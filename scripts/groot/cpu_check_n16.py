#!/usr/bin/env python
"""CPU checks of the GR00T N1.6 runtime (dev host; no GPU). Writes a JSON report.

1 imports/versions; torchcodec with the bundled FFmpeg
2 processor from the base checkpoint; formalize_language: stock override ignored, wrapper override works
3 text survival: "progress: 2/3 done; memory: <76, 83>" through processor + tokenizer, both settings
4 language-key selection: a demo copy with two extra annotation columns, built through the real training
  data pipeline (launch_finetune_ctx.build_config -> Gr00tN1d6Pipeline._create_dataset), 8 samples collated
5 model: bf16 load on CPU, parameter / trainable counts (tune_top_llm_layers), one zero-shot inference
  on demo_data/gr1.PickNPlace (pretraining embodiment GR1) and one on the cube_to_bowl_5 copy
  (NEW_EMBODIMENT, statistics from step 4).
  CPU only: Eagle hard-requires flash_attention_2, which has no CPU kernel. For this check the flash
  availability test is bypassed at construction and attention is switched to SDPA afterwards (LLM:
  "sdpa"; SigLIP2 vision: per-image SDPA, equivalent to the packed varlen flash call). Not used on GPU.
Usage: cpu_check_n16.py --weights DIR --work DIR --report FILE [--skip-model]
"""
import argparse
import gc
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback

import numpy as np


TEXT = "progress: 2/3 done; memory: <76, 83>"
REPORT = {"checks": {}}


def rss_gb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)


def check(name):
    def deco(fn):
        def run(*a, **k):
            t = time.time()
            try:
                out = fn(*a, **k)
                REPORT["checks"][name] = {"ok": True, "seconds": round(time.time() - t, 1), "peak_rss_gb": rss_gb(), **(out or {})}
            except Exception as exc:
                REPORT["checks"][name] = {"ok": False, "seconds": round(time.time() - t, 1), "error": repr(exc),
                                          "traceback": traceback.format_exc()[-3000:]}
            print(f"== {name}: {json.dumps(REPORT['checks'][name], default=str)[:3000]}", flush=True)
            return REPORT["checks"][name]
        return run
    return deco


@check("1_imports")
def imports():
    import flash_attn
    import torch
    import torchcodec  # noqa: F401  (raises if no FFmpeg 4-7 can be loaded)
    import transformers

    import gr00t

    maps = open("/proc/self/maps").read()
    ff = sorted({l.split()[-1] for l in maps.splitlines() if "libavcodec.so" in l})
    return {"python": sys.version.split()[0], "torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(), "flash_attn": flash_attn.__version__,
            "transformers": transformers.__version__, "gr00t": str(Path(gr00t.__file__).parent),
            "torchcodec_ffmpeg_libavcodec": ff}


@check("2_processor_formalize_switch")
def processor_switch(weights):
    from transformers import AutoProcessor

    import gr00t.model  # noqa: F401  (registers Gr00tN1d6 with the Auto classes)

    base = AutoProcessor.from_pretrained(weights)
    stock = AutoProcessor.from_pretrained(weights, formalize_language=False)
    import launch_finetune_ctx as L

    L.patch_processor_formalize_language()
    patched = AutoProcessor.from_pretrained(weights, formalize_language=False)
    assert base.formalize_language is True
    assert stock.formalize_language is True, "stock from_pretrained unexpectedly honoured the override"
    assert patched.formalize_language is False
    return {"processor_class": type(base).__name__,
            "checkpoint_formalize_language": base.formalize_language,
            "stock_from_pretrained_with_formalize_language_False": stock.formalize_language,
            "wrapper_patched_from_pretrained_with_formalize_language_False": patched.formalize_language,
            "letter_box_transform": getattr(base, "letter_box_transform", None),
            "embodiments_with_modality_configs": sorted(base.get_modality_configs()),
            "embodiments_with_statistics": sorted(base.state_action_processor.statistics)}


@check("3_text_survival")
def text_survival(weights, repo):
    from transformers import AutoProcessor

    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.types import MessageType

    proc = AutoProcessor.from_pretrained(weights)
    proc.eval()
    mc = proc.get_modality_configs()["gr1"]
    loader = LeRobotEpisodeLoader(repo / "demo_data/gr1.PickNPlace", mc, video_backend="torchcodec")
    step = extract_step_data(loader[0], 0, mc, EmbodimentTag.GR1)
    original_text = step.text
    step.text = TEXT
    import re

    tok = proc.processor.tokenizer
    formalized = re.sub(r"[^\w\s]", "", TEXT.lower())  # what the processor does when formalize_language=True
    out = {"original_demo_text": original_text, "input": TEXT, "formalized_form": formalized}
    for flag in (True, False):
        proc.formalize_language = flag
        sample = proc([{"type": MessageType.EPISODE_STEP.value, "content": step}])
        prompt = sample["vlm_content"]["text"]
        ids = proc.collator([sample])["inputs"]["input_ids"][0].tolist()
        decoded = tok.decode(ids)
        out[f"formalize_{flag}"] = {
            "raw_text_in_prompt": TEXT in prompt,
            "raw_text_in_decoded_input_ids": TEXT in decoded,
            "formalized_text_in_decoded_input_ids": formalized in decoded,
            "sequence_length": len(ids),
            "decoded_head": decoded[:160],
        }
    assert out["formalize_False"]["raw_text_in_prompt"] and out["formalize_False"]["raw_text_in_decoded_input_ids"]
    assert out["formalize_True"]["formalized_text_in_decoded_input_ids"] and not out["formalize_True"]["raw_text_in_prompt"]
    out["instruction_tokens_raw"] = len(tok(TEXT, add_special_tokens=False)["input_ids"])
    out["instruction_tokens_formalized"] = len(tok(formalized, add_special_tokens=False)["input_ids"])
    return out


@check("4_language_key_selection_training_pipeline")
def language_key(weights, repo, work, state):
    import make_ctx_demo

    import launch_finetune_ctx as L
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.model.gr00t_n1d6.setup import Gr00tN1d6Pipeline

    demo = make_ctx_demo.main(repo / "demo_data/cube_to_bowl_5", work / "cube_to_bowl_5_ctx")
    ft = L.CtxFinetuneConfig(
        base_model_path=str(weights), dataset_path=demo["dataset"], embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
        modality_config_path=str(repo / "examples/SO100/so100_config.py"),
        language_key="annotation.human.ctx_b", formalize_language=False, global_batch_size=8,
        dataloader_num_workers=0, output_dir=str(work / "ft-cpu-check"), num_gpus=1, max_steps=20, save_steps=20,
        shard_size=256, color_jitter_params={"brightness": 0.3, "contrast": 0.4, "saturation": 0.5, "hue": 0.08})
    L.apply_patches(ft)
    config, language = L.build_config(ft)
    config.validate()
    cfg_dir = work / "ft-cpu-check" / "experiment_cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    pipe = Gr00tN1d6Pipeline(config, cfg_dir)
    train_ds, _ = pipe._create_dataset(cfg_dir)
    proc = pipe.processor
    assert proc.formalize_language is False, "pipeline processor still formalizes language"
    lang_keys = proc.get_modality_configs()["new_embodiment"]["language"].modality_keys
    expected = {v["text"] for v in demo["columns"]["annotation.human.ctx_b"].values()}
    samples, texts = [], []
    it = iter(train_ds)
    for _ in range(8):
        s = next(it)
        samples.append(s)
        p = s["vlm_content"]["text"]
        texts.append(next((t for t in expected if t in p), "NOT FOUND: " + p[:200]))
    batch = proc.collator(samples)["inputs"]
    shapes = {k: list(v.shape) for k, v in batch.items() if hasattr(v, "shape")}
    assert all(not t.startswith("NOT FOUND") for t in texts), texts
    state["ne_processor"] = proc
    del train_ds, it, samples
    gc.collect()
    return {"language_source": language, "processor_language_keys": lang_keys,
            "formalize_language_in_pipeline_processor": proc.formalize_language,
            "texts_of_8_samples": texts, "collated_shapes": shapes,
            "video_backend": config.data.video_backend}


def cpu_attention_shim():
    """Test-only: allow constructing the flash-attention model on CPU; see module docstring."""
    import torch
    import torch.nn.functional as F
    import transformers.modeling_utils as mu

    mu.PreTrainedModel._check_and_enable_flash_attn_2 = classmethod(lambda cls, config, *a, **k: config)

    def per_image_sdpa(module, query, key, value, attention_mask=None, dropout=0.0, scaling=None,
                       seq_len_list=None, **kwargs):
        lens = seq_len_list or [query.shape[2]]
        outs, s = [], 0
        for n in lens:
            outs.append(F.scaled_dot_product_attention(query[:, :, s:s + n], key[:, :, s:s + n], value[:, :, s:s + n],
                                                       scale=scaling, is_causal=False))
            s += n
        assert s == query.shape[2]
        return torch.cat(outs, dim=2).transpose(1, 2).contiguous(), None

    mu.AttentionInterface._global_mapping["cpu_per_image_sdpa"] = per_image_sdpa


def switch_attention(model):
    switched = {}
    for m in model.modules():
        cfg = getattr(m, "config", None)
        for c in [cfg] + [getattr(cfg, n, None) for n in ("text_config", "vision_config")]:
            mt = getattr(c, "model_type", None)
            if mt == "qwen3":
                c._attn_implementation = "sdpa"
            elif mt == "siglip2_vision_model":
                c._attn_implementation = "cpu_per_image_sdpa"
            else:
                continue
            switched[mt] = c._attn_implementation
    return switched


def make_policy(model, processor, tag):
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    from gr00t.policy.policy import BasePolicy

    pol = Gr00tPolicy.__new__(Gr00tPolicy)  # Gr00tPolicy.__init__ minus loading (it loads fp32 first: ~13 GB)
    BasePolicy.__init__(pol, strict=True)
    pol.model, pol.processor, pol.embodiment_tag = model, processor, tag
    pol.processor.eval()
    pol.modality_configs = processor.get_modality_configs()[tag.value]
    pol.collate_fn = processor.collator
    pol.language_key = pol.modality_configs["language"].modality_keys[0]
    return pol


def observation_from_step(step, language_key, text):
    obs = {"video": {k: np.stack(v)[None] for k, v in step.images.items()},
           "state": {k: np.asarray(v, dtype=np.float32)[None] for k, v in step.states.items()},
           "language": {language_key: [[text]]}}
    return obs


@check("5_model_cpu_bf16_inference")
def model_check(weights, repo, work, state):
    import torch
    from transformers import AutoModel, AutoProcessor

    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
    from gr00t.data.embodiment_tags import EmbodimentTag

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))
    cpu_attention_shim()
    t = time.time()
    model = AutoModel.from_pretrained(weights, torch_dtype=torch.bfloat16)
    load_s = round(time.time() - t, 1)
    rss_after_load = rss_gb()
    total = sum(p.numel() for p in model.parameters())
    trainable = {n: p.numel() for n, p in model.named_parameters() if p.requires_grad}
    llm_layers = len(model.backbone.model.language_model.model.layers)
    trainable_llm_layers = sorted({int(n.split("layers.")[1].split(".")[0]) for n in trainable
                                   if "language_model.model.layers." in n})
    by_part = {}
    for n, c in trainable.items():
        part = "backbone.llm_layers" if "language_model" in n else n.split(".")[0] + "." + n.split(".")[1]
        by_part[part] = by_part.get(part, 0) + c
    model.eval()
    model.to(dtype=torch.bfloat16)
    switched = switch_attention(model)
    out = {"load_seconds": load_s, "rss_gb_after_load": rss_after_load, "params_total": total,
           "params_trainable_as_loaded": sum(trainable.values()), "trainable_by_part": by_part,
           "config_tune_top_llm_layers": model.config.tune_top_llm_layers, "llm_layers_kept": llm_layers,
           "trainable_llm_layer_indices": trainable_llm_layers, "attention_cpu": switched}

    # (a) zero-shot, base checkpoint, demo_data/gr1.PickNPlace (pretraining embodiment GR1)
    proc = AutoProcessor.from_pretrained(weights)
    pol = make_policy(model, proc, EmbodimentTag.GR1)
    mc = pol.modality_configs
    loader = LeRobotEpisodeLoader(repo / "demo_data/gr1.PickNPlace", mc, video_backend="torchcodec")
    step = extract_step_data(loader[0], 0, mc, EmbodimentTag.GR1)
    # the "task" key is random.choice(episodes.jsonl tasks) upstream, which here may be "valid": use tasks[0]
    instruction = loader.episodes_metadata[0]["tasks"][0]
    obs = observation_from_step(step, pol.language_key, instruction)
    torch.manual_seed(0)
    t = time.time()
    action, _ = pol.get_action(obs)
    infer_s = round(time.time() - t, 1)
    err, hold = {}, {}
    for k, v in action.items():
        assert np.isfinite(v).all(), k
        gt = step.actions[k]  # (16, D), physical units
        err[k] = round(float(np.abs(v[0] - gt).mean()), 4)
        if k in step.states:
            hold[k] = round(float(np.abs(np.repeat(step.states[k][-1:], len(gt), 0) - gt).mean()), 4)
    out["gr1_zero_shot"] = {"instruction": instruction, "seconds": infer_s,
                            "action_shapes": {k: list(v.shape) for k, v in action.items()},
                            "mae_vs_demo_actions": err, "mae_hold_current_state_baseline": hold}

    # (b) NEW_EMBODIMENT on the cube_to_bowl_5 copy, raw text under the selected key (statistics: step 4)
    ne = state.get("ne_processor")
    if ne is not None:
        pol2 = make_policy(model, ne, EmbodimentTag.NEW_EMBODIMENT)
        mc2 = pol2.modality_configs
        loader2 = LeRobotEpisodeLoader(work / "cube_to_bowl_5_ctx", mc2, video_backend="torchcodec")
        step2 = extract_step_data(loader2[0], 10, mc2, EmbodimentTag.NEW_EMBODIMENT)
        obs2 = observation_from_step(step2, pol2.language_key, step2.text)
        t = time.time()
        action2, _ = pol2.get_action(obs2)
        out["cube_to_bowl_5_new_embodiment"] = {
            "language_key": pol2.language_key, "instruction": step2.text, "seconds": round(time.time() - t, 1),
            "action_shapes": {k: list(v.shape) for k, v in action2.items()},
            "finite": bool(all(np.isfinite(v).all() for v in action2.values())),
            "note": "base checkpoint has no trained NEW_EMBODIMENT projector: call path only"}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--skip-model", action="store_true")
    a = ap.parse_args()
    import gr00t

    repo = Path(gr00t.__file__).resolve().parents[1]
    a.work.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    REPORT.update({"weights": str(a.weights), "repo": str(repo),
                   "repo_commit": (repo / "GIT_COMMIT").read_text().strip() if (repo / "GIT_COMMIT").exists() else None,
                   "started_unix": time.time()})
    state = {}
    imports()
    processor_switch(a.weights)
    text_survival(a.weights, repo)
    language_key(a.weights, repo, a.work, state)
    if not a.skip_model:
        model_check(a.weights, repo, a.work, state)
    REPORT["all_ok"] = all(c["ok"] for c in REPORT["checks"].values())
    REPORT["peak_rss_gb"] = rss_gb()
    a.report.write_text(json.dumps(REPORT, indent=2, default=str) + "\n")
    print("CPU_CHECK_ALL_OK" if REPORT["all_ok"] else "CPU_CHECK_FAILED", flush=True)
    sys.exit(0 if REPORT["all_ok"] else 1)


if __name__ == "__main__":
    main()
