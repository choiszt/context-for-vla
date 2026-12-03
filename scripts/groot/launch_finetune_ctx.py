#!/usr/bin/env python
"""GR00T N1.6 fine-tuning launcher for Context-for-VLA.

Mirrors Isaac-GR00T ``gr00t/experiment/launch_finetune.py`` at branch n1d6, commit
9b37aa1ce69c73c6d165233fa88128283bba4508 (same FinetuneConfig CLI, same config assembly) and adds
switches that upstream does not expose:

--formalize-language / --no-formalize-language   (default here: --no-formalize-language)
    With formalize_language=True the processor lowercases the instruction and deletes every
    character matching [^\\w\\s] before tokenization. When fine-tuning from a checkpoint,
    Gr00tN1d6Processor.from_pretrained ignores a formalize_language override (it is not in its
    override_keys), so the base checkpoint's processor_config.json value (True for
    nvidia/GR00T-N1.6-3B) silently wins. This launcher applies the override. The value is saved in
    <output>/processor/processor_config.json and copied into every checkpoint, so serving a
    checkpoint (gr00t/eval/run_gr00t_server.py or serve_n16.py) uses the same setting.
--language-key annotation.<source>.<type>[.<name>]
    Which annotation column is the language input. Upstream always uses
    modality_configs[tag]["language"].modality_keys[0] (for LIBERO_PANDA:
    annotation.human.action.task_description). The part after "annotation." must be listed under
    "annotation" in <dataset>/meta/modality.json; its "original_key" (default: the full key) is the
    parquet column holding indices into meta/tasks.jsonl. "task"/"sub_task" read episodes.jsonl.
--seed N                  config.data.seed (upstream: always 42).
--tune-top-llm-layers N   override the base checkpoint's value (4 for GR00T-N1.6-3B).
--video-backend NAME      config.data.video_backend (default torchcodec, as upstream).
--use-ddp                 DDP instead of DeepSpeed ZeRO-2 when num_gpus > 1.
--backbone-logits-last-only   memory only (2026-11-07): the backbone LM builds vocabulary logits for the last position
                          only (GR00T reads hidden states, never the logits); loss and gradients unchanged. Default off.

Run it exactly like the upstream script: ``python launch_finetune_ctx.py ...`` for one GPU,
``torchrun --nproc_per_node=N --master_port=P launch_finetune_ctx.py ... --num-gpus N`` for N GPUs.
"""

from dataclasses import asdict, dataclass, replace
import datetime
import json
import os
from pathlib import Path
import sys

import tyro

from gr00t.configs.base_config import get_default_config
from gr00t.configs.finetune_config import FinetuneConfig


UPSTREAM_COMMIT = "9b37aa1ce69c73c6d165233fa88128283bba4508"
LANG_KEYS_FROM_EPISODES = ("task", "sub_task")


@dataclass
class CtxFinetuneConfig(FinetuneConfig):
    formalize_language: bool = False
    """Lowercase the instruction and strip punctuation (upstream processor default: True)."""

    language_key: str | None = None
    """Annotation column used as language input, e.g. annotation.human.ctx_L3 (None: embodiment default)."""

    seed: int = 42
    """Data sampling and training seed (config.data.seed)."""

    tune_top_llm_layers: int | None = None
    """Number of top LLM layers to fine-tune (None: keep the base checkpoint's value, 4)."""

    video_backend: str = "torchcodec"
    """Video decoding backend for training data (config.data.video_backend)."""

    use_ddp: bool = False
    """Use DDP instead of DeepSpeed ZeRO-2 for multi-GPU training."""

    backbone_logits_last_only: bool = False
    """Memory only (2026-11-07): the backbone's Qwen3 LM computes vocabulary logits for the last position only.
    GR00T reads hidden_states[-1] and never the logits (gr00t/model/modules/eagle_backbone.py forward), so the
    [batch, tokens, vocabulary] logits -- 27.5 GiB at ~1.2k backbone tokens x 80 samples per GPU, the OOM of the E1 pad
    smoke one job group (Qwen3 lm_head, 10-16) -- are not built; loss and gradients are unchanged. Also sets
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True unless already set (allocator only)."""


def load_modality_config(modality_config_path: str):
    """Same as upstream launch_finetune.load_modality_config."""
    import importlib

    path = Path(modality_config_path)
    if path.exists() and path.suffix == ".py":
        sys.path.append(str(path.parent))
        importlib.import_module(path.stem)
        print(f"Loaded modality config: {path}")
    else:
        raise FileNotFoundError(f"Modality config path does not exist: {modality_config_path}")


def patch_processor_formalize_language():
    """Make Gr00tN1d6Processor.from_pretrained honour a formalize_language override."""
    from gr00t.model.gr00t_n1d6.processing_gr00t_n1d6 import Gr00tN1d6Processor

    if getattr(Gr00tN1d6Processor, "_context_vla_formalize_patch", False):
        return
    original = Gr00tN1d6Processor.from_pretrained.__func__

    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        value = kwargs.pop("formalize_language", None)
        processor = original(cls, pretrained_model_name_or_path, **kwargs)
        if value is not None:
            before = processor.formalize_language
            processor.formalize_language = bool(value)
            print(
                f"[context-vla] processor.formalize_language: checkpoint={before} -> {processor.formalize_language}",
                flush=True,
            )
        return processor

    Gr00tN1d6Processor.from_pretrained = classmethod(from_pretrained)
    Gr00tN1d6Processor._context_vla_formalize_patch = True


def patch_tune_top_llm_layers(n: int):
    """Pass tune_top_llm_layers=n to AutoModel.from_pretrained in the N1.6 training pipeline."""
    import transformers

    import gr00t.model.gr00t_n1d6.setup as setup_module

    class _AutoModelTopLayers:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            kwargs.setdefault("tune_top_llm_layers", n)
            return transformers.AutoModel.from_pretrained(*args, **kwargs)

    setup_module.AutoModel = _AutoModelTopLayers


def patch_backbone_logits_last_only():
    """Qwen3ForCausalLM.forward with logits_to_keep=1 whenever no labels are passed (see CtxFinetuneConfig)."""
    from transformers.models.qwen3 import modeling_qwen3

    cls = modeling_qwen3.Qwen3ForCausalLM
    if getattr(cls, "_context_vla_logits_last_only", False):
        return
    original = cls.forward

    def forward(self, *args, **kwargs):
        if kwargs.get("labels") is None and not kwargs.get("logits_to_keep"):
            kwargs["logits_to_keep"] = 1
        return original(self, *args, **kwargs)

    cls.forward = forward
    cls._context_vla_logits_last_only = True
    print("[context-vla] Qwen3ForCausalLM logits: last position only (labels None)", flush=True)


def check_language_key(dataset_path: str, key: str) -> dict:
    """Fail fast if the dataset does not carry the requested language column."""
    if key in LANG_KEYS_FROM_EPISODES:
        return {"key": key, "source": "meta/episodes.jsonl tasks"}
    if not key.startswith("annotation."):
        raise ValueError(f"--language-key must start with 'annotation.' (or be task/sub_task): {key}")
    meta = Path(dataset_path) / "meta"
    modality = json.loads((meta / "modality.json").read_text())
    sub = key[len("annotation."):]
    annotations = modality.get("annotation", {})
    if sub not in annotations:
        raise ValueError(
            f"{sub!r} is not listed under 'annotation' in {meta / 'modality.json'}; listed: {sorted(annotations)}"
        )
    column = annotations[sub].get("original_key", key)
    features = json.loads((meta / "info.json").read_text()).get("features", {})
    if column not in features:
        raise ValueError(f"column {column!r} (for {key}) is not a feature in {meta / 'info.json'}")
    return {"key": key, "parquet_column": column, "values": "indices into meta/tasks.jsonl"}


def build_config(ft: CtxFinetuneConfig):
    """Upstream launch_finetune.py config assembly + the Context-for-VLA switches."""
    from gr00t.data.types import ModalityConfig  # noqa: F401  (type of the replaced entry)

    embodiment_tag = ft.embodiment_tag.value
    if ft.modality_config_path is not None:
        load_modality_config(ft.modality_config_path)

    config = get_default_config().load_dict(
        {
            "data": {
                "download_cache": False,
                "datasets": [
                    {
                        "dataset_paths": [ft.dataset_path],
                        "mix_ratio": 1.0,
                        "embodiment_tag": embodiment_tag,
                    }
                ],
            }
        }
    )
    config.load_config_path = None

    # --- upstream overrides (launch_finetune.py @ n1d6) ---
    config.model.tune_llm = ft.tune_llm
    config.model.tune_visual = ft.tune_visual
    config.model.tune_projector = ft.tune_projector
    config.model.tune_diffusion_model = ft.tune_diffusion_model
    config.model.state_dropout_prob = ft.state_dropout_prob
    config.model.random_rotation_angle = ft.random_rotation_angle
    config.model.color_jitter_params = ft.color_jitter_params
    if ft.extra_augmentation_config:
        config.model.extra_augmentation_config = json.loads(ft.extra_augmentation_config)
    else:
        config.model.extra_augmentation_config = None

    config.model.load_bf16 = False
    config.model.reproject_vision = False
    config.model.eagle_collator = True
    config.model.model_name = "nvidia/Eagle-Block2A-2B-v2"
    config.model.backbone_trainable_params_fp32 = True
    config.model.use_relative_action = True

    config.training.experiment_name = ft.experiment_name
    config.training.start_from_checkpoint = ft.base_model_path
    config.training.optim = "adamw_torch"
    config.training.global_batch_size = ft.global_batch_size
    config.training.dataloader_num_workers = ft.dataloader_num_workers
    config.training.learning_rate = ft.learning_rate
    config.training.gradient_accumulation_steps = ft.gradient_accumulation_steps
    config.training.output_dir = ft.output_dir
    config.training.save_steps = ft.save_steps
    config.training.save_total_limit = ft.save_total_limit
    config.training.num_gpus = ft.num_gpus
    config.training.use_wandb = ft.use_wandb
    config.training.max_steps = ft.max_steps
    config.training.weight_decay = ft.weight_decay
    config.training.warmup_ratio = ft.warmup_ratio
    config.training.wandb_project = ft.wandb_project

    config.data.shard_size = ft.shard_size
    config.data.episode_sampling_rate = ft.episode_sampling_rate
    config.data.num_shards_per_epoch = ft.num_shards_per_epoch

    # --- Context-for-VLA additions ---
    config.model.formalize_language = ft.formalize_language
    if ft.tune_top_llm_layers is not None:
        config.model.tune_top_llm_layers = ft.tune_top_llm_layers
    config.data.seed = ft.seed
    config.data.video_backend = ft.video_backend
    config.training.use_ddp = ft.use_ddp
    language = None
    if ft.language_key is not None:
        language = check_language_key(ft.dataset_path, ft.language_key)
        modality_configs = config.data.modality_configs[embodiment_tag]
        modality_configs["language"] = replace(modality_configs["language"], modality_keys=[ft.language_key])
    return config, language


def apply_patches(ft: CtxFinetuneConfig):
    patch_processor_formalize_language()
    if ft.tune_top_llm_layers is not None:
        patch_tune_top_llm_layers(ft.tune_top_llm_layers)
    if ft.backbone_logits_last_only:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        patch_backbone_logits_last_only()


def _versions() -> dict:
    out = {}
    for name in ("torch", "transformers", "flash_attn", "deepspeed", "torchcodec", "tyro"):
        try:
            out[name] = __import__(name).__version__
        except Exception as exc:  # recorded, not fatal
            out[name] = f"unavailable: {exc.__class__.__name__}"
    import torch

    out["torch_cuda"] = torch.version.cuda
    return out


def record(ft: CtxFinetuneConfig, config, language):
    if int(os.environ.get("RANK", "0")) != 0:
        return
    import gr00t

    repo = Path(gr00t.__file__).resolve().parents[1]
    commit_file = repo / "GIT_COMMIT"
    out = Path(config.training.output_dir)
    if config.training.experiment_name:
        out = out / config.training.experiment_name
    out.mkdir(parents=True, exist_ok=True)
    args = {k: (v.value if hasattr(v, "value") else v) for k, v in asdict(ft).items()}
    rec = {
        "at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "launcher": str(Path(__file__).resolve()),
        "upstream_commit_expected": UPSTREAM_COMMIT,
        "gr00t_repo": str(repo),
        "gr00t_repo_commit": commit_file.read_text().strip() if commit_file.exists() else None,
        "args": args,
        "effective": {
            "formalize_language": config.model.formalize_language,
            "language_key": config.data.modality_configs[ft.embodiment_tag.value]["language"].modality_keys,
            "language_source": language,
            "seed": config.data.seed,
            "video_backend": config.data.video_backend,
            "use_ddp": config.training.use_ddp,
            "tune_top_llm_layers": ft.tune_top_llm_layers if ft.tune_top_llm_layers is not None else "checkpoint",
            "backbone_logits_last_only": ft.backbone_logits_last_only,
            "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        },
        "versions": _versions(),
        "argv": sys.argv,
    }
    (out / "context_vla_launch.json").write_text(json.dumps(rec, indent=2, default=str) + "\n")
    print("[context-vla] launch record:", json.dumps(rec["effective"], default=str), flush=True)


def main(argv=None):
    if "LOGURU_LEVEL" not in os.environ:
        os.environ["LOGURU_LEVEL"] = "INFO"
    ft = tyro.cli(CtxFinetuneConfig, description=__doc__, args=argv)
    import gr00t

    commit_file = Path(gr00t.__file__).resolve().parents[1] / "GIT_COMMIT"
    if "GROOT_COMMIT_HASH" not in os.environ and commit_file.exists():
        os.environ["GROOT_COMMIT_HASH"] = commit_file.read_text().strip()
    apply_patches(ft)
    config, language = build_config(ft)
    record(ft, config, language)
    from gr00t.experiment.experiment import run

    run(config)


if __name__ == "__main__":
    main()
