#!/usr/bin/env python3
"""GR00T N1.6 text-length check of a corrected RoboCasa release's trainable conditions (Context-for-VLA, 2026-10-31;
scripts/core1/appx/prepare_casafix.py; the labelling LLM's reviews a project note item 2
and a project note items 1-3).

The training path of the GR00T runs (Gr00tN1d6Processor.from_pretrained(base), formalize_language off as
launch_finetune_ctx.py --no-formalize-language, the run's frozen modality config):
  1. images: one real training sample of the base RoboCasa GR00T dataset (images do not depend on the text) through
     ShardedSingleStepDataset -> ShardedMixtureDataset(processor, training=True); its vlm_content images are the
     processor's own transformed frames, T x V of them (delta_indices x the config's video keys: 3 RoboCasa cameras),
     checked against the frozen config;
  2. text: the Eagle text tokens of every string a trainable condition uses; then its K longest strings through
     _apply_vlm_processing (chat template + the sample's images, exactly as _get_vlm_inputs calls it) and the
     collator's own processor call (padding=True, no truncation argument) = the training input_ids;
  3. no truncation: that encoding must equal an explicit no-truncation reference (same text and images,
     truncation=False, padding=False), and the decoded training input_ids must contain the whole string, tail included;
  4. cap: only the limits that act on the final input_ids, each with its file and field: the Eagle language backbone's
     text_config.max_position_embeddings and the tokenizer's model_max_length; vision / tiling fields are reported apart.
     A condition passes when the longest training input of its K longest strings fits the cap and every check of 3 holds.
     No such limit found = unverified = fail.

Run with the GR00T runtime python after its env.sh, CPU only:
  source /tmp/context-vla-groot-n16-20261003/env.sh; /tmp/context-vla-groot-n16-20261003/venv/bin/python \
      casafix_groot_tokens.py --release R --conditions I+M --config RUN/code/robocasa365_context_config.py --report F
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import datetime
import hashlib
import json
import os
import pathlib
import shutil
import sys
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
BASE = ROOT / 'datasets/groot-robocasa-20261003/root'
SLUG = {'I': 'cond_I', 'I+P': 'cond_IP', 'I+M': 'cond_IM', 'I+PM': 'cond_IPM', 'N': 'cond_N'}


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def scratch_copy(src, dst):
    """meta (stats copied, tasks.jsonl linked), data/ and videos/ symlinked: GR00T may write relative stats into meta."""
    (dst / 'meta').mkdir(parents=True)
    for f in sorted((src / 'meta').iterdir()):
        if f.name == 'tasks.jsonl':
            os.symlink(f.resolve(), dst / 'meta' / f.name)
        elif f.is_file():
            shutil.copy(f, dst / 'meta' / f.name)
    for d in ('data', 'videos'):
        os.symlink((src / d).resolve(), dst / d)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--release', type=pathlib.Path, required=True)
    p.add_argument('--conditions', required=True, help='comma-separated trainable conditions')
    p.add_argument('--config', type=pathlib.Path, required=True, help="the run's frozen robocasa365_context_config.py")
    p.add_argument('--base-model', type=pathlib.Path, default=ROOT / 'weights/GR00T-N1.6-3B')
    p.add_argument('--sample-dataset', type=pathlib.Path, default=BASE / 'per_task/validation/CuttingToolSelection')
    p.add_argument('--top-k', type=int, default=16)
    p.add_argument('--video-backend', default='torchcodec')
    p.add_argument('--report', type=pathlib.Path, required=True)
    p.add_argument('--slugs', default='', help='content conditions (2026-11-01): COND=cond_<slug>,... their GR00T columns')
    a = p.parse_args()
    t0 = time.monotonic()
    conds = a.conditions.split(',')
    if a.slugs:  # additive: the W1 columns above are never re-bound
        new = dict(x.split('=', 1) for x in a.slugs.split(','))
        if set(new) & set(SLUG) or set(new.values()) & set(SLUG.values()):
            raise SystemExit('--slugs re-binds a W1 condition or column: %s' % new)
        SLUG.update(new)
    os.environ['CVLA_GROOT_NO_REGISTER'] = '1'
    import importlib.util
    spec = importlib.util.spec_from_file_location('robocasa365_context_config_casafix', str(a.config))
    cfgmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfgmod)
    import gr00t
    import transformers
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS, register_modality_config
    from gr00t.data.dataset.sharded_mixture_dataset import ShardedMixtureDataset
    from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.model.gr00t_n1d6 import processing_gr00t_n1d6
    from gr00t.model.gr00t_n1d6.processing_gr00t_n1d6 import Gr00tN1d6Processor
    tag = EmbodimentTag.NEW_EMBODIMENT
    problems = []
    rep = {'release': str(a.release), 'manifest_sha256': sha(a.release / 'manifest.json'), 'conditions': conds,
           'config': str(a.config), 'config_sha256': sha(a.config), 'base_model': str(a.base_model),
           'gr00t_module': os.path.dirname(gr00t.__file__), 'transformers': transformers.__version__,
           'processor_source': processing_gr00t_n1d6.__file__, 'processor_source_sha256': sha(processing_gr00t_n1d6.__file__),
           'started': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'), 'conditions_report': {}}
    key = 'annotation.human.' + SLUG[conds[0]]
    # 2026-11-01: a content condition's column exists only in its own converted dataset, while the image sample comes
    # from the base dataset (W1 columns); images and processor do not depend on the text column, and the strings are
    # tokenized explicitly below, so the sample is read under cond_I there. Every W1 condition keeps its own key.
    base_keys = json.loads((a.sample_dataset / 'meta' / 'modality.json').read_text()).get('annotation', {})
    if key[len('annotation.'):] not in base_keys:
        key = rep['sample_language_key'] = 'annotation.human.cond_I'
    cfg = cfgmod.make_config(key)
    if tag.value not in MODALITY_CONFIGS:
        register_modality_config(cfg, embodiment_tag=tag)
    MODALITY_CONFIGS[tag.value] = cfg
    proc = Gr00tN1d6Processor.from_pretrained(str(a.base_model), modality_configs={tag.value: cfg}, use_relative_action=True)
    proc.formalize_language = False
    collator = proc.collator
    vlm = collator.processor
    tok = vlm.tokenizer
    eagle = pathlib.Path(tok.name_or_path)
    rep['eagle'] = {'dir': str(eagle), **{f: sha(eagle / f) for f in ('config.json', 'tokenizer_config.json',
                                                                      'processor_config.json') if (eagle / f).is_file()}}
    # 4. limits on the final input_ids (and the other length fields, reported apart)
    econf = json.loads((eagle / 'config.json').read_text()) if (eagle / 'config.json').is_file() else {}
    limits = {}
    llm = (econf.get('text_config') or {}).get('max_position_embeddings')
    if isinstance(llm, int) and llm > 0:
        limits['%s:text_config.max_position_embeddings' % (eagle / 'config.json')] = llm
    tml = getattr(tok, 'model_max_length', None)
    if isinstance(tml, int) and 0 < tml < 10 ** 9:
        limits['tokenizer.model_max_length (%s)' % (eagle / 'tokenizer_config.json')] = tml
    rep['input_id_limits'] = limits
    rep['other_length_fields'] = {k: econf.get(k) for k in ('max_dynamic_tiles', 'image_token_index') if k in econf}
    pconf = eagle / 'processor_config.json'
    if pconf.is_file():
        rep['other_length_fields'].update({'processor.' + k: v for k, v in json.loads(pconf.read_text()).items()
                                           if k in ('pixels_per_token', 'image_token', 'video_token')})
    cap = min(limits.values()) if limits else None
    rep['cap'] = cap
    if cap is None:
        problems.append('no limit on the final input_ids found in the frozen Eagle config / tokenizer: unverified')
    # 1. one real training sample's images
    video = cfg['video']
    want_images = len(video.modality_keys) * len(video.delta_indices)
    scratch = pathlib.Path(tempfile.mkdtemp(prefix='casafix-groot-tokens-', dir='/tmp'))
    try:
        path = scratch / a.sample_dataset.name
        scratch_copy(a.sample_dataset, path)
        ds = ShardedSingleStepDataset(dataset_path=path, embodiment_tag=tag, modality_configs=cfg,
                                      video_backend=a.video_backend, shard_size=32, episode_sampling_rate=0.1, seed=42)
        mix = ShardedMixtureDataset(datasets=[ds], weights=[1.0], processor=proc, seed=42, training=True,
                                    num_shards_per_epoch=4)
        sample = next(iter(mix))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    pil = sample['vlm_content']['images']
    images = np.stack([np.transpose(np.asarray(im), (2, 0, 1)) for im in pil])
    rep['images'] = {'from_sample': len(pil), 'expected_from_config': want_images, 'video_keys': list(video.modality_keys),
                     'delta_indices': list(video.delta_indices), 'shape': list(images.shape),
                     'sample_dataset': str(a.sample_dataset)}
    if len(pil) != want_images or want_images != 3 * len(video.delta_indices):
        problems.append('images: %d from the sample, %d from the config (3 RoboCasa cameras x %d frames)'
                        % (len(pil), want_images, len(video.delta_indices)))
    print(json.dumps({'images': rep['images'], 'cap': cap, 'limits': limits}), flush=True)
    # 2-3. every used string's text tokens; the K longest through the training path, checked against no truncation
    for c in conds:
        strings = json.loads((a.release / ('prompts-%s.json' % c)).read_text())
        index = np.load(a.release / ('prompts-%s.npy' % c))
        used = np.unique(index).tolist()
        counts = []
        for b in range(0, len(used), 4096):
            counts += [len(x) for x in tok([strings[j] for j in used[b:b + 4096]], add_special_tokens=False)['input_ids']]
        order = np.argsort(counts)[::-1][:a.top_k].tolist()
        rec = {'unique_strings': len(used), 'text_tokens_max': int(max(counts)),
               'text_tokens_mean': round(float(np.mean(counts)), 2), 'checked': []}
        for i in order:
            s = strings[used[i]]
            vc = proc._apply_vlm_processing(images, s)['vlm_content']
            imgs, _ = vlm.process_vision_info([vc['conversation']])
            enc = vlm(text=[vc['text']], images=imgs, return_tensors='pt', padding=True)['input_ids'][0].tolist()
            ref = vlm(text=[vc['text']], images=imgs, return_tensors='pt', padding=False,
                      truncation=False)['input_ids'][0].tolist()
            decoded = tok.decode(enc, skip_special_tokens=False)
            chk = {'text_tokens': counts[i], 'input_ids': len(enc), 'equals_no_truncation_reference': enc == ref,
                   'string_in_decoded_input': s in decoded, 'string_in_chat_text': s in vc['text']}
            chk['ok'] = cap is not None and chk['input_ids'] <= cap and all(
                chk[k] for k in ('equals_no_truncation_reference', 'string_in_decoded_input', 'string_in_chat_text'))
            rec['checked'].append(chk)
        rec['longest'] = strings[used[order[0]]]
        rec['longest_input_ids'] = max(x['input_ids'] for x in rec['checked'])
        rec['template_and_image_ids'] = rec['checked'][0]['input_ids'] - rec['checked'][0]['text_tokens']
        rec['fits'] = all(x['ok'] for x in rec['checked'])
        if not rec['fits']:
            problems.append('%s: %s' % (c, [x for x in rec['checked'] if not x['ok']][:2]))
        rep['conditions_report'][c] = rec
        print(json.dumps({'tokens': c, **{k: v for k, v in rec.items() if k not in ('longest', 'checked')}}), flush=True)
    rep.update(ok=not problems, problems=problems, seconds=round(time.monotonic() - t0, 1))
    a.report.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.report.with_name('.%s.tmp%d' % (a.report.name, os.getpid()))
    tmp.write_text(json.dumps(rep, indent=1, default=str, ensure_ascii=False) + '\n')
    os.replace(tmp, a.report)
    print('CASAFIX_GROOT_TOKENS_%s cap %s %s' % ('PASS' if rep['ok'] else 'FAIL', cap, problems[:3]), flush=True)
    return 0 if rep['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
