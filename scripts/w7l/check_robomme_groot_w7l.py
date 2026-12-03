#!/usr/bin/env python3
"""groot-robomme-20261016-w7l-{dense,pad} through GR00T N1.6's own data pipeline (CPU only; Context-for-VLA, 2026-10-16).

A copy of scripts/groot/check_robomme_groot_v2.py (not edited) for the E1 datasets of scripts/w7l/convert_robomme_w7l.py.
Run with the GR00T runtime python (/tmp/context-vla-groot-n16-20261003/venv/bin/python, after sourcing env.sh). Nothing
is written into --dataset (the processor sample uses a scratch view whose data/ and videos/ are symlinks).
  1. stats: meta/stats.json, meta/episodes.jsonl and every view's episodes.jsonl / stats.json / relative_stats.json are
     byte-identical to v2's (whose own GR00T check reproduced them: groot-robomme-20261003-v2/groot_loader_check.json);
     gr00t.data.stats.check_stats_validity on the root and every view (GR00T would not regenerate them)
  2. parquet path: LeRobotEpisodeLoader._load_parquet_data for every root episode, one condition (loader) at a time (the
     pad tasks.jsonl holds ~0.5 GB of strings): the language strings == the W7L release text of every row (eagle/ tables
     for Dense x2/x4, the shared release tables otherwise; I+PM and N = the W1 tables the release hard-links);
     state/action groups == the release arrays (first condition)
  3. items with video (torchcodec): loader[k] for 3 episodes, first new-condition key vs v1 with the I+PM key: identical
  4. one training sample per new condition: ShardedSingleStepDataset (train-d010 scratch view) -> ShardedMixtureDataset ->
     Gr00tN1d6Processor.from_pretrained(base, formalize_language=False) -> collator: text == release text of that frame,
     kept verbatim in the VLM text; input_ids length (the backbone input of a training sample)
  5. tokens: Eagle text-token counts of every unique string per condition and the full VLM input (chat template + 2
     images) of each condition's longest string; GR00T never truncates text
Usage: check_robomme_groot_w7l.py --variant dense|pad [--report logs/w7l-20261016/groot-<variant>-loader-check.json]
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
HERE = pathlib.Path(__file__).resolve().parent
W7L = ROOT / 'datasets/w7l-robomme-text-20261016'
V1 = ROOT / 'datasets/groot-robomme-20261003'
V2 = ROOT / 'datasets/groot-robomme-20261003-v2'
BASE = {'I+PM': 'cond_IPM', 'N': 'cond_N'}
NEW = {'dense': {'I+PM-x2': 'cond_IPMx2', 'I+PM-x4': 'cond_IPMx4'},
       'pad': {'N-none1k': 'cond_Nnone1k', 'I+PM-none1k': 'cond_IPMnone1k', 'N-fact1k': 'cond_Nfact1k',
               'I+PM-fact1k': 'cond_IPMfact1k'}}
VIEWS = ('train-d100', 'train-d050', 'train-d025', 'train-d010', 'validation')
REF_EPISODES = (0, 700, 1563)


def text_dir(c):
    return W7L / 'eagle' if c in ('I+PM-x2', 'I+PM-x4') else W7L


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(16 << 20), b''):
            h.update(b)
    return h.hexdigest()


def scratch_copy(src, dst):
    """meta without stats.json / relative_stats.json, data/ and videos/ symlinked to src's own directories."""
    (dst / 'meta').mkdir(parents=True)
    for f in ('info.json', 'episodes.jsonl', 'modality.json'):
        shutil.copy(src / 'meta' / f, dst / 'meta' / f)
    os.symlink((src / 'meta/tasks.jsonl').resolve(), dst / 'meta/tasks.jsonl')
    for d in ('data', 'videos'):
        os.symlink((src / d).resolve(), dst / d)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--variant', choices=sorted(NEW), required=True)
    p.add_argument('--dataset', type=pathlib.Path, default=None)
    p.add_argument('--base-model', type=pathlib.Path, default=ROOT / 'weights/GR00T-N1.6-3B')
    p.add_argument('--config', type=pathlib.Path, default=HERE / 'groot' / 'robomme_context_config.py',
                   help='robomme_context_config.py (make_config(language_key) is used; CVLA_GROOT_CONDITION is not)')
    p.add_argument('--report', type=pathlib.Path)
    p.add_argument('--scratch', type=pathlib.Path, default=pathlib.Path('/tmp'))
    p.add_argument('--video-backend', default='torchcodec')
    p.add_argument('--skip', nargs='*', default=[], choices=['stats', 'parquet', 'items', 'processor', 'tokens'])
    a = p.parse_args()
    D = a.dataset or ROOT / 'datasets' / ('groot-robomme-20261016-w7l-%s' % a.variant)
    new = NEW[a.variant]
    conds = {**BASE, **new}
    keys = {c: 'annotation.human.' + s for c, s in conds.items()}
    os.environ['CVLA_GROOT_NO_REGISTER'] = '1'
    import importlib.util
    spec = importlib.util.spec_from_file_location('robomme_context_config_checked', str(a.config))
    cfgmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfgmod)
    import gr00t
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS, register_modality_config
    from gr00t.data import stats as gstats
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.embodiment_tags import EmbodimentTag
    tag = EmbodimentTag.NEW_EMBODIMENT
    first_new = next(iter(new))
    if tag.value not in MODALITY_CONFIGS:
        register_modality_config(cfgmod.make_config(keys[first_new]), embodiment_tag=tag)
    episodes = sorted(json.loads((W7L / 'episodes.json').read_text()), key=lambda e: e['start'])
    rel = {'state': np.load(W7L / 'state.npy'), 'actions': np.load(W7L / 'actions.npy')}

    def prompts(c):
        d = text_dir(c)
        return json.loads((d / ('prompts-%s.json' % c)).read_text()), np.load(d / ('prompts-%s.npy' % c))

    rep = {'dataset': str(D), 'variant': a.variant, 'conditions': conds, 'gr00t_module': os.path.dirname(gr00t.__file__),
           'video_backend': a.video_backend, 'config': str(a.config), 'config_sha256': sha(a.config),
           'numpy': np.__version__, 'started': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
    problems = []
    t0 = time.monotonic()
    targets = [('root', D)] + [(v, D / 'views' / v) for v in VIEWS]
    scratch_root = pathlib.Path(tempfile.mkdtemp(prefix='groot-robomme-w7l-check-', dir=a.scratch))

    # 1. stats: byte identity with v2 + GR00T's validity check (no regeneration)
    if 'stats' not in a.skip:
        rep['stats'] = {}
        for name, path in targets:
            v2path = V2 if name == 'root' else V2 / 'views' / name
            same = {}
            for f in ('stats.json', 'relative_stats.json', 'episodes.jsonl'):
                if (v2path / 'meta' / f).exists() or (path / 'meta' / f).exists():
                    same[f] = (path / 'meta' / f).is_file() and (v2path / 'meta' / f).is_file() and \
                        sha(path / 'meta' / f) == sha(v2path / 'meta' / f)
            info = json.loads((path / 'meta/info.json').read_text())
            lowdim = [k for k in info['features'] if 'float' in info['features'][k]['dtype']]
            valid = bool(gstats.check_stats_validity(path, lowdim))
            rec = {'lowdim_features': lowdim, 'stats_valid_no_regeneration': valid, 'byte_identical_to_v2': same}
            if not valid:
                problems.append('%s: GR00T would regenerate stats.json' % name)
            if not all(same.values()):
                problems.append('%s: meta differs from v2 %s' % (name, same))
            rep['stats'][name] = rec
            print(json.dumps({'stats': name, **rec}), flush=True)

    # 2. parquet path, every root episode, one condition (one GR00T loader) at a time
    if 'parquet' not in a.skip:
        frames = {}
        for n_c, (c, key) in enumerate(keys.items()):
            strings, index = prompts(c)
            loader = LeRobotEpisodeLoader(D, cfgmod.make_config(key), video_backend=a.video_backend)
            frames[c] = 0
            bad = 0
            for meta in loader.episodes_metadata:
                i = meta['episode_index']
                e = episodes[i]
                df = loader._load_parquet_data(i)
                want = [strings[j] for j in index[e['start']:e['end']].tolist()]
                if df['language.' + key].tolist() != want:
                    bad += 1
                    problems.append('episode %d: %s language differs' % (i, c))
                frames[c] += len(df)
                if n_c == 0:
                    st = np.concatenate([np.vstack([np.asarray(x, np.float32) for x in df['state.' + g]])
                                         for g in ('arm', 'gripper')], 1)
                    ac = np.concatenate([np.vstack([np.asarray(x, np.float32) for x in df['action.' + g]])
                                         for g in ('arm', 'gripper')], 1)
                    if not np.array_equal(st, rel['state'][e['start']:e['end']]) or \
                            not np.array_equal(ac, rel['actions'][e['start']:e['end']]):
                        problems.append('episode %d: GR00T state/action groups differ from the release' % i)
            del loader
            print(json.dumps({'parquet_condition': c, 'frames': frames[c], 'episodes_differing': bad,
                              's': round(time.monotonic() - t0)}), flush=True)
        rep['parquet_frames_checked'] = frames

    # 3. items with video: the first new key == v1 with the I+PM key, frame for frame
    if 'items' not in a.skip:
        l2 = LeRobotEpisodeLoader(D, cfgmod.make_config(keys[first_new]), video_backend=a.video_backend)
        l1 = LeRobotEpisodeLoader(V1, cfgmod.make_config(keys['I+PM']), video_backend=a.video_backend)
        items = []
        for i in REF_EPISODES:
            d2, d1 = l2[i], l1[i]
            rec = {'episode': i, 'rows': len(d2), 'length': episodes[i]['frames']}
            for cam in ('front', 'wrist'):
                f2, f1 = np.stack(list(d2['video.' + cam])), np.stack(list(d1['video.' + cam]))
                rec[cam] = {'frames': len(f2), 'shape': list(f2.shape[1:]), 'dtype': str(f2.dtype),
                            'identical_to_v1': bool(f2.shape == f1.shape and np.array_equal(f2, f1))}
                if not rec[cam]['identical_to_v1'] or len(f2) != episodes[i]['frames']:
                    problems.append('episode %d %s: video %s' % (i, cam, rec[cam]))
            rec['text_frame0'] = d2['language.' + keys[first_new]].iloc[0][:300]
            items.append(rec)
            print(json.dumps({'item': i, 'front': rec['front'], 'wrist': rec['wrist']}), flush=True)
        del l1, l2
        rep['items'] = items

    # 4. training samples (one per new condition) and 5. tokens
    if 'processor' not in a.skip or 'tokens' not in a.skip:
        from gr00t.data.dataset.sharded_mixture_dataset import ShardedMixtureDataset
        from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset, extract_step_data
        from gr00t.model.gr00t_n1d6.processing_gr00t_n1d6 import Gr00tN1d6Processor
        view = 'train-d010'
        path = scratch_root / view
        scratch_copy(D / 'views' / view, path)
        shutil.copyfile(D / 'views' / view / 'meta/stats.json', path / 'meta/stats.json')
        shutil.copyfile(D / 'views' / view / 'meta/relative_stats.json', path / 'meta/relative_stats.json')

        def make_processor(cfg):
            proc = Gr00tN1d6Processor.from_pretrained(str(a.base_model), modality_configs={tag.value: cfg},
                                                      use_relative_action=True)
            base = proc.formalize_language
            proc.formalize_language = False  # as launch_finetune_ctx.py --no-formalize-language
            return proc, base

        rep['processor_samples'] = {}
        proc = None
        for c in new:
            if 'processor' in a.skip:
                break
            strings, index = prompts(c)
            cfg = cfgmod.make_config(keys[c])
            MODALITY_CONFIGS[tag.value] = cfg
            proc, base_formalize = make_processor(cfg)
            ds = ShardedSingleStepDataset(dataset_path=path, embodiment_tag=tag, modality_configs=cfg,
                                          video_backend=a.video_backend, shard_size=32, episode_sampling_rate=0.1, seed=42)
            df = ds.episode_loader[0]
            step = extract_step_data(df, 0, cfg, tag)
            first_ep = ds.episode_loader.episodes_metadata[0]['episode_index']
            prompt0 = strings[int(index[episodes[first_ep]['start']])]
            mix = ShardedMixtureDataset(datasets=[ds], weights=[1.0], processor=proc, seed=42, training=True,
                                        num_shards_per_epoch=4)
            sample = next(iter(mix))
            batch = proc.collator([sample])
            text = sample['vlm_content']['text'] if 'vlm_content' in sample else ''
            view_rows = np.concatenate([np.arange(episodes[m['episode_index']]['start'], episodes[m['episode_index']]['end'])
                                        for m in ds.episode_loader.episodes_metadata])
            cond_strings = {strings[j] for j in set(index[view_rows].tolist())}
            rec = {'language_key': keys[c], 'base_processor_formalize_language': base_formalize,
                   'formalize_language_used': proc.formalize_language,
                   'text_equals_release_frame0': step.text == prompt0, 'step_text_head': step.text[:300],
                   'sampled_frame_prompt_verbatim_in_vlm_text': any(s in text for s in cond_strings),
                   'vlm_text_tail': text[-300:], 'input_ids_shape': list(batch['inputs']['input_ids'].shape),
                   'embodiment_id': int(proc.embodiment_id_mapping[tag.value])}
            if step.text != prompt0 or not rec['sampled_frame_prompt_verbatim_in_vlm_text'] or proc.formalize_language:
                problems.append('%s: processor text check failed (%s)' % (c, {k: rec[k] for k in (
                    'text_equals_release_frame0', 'sampled_frame_prompt_verbatim_in_vlm_text', 'formalize_language_used')}))
            rep['processor_samples'][c] = rec
            print(json.dumps({'processor_sample': c, **{k: rec[k] for k in (
                'text_equals_release_frame0', 'sampled_frame_prompt_verbatim_in_vlm_text', 'input_ids_shape')}}), flush=True)
            del ds, mix, sample, batch
        if 'tokens' not in a.skip:
            if proc is None:
                proc, _ = make_processor(cfgmod.make_config(keys[first_new]))
            collator = proc.collator
            tok = collator.processor.tokenizer
            rep['tokens'] = {}
            for c in conds:
                strings, index = prompts(c)
                used = sorted(set(index.tolist()))
                counts = []
                for b in range(0, len(used), 2048):
                    counts += [len(x) for x in tok([strings[j] for j in used[b:b + 2048]], add_special_tokens=False)['input_ids']]
                longest = used[int(np.argmax(counts))]
                frame_counts = np.asarray(counts)[np.searchsorted(used, index)]
                rec = {'unique_strings': len(used), 'groot_text_tokens_min': int(min(counts)),
                       'groot_text_tokens_mean': round(float(np.mean(counts)), 2), 'groot_text_tokens_max': int(max(counts)),
                       'frame_weighted_p50': float(np.percentile(frame_counts, 50)),
                       'frame_weighted_p99': float(np.percentile(frame_counts, 99)), 'longest_head': strings[longest][:200]}
                vc = proc._apply_vlm_processing(np.zeros((2, 3, 252, 252), np.uint8), strings[longest])['vlm_content']
                image_inputs, _ = collator.processor.process_vision_info([vc['conversation']])
                enc = collator.processor(text=[vc['text']], images=image_inputs, return_tensors='pt', padding=True)
                rec['longest_vlm_input_ids'] = int(enc['input_ids'].shape[-1])
                rec['longest_verbatim_in_chat_text'] = strings[longest] in vc['text']
                if not rec['longest_verbatim_in_chat_text']:
                    problems.append('%s: longest prompt not verbatim in the chat text' % c)
                rep['tokens'][c] = rec
                print(json.dumps({'tokens': c, **{k: v for k, v in rec.items() if k != 'longest_head'}}), flush=True)
    shutil.rmtree(scratch_root, ignore_errors=True)
    rep.update(ok=not problems, problems=problems[:100], n_problems=len(problems), seconds=round(time.monotonic() - t0, 1),
               finished=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        tmp = a.report.with_name('.%s.tmp%d' % (a.report.name, os.getpid()))
        tmp.write_text(json.dumps(rep, indent=1, default=str) + '\n')
        os.replace(tmp, a.report)
    print(json.dumps({'ok': rep['ok'], 'n_problems': len(problems), 'problems': problems[:10], 'seconds': rep['seconds']}),
          flush=True)
    return 0 if rep['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
