#!/usr/bin/env python3
"""(iprop copy of scripts/pc2x2/groot/check_robomme_groot_pc.py: column I+Prop of datasets/groot-robomme-20261116-iprop
against datasets/iprop-robomme-text-20261116; earlier notes follow.) datasets/groot-robomme-20261112-s1c through GR00T N1.6's own data pipeline (Context-for-VLA, 2026-10-26;
the experiment record): a copy of scripts/core1/b2/mme/groot/check_robomme_groot_w8.py (not edited) with the S1c column
I+PM-B against the S1c release datasets/s1c-robomme-text-20261112 (scripts/fmt1112/groot/convert_robomme_groot_s1c.py SETS /
SET_OF), the I+PM-B key in place of I+St for the item / processor checks, and --config
scripts/fmt1112/groot/robomme_context_config_s1c.py. W8 COPY'S ORIGINAL DOCSTRING:
ORIGINAL (CPU only; Context-for-VLA, 2026-10-16;
project notes). A versioned copy of scripts/groot/check_robomme_groot_v2.py (not edited) for
the w7 dataset = v2 + five language columns (I+PM-unk, I+M-ord, I+M-met, I+M-g2, G2; scripts/w7/groot/
convert_robomme_groot_w7.py). Same five checks; what differs:
  * the texts: v2's twelve columns against the W2-text release, the five new ones against the w7 release
    datasets/w7-robomme-spatial-20261016 (prompts-<C>.json[prompts-<C>.npy[row]]);
  * 2. parquet: GR00T's LeRobotEpisodeLoader for every root episode and --conditions (default: the five new ones, I
    and C+PM: GR00T's annotation -> original_key -> tasks.jsonl mapping on the appended and on the v2 part of the
    task table; the converter's own verify stage already compares all 17 columns with pyarrow);
  * 3. items: the new dataset (G2 key) against v2 (I+PM key): identical video frames (videos are hard links);
  * 4. one training sample per new condition through the processor; 5. GR00T (Eagle) token counts of every unique
    string of the new conditions and C+PM.
Run with the GR00T runtime python (/tmp/context-vla-groot-n16-20261003/venv/bin/python, source env.sh first), with
--config scripts/w7/groot/robomme_context_config.py (it knows the new keys). Nothing here writes into --dataset.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import datetime
import json
import os
import pathlib
import shutil
import sys
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
W2 = ROOT / 'datasets/w2-robomme-text-20260929'
SETS = {'iprop': ROOT / 'datasets/iprop-robomme-text-20261116'}
SET_OF = {'I+Prop': 'iprop'}
V1 = ROOT / 'datasets/groot-robomme-20261003-v2'  # the base of this dataset (items: identical video frames)
CONDS = {'I': 'cond_I', 'I+P': 'cond_IP', 'I+M': 'cond_IM', 'I+PM': 'cond_IPM', 'N': 'cond_N',
         'D0': 'cond_D0', 'D25': 'cond_D25', 'D50': 'cond_D50', 'D100': 'cond_D100', 'C': 'cond_C',
         'C+PM': 'cond_CPM', 'I+PM-KV': 'cond_IPMKV',
         'I+Prop': 'cond_Iprop'}
KEYS = {c: 'annotation.human.' + s for c, s in CONDS.items()}
NEW = tuple(SET_OF)
PARQUET_DEFAULT = NEW + ('I', 'C+PM')
TOKENS_FOR = NEW + ('C+PM',)
VIEWS = ('train-d100', 'train-d050', 'train-d025', 'train-d010', 'validation')
REF_EPISODES = (0, 700, 1563)
REGENERATE = ('root', 'train-d100')  # targets whose stats GR00T regenerates from scratch (all targets: validity check)
HORIZON = 16


def jsonl(path):
    return [json.loads(x) for x in pathlib.Path(path).read_text().splitlines() if x.strip()]


def scratch_copy(src, dst):
    """meta without stats.json / relative_stats.json, data/ and videos/ symlinked to src's own directories."""
    (dst / 'meta').mkdir(parents=True)
    for f in ('info.json', 'episodes.jsonl', 'modality.json'):
        shutil.copy(src / 'meta' / f, dst / 'meta' / f)
    os.symlink((src / 'meta/tasks.jsonl').resolve(), dst / 'meta/tasks.jsonl')
    for d in ('data', 'videos'):
        os.symlink((src / d).resolve(), dst / d)


def max_diff(a, b):
    return max(float(np.max(np.abs(np.asarray(a[k], dtype=np.float64) - np.asarray(b[k], dtype=np.float64))))
               for k in b)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=pathlib.Path, required=True)
    p.add_argument('--base-model', type=pathlib.Path, default=ROOT / 'weights/GR00T-N1.6-3B')
    p.add_argument('--config', type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent / 'robomme_context_config.py',
                   help='robomme_context_config.py (make_config(language_key) is used; CVLA_GROOT_CONDITION is not)')
    p.add_argument('--report', type=pathlib.Path)
    p.add_argument('--scratch', type=pathlib.Path, default=pathlib.Path('/tmp'))
    p.add_argument('--video-backend', default='torchcodec')
    p.add_argument('--skip', nargs='*', default=[], choices=['stats', 'parquet', 'items', 'processor', 'tokens'])
    p.add_argument('--conditions', default=','.join(PARQUET_DEFAULT), help='parquet check: conditions (comma list)')
    a = p.parse_args()
    parquet_conds = [c for c in a.conditions.split(',') if c]
    if any(c not in CONDS for c in parquet_conds):
        raise SystemExit('unknown --conditions %s' % parquet_conds)
    D = a.dataset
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
    if tag.value not in MODALITY_CONFIGS:
        register_modality_config(cfgmod.make_config(KEYS['I+Prop']), embodiment_tag=tag)
    episodes = sorted(json.loads((W2 / 'episodes.json').read_text()), key=lambda e: e['start'])
    src_of = {c: (SETS[SET_OF[c]] if c in NEW else W2) for c in CONDS}
    rel = {'state': np.load(W2 / 'state.npy'), 'actions': np.load(W2 / 'actions.npy'),
           'prompts': {c: (json.loads((src_of[c] / ('prompts-%s.json' % c)).read_text()),
                           np.load(src_of[c] / ('prompts-%s.npy' % c))) for c in CONDS}}
    rep = {'dataset': str(D), 'gr00t_module': os.path.dirname(gr00t.__file__), 'video_backend': a.video_backend,
           'config': str(a.config), 'numpy': np.__version__,
           'started': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
    problems = []
    t0 = time.monotonic()
    targets = [('root', D)] + [(v, D / 'views' / v) for v in VIEWS]
    scratch_root = pathlib.Path(tempfile.mkdtemp(prefix='groot-robomme-iprop-check-', dir=a.scratch))
    scratch = {}

    # 1. stats
    if 'stats' not in a.skip:
        rep['stats'] = {}
        for name, path in targets:
            info = json.loads((path / 'meta/info.json').read_text())
            lowdim = [k for k in info['features'] if 'float' in info['features'][k]['dtype']]
            valid = gstats.check_stats_validity(path, lowdim)
            rec0 = {'lowdim_features': lowdim, 'stats_valid_no_regeneration': bool(valid)}
            if not valid:
                problems.append('%s: GR00T would regenerate stats.json' % name)
            if name not in REGENERATE:  # stats/relative stats are byte copies of v1's (validation.json); reproduce two
                rep['stats'][name] = rec0
                print(json.dumps({'stats': name, **rec0}), flush=True)
                continue
            s = scratch_root / name
            scratch_copy(path, s)
            scratch[name] = s
            gstats.generate_stats(s)
            theirs = json.loads((s / 'meta/stats.json').read_text())
            ours = json.loads((path / 'meta/stats.json').read_text())
            close = set(theirs) == set(ours) and all(
                np.allclose(np.asarray(ours[k][q], np.float64), np.asarray(theirs[k][q], np.float64), rtol=1e-6, atol=1e-6)
                for k in theirs for q in theirs[k])
            rec = {**rec0,
                   'gr00t_stats_vs_shipped_max_abs_diff': (max(max_diff(ours[k], theirs[k]) for k in theirs)
                                                           if set(theirs) == set(ours) else None),
                   'gr00t_stats_close_rtol_atol_1e-6': close}
            if not close:
                problems.append('%s: stats.json not reproduced by GR00T' % name)
            if name.startswith('train-'):
                t = time.monotonic()
                gstats.generate_rel_stats(s, tag)
                relstats = json.loads((s / 'meta/relative_stats.json').read_text())
                shipped = json.loads((path / 'meta/relative_stats.json').read_text())
                d_rel = max_diff(relstats['arm'], shipped['arm'])
                rec.update({'relative_stats_keys': sorted(relstats), 'gr00t_rel_stats_vs_shipped_max_abs_diff': d_rel,
                            'gr00t_generate_rel_stats_seconds': round(time.monotonic() - t, 1)})
                if sorted(relstats) != ['arm'] or d_rel > 1e-6:
                    problems.append('%s: relative stats %s / diff vs shipped %g' % (name, sorted(relstats), d_rel))
            rep['stats'][name] = rec
            print(json.dumps({'stats': name, **rec}), flush=True)

    # 2. parquet path, every root episode, all 12 conditions: 12 GR00T loaders (one language key each, as GR00T requires);
    #    the parquet file is read once per episode (pandas.read_parquet memoised for the 12 _load_parquet_data calls of
    #    that episode, each of which runs GR00T's own annotation -> original_key -> tasks.jsonl mapping)
    if 'parquet' not in a.skip:
        import pandas as pd
        orig_read = pd.read_parquet
        memo = {}

        def read_once(path, *args, **kwargs):
            key = str(path)
            if key not in memo:
                memo.clear()
                memo[key] = orig_read(path, *args, **kwargs)
            return memo[key].copy()
        pd.read_parquet = read_once
        try:
            loaders = {c: LeRobotEpisodeLoader(D, cfgmod.make_config(KEYS[c]), video_backend=a.video_backend)
                       for c in parquet_conds}
            frames = dict.fromkeys(parquet_conds, 0)
            for n_ep, meta in enumerate(loaders[parquet_conds[0]].episodes_metadata):
                i = meta['episode_index']
                e = episodes[i]
                for c in parquet_conds:
                    key = KEYS[c]
                    df = loaders[c]._load_parquet_data(i)
                    strings, index = rel['prompts'][c]
                    want = [strings[j] for j in index[e['start']:e['end']].tolist()]
                    if df['language.' + key].tolist() != want:
                        problems.append('episode %d: %s language differs' % (i, c))
                    frames[c] += len(df)
                    if c == parquet_conds[0]:
                        st = np.concatenate([np.vstack([np.asarray(x, np.float32) for x in df['state.' + g]])
                                             for g in ('arm', 'gripper')], 1)
                        ac = np.concatenate([np.vstack([np.asarray(x, np.float32) for x in df['action.' + g]])
                                             for g in ('arm', 'gripper')], 1)
                        if not np.array_equal(st, rel['state'][e['start']:e['end']]) or \
                                not np.array_equal(ac, rel['actions'][e['start']:e['end']]):
                            problems.append('episode %d: GR00T state/action groups differ from the release' % i)
                if (n_ep + 1) % 250 == 0:
                    print(json.dumps({'parquet_episodes': n_ep + 1, 'problems': len(problems), 's': round(time.monotonic() - t0)}),
                          flush=True)
        finally:
            pd.read_parquet = orig_read
        del loaders
        rep['parquet_frames_checked'] = frames
        print(json.dumps({'parquet_frames_checked': frames, 'problems': len(problems), 's': round(time.monotonic() - t0)}),
              flush=True)

    # 3. items with video: this dataset (new key) == v2 (I+PM key) frame for frame
    if 'items' not in a.skip:
        l2 = LeRobotEpisodeLoader(D, cfgmod.make_config(KEYS['I+Prop']), video_backend=a.video_backend)
        l1 = LeRobotEpisodeLoader(V1, cfgmod.make_config(KEYS['I+PM']), video_backend=a.video_backend)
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
            rec['text_Iprop_frame0'] = d2['language.' + KEYS['I+Prop']].iloc[0]
            items.append(rec)
            print(json.dumps({'item': i, 'front': rec['front'], 'wrist': rec['wrist']}), flush=True)
        rep['items'] = items

    # 4. training samples (one per new condition) and 5. tokens
    if 'processor' not in a.skip or 'tokens' not in a.skip:
        from gr00t.data.dataset.sharded_mixture_dataset import ShardedMixtureDataset
        from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset, extract_step_data
        from gr00t.model.gr00t_n1d6.processing_gr00t_n1d6 import Gr00tN1d6Processor
        view = 'train-d010'
        path = scratch.get(view)
        if path is None:  # stats skipped: make the scratch copy here (GR00T may write relative_stats.json into it)
            path = scratch_root / view
            scratch_copy(D / 'views' / view, path)
        shutil.copyfile(D / 'views' / view / 'meta/stats.json', path / 'meta/stats.json')
        if not (path / 'meta/relative_stats.json').exists():
            shutil.copyfile(D / 'views' / view / 'meta/relative_stats.json', path / 'meta/relative_stats.json')

        def make_processor(cfg):
            proc = Gr00tN1d6Processor.from_pretrained(str(a.base_model), modality_configs={tag.value: cfg},
                                                      use_relative_action=True)
            base = proc.formalize_language
            proc.formalize_language = False  # as launch_finetune_ctx.py --no-formalize-language
            return proc, base

        rep['processor_samples'] = {}
        proc = None
        for c in NEW:
            if 'processor' in a.skip:
                break
            cfg = cfgmod.make_config(KEYS[c])
            MODALITY_CONFIGS[tag.value] = cfg
            proc, base_formalize = make_processor(cfg)
            ds = ShardedSingleStepDataset(dataset_path=path, embodiment_tag=tag, modality_configs=cfg,
                                          video_backend=a.video_backend, shard_size=32, episode_sampling_rate=0.1, seed=42)
            df = ds.episode_loader[0]
            step = extract_step_data(df, 0, cfg, tag)
            first_ep = ds.episode_loader.episodes_metadata[0]['episode_index']
            strings, index = rel['prompts'][c]
            prompt0 = strings[int(index[episodes[first_ep]['start']])]
            mix = ShardedMixtureDataset(datasets=[ds], weights=[1.0], processor=proc, seed=42, training=True,
                                        num_shards_per_epoch=4)
            sample = next(iter(mix))
            batch = proc.collator([sample])
            text = sample['vlm_content']['text'] if 'vlm_content' in sample else ''
            view_rows = np.concatenate([np.arange(episodes[m['episode_index']]['start'], episodes[m['episode_index']]['end'])
                                        for m in ds.episode_loader.episodes_metadata])
            cond_strings = {strings[j] for j in set(index[view_rows].tolist())}
            rec = {'language_key': KEYS[c], 'base_processor_formalize_language': base_formalize,
                   'formalize_language_used': proc.formalize_language,
                   'text_equals_release_frame0': step.text == prompt0, 'step_text': step.text,
                   'sampled_frame_prompt_verbatim_in_vlm_text': any(s in text for s in cond_strings),
                   'vlm_text_tail': text[-300:], 'input_ids_shape': list(batch['inputs']['input_ids'].shape),
                   'embodiment_id': int(proc.embodiment_id_mapping[tag.value])}
            if step.text != prompt0 or not rec['sampled_frame_prompt_verbatim_in_vlm_text'] or proc.formalize_language:
                problems.append('%s: processor text check failed (%s)' % (c, {k: rec[k] for k in (
                    'text_equals_release_frame0', 'sampled_frame_prompt_verbatim_in_vlm_text', 'formalize_language_used')}))
            rep['processor_samples'][c] = rec
            print(json.dumps({'processor_sample': c, **{k: rec[k] for k in (
                'text_equals_release_frame0', 'sampled_frame_prompt_verbatim_in_vlm_text', 'input_ids_shape')}}), flush=True)
        if 'tokens' not in a.skip:
            if proc is None:
                proc, _ = make_processor(cfgmod.make_config(KEYS['C+PM']))
            collator = proc.collator
            tok = collator.processor.tokenizer
            rep['tokens'] = {}
            for c in TOKENS_FOR:
                strings, index = rel['prompts'][c]
                used = sorted(set(index.tolist()))
                counts = []
                for b in range(0, len(used), 4096):
                    counts += [len(x) for x in tok([strings[j] for j in used[b:b + 4096]], add_special_tokens=False)['input_ids']]
                longest = used[int(np.argmax(counts))]
                rec = {'unique_strings': len(used), 'groot_text_tokens_min': int(min(counts)),
                       'groot_text_tokens_mean': round(float(np.mean(counts)), 2), 'groot_text_tokens_max': int(max(counts)),
                       'longest': strings[longest]}
                # full VLM input of the longest prompt through the processor's own path (2 camera frames, 252 px as
                # after the eval transform; formalize off) and the collator's tokenizer/vision processing
                vc = proc._apply_vlm_processing(np.zeros((2, 3, 252, 252), np.uint8), strings[longest])['vlm_content']
                image_inputs, _ = collator.processor.process_vision_info([vc['conversation']])
                enc = collator.processor(text=[vc['text']], images=image_inputs, return_tensors='pt', padding=True)
                rec['longest_vlm_input_ids'] = int(enc['input_ids'].shape[-1])
                rec['longest_verbatim_in_chat_text'] = strings[longest] in vc['text']
                if not rec['longest_verbatim_in_chat_text']:
                    problems.append('%s: longest prompt not verbatim in the chat text' % c)
                rep['tokens'][c] = rec
                print(json.dumps({'tokens': c, **{k: v for k, v in rec.items() if k != 'longest'}}), flush=True)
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
