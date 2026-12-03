#!/usr/bin/env python3
"""Validate datasets/groot-robocasa-20261003 with GR00T N1.6's own data loader (run with the GR00T runtime python).

  1. parquet path, every episode of per_task/all/<Task> (32 datasets) and merged/all, every condition:
     LeRobotEpisodeLoader._load_parquet_data (GR00T's modality.json slicing and tasks.jsonl language lookup, no video;
     one loader per dataset whose language config lists all five keys, so each parquet file is read once)
     -> language strings == release prompts on every frame; state / action groups (cast to float32 as extract_step_data
     does), concatenated in the eval-runner policy order == state.npy / actions.npy.
  2. full items: loader[i] (GR00T video backend decodes all frames of the three cameras) for --items episodes per view;
     frame counts and image shapes.
  3. ShardedSingleStepDataset for every view, both layouts (per_task: 32 datasets; merged: 1): episode and shard
     counts, statistics keys, and one VLAStepData from extract_step_data with its keys and shapes (printed).
  4. gr00t.data.stats.check_stats_validity is True for every dataset (fine-tuning will not regenerate stats.json);
     with --generate-check (local staged copies only) generate_stats and generate_rel_stats(NEW_EMBODIMENT, this
     modality config) leave every meta/ untouched.
  5. with --base-model DIR: one training sample through ShardedMixtureDataset + Gr00tN1d6Processor.from_pretrained(base)
     (the fine-tuning path, formalize_language False, language annotation.human.cond_IPM) on a small validation
     dataset (--sample-dataset, shard_size 256 so that every shard is non-empty): keys and shapes.
Results: <out>/checks/groot_loader.json (default out = NAS dataset dir; --root may point at a staged local copy).
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import datetime
import json
import os
import pathlib
import sys
import time

import numpy as np

OUT = pathlib.Path(('$CVLA_ROOT/datasets/groot-robocasa-20261003').replace("$CVLA_ROOT", CVLA_ROOT))
RELEASE = pathlib.Path(('$CVLA_ROOT/datasets/w1-robocasa-20260929').replace("$CVLA_ROOT", CVLA_ROOT))
CONDS = {'I': 'annotation.human.cond_I', 'I+P': 'annotation.human.cond_IP', 'I+M': 'annotation.human.cond_IM',
         'I+PM': 'annotation.human.cond_IPM', 'N': 'annotation.human.cond_N'}
POLICY_STATE = ('end_effector_position_relative', 'end_effector_rotation_relative', 'base_position', 'base_rotation',
                'gripper_qpos')
POLICY_ACTION = ('end_effector_position', 'end_effector_rotation', 'gripper_close', 'base_motion', 'control_mode')


def describe(x):
    if isinstance(x, np.ndarray):
        return 'ndarray%s %s' % (tuple(x.shape), x.dtype)
    if isinstance(x, (list, tuple)):
        return '%s[%d] of %s' % (type(x).__name__, len(x), describe(x[0]) if len(x) else '-')
    if isinstance(x, dict):
        return {k: describe(v) for k, v in x.items()}
    if isinstance(x, str):
        return 'str(%d chars): %r' % (len(x), x[:160])
    return '%s %r' % (type(x).__name__, x)


def describe_any(x):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return 'Tensor%s %s' % (tuple(x.shape), str(x.dtype).replace('torch.', ''))
    except ImportError:
        pass
    if isinstance(x, dict) or hasattr(x, 'items'):
        return {k: describe_any(v) for k, v in x.items()}
    return describe(x)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=pathlib.Path, default=OUT / 'root')
    p.add_argument('--out', type=pathlib.Path, default=OUT)
    p.add_argument('--parquet-layouts', nargs='*', default=['per_task', 'merged'])
    p.add_argument('--views', nargs='*', default=['all', 'train-d100', 'train-d025', 'validation'])
    p.add_argument('--items', type=int, default=2, help='full loader[i] items (with video) per view')
    p.add_argument('--item-tasks', nargs='*', default=None, help='take the full items from these tasks only')
    p.add_argument('--video-backend', default='torchcodec')
    p.add_argument('--max-episodes-per-task', type=int, default=0, help='0 = every episode')
    p.add_argument('--generate-check', action='store_true', help='run gr00t generate_stats (local copies only)')
    p.add_argument('--base-model', type=pathlib.Path, help='local nvidia/GR00T-N1.6-3B directory for the processor sample')
    p.add_argument('--result-name', default='groot_loader')
    p.add_argument('--sample-dataset', default='per_task/validation/CuttingToolSelection')
    a = p.parse_args()
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import robocasa365_context_config as cfg
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset, extract_step_data
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.types import ModalityConfig
    import gr00t

    manifest = json.loads((RELEASE / 'manifest.json').read_text())
    episodes = json.loads((RELEASE / 'episodes.json').read_text())
    by_id = {e['episode_id']: e for e in episodes}
    prompts = {c: (json.loads((RELEASE / ('prompts-%s.json' % c)).read_text()),
                   np.load(RELEASE / ('prompts-%s.npy' % c), mmap_mode='r')) for c in CONDS}
    state = np.load(RELEASE / 'state.npy', mmap_mode='r')
    actions = np.load(RELEASE / 'actions.npy', mmap_mode='r')
    tasks = manifest['tasks']
    problems = []
    result = {'gr00t_module': os.path.dirname(gr00t.__file__), 'root': str(a.root), 'video_backend': a.video_backend}
    started = time.monotonic()

    # 1. parquet path, all conditions
    frames_checked = collections.Counter()
    targets = [('per_task', a.root / 'per_task' / 'all' / t) for t in tasks] if 'per_task' in a.parquet_layouts else []
    targets += [('merged', a.root / 'merged' / 'all')] if 'merged' in a.parquet_layouts else []
    for view, d in targets:
        t = d.name
        loader = LeRobotEpisodeLoader(d, cfg.make_config(CONDS['I']), video_backend=a.video_backend)
        # all five keys in one pass (the constructor allows one language key; _load_parquet_data maps every listed key)
        loader.modality_configs['language'] = ModalityConfig(delta_indices=[0], modality_keys=list(CONDS.values()))
        metas = loader.episodes_metadata
        if a.max_episodes_per_task:
            metas = metas[:a.max_episodes_per_task]
        for meta in metas:
            e = by_id[meta['episode_id']]
            df = loader._load_parquet_data(meta['episode_index'])
            for c, key in CONDS.items():
                texts = df['language.' + key].tolist()
                strings, index = prompts[c]
                want = [strings[i] for i in np.asarray(index[e['start']:e['end']]).tolist()]
                if texts != want:
                    problems.append('%s/%s ep %d: %s language differs' % (view, t, meta['episode_index'], c))
                frames_checked['%s %s' % (view, c)] += len(texts)
                if c == 'I':
                    s = np.concatenate([np.vstack([np.asarray(x, np.float32) for x in df['state.' + k]])
                                        for k in POLICY_STATE], 1)
                    ac = np.concatenate([np.vstack([np.asarray(x, np.float32) for x in df['action.' + k]])
                                         for k in POLICY_ACTION], 1)
                    if not np.array_equal(s, state[e['start']:e['end']]):
                        problems.append('%s/%s ep %d: GR00T state != state.npy' % (view, t, meta['episode_index']))
                    if not np.array_equal(ac, actions[e['start']:e['end']]):
                        problems.append('%s/%s ep %d: GR00T action != actions.npy' % (view, t, meta['episode_index']))
        print(json.dumps({'parquet_view': view, 'task': t, 'episodes': len(metas), 'problems': len(problems),
                          's': round(time.monotonic() - started)}), flush=True)
    result['parquet_frames_checked'] = dict(frames_checked)
    out = a.out / 'checks' / ('%s.json' % a.result_name)
    out.parent.mkdir(parents=True, exist_ok=True)

    def save(stage):
        partial = dict(result, stage_completed=stage, problems=problems[:200], n_problems=len(problems))
        out.write_text(json.dumps(partial, indent=1, default=str) + '\n')
    save('parquet')

    # 2 + 3. full items and step data per view
    result['views'] = {}
    for view in [(lay, v) for lay in ('per_task', 'merged') for v in a.views]:
        info = {}
        dsets = []
        paths = [a.root / 'per_task' / view[1] / t for t in tasks] if view[0] == 'per_task' else \
            [a.root / 'merged' / view[1]]
        for path in paths:
            ds = ShardedSingleStepDataset(path, EmbodimentTag.NEW_EMBODIMENT,
                                          cfg.make_config(CONDS['I+PM']), video_backend=a.video_backend,
                                          shard_size=1024, episode_sampling_rate=0.1, seed=42)
            dsets.append(ds)
        view = '/'.join(view)
        info['datasets'] = len(dsets)
        info['episodes'] = sum(len(ds.episode_loader) for ds in dsets)
        info['shards'] = sum(len(ds) for ds in dsets)
        stats = dsets[0].get_dataset_statistics()
        info['statistics_keys'] = {m: sorted(v) for m, v in stats.items() if isinstance(v, dict)}
        items = []
        picks = []
        for ds in dsets:
            for pos, meta in enumerate(ds.episode_loader.episodes_metadata):
                if not a.item_tasks or by_id[meta['episode_id']]['task'] in a.item_tasks:
                    picks.append((ds, pos))
                    break
        for ds, pos in picks[:a.items]:
            loader = ds.episode_loader
            meta = loader.episodes_metadata[pos]
            df = loader[pos]
            n = meta['length']
            vids = {k: (len(df[k]), describe(df[k].iloc[0])) for k in df.columns if k.startswith('video.')}
            if len(df) != n or any(v[0] != n for v in vids.values()):
                problems.append('%s %s ep %d: loader item has %d rows (video %s), length %d'
                                % (view, ds.dataset_path, meta['episode_index'], len(df), vids, n))
            step = extract_step_data(df, 0, ds.modality_configs, ds.embodiment_tag)
            items.append({'dataset': str(ds.dataset_path), 'episode_index': meta['episode_index'],
                          'episode_id': meta['episode_id'], 'rows': len(df),
                          'columns': list(df.columns), 'video': vids,
                          'step0': {'images': describe(step.images), 'states': describe(step.states),
                                    'actions': describe(step.actions), 'text': describe(step.text),
                                    'embodiment': step.embodiment.value}})
        info['items'] = items
        result['views'][view] = info
        print(json.dumps({'view': view, **{k: v for k, v in info.items() if k != 'items'}}), flush=True)
        save('views')
    # 4. stats validity (read-only) and, on local copies, generate_stats as a no-op
    from gr00t.data import stats as gstats
    datasets = [a.root / 'per_task' / v / t for v in a.views for t in tasks] + [a.root / 'merged' / v for v in a.views]
    invalid, touched = [], []
    for d in datasets:
        info = json.loads((d / 'meta' / 'info.json').read_text())
        lowdim = [k for k, f in info['features'].items() if 'float' in f['dtype']]
        if not gstats.check_stats_validity(d, lowdim):
            invalid.append(str(d))
        if a.generate_check:
            if str(d.resolve()).startswith('/mnt/'):
                raise SystemExit('--generate-check is for local copies only')
            before = sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in (d / 'meta').iterdir())
            gstats.generate_stats(d)
            gstats.generate_rel_stats(d, EmbodimentTag.NEW_EMBODIMENT)
            after = sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in (d / 'meta').iterdir())
            if before != after:
                touched.append(str(d))
    if invalid or touched:
        problems.append('stats invalid for %d datasets %s; generate_stats touched %d %s'
                        % (len(invalid), invalid[:3], len(touched), touched[:3]))
    result['stats_valid'] = {'datasets': len(datasets), 'invalid': len(invalid),
                             'generate_stats_untouched': (len(datasets) - len(touched)) if a.generate_check else None}
    save('stats')

    # 5. processor sample (the fine-tuning path)
    if a.base_model:
        from gr00t.data.dataset.sharded_mixture_dataset import ShardedMixtureDataset
        from gr00t.model.gr00t_n1d6.processing_gr00t_n1d6 import Gr00tN1d6Processor
        mcfg = cfg.make_config(CONDS['I+PM'])
        ds = ShardedSingleStepDataset(a.root / a.sample_dataset, EmbodimentTag.NEW_EMBODIMENT, mcfg,
                                      video_backend=a.video_backend, shard_size=256, episode_sampling_rate=0.1, seed=42)
        proc = Gr00tN1d6Processor.from_pretrained(str(a.base_model), modality_configs={'new_embodiment': mcfg},
                                                  use_relative_action=True)
        proc.formalize_language = False
        mix = ShardedMixtureDataset(datasets=[ds], weights=[1.0], processor=proc, seed=42, training=True,
                                    num_shards_per_epoch=2, override_pretraining_statistics=True)
        sample = next(iter(mix))
        result['processor_sample'] = {'dataset': str(ds.dataset_path), 'formalize_language': proc.formalize_language,
                                      'embodiment_id': proc.embodiment_id_mapping.get('new_embodiment'),
                                      'keys_shapes': describe_any(sample)}
        print(json.dumps({'processor_sample': result['processor_sample']}, indent=1, default=str), flush=True)
    result.update(ok=not problems, problems=problems[:200], n_problems=len(problems),
                  seconds=round(time.monotonic() - started, 1),
                  checked=datetime.datetime.now(datetime.timezone.utc).isoformat())
    out.write_text(json.dumps(result, indent=1, default=str) + '\n')
    print(json.dumps({'ok': result['ok'], 'n_problems': len(problems), 'frames': dict(frames_checked)}), flush=True)
    for view, info in result['views'].items():
        for item in info['items'][:1]:
            print('== %s sample (%s, episode %d)' % (view, item['dataset'], item['episode_index']))
            print(json.dumps(item['step0'], indent=1))
    return 0 if result['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
