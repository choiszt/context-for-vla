#!/usr/bin/env python3
"""Independent checks of datasets/groot-robocasa-20261003 against the W1 release and the official data (2026-10-03).

Reads only written outputs, the release (datasets/w1-robocasa-20260929) and the official LeRobot datasets; shares no code
with convert_robocasa.py. Sections (default: all but archive), results in <out>/checks/<section>.json:
  counts   episodes/frames of every view (per_task/<view>/<Task> and merged/<view>) vs the release manifest and the
           episodes.json selections, in order; info.json totals; meta files; symlinks; parquet file sets and row counts
  text     every frame, every condition, both layouts: tasks.jsonl[annotation.human.cond_<C>] == the release prompt
           (tasks.jsonl parsed line by line with json.loads like GR00T's loader); task_index and
           annotation.human.task_description == condition I; merged: every remapped index column has the same string as
           in the per-task parquet; tasks.jsonl identical across the views of a layout; modality.json annotation keys
  numeric  every frame: per-task parquet official columns == the official parquet (all 15 columns, Table.equals);
           observation.state / action sliced by the written modality.json, concatenated in the eval-runner policy order,
           float32 == state.npy / actions.npy (both layouts); merged non-index columns == per-task parquet, episode_index /
           index renumbered as declared; alignment-sample.json simulator states (policy order) == parquet within 1e-5
  stats    every per-task view: meta/stats.json == GR00T's gr00t/data/stats.py code path (pandas read_parquet, per-row
           np.asarray float32, vstack) recomputed from the view's parquet; merged views: same formula from pyarrow arrays
  videos   every episode x 3 cameras: per-task file is a hardlink of the official file (same device + inode), size ==
           release files.json, h264 256x256 20 fps, container frame count == episode length (PyAV); merged symlink
           resolves to the same inode
  archive  archive members == expected set (parquet + meta + symlinks + json lists, no video files); sha256 file and
           stage.json agree with the archive bytes
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import concurrent.futures as cf
import datetime
import gzip
import hashlib
import json
import os
import pathlib
import sys
import tarfile
import time

import numpy as np

ROOT = pathlib.Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
RELEASE = ROOT / 'datasets/w1-robocasa-20260929'
OUT = ROOT / 'datasets/groot-robocasa-20261003'
CONDS = {'I': 'cond_I', 'I+P': 'cond_IP', 'I+M': 'cond_IM', 'I+PM': 'cond_IPM', 'N': 'cond_N'}
VIEWS = ('all', 'train-d100', 'train-d025', 'validation')
POLICY_STATE = ('end_effector_position_relative', 'end_effector_rotation_relative', 'base_position', 'base_rotation',
                'gripper_qpos')
POLICY_ACTION = ('end_effector_position', 'end_effector_rotation', 'gripper_close', 'base_motion', 'control_mode')
CAMS = {'agentview_left': 'observation.images.robot0_agentview_left',
        'agentview_right': 'observation.images.robot0_agentview_right',
        'eye_in_hand': 'observation.images.robot0_eye_in_hand'}
META_FILES = {'info.json', 'episodes.jsonl', 'tasks.jsonl', 'modality.json', 'stats.json', 'splits.json', 'embodiment.json'}
INDEX_COLS = ('annotation.human.task_description', 'annotation.human.task_name', 'annotation.human.subtask',
              'annotation.human.subtask_name', 'annotation.human.subtask_stage', 'task_index') + \
    tuple('annotation.human.' + s for s in CONDS.values())
PLAIN_COLS = ('observation.state', 'action', 'next.reward', 'next.done', 'timestamp', 'frame_index', 'subtask_idx')


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def jsonl(path):
    with open(path, 'r') as f:
        return [json.loads(line) for line in f]


def strings_of(path):
    rows = jsonl(path)
    table = {r['task_index']: r['task'] for r in rows}
    if sorted(table) != list(range(len(rows))):
        raise ValueError('%s: task indices are not 0..K-1' % path)
    return table


def in_view(view, e):
    if view == 'all':
        return True
    if view == 'validation':
        return e['role'] == 'validation'
    return e['role'] == 'train' and view.split('-', 1)[1] in e['subsets']


def fixed(col, width):
    arr = col.combine_chunks()
    return arr.flatten().to_numpy(zero_copy_only=False).reshape(len(arr), width)


class Ctx:
    def __init__(self, out):
        self.out = out
        self.root = out / 'root'
        self.manifest = json.loads((RELEASE / 'manifest.json').read_text())
        self.episodes = json.loads((RELEASE / 'episodes.json').read_text())
        self.tasks = self.manifest['tasks']
        self.by_task = collections.defaultdict(list)
        for e in self.episodes:
            self.by_task[e['task']].append(e)
        for t in self.by_task:
            self.by_task[t].sort(key=lambda e: e['lerobot_episode_index'])
        self.ds = {t: self.by_task[t][0]['dataset'] for t in self.tasks}
        self.data_root = pathlib.Path(self.manifest['data_root'])
        # merged order as documented: tasks in release-manifest order, then official episode index
        self.order = [e for t in self.tasks for e in self.by_task[t]]
        self.g = {e['episode_id']: i for i, e in enumerate(self.order)}
        self.offset = np.concatenate([[0], np.cumsum([e['frames'] for e in self.order])]).astype(np.int64)
        self._prompts = None

    def prompts(self):
        if self._prompts is None:
            self._prompts = {c: (json.loads((RELEASE / ('prompts-%s.json' % c)).read_text()),
                                 np.load(RELEASE / ('prompts-%s.npy' % c), mmap_mode='r')) for c in CONDS}
        return self._prompts

    def parquet(self, task, idx, official=False):
        base = (self.data_root if official else self.root) / self.ds[task]
        return base / 'data' / ('chunk-%03d' % (idx // 1000)) / ('episode_%06d.parquet' % idx)

    def merged_parquet(self, g):
        return self.root / 'merged' / 'store' / 'data' / ('chunk-%03d' % (g // 1000)) / ('episode_%06d.parquet' % g)


def record(ctx, name, result):
    result = dict(result, section=name, checked=now())
    path = ctx.out / 'checks' / ('%s.json' % name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + '.tmp')
    tmp.write_text(json.dumps(result, indent=1, default=str) + '\n')
    os.replace(tmp, path)
    print(json.dumps({'section': name, 'ok': result['ok'], 'problems': result.get('problems', [])[:5],
                      'summary': {k: v for k, v in result.items() if k not in ('problems', 'per_task', 'section')}},
                     default=str)[:3000], flush=True)
    return result


def pairs_unique(a, b):
    return np.unique(np.stack([np.asarray(a, np.int64), np.asarray(b, np.int64)], 1), axis=0).tolist()


# -------------------------------------------------------------------------------------------------------------- counts
def check_meta_dir(d, want, info_frames, problems, label, link_targets):
    meta = set(os.listdir(d / 'meta'))
    if meta != META_FILES:
        problems.append('%s meta files %s' % (label, sorted(meta)))
    for link, target in link_targets.items():
        if not (d / link).is_symlink() or os.path.isabs(os.readlink(d / link)) or \
                os.path.realpath(d / link) != os.path.realpath(target):
            problems.append('%s/%s is not a relative symlink to %s' % (label, link, target))
    info = json.loads((d / 'meta' / 'info.json').read_text())
    if (info['total_episodes'], info['total_frames'], info['total_videos']) != (len(want), info_frames, 3 * len(want)):
        problems.append('%s info.json totals' % label)
    return info


def check_counts(ctx):
    import pyarrow.parquet as pq
    problems = []
    m = ctx.manifest
    expected = {'all': (len(ctx.episodes), m['frames']),
                'train-d100': (m['subset_counts']['d100']['episodes'], m['subset_counts']['d100']['frames']),
                'train-d025': (m['subset_counts']['d025']['episodes'], m['subset_counts']['d025']['frames']),
                'validation': (m['validation']['episodes'], m['validation']['frames'])}
    got = {}
    for view in VIEWS:
        listing = json.loads((ctx.root / 'per_task' / view / 'datasets.json').read_text())
        if listing['datasets'] != ['per_task/%s/%s' % (view, t) for t in ctx.tasks]:
            problems.append('per_task/%s datasets.json lists unexpected datasets' % view)
        n_ep = n_fr = 0
        for t in ctx.tasks:
            d = ctx.root / 'per_task' / view / t
            want = [e for e in ctx.by_task[t] if in_view(view, e)]
            frames = sum(e['frames'] for e in want)
            check_meta_dir(d, want, frames, problems, 'per_task/%s/%s' % (view, t),
                           {k: ctx.root / ctx.ds[t] / k for k in ('data', 'videos')})
            eps = jsonl(d / 'meta' / 'episodes.jsonl')
            if [(x['episode_index'], x['length'], x['episode_id']) for x in eps] != \
                    [(e['lerobot_episode_index'], e['frames'], e['episode_id']) for e in want]:
                problems.append('per_task/%s/%s episodes.jsonl != release selection' % (view, t))
            n_ep += len(eps)
            n_fr += sum(x['length'] for x in eps)
        # merged
        d = ctx.root / 'merged' / view
        want = [e for e in ctx.order if in_view(view, e)]
        frames = sum(e['frames'] for e in want)
        check_meta_dir(d, want, frames, problems, 'merged/%s' % view,
                       {k: ctx.root / 'merged' / 'store' / k for k in ('data', 'videos')})
        eps = jsonl(d / 'meta' / 'episodes.jsonl')
        if [(x['episode_index'], x['length'], x['episode_id'], x['task'], x['task_episode_index']) for x in eps] != \
                [(ctx.g[e['episode_id']], e['frames'], e['episode_id'], e['task'], e['lerobot_episode_index'])
                 for e in want]:
            problems.append('merged/%s episodes.jsonl != release selection in the documented global order' % view)
        merged_info = json.loads((d / 'dataset.json').read_text())
        got[view] = {'per_task': (n_ep, n_fr), 'merged': (len(eps), sum(x['length'] for x in eps))}
        for kind, val in got[view].items():
            if val != expected[view]:
                problems.append('%s %s: %s episodes/frames, release %s' % (kind, view, val, expected[view]))
        if (listing['episodes'], listing['frames']) != expected[view] or \
                (merged_info['episodes'], merged_info['frames']) != expected[view]:
            problems.append('%s: datasets.json / dataset.json counts' % view)

    def rows(item):
        kind, t, e = item
        p = ctx.parquet(t, e['lerobot_episode_index']) if kind == 'per_task' else ctx.merged_parquet(ctx.g[e['episode_id']])
        return kind, e, pq.ParquetFile(p).metadata.num_rows
    n_files = collections.Counter()
    items = [(k, t, e) for k in ('per_task', 'merged') for t in ctx.tasks for e in ctx.by_task[t]]
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        for kind, e, n in pool.map(rows, items):
            n_files[kind] += 1
            if n != e['frames']:
                problems.append('%s %s: %d parquet rows, release %d' % (kind, e['episode_id'], n, e['frames']))
    for t in ctx.tasks:
        files = sorted(os.listdir(ctx.root / ctx.ds[t] / 'data' / 'chunk-000'))
        if files != ['episode_%06d.parquet' % e['lerobot_episode_index'] for e in ctx.by_task[t]]:
            problems.append('unexpected per-task parquet file set in %s' % t)
    store = ctx.root / 'merged' / 'store' / 'data'
    found = sorted('%s/%s' % (c, f) for c in os.listdir(store) for f in os.listdir(store / c))
    if found != sorted('chunk-%03d/episode_%06d.parquet' % (g // 1000, g) for g in range(len(ctx.order))):
        problems.append('unexpected merged parquet file set')
    return {'ok': not problems, 'problems': problems,
            'views': {v: {'per_task': got[v]['per_task'], 'merged': got[v]['merged'], 'release': expected[v]}
                      for v in VIEWS}, 'parquet_files': dict(n_files), 'tasks': len(ctx.tasks)}


# ---------------------------------------------------------------------------------------------------------------- text
def check_text_task(ctx, t, merged_strings):
    import pyarrow.parquet as pq
    problems = []
    prompts = ctx.prompts()
    if len({(ctx.root / 'per_task' / v / t / 'meta' / 'tasks.jsonl').read_bytes() for v in VIEWS}) != 1:
        problems.append('%s: tasks.jsonl differs between per-task views' % t)
    strings = strings_of(ctx.root / 'per_task' / 'all' / t / 'meta' / 'tasks.jsonl')
    pairs = {c: set() for c in CONDS}
    merged_pairs = {c: set() for c in INDEX_COLS}
    frames = 0
    for e in ctx.by_task[t]:
        tab = pq.read_table(ctx.parquet(t, e['lerobot_episode_index']), columns=list(INDEX_COLS))
        mtab = pq.read_table(ctx.merged_parquet(ctx.g[e['episode_id']]), columns=list(INDEX_COLS))
        frames += tab.num_rows
        rel_i = prompts['I'][1][e['start']:e['end']]
        for c, slug in CONDS.items():
            rel = prompts[c][1][e['start']:e['end']]
            ours = tab.column('annotation.human.' + slug).to_numpy()
            mine = mtab.column('annotation.human.' + slug).to_numpy()
            if len(ours) != len(rel) or len(mine) != len(rel):
                problems.append('%s: %s length' % (e['episode_id'], c))
                continue
            for a, b in pairs_unique(ours, rel):
                pairs[c].add((a, b))
            for a, b in pairs_unique(mine, rel):
                pairs[c].add(('m', a, b))
        for name in ('task_index', 'annotation.human.task_description'):
            for a, b in pairs_unique(tab.column(name).to_numpy(), rel_i):
                if strings[a] != prompts['I'][0][b]:
                    problems.append('%s: %s text != condition I' % (e['episode_id'], name))
                    break
        for name in INDEX_COLS:
            for a, b in pairs_unique(mtab.column(name).to_numpy(), tab.column(name).to_numpy()):
                merged_pairs[name].add((a, b))
    bad = collections.Counter()
    for c in CONDS:
        for p in pairs[c]:
            if p[0] == 'm':
                if merged_strings[p[1]] != prompts[c][0][p[2]]:
                    bad['merged ' + c] += 1
            elif strings[p[0]] != prompts[c][0][p[1]]:
                bad['per_task ' + c] += 1
    for name in INDEX_COLS:
        for a, b in merged_pairs[name]:
            if merged_strings[a] != strings[b]:
                bad['merged-vs-per_task ' + name] += 1
    for k, n in bad.items():
        problems.append('%s: %d differing (value, reference) pairs in %s' % (t, n, k))
    return {'task': t, 'frames': frames, 'strings': len(strings), 'problems': problems,
            'pairs': {c: len(v) for c, v in pairs.items()}}


def check_text(ctx, workers):
    problems = []
    for v in VIEWS:
        for t in ctx.tasks:
            mod = json.loads((ctx.root / 'per_task' / v / t / 'meta' / 'modality.json').read_text())
            for slug in CONDS.values():
                if mod.get('annotation', {}).get('human.' + slug, {}).get('original_key') != 'annotation.human.' + slug:
                    problems.append('per_task/%s/%s: modality.json lacks annotation human.%s' % (v, t, slug))
        mod = json.loads((ctx.root / 'merged' / v / 'meta' / 'modality.json').read_text())
        for slug in CONDS.values():
            if mod.get('annotation', {}).get('human.' + slug, {}).get('original_key') != 'annotation.human.' + slug:
                problems.append('merged/%s: modality.json lacks annotation human.%s' % (v, slug))
    if len({(ctx.root / 'merged' / v / 'meta' / 'tasks.jsonl').read_bytes() for v in VIEWS}) != 1:
        problems.append('merged tasks.jsonl differs between views')
    merged_strings = strings_of(ctx.root / 'merged' / 'all' / 'meta' / 'tasks.jsonl')
    out = {}
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(lambda t: check_text_task(ctx, t, merged_strings), ctx.tasks):
            out[r['task']] = r
    problems += [p for r in out.values() for p in r['problems']]
    frames = sum(r['frames'] for r in out.values())
    return {'ok': not problems and frames == ctx.manifest['frames'], 'problems': problems,
            'frames_checked_per_layout': frames, 'frames_expected': ctx.manifest['frames'], 'conditions': list(CONDS),
            'merged_tasks_jsonl_strings': len(merged_strings),
            'method': 'per frame: unique (our column value, release prompt index) pairs over all frames, each compared '
                      'as strings: tasks.jsonl (json.loads per line) vs prompts-<C>.json; merged index columns vs the '
                      'per-task columns the same way',
            'per_task': {t: {k: r[k] for k in ('frames', 'pairs', 'strings')} for t, r in out.items()}}


# ------------------------------------------------------------------------------------------------------------- numeric
def policy(tab, mod, width, part, names):
    raw = fixed(tab.column({'state': 'observation.state', 'action': 'action'}[part]), width)
    return np.concatenate([raw[:, mod[part][k]['start']:mod[part][k]['end']] for k in names], 1).astype(np.float32)


def check_numeric_task(ctx, t, state, actions, mod, mmod):
    import pyarrow.parquet as pq
    problems = []
    frames = 0
    for e in ctx.by_task[t]:
        idx, g = e['lerobot_episode_index'], ctx.g[e['episode_id']]
        ours = pq.read_table(ctx.parquet(t, idx))
        official = pq.read_table(ctx.parquet(t, idx, official=True))
        merged = pq.read_table(ctx.merged_parquet(g))
        if not ours.select(official.column_names).equals(official):
            problems.append('%s: official columns changed' % e['episode_id'])
        if not merged.select(list(PLAIN_COLS)).equals(ours.select(list(PLAIN_COLS))):
            problems.append('%s: merged plain columns differ from the per-task parquet' % e['episode_id'])
        if ours.column_names != merged.column_names:
            problems.append('%s: merged column order differs' % e['episode_id'])
        if not (merged.column('episode_index').to_numpy() == g).all():
            problems.append('%s: merged episode_index != %d' % (e['episode_id'], g))
        if not np.array_equal(merged.column('index').to_numpy(), ctx.offset[g] + np.arange(merged.num_rows)):
            problems.append('%s: merged index != %d + frame' % (e['episode_id'], ctx.offset[g]))
        for name, tab, md in (('per_task', ours, mod), ('merged', merged, mmod)):
            if not np.array_equal(policy(tab, md, 16, 'state', POLICY_STATE), state[e['start']:e['end']]):
                problems.append('%s %s: state != state.npy' % (name, e['episode_id']))
            if not np.array_equal(policy(tab, md, 12, 'action', POLICY_ACTION), actions[e['start']:e['end']]):
                problems.append('%s %s: action != actions.npy' % (name, e['episode_id']))
        frames += ours.num_rows
    return {'task': t, 'frames': frames, 'problems': problems}


def check_numeric(ctx, workers):
    import pyarrow.parquet as pq
    state = np.load(RELEASE / 'state.npy', mmap_mode='r')
    actions = np.load(RELEASE / 'actions.npy', mmap_mode='r')
    mmod = json.loads((ctx.root / 'merged' / 'all' / 'meta' / 'modality.json').read_text())
    mods = {t: json.loads((ctx.root / 'per_task' / 'all' / t / 'meta' / 'modality.json').read_text()) for t in ctx.tasks}
    out = {}
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(lambda t: check_numeric_task(ctx, t, state, actions, mods[t], mmod), ctx.tasks):
            out[r['task']] = r
    problems = [p for r in out.values() for p in r['problems']]
    # simulator observations (the eval code path) of the release alignment sample vs our parquet, by modality.json names
    align = json.loads((RELEASE / 'alignment-sample.json').read_text())['rows']
    by_id = {e['episode_id']: e for e in ctx.episodes}
    worst, n_sim = 0.0, 0
    for row in align:
        e = by_id[row['episode_id']]
        tab = pq.read_table(ctx.parquet(e['task'], e['lerobot_episode_index']), columns=['observation.state'])
        s = fixed(tab.column('observation.state'), 16)[row['frame']]
        mod = mods[e['task']]
        ours = np.concatenate([s[mod['state'][k]['start']:mod['state'][k]['end']] for k in POLICY_STATE])
        diff = float(np.abs(ours - np.asarray(row['state'], dtype=np.float64)).max())
        if row['state_source'] == 'sim':
            n_sim += 1
            worst = max(worst, diff)
            if diff > 1e-5:
                problems.append('alignment row %s: sim state differs by %.3g' % (row['row'], diff))
    frames = sum(r['frames'] for r in out.values())
    return {'ok': not problems and frames == ctx.manifest['frames'], 'problems': problems, 'frames_checked': frames,
            'alignment_rows': len(align), 'alignment_sim_rows': n_sim, 'alignment_max_abs_diff': worst,
            'policy_order': {'state': POLICY_STATE, 'action': POLICY_ACTION}}


# --------------------------------------------------------------------------------------------------------------- stats
def gr00t_formula(x):
    return dict(mean=np.mean(x, axis=0).tolist(), std=np.std(x, axis=0).tolist(), min=np.min(x, axis=0).tolist(),
                max=np.max(x, axis=0).tolist(), q01=np.quantile(x, 0.01, axis=0).tolist(),
                q99=np.quantile(x, 0.99, axis=0).tolist())


def check_stats(ctx, workers):
    import pandas as pd
    import pyarrow.parquet as pq
    feats = ('observation.state', 'action', 'next.reward', 'timestamp')

    def one(t):
        problems = []
        frames = {e['lerobot_episode_index']: pd.read_parquet(ctx.parquet(t, e['lerobot_episode_index']),
                                                               columns=list(feats)) for e in ctx.by_task[t]}
        for v in VIEWS:
            d = ctx.root / 'per_task' / v / t / 'meta'
            info = json.loads((d / 'info.json').read_text())
            lowdim = [k for k, f in info['features'].items() if 'float' in f['dtype']]
            if sorted(lowdim) != sorted(feats):
                problems.append('per_task/%s/%s float features %s' % (v, t, lowdim))
            written = json.loads((d / 'stats.json').read_text())
            idx = sorted(x['episode_index'] for x in jsonl(d / 'episodes.jsonl'))
            df = pd.concat([frames[i] for i in idx], axis=0)
            for k in lowdim:  # gr00t/data/stats.py calculate_dataset_statistics, verbatim formula
                x = np.vstack([np.asarray(r, dtype=np.float32) for r in df[k]])
                if written.get(k) != gr00t_formula(x):
                    problems.append('per_task/%s/%s stats.json %s differs from the GR00T formula' % (v, t, k))
        return t, problems
    problems = []
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for t, p in pool.map(one, ctx.tasks):
            problems += p
    # merged views: the same formula on the same float32 rows (pyarrow instead of per-row pandas objects, equal values)
    cols = {k: [] for k in feats}

    def load(g):
        tab = pq.read_table(ctx.merged_parquet(g), columns=list(feats))
        return (fixed(tab.column('observation.state'), 16).astype(np.float32),
                fixed(tab.column('action'), 12).astype(np.float32),
                tab.column('next.reward').to_numpy().astype(np.float32).reshape(-1, 1),
                tab.column('timestamp').to_numpy().astype(np.float32).reshape(-1, 1))
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for parts in pool.map(load, range(len(ctx.order))):
            for k, x in zip(feats, parts):
                cols[k].append(x)
    lengths = np.asarray([e['frames'] for e in ctx.order])
    for k in feats:
        allx = np.vstack(cols[k])
        cols[k] = None
        for v in VIEWS:
            d = ctx.root / 'merged' / v / 'meta'
            written = json.loads((d / 'stats.json').read_text())
            mask = np.repeat(np.asarray([in_view(v, e) for e in ctx.order]), lengths)
            x = allx if mask.all() else np.ascontiguousarray(allx[mask])
            if written.get(k) != gr00t_formula(x):
                problems.append('merged/%s stats.json %s differs from the GR00T formula' % (v, k))
            del x
        del allx
    return {'ok': not problems, 'problems': problems, 'views': list(VIEWS), 'tasks': len(ctx.tasks),
            'method': 'per_task: pandas read_parquet of the view episodes (episode order) -> gr00t/data/stats.py code, '
                      'exact; merged: same formula on pyarrow float32 rows in global order, exact'}


# -------------------------------------------------------------------------------------------------------------- videos
def check_videos(ctx, workers):
    import av
    files = {f['path']: f for f in json.loads((RELEASE / 'files.json').read_text())}
    items = [(t, e, short) for t in ctx.tasks for e in ctx.by_task[t] for short in CAMS]

    def one(item):
        t, e, short = item
        rel = e['videos'][short]
        src = ctx.data_root / rel
        idx, g = e['lerobot_episode_index'], ctx.g[e['episode_id']]
        dst = ctx.root / ctx.ds[t] / 'videos' / ('chunk-%03d' % (idx // 1000)) / CAMS[short] / ('episode_%06d.mp4' % idx)
        link = ctx.root / 'merged' / 'store' / 'videos' / ('chunk-%03d' % (g // 1000)) / CAMS[short] / \
            ('episode_%06d.mp4' % g)
        problems = []
        s, d = os.stat(src), os.lstat(dst)
        if (s.st_dev, s.st_ino) != (d.st_dev, d.st_ino) or os.path.islink(dst):
            problems.append('%s is not a hardlink of %s' % (dst, src))
        want_link = '../../../../../%s/videos/chunk-%03d/%s/episode_%06d.mp4' % (ctx.ds[t], idx // 1000, CAMS[short], idx)
        if not link.is_symlink() or os.readlink(link) != want_link or not os.path.samefile(link, dst):
            problems.append('%s does not resolve to %s' % (link, dst))
        if d.st_size != files[rel]['bytes']:
            problems.append('%s size %d != files.json %d' % (dst, d.st_size, files[rel]['bytes']))
        with av.open(str(dst)) as c:
            st = c.streams.video[0]
            n = int(st.frames)
            fmt = (st.codec_context.name, st.codec_context.width, st.codec_context.height, float(st.average_rate))
        if n != e['frames']:
            problems.append('%s: %d video frames, episode %d' % (dst, n, e['frames']))
        if fmt != ('h264', 256, 256, 20.0):
            problems.append('%s: format %s' % (dst, fmt))
        return problems, d.st_size, s.st_nlink
    problems, total, nlinks = [], 0, collections.Counter()
    started = time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (p, size, nl) in enumerate(pool.map(one, items)):
            problems += p
            total += size
            nlinks[nl] += 1
            if i and i % 10000 == 0:
                print(json.dumps({'videos_checked': i, 'of': len(items), 's': round(time.monotonic() - started)}),
                      flush=True)
    return {'ok': not problems, 'problems': problems, 'videos_checked': len(items), 'bytes': total,
            'official_link_counts': dict(nlinks),
            'method': 'per-task file: same (st_dev, st_ino) as the official file, i.e. byte-identical; size == release '
                      'files.json; PyAV stream h264 256x256 20 fps with frames == episode length; merged symlink is '
                      'relative and resolves to the per-task file'}


# ------------------------------------------------------------------------------------------------------------- archive
def check_archive(ctx):
    problems = []
    stage = json.loads((ctx.out / 'archive' / 'stage.json').read_text())
    entry = [x for x in stage['archives'] if x['kind'] == 'meta+parquet'][0]
    path = pathlib.Path(entry['source'])
    line = (path.parent / (path.name + '.sha256')).read_text().split()
    h = hashlib.sha256()
    names, symlinks, sizes = set(), {}, {}
    with open(path, 'rb') as raw:
        class Reader:
            def read(self, n=-1):
                b = raw.read(n)
                h.update(b)
                return b
        with gzip.GzipFile(fileobj=Reader(), mode='rb') as gz:
            with tarfile.open(fileobj=gz, mode='r|') as tar:
                for m in tar:
                    names.add(m.name)
                    if m.issym():
                        symlinks[m.name] = m.linkname
                    elif m.isfile():
                        sizes[m.name] = m.size
                    else:
                        problems.append('unexpected member type %s' % m.name)
        while raw.read(1 << 20):
            pass
    digest = h.hexdigest()
    if digest != entry['sha256'] or line[0] != digest or path.stat().st_size != entry['bytes']:
        problems.append('archive sha256 %s, stage.json %s, .sha256 %s' % (digest, entry['sha256'], line[0]))
    want_files, want_links = set(), {}
    for t in ctx.tasks:
        for e in ctx.by_task[t]:
            want_files.add('%s/data/chunk-000/episode_%06d.parquet' % (ctx.ds[t], e['lerobot_episode_index']))
        for v in VIEWS:
            want_files |= {'per_task/%s/%s/meta/%s' % (v, t, f) for f in META_FILES}
            for link in ('data', 'videos'):
                want_links['per_task/%s/%s/%s' % (v, t, link)] = '../../../%s/%s' % (ctx.ds[t], link)
    for v in VIEWS:
        want_files |= {'merged/%s/meta/%s' % (v, f) for f in META_FILES} | {'merged/%s/dataset.json' % v,
                                                                          'per_task/%s/datasets.json' % v}
        for link in ('data', 'videos'):
            want_links['merged/%s/%s' % (v, link)] = '../store/%s' % link
    for g, e in enumerate(ctx.order):
        want_files.add('merged/store/data/chunk-%03d/episode_%06d.parquet' % (g // 1000, g))
        i = e['lerobot_episode_index']
        for key in CAMS.values():
            want_links['merged/store/videos/chunk-%03d/%s/episode_%06d.mp4' % (g // 1000, key, g)] = \
                '../../../../../%s/videos/chunk-%03d/%s/episode_%06d.mp4' % (ctx.ds[e['task']], i // 1000, key, i)
    want_files.add('splits.json')
    if set(sizes) != want_files:
        problems.append('archive files differ: %d missing, %d extra (e.g. %s / %s)'
                        % (len(want_files - set(sizes)), len(set(sizes) - want_files),
                           sorted(want_files - set(sizes))[:3], sorted(set(sizes) - want_files)[:3]))
    if symlinks != want_links:
        diff = [k for k in set(symlinks) | set(want_links) if symlinks.get(k) != want_links.get(k)]
        problems.append('archive symlinks differ at %d paths, e.g. %s' % (len(diff), sorted(diff)[:3]))
    if any(n.endswith('.mp4') for n in sizes):
        problems.append('archive contains video files')
    for n, size in sizes.items():
        if (ctx.root / n).stat().st_size != size:
            problems.append('%s size differs from NAS' % n)
    return {'ok': not problems, 'problems': problems, 'archive': str(path), 'sha256': digest,
            'bytes': path.stat().st_size, 'members': len(names), 'symlinks': len(symlinks), 'files': len(sizes)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=pathlib.Path, default=OUT)
    p.add_argument('sections', nargs='*', default=['counts', 'text', 'numeric', 'stats', 'videos'])
    p.add_argument('--workers', type=int, default=8, help='threads (one process)')
    a = p.parse_args()
    ctx = Ctx(a.out)
    results = {}
    for s in a.sections:
        started = time.monotonic()
        fn = {'counts': lambda: check_counts(ctx), 'text': lambda: check_text(ctx, a.workers),
              'numeric': lambda: check_numeric(ctx, a.workers), 'stats': lambda: check_stats(ctx, a.workers),
              'videos': lambda: check_videos(ctx, a.workers), 'archive': lambda: check_archive(ctx)}[s]
        r = fn()
        r['seconds'] = round(time.monotonic() - started, 1)
        results[s] = record(ctx, s, r)
    return 0 if all(r['ok'] for r in results.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
