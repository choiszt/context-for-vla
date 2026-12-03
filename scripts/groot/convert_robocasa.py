#!/usr/bin/env python3
"""Convert the W1 RoboCasa365 release into GR00T-LeRobot datasets for GR00T N1.6 (Context-for-VLA, 2026-10-03).

Sources (read-only):
  datasets/w1-robocasa-20260929            16,181 demos of the 32 RoboCasa365 target composite tasks; per-frame prompts
                                           prompts-<C>.json/.npy for C in I, I+P, I+M, I+PM, N; state.npy/actions.npy
  <release data_root>/<Task>/<date>/lerobot  the official LeRobot v2.1 datasets (already GR00T-LeRobot: meta/modality.json)

Output: datasets/groot-robocasa-20261003/root = the dataset ROOT. A worker rebuilds the same tree on local disk from the
existing per-task video tars plus one meta+parquet archive (stage_robocasa.py); nothing is renamed after extraction.
  <Task>/<date>/lerobot/data/chunk-000/episode_NNNNNN.parquet
        the official parquet, every official column and value unchanged, plus five int64 columns
        annotation.human.cond_{I,IP,IM,IPM,N}: per-frame index into the task's tasks.jsonl whose string is exactly the
        release prompt of that frame (prompts-<C>.json[prompts-<C>.npy[row]]).
  <Task>/<date>/lerobot/videos/chunk-000/observation.images.<cam>/episode_NNNNNN.mp4
        NAS: hardlinks to the official mp4; local: extracted from the video tars (same member paths).
  per_task/<view>/<Task>/       one GR00T dataset per (view, task) -- the official RoboCasa365 recipe layout:
        meta/{info.json, episodes.jsonl, tasks.jsonl, modality.json, stats.json, splits.json, embodiment.json}
        data -> ../../../<Task>/<date>/lerobot/data, videos -> .../videos   (relative symlinks)
  merged/<view>/                one GR00T dataset per view with all 32 tasks (a single --dataset-path):
        meta/ (global episode indices 0..16180, one global tasks.jsonl), data -> ../store/data, videos -> ../store/videos
  merged/store/data/chunk-CCC/episode_GGGGGG.parquet   the per-task parquet with episode_index / index renumbered and
        every tasks.jsonl index column (task_index, annotation.human.*) remapped to the global table (same strings)
  merged/store/videos/chunk-CCC/observation.images.<cam>/episode_GGGGGG.mp4 -> relative symlink to the per-task file
  views: all (16,181 demos), train-d100 (16,021), train-d025 (4,014), validation (160 = 5 per task). GR00T trains on
        every episode listed in meta/episodes.jsonl, so subsets are separate meta/ directories over shared files.
  per_task/<view>/datasets.json, merged/<view>/dataset.json, splits.json: paths and selections.

tasks.jsonl of a task = the official entries (indices unchanged) followed by the new prompt strings, identical in every
view of the task (the parquet is shared). stats.json of a view = GR00T's own gr00t/data/stats.py formula over exactly that
view's episodes (float32 rows in episode order; mean/std/min/max/q01/q99 of observation.state, action, next.reward,
timestamp), so GR00T never regenerates it (it would glob every parquet file behind the shared data/ symlink).

Commands: build (per task; process pool; resumable via build/<Task>.json), merge (merged store + views), finalize
(splits.json, datasets.json, manifest.json), archive (meta+parquet tar.gz + sha256 + stage.json). Checks: check_robocasa.py.
Runs in /tmp/groot-convert-venv (python3.11 + numpy, pyarrow); writes only below datasets/groot-robocasa-20261003.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import concurrent.futures as cf
import datetime
import gzip
import hashlib
import io
import json
import os
import pathlib
import stat
import sys
import tarfile
import time
import traceback

import numpy as np

ROOT = pathlib.Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
RELEASE = ROOT / 'datasets/w1-robocasa-20260929'
VIDEO_TARS = ROOT / 'datasets/w1-robocasa-videotars-20260929'
OUT = ROOT / 'datasets/groot-robocasa-20261003'
NAME = 'groot-robocasa-20261003'
VERSION = 'groot-robocasa-v1'
ARCHIVE_NAME = NAME + '-meta-parquet.tar.gz'
MY_FILES = ('convert_robocasa.py', 'check_robocasa.py', 'check_robocasa_groot.py', 'stage_robocasa.py',
            'robocasa365_context_config.py')
PER_TASK, MERGED = 'per_task', 'merged'

# release condition -> parquet column / modality.json annotation key
CONDITIONS = (('I', 'cond_I'), ('I+P', 'cond_IP'), ('I+M', 'cond_IM'), ('I+PM', 'cond_IPM'), ('N', 'cond_N'))
COLUMN = {c: 'annotation.human.' + slug for c, slug in CONDITIONS}
VIEWS = ('all', 'train-d100', 'train-d025', 'validation')
CAMERAS = {'agentview_left': 'observation.images.robot0_agentview_left',
           'agentview_right': 'observation.images.robot0_agentview_right',
           'eye_in_hand': 'observation.images.robot0_eye_in_hand'}
OFFICIAL_SCHEMA = {
    'annotation.human.task_description': 'int64', 'annotation.human.task_name': 'int64',
    'observation.state': 'fixed_size_list<element: double>[16]', 'action': 'fixed_size_list<element: double>[12]',
    'next.reward': 'float', 'next.done': 'bool', 'timestamp': 'float', 'frame_index': 'int64', 'episode_index': 'int64',
    'index': 'int64', 'task_index': 'int64', 'annotation.human.subtask': 'int64', 'annotation.human.subtask_name': 'int64',
    'annotation.human.subtask_stage': 'int64', 'subtask_idx': 'int64'}
# columns holding indices into meta/tasks.jsonl (remapped in the merged store); subtask_idx is an ordinal, not an index
TASK_INDEX_COLUMNS = ('annotation.human.task_description', 'annotation.human.task_name', 'annotation.human.subtask',
                      'annotation.human.subtask_name', 'annotation.human.subtask_stage', 'task_index') + \
    tuple(COLUMN[c] for c, _ in CONDITIONS)
# official meta/modality.json slices (identical in all 32 datasets; asserted per task)
STATE_SLICES = {'base_position': (0, 3), 'base_rotation': (3, 7), 'end_effector_position_relative': (7, 10),
                'end_effector_rotation_relative': (10, 14), 'gripper_qpos': (14, 16)}
ACTION_SLICES = {'base_motion': (0, 4), 'control_mode': (4, 5), 'end_effector_position': (5, 8),
                 'end_effector_rotation': (8, 11), 'gripper_close': (11, 12)}
# release / eval-runner policy order (scripts/phase0/robocasa_obs.py STATE_KEYS, ACTION_LAYOUT)
POLICY_STATE = ('end_effector_position_relative', 'end_effector_rotation_relative', 'base_position', 'base_rotation',
                'gripper_qpos')
POLICY_ACTION = ('end_effector_position', 'end_effector_rotation', 'gripper_close', 'base_motion', 'control_mode')
STATS_FEATURES = ('observation.state', 'action', 'next.reward', 'timestamp')  # info.json features with a float dtype


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(path, block=8 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(block), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_write(path, data):
    """Write a NEW directory entry (temp file + rename): never writes through an existing hardlink or symlink."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.%s.tmp%d' % (path.name, os.getpid()))
    with open(tmp, 'wb') as f:
        f.write(data if isinstance(data, bytes) else data.encode())
    os.replace(tmp, path)


def write_if_changed(path, data):
    """atomic_write unless the file already holds exactly these bytes (keeps archived files stable on re-runs)."""
    data = data if isinstance(data, bytes) else data.encode()
    if pathlib.Path(path).is_file() and pathlib.Path(path).read_bytes() == data:
        return False
    atomic_write(path, data)
    return True


def ensure_symlink(target, path):
    path = pathlib.Path(path)
    if os.path.lexists(path):
        if not path.is_symlink() or os.readlink(path) != target:
            raise ValueError('unexpected existing %s' % path)
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(target, path)
    return True


def dumps(obj, indent=None):
    return json.dumps(obj, indent=indent) + '\n'


def in_view(view, e):
    if view == 'all':
        return True
    if view == 'validation':
        return e['role'] == 'validation'
    return e['role'] == 'train' and view.split('-', 1)[1] in e['subsets']


def policy_order(raw, slices, names):
    return np.concatenate([raw[:, slices[n][0]:slices[n][1]] for n in names], axis=1)


def stats_of(x):
    """gr00t/data/stats.py calculate_dataset_statistics on a C-contiguous float32 (N, D) array in episode order."""
    return {'mean': np.mean(x, axis=0).tolist(), 'std': np.std(x, axis=0).tolist(), 'min': np.min(x, axis=0).tolist(),
            'max': np.max(x, axis=0).tolist(), 'q01': np.quantile(x, 0.01, axis=0).tolist(),
            'q99': np.quantile(x, 0.99, axis=0).tolist()}


def gr00t_stats(rows):
    return stats_of(np.vstack(rows))


_RELEASE = None


def release():
    """Release view shared by the tasks of one process (arrays memory-mapped)."""
    global _RELEASE
    if _RELEASE is None:
        manifest = json.loads((RELEASE / 'manifest.json').read_text())
        prompts = {c: (json.loads((RELEASE / ('prompts-%s.json' % c)).read_text()),
                       np.load(RELEASE / ('prompts-%s.npy' % c), mmap_mode='r')) for c, _ in CONDITIONS}
        for c, (strings, _) in prompts.items():
            if len(set(strings)) != len(strings):
                raise ValueError('release prompts-%s.json has duplicate strings' % c)
        _RELEASE = {'manifest': manifest, 'episodes': json.loads((RELEASE / 'episodes.json').read_text()),
                    'state': np.load(RELEASE / 'state.npy', mmap_mode='r'),
                    'actions': np.load(RELEASE / 'actions.npy', mmap_mode='r'), 'prompts': prompts}
    return _RELEASE


def task_episodes(rel, task):
    return sorted((e for e in rel['episodes'] if e['task'] == task), key=lambda e: e['lerobot_episode_index'])


def fixed_list(column, width):
    arr = column.combine_chunks()
    values = arr.flatten().to_numpy(zero_copy_only=False)
    if arr.null_count or len(values) != len(arr) * width:
        raise ValueError('unexpected list column layout')
    return values.reshape(len(arr), width)


def check_modality(modality):
    for part, slices in (('state', STATE_SLICES), ('action', ACTION_SLICES)):
        got = {k: (v['start'], v['end']) for k, v in modality[part].items()}
        if got != slices or any(v.get('original_key') != {'state': 'observation.state', 'action': 'action'}[part]
                                for v in modality[part].values()):
            raise ValueError('official modality.json %s slices differ from the expected layout: %s' % (part, got))
    videos = {k: v['original_key'] for k, v in modality['video'].items()}
    if videos != {v.split('observation.images.')[1]: v for v in CAMERAS.values()}:
        raise ValueError('official modality.json video keys differ: %s' % videos)


def updated_hf_metadata(metadata):
    """Declare the new columns in the parquet 'huggingface' schema metadata (official entries kept as they are)."""
    metadata = dict(metadata or {})
    if b'huggingface' in metadata:
        hf = json.loads(metadata[b'huggingface'])
        feats = hf.setdefault('info', {}).setdefault('features', {})
        for c, _ in CONDITIONS:
            feats[COLUMN[c]] = {'dtype': 'int64', '_type': 'Value'}
        metadata[b'huggingface'] = json.dumps(hf).encode()
    return metadata


def write_parquet(table, target):
    import pyarrow.parquet as pq
    tmp = target.with_name('.%s.tmp%d' % (target.name, os.getpid()))
    pq.write_table(table, tmp, compression='snappy')
    os.replace(tmp, target)


# ------------------------------------------------------------------------------------------------------------- build
def build_task(task, out, link_videos=True):
    import pyarrow as pa
    import pyarrow.parquet as pq
    started = time.monotonic()
    rel = release()
    data_root = pathlib.Path(rel['manifest']['data_root'])
    eps = task_episodes(rel, task)
    if not eps:
        raise ValueError('no release episodes for task %s' % task)
    ds_rel = {e['dataset'] for e in eps}
    if len(ds_rel) != 1:
        raise ValueError('task %s spans several datasets: %s' % (task, sorted(ds_rel)))
    ds_rel = ds_rel.pop()
    src, dst = data_root / ds_rel, out / 'root' / ds_rel
    meta = src / 'meta'
    info = json.loads((meta / 'info.json').read_text())
    modality = json.loads((meta / 'modality.json').read_text())
    check_modality(modality)
    embodiment = (meta / 'embodiment.json').read_bytes()
    official_tasks = sorted((json.loads(l) for l in (meta / 'tasks.jsonl').read_text().splitlines() if l.strip()),
                            key=lambda t: t['task_index'])
    if [t['task_index'] for t in official_tasks] != list(range(len(official_tasks))):
        raise ValueError('official tasks.jsonl indices of %s are not 0..K-1' % task)
    official_eps = {x['episode_index']: x for x in
                    (json.loads(l) for l in (meta / 'episodes.jsonl').read_text().splitlines() if l.strip())}
    ours = {e['lerobot_episode_index'] for e in eps}
    if set(official_eps) != ours:
        raise ValueError('%s: release keeps %d of %d official episodes; this converter expects all'
                         % (task, len(ours), len(official_eps)))
    chunk_size, fps = int(info['chunks_size']), int(info['fps'])
    if fps != 20 or info['codebase_version'] != 'v2.1':
        raise ValueError('%s: unexpected info.json (fps %s, %s)' % (task, fps, info['codebase_version']))

    # task string table: official entries first (indices unchanged), then the release prompts in first-use order
    strings = [t['task'] for t in official_tasks]
    position = {}
    for i, s in enumerate(strings):
        position.setdefault(s, i)
    official_duplicates = len(strings) - len(position)
    maps, new_strings = {}, {}
    for c, _ in CONDITIONS:
        rel_strings, rel_index = rel['prompts'][c]
        m, before = {}, len(strings)
        for e in eps:
            ids = np.asarray(rel_index[e['start']:e['end']])
            unique, first = np.unique(ids, return_index=True)
            for rid in unique[np.argsort(first)].tolist():
                if rid in m:
                    continue
                s = rel_strings[rid]
                if s not in position:
                    position[s] = len(strings)
                    strings.append(s)
                m[rid] = position[s]
        maps[c], new_strings[c] = m, len(strings) - before
    tasks_jsonl = ''.join(json.dumps({'task_index': i, 'task': s}) + '\n' for i, s in enumerate(strings)).encode()

    # parquet + videos, episode by episode
    rows = {k: {} for k in STATS_FEATURES}
    counts = {'parquet_written': 0, 'links_created': 0, 'links_existing': 0}
    made_dirs = set()
    schema_ref = None
    for e in eps:
        idx, n = e['lerobot_episode_index'], e['frames']
        chunk = idx // chunk_size
        rel_pq = info['data_path'].format(episode_chunk=chunk, episode_index=idx)
        table = pq.read_table(src / rel_pq)
        got = {f.name: str(f.type) for f in table.schema}
        if got != OFFICIAL_SCHEMA:
            raise ValueError('%s ep %d: unexpected parquet schema %s' % (task, idx, got))
        if schema_ref is None:
            schema_ref = table.schema.remove_metadata()
        elif not table.schema.remove_metadata().equals(schema_ref):
            raise ValueError('%s ep %d: column order/types differ from the first episode' % (task, idx))
        if table.num_rows != n or official_eps[idx]['length'] != n:
            raise ValueError('%s ep %d: %d rows, release %d, episodes.jsonl %d'
                             % (task, idx, table.num_rows, n, official_eps[idx]['length']))
        col = lambda name: table.column(name).to_numpy()  # noqa: E731
        if not np.array_equal(col('frame_index'), np.arange(n)) or not (col('episode_index') == idx).all():
            raise ValueError('%s ep %d: frame_index/episode_index not as expected' % (task, idx))
        state_raw, action_raw = fixed_list(table.column('observation.state'), 16), fixed_list(table.column('action'), 12)
        state32, action32 = state_raw.astype(np.float32), action_raw.astype(np.float32)
        if not np.array_equal(policy_order(state32, STATE_SLICES, POLICY_STATE), rel['state'][e['start']:e['end']]):
            raise ValueError('%s ep %d: state differs from the release state.npy' % (task, idx))
        if not np.array_equal(policy_order(action32, ACTION_SLICES, POLICY_ACTION), rel['actions'][e['start']:e['end']]):
            raise ValueError('%s ep %d: action differs from the release actions.npy' % (task, idx))
        for name in ('annotation.human.task_description', 'task_index'):
            used = {strings[int(v)] for v in np.unique(col(name))}
            if used != {e['instruction']}:
                raise ValueError('%s ep %d: %s strings %s != release instruction' % (task, idx, name, used))
        new_cols = {}
        for c, _ in CONDITIONS:
            ids = np.asarray(rel['prompts'][c][1][e['start']:e['end']], dtype=np.int64)
            unique, inverse = np.unique(ids, return_inverse=True)
            new_cols[COLUMN[c]] = np.asarray([maps[c][v] for v in unique.tolist()], dtype=np.int64)[inverse]
        if {strings[int(v)] for v in np.unique(new_cols[COLUMN['I']])} != {e['instruction']}:
            raise ValueError('%s ep %d: cond_I is not the native instruction' % (task, idx))
        out_table = table
        for name, values in new_cols.items():
            out_table = out_table.append_column(pa.field(name, pa.int64()), pa.array(values, type=pa.int64()))
        out_table = out_table.replace_schema_metadata(updated_hf_metadata(table.schema.metadata))
        target = dst / rel_pq
        if target.parent not in made_dirs:
            target.parent.mkdir(parents=True, exist_ok=True)
            made_dirs.add(target.parent)
        write_parquet(out_table, target)
        counts['parquet_written'] += 1
        rows['observation.state'][idx] = state32
        rows['action'][idx] = action32
        rows['next.reward'][idx] = col('next.reward').astype(np.float32).reshape(-1, 1)
        rows['timestamp'][idx] = col('timestamp').astype(np.float32).reshape(-1, 1)
        if link_videos:
            for short, key in CAMERAS.items():
                rel_mp4 = info['video_path'].format(episode_chunk=chunk, video_key=key, episode_index=idx)
                if e['videos'][short] != '%s/%s' % (ds_rel, rel_mp4):
                    raise ValueError('%s ep %d: release video path %s is not the official layout'
                                     % (task, idx, e['videos'][short]))
                s, d = src / rel_mp4, dst / rel_mp4
                if not stat.S_ISREG(os.lstat(s).st_mode):
                    raise ValueError('official video is not a regular file: %s' % s)
                if d.parent not in made_dirs:
                    d.parent.mkdir(parents=True, exist_ok=True)
                    made_dirs.add(d.parent)
                if os.path.lexists(d):
                    if not os.path.samefile(s, d):
                        raise ValueError('existing %s is not a hardlink of %s' % (d, s))
                    counts['links_existing'] += 1
                else:
                    os.link(s, d)
                    counts['links_created'] += 1

    # per-view GR00T datasets
    modality_out = json.loads(json.dumps(modality))
    for c, _ in CONDITIONS:
        modality_out.setdefault('annotation', {})[COLUMN[c][len('annotation.'):]] = {'original_key': COLUMN[c]}
    all_idx = [e['lerobot_episode_index'] for e in eps]
    by_role = lambda pred: [e['lerobot_episode_index'] for e in eps if pred(e)]  # noqa: E731
    split_lists = {'train': by_role(lambda e: e['role'] == 'train'),
                   'validation': by_role(lambda e: e['role'] == 'validation'),
                   'd100': by_role(lambda e: e['role'] == 'train' and 'd100' in e['subsets']),
                   'd025': by_role(lambda e: e['role'] == 'train' and 'd025' in e['subsets'])}
    view_counts = {}
    for view in VIEWS:
        sel = [e for e in eps if in_view(view, e)]
        vdir = out / 'root' / PER_TASK / view / task
        vinfo = json.loads(json.dumps(info))
        for c, _ in CONDITIONS:
            vinfo['features'][COLUMN[c]] = {'dtype': 'int64', 'shape': [1]}
        frames = sum(e['frames'] for e in sel)
        vinfo.update(total_episodes=len(sel), total_frames=frames, total_tasks=len(strings),
                     total_videos=len(sel) * len(CAMERAS), total_chunks=len({e['lerobot_episode_index'] // chunk_size
                                                                           for e in sel}))
        if view != 'all':
            vinfo['splits'] = {}
        episodes_jsonl = ''.join(json.dumps(dict(official_eps[e['lerobot_episode_index']], episode_id=e['episode_id'],
                                                 role=e['role'], subsets=e['subsets'])) + '\n' for e in sel)
        sel_idx = [e['lerobot_episode_index'] for e in sel]
        stats = {k: gr00t_stats([rows[k][i] for i in sel_idx]) for k in STATS_FEATURES}
        splits = {'version': VERSION, 'release': rel['manifest']['release'], 'task': task, 'view': view,
                  'episode_id': '<Task>-<episode_index:06d> (release episodes.json episode_id)',
                  'view_episodes': sel_idx, **split_lists,
                  'episode_ids': {str(e['lerobot_episode_index']): e['episode_id'] for e in eps}}
        files = {'info.json': dumps(vinfo, 4), 'episodes.jsonl': episodes_jsonl, 'tasks.jsonl': tasks_jsonl,
                 'modality.json': dumps(modality_out, 4), 'stats.json': dumps(stats, 4), 'splits.json': dumps(splits),
                 'embodiment.json': embodiment}
        for name, data in files.items():
            atomic_write(vdir / 'meta' / name, data)
        for link in ('data', 'videos'):
            ensure_symlink('../../../%s/%s' % (ds_rel, link), vdir / link)
        view_counts[view] = {'episodes': len(sel), 'frames': frames}
    summary = {'version': VERSION, 'task': task, 'dataset': ds_rel, 'episodes': len(eps), 'frames': sum(e['frames'] for e in eps),
               'views': view_counts, 'official_tasks': len(official_tasks), 'official_duplicate_strings': official_duplicates,
               'new_strings': new_strings, 'tasks_jsonl_strings': len(strings), 'tasks_jsonl_sha256': sha_bytes(tasks_jsonl),
               'unique_prompts': {c: len(maps[c]) for c, _ in CONDITIONS}, 'counts': counts,
               'episode_index_range': [min(all_idx), max(all_idx)], 'splits': {k: len(v) for k, v in split_lists.items()},
               'seconds': round(time.monotonic() - started, 1), 'finished': utc_now()}
    atomic_write(out / 'build' / ('%s.json' % task), dumps(summary, 1))
    return summary


def _build_one(task, out, link_videos):
    try:
        return task, build_task(task, out, link_videos), None
    except Exception as exc:  # noqa: BLE001 - reported, other tasks continue
        return task, None, '%r\n%s' % (exc, traceback.format_exc()[-3000:])


def cmd_build(a):
    tasks = a.tasks or json.loads((RELEASE / 'manifest.json').read_text())['tasks']
    todo = [t for t in tasks if a.force or not (a.out / 'build' / ('%s.json' % t)).exists()]
    print(json.dumps({'event': 'build_start', 'tasks': len(tasks), 'todo': len(todo), 'workers': a.workers,
                      'at': utc_now()}), flush=True)
    errors = {}
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(_build_one, t, a.out, not a.no_videos) for t in todo]
        for f in cf.as_completed(futures):
            task, summary, error = f.result()
            if error:
                errors[task] = error
                print(json.dumps({'event': 'task_error', 'task': task, 'error': error[:2000]}), flush=True)
            else:
                print(json.dumps({'event': 'task_done', 'task': task, 'episodes': summary['episodes'],
                                  'frames': summary['frames'], 'strings': summary['tasks_jsonl_strings'],
                                  'counts': summary['counts'], 'seconds': summary['seconds']}), flush=True)
    print(json.dumps({'event': 'build_finish', 'errors': sorted(errors), 'at': utc_now()}), flush=True)
    return 1 if errors else 0


# ------------------------------------------------------------------------------------------------------------- merge
def merged_plan(out):
    """Global episode order (tasks in release-manifest order, then official episode index) and the global task table
    (per-task tables in that order, each string once)."""
    rel = release()
    tasks = rel['manifest']['tasks']
    strings, position, local_to_global, order, ds = [], {}, {}, [], {}
    for t in tasks:
        ds[t] = json.loads((out / 'build' / ('%s.json' % t)).read_text())['dataset']
        table = sorted((json.loads(l) for l in (out / 'root' / PER_TASK / 'all' / t / 'meta' / 'tasks.jsonl')
                        .read_text().splitlines()), key=lambda r: r['task_index'])
        m = np.empty(len(table), dtype=np.int64)
        for i, row in enumerate(table):
            if row['task_index'] != i:
                raise ValueError('%s tasks.jsonl is not 0..K-1' % t)
            if row['task'] not in position:
                position[row['task']] = len(strings)
                strings.append(row['task'])
            m[i] = position[row['task']]
        local_to_global[t] = m
    offset = 0
    for t in tasks:
        for e in task_episodes(rel, t):
            order.append({'g': len(order), 'offset': offset, 'task': t, 'e': e})
            offset += e['frames']
    return {'tasks': tasks, 'strings': strings, 'l2g': local_to_global, 'order': order, 'ds': ds, 'frames': offset}


def merge_task(task, items, l2g, ds_rel, out):
    import pyarrow as pa
    import pyarrow.parquet as pq
    root = out / 'root'
    store = root / MERGED / 'store'
    extra = {'next.reward': [], 'timestamp': []}
    links = 0
    for it in items:
        g, offset, e = it['g'], it['offset'], it['e']
        i, n = e['lerobot_episode_index'], e['frames']
        table = pq.read_table(root / ds_rel / 'data' / ('chunk-%03d' % (i // 1000)) / ('episode_%06d.parquet' % i))
        metadata = table.schema.metadata
        for name in TASK_INDEX_COLUMNS:
            j = table.schema.get_field_index(name)
            table = table.set_column(j, pa.field(name, pa.int64()),
                                     pa.array(l2g[table.column(name).to_numpy()], type=pa.int64()))
        for name, values in (('episode_index', np.full(n, g, dtype=np.int64)),
                             ('index', offset + np.arange(n, dtype=np.int64))):
            table = table.set_column(table.schema.get_field_index(name), pa.field(name, pa.int64()),
                                     pa.array(values, type=pa.int64()))
        table = table.replace_schema_metadata(metadata)
        target = store / 'data' / ('chunk-%03d' % (g // 1000)) / ('episode_%06d.parquet' % g)
        target.parent.mkdir(parents=True, exist_ok=True)
        write_parquet(table, target)
        extra['next.reward'].append(table.column('next.reward').to_numpy().astype(np.float32).reshape(-1, 1))
        extra['timestamp'].append(table.column('timestamp').to_numpy().astype(np.float32).reshape(-1, 1))
        for key in CAMERAS.values():
            link = store / 'videos' / ('chunk-%03d' % (g // 1000)) / key / ('episode_%06d.mp4' % g)
            dest = root / ds_rel / 'videos' / ('chunk-%03d' % (i // 1000)) / key / ('episode_%06d.mp4' % i)
            links += ensure_symlink(os.path.relpath(dest, link.parent), link)
    return task, {k: np.vstack(v) for k, v in extra.items()}, links


def cmd_merge(a):
    started = time.monotonic()
    rel = release()
    plan = merged_plan(a.out)
    root = a.out / 'root'
    by_task = {t: [it for it in plan['order'] if it['task'] == t] for t in plan['tasks']}
    print(json.dumps({'event': 'merge_start', 'episodes': len(plan['order']), 'frames': plan['frames'],
                      'strings': len(plan['strings']), 'at': utc_now()}), flush=True)
    extra, links = {}, 0
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(merge_task, t, by_task[t], plan['l2g'][t], plan['ds'][t], a.out) for t in plan['tasks']]
        for f in cf.as_completed(futures):
            t, arrays, n = f.result()
            extra[t], links = arrays, links + n
            print(json.dumps({'event': 'merge_task_done', 'task': t, 'episodes': len(by_task[t]),
                              's': round(time.monotonic() - started, 1)}), flush=True)
    # meta of the merged views
    template = json.loads((root / PER_TASK / 'all' / plan['tasks'][0] / 'meta' / 'info.json').read_text())
    modality = (root / PER_TASK / 'all' / plan['tasks'][0] / 'meta' / 'modality.json').read_bytes()
    embodiment = (root / PER_TASK / 'all' / plan['tasks'][0] / 'meta' / 'embodiment.json').read_bytes()
    for t in plan['tasks'][1:]:
        if (root / PER_TASK / 'all' / t / 'meta' / 'modality.json').read_bytes() != modality:
            raise SystemExit('modality.json differs between tasks')
    tasks_jsonl = ''.join(json.dumps({'task_index': i, 'task': s}) + '\n' for i, s in enumerate(plan['strings'])).encode()
    # float32 rows in global order: state/action from the release arrays (bitwise == float32 of the parquet, checked in
    # build) put back into the parquet column order; reward/timestamp as read from the merged parquet
    rows = np.concatenate([np.arange(it['e']['start'], it['e']['end'], dtype=np.int64) for it in plan['order']])
    ep_of_row = np.repeat(np.arange(len(plan['order'])), [it['e']['frames'] for it in plan['order']])
    item = lambda it: {'task': it['task'], 'episode_index': it['g'], 'task_episode_index': it['e']['lerobot_episode_index'],  # noqa: E731
                       'episode_id': it['e']['episode_id']}
    splits_all = {'train': [item(it) for it in plan['order'] if it['e']['role'] == 'train'],
                  'validation': [item(it) for it in plan['order'] if it['e']['role'] == 'validation'],
                  'd100': [item(it) for it in plan['order'] if in_view('train-d100', it['e'])],
                  'd025': [item(it) for it in plan['order'] if in_view('train-d025', it['e'])]}
    view_eps = {v: np.asarray([in_view(v, it['e']) for it in plan['order']]) for v in VIEWS}
    stats = {v: {} for v in VIEWS}
    for feature, source, slices, names in (('observation.state', rel['state'], STATE_SLICES, POLICY_STATE),
                                           ('action', rel['actions'], ACTION_SLICES, POLICY_ACTION)):
        policy = np.asarray(source[rows], dtype=np.float32)
        perm = np.concatenate([np.arange(*slices[n]) for n in names])
        raw = np.empty_like(policy)
        raw[:, perm] = policy
        del policy
        for v in VIEWS:
            x = raw if view_eps[v].all() else np.ascontiguousarray(raw[view_eps[v][ep_of_row]])
            stats[v][feature] = stats_of(x)
            del x
        del raw
    for feature in ('next.reward', 'timestamp'):
        allx = np.vstack([extra[t][feature] for t in plan['tasks']])
        for v in VIEWS:
            x = allx if view_eps[v].all() else np.ascontiguousarray(allx[view_eps[v][ep_of_row]])
            stats[v][feature] = stats_of(x)
    for v in VIEWS:
        sel = [it for it in plan['order'] if in_view(v, it['e'])]
        vinfo = json.loads(json.dumps(template))
        frames = sum(it['e']['frames'] for it in sel)
        vinfo.update(total_episodes=len(sel), total_frames=frames, total_tasks=len(plan['strings']),
                     total_videos=3 * len(sel), total_chunks=len({it['g'] // 1000 for it in sel}),
                     splits={'train': '0:%d' % len(plan['order'])} if v == 'all' else {})
        episodes_jsonl = ''.join(json.dumps({'episode_index': it['g'], 'tasks': [it['e']['instruction']],
                                             'length': it['e']['frames'], 'episode_id': it['e']['episode_id'],
                                             'task': it['task'], 'task_episode_index': it['e']['lerobot_episode_index'],
                                             'role': it['e']['role'], 'subsets': it['e']['subsets']}) + '\n' for it in sel)
        splits = {'version': VERSION, 'release': rel['manifest']['release'], 'view': v,
                  'note': 'episode_index = global index of this merged dataset; task_episode_index = official index in '
                          'the task dataset; episode_id = release episodes.json id',
                  'view_episodes': [it['g'] for it in sel], **splits_all}
        vdir = root / MERGED / v
        files = {'info.json': dumps(vinfo, 4), 'episodes.jsonl': episodes_jsonl, 'tasks.jsonl': tasks_jsonl,
                 'modality.json': modality, 'stats.json': dumps(stats[v], 4), 'splits.json': dumps(splits),
                 'embodiment.json': embodiment}
        for name, data in files.items():
            atomic_write(vdir / 'meta' / name, data)
        for link in ('data', 'videos'):
            ensure_symlink('../store/%s' % link, vdir / link)
    summary = {'version': VERSION, 'episodes': len(plan['order']), 'frames': plan['frames'],
               'strings': len(plan['strings']), 'tasks_jsonl_sha256': sha_bytes(tasks_jsonl), 'video_links_created': links,
               'views': {v: {'episodes': int(view_eps[v].sum()),
                             'frames': int(sum(it['e']['frames'] for it in plan['order'] if in_view(v, it['e'])))}
                         for v in VIEWS},
               'seconds': round(time.monotonic() - started, 1), 'finished': utc_now()}
    atomic_write(a.out / 'build' / '_merged.json', dumps(summary, 1))
    print(json.dumps(dict(event='merge_done', **summary)), flush=True)


# ---------------------------------------------------------------------------------------------------------- finalize
def cmd_finalize(a):
    rel_manifest = json.loads((RELEASE / 'manifest.json').read_text())
    episodes = json.loads((RELEASE / 'episodes.json').read_text())
    tasks = rel_manifest['tasks']
    summaries = {}
    for t in tasks:
        p = a.out / 'build' / ('%s.json' % t)
        if not p.exists():
            raise SystemExit('task %s not built' % t)
        summaries[t] = json.loads(p.read_text())
    merged = json.loads((a.out / 'build' / '_merged.json').read_text())
    root = a.out / 'root'
    ds_of = {t: summaries[t]['dataset'] for t in tasks}
    item = lambda e: {'task': e['task'], 'episode_index': e['lerobot_episode_index'], 'episode_id': e['episode_id']}  # noqa: E731
    order = sorted(episodes, key=lambda e: (tasks.index(e['task']), e['lerobot_episode_index']))
    old_splits = json.loads((root / 'splits.json').read_text()) if (root / 'splits.json').exists() else {}
    splits = {'version': VERSION, 'release': rel_manifest['release'], 'created': old_splits.get('created', utc_now()),
              'note': 'episode_index = official LeRobot index inside the task dataset <Task>/<date>/lerobot (= release '
                      'lerobot_episode_index; per_task/ datasets use it); merged_index = index in the merged/ datasets '
                      '(tasks in this order, then episode_index); episode_id = release episodes.json id',
              'tasks': tasks, 'datasets': ds_of}
    for name, pred in (('train', lambda e: e['role'] == 'train'), ('validation', lambda e: e['role'] == 'validation'),
                       ('d100', lambda e: in_view('train-d100', e)), ('d025', lambda e: in_view('train-d025', e))):
        splits[name] = [dict(item(e), merged_index=g) for g, e in enumerate(order) if pred(e)]
    write_if_changed(root / 'splits.json', dumps(splits))
    views = {}
    for view in VIEWS:
        rel_dirs = ['%s/%s/%s' % (PER_TASK, view, t) for t in tasks]
        per_task = {t: dict(summaries[t]['views'][view]) for t in tasks}
        for t in tasks:  # GR00T shard count at shard_size 1024 and a 16-step action chunk (anchors 0..T-16)
            lengths = [json.loads(l)['length'] for l in
                       (root / PER_TASK / view / t / 'meta' / 'episodes.jsonl').read_text().splitlines()]
            per_task[t]['shards'] = int(-(-sum(max(0, n - 15) for n in lengths) // 1024))
        first = per_task[tasks[0]]['shards'] ** 0.4
        for t in tasks:
            per_task[t]['mix_ratio_alpha04'] = per_task[t]['shards'] ** 0.4 / first
        info = {'version': VERSION, 'view': view, 'embodiment_tag': 'new_embodiment',
                'note': 'one GR00T LeRobot dataset per task (official RoboCasa365 recipe): pass each path as its own '
                        'SingleDatasetConfig (embodiment_tag new_embodiment). mix_ratio 1.0 each = task-balanced '
                        'sampling (as the pi0.5 W1 runs); mix_ratio = per_task[t].mix_ratio_alpha04 reproduces the '
                        'official ds_weights_alpha 0.4 (shards^0.4 at shard_size 1024, action horizon 16)',
                'datasets': rel_dirs, 'nas_paths': [str(root / d) for d in rel_dirs],
                'episodes': sum(v['episodes'] for v in per_task.values()),
                'frames': sum(v['frames'] for v in per_task.values()), 'per_task': per_task}
        write_if_changed(root / PER_TASK / view / 'datasets.json', dumps(info, 1))
        minfo = {'version': VERSION, 'view': view, 'embodiment_tag': 'new_embodiment',
                 'note': 'one GR00T LeRobot dataset with all 32 tasks (single --dataset-path; frame-proportional sampling)',
                 'dataset': '%s/%s' % (MERGED, view), 'nas_path': str(root / MERGED / view),
                 'episodes': merged['views'][view]['episodes'], 'frames': merged['views'][view]['frames']}
        write_if_changed(root / MERGED / view / 'dataset.json', dumps(minfo, 1))
        if (minfo['episodes'], minfo['frames']) != (info['episodes'], info['frames']):
            raise SystemExit('merged and per-task counts differ for %s' % view)
        views[view] = {k: info[k] for k in ('episodes', 'frames')}
    here = pathlib.Path(__file__).resolve().parent
    code = {name: sha_file(here / name) for name in MY_FILES if (here / name).exists()}
    manifest_path = a.out / 'manifest.json'
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest = {
        'name': NAME, 'version': VERSION, 'created': old.get('created', utc_now()), 'updated': utc_now(),
        'root': str(root),
        'layout': {'per_task': 'per_task/<view>/<Task>: 32 GR00T datasets per view (official RoboCasa365 layout)',
                   'merged': 'merged/<view>: one GR00T dataset per view (global episode indices, global tasks.jsonl)',
                   'storage': '<Task>/<date>/lerobot/{data,videos} (official paths) and merged/store/{data,videos}'},
        'source': {'release': str(RELEASE), 'release_manifest_sha256': sha_file(RELEASE / 'manifest.json'),
                   'release_episodes_sha256': sha_file(RELEASE / 'episodes.json'),
                   'release_created': rel_manifest.get('created'), 'official_data_root': rel_manifest['data_root'],
                   'video_tars': str(VIDEO_TARS), 'video_tars_packs_sha256': sha_file(VIDEO_TARS / 'packs.json')},
        'conditions': {c: COLUMN[c] for c, _ in CONDITIONS},
        'default_language': 'task_index / annotation.human.task_description = release instruction = condition I',
        'views': views, 'tasks': tasks,
        'episodes': sum(s['episodes'] for s in summaries.values()),
        'frames': sum(s['frames'] for s in summaries.values()),
        'merged': {k: merged[k] for k in ('episodes', 'frames', 'strings', 'tasks_jsonl_sha256')},
        'per_task': {t: {k: summaries[t][k] for k in ('dataset', 'episodes', 'frames', 'tasks_jsonl_strings',
                                                       'tasks_jsonl_sha256', 'new_strings', 'unique_prompts')}
                     for t in tasks},
        'state_slices': STATE_SLICES, 'action_slices': ACTION_SLICES,
        'release_policy_order': {'state': POLICY_STATE, 'action': POLICY_ACTION},
        'code_sha256': code, 'archive': old.get('archive')}
    atomic_write(manifest_path, dumps(manifest, 1))
    print(json.dumps({'event': 'finalized', 'views': views, 'episodes': manifest['episodes'],
                      'frames': manifest['frames']}), flush=True)


# ----------------------------------------------------------------------------------------------------------- archive
class HashingWriter:
    def __init__(self, handle):
        self.handle, self.digest, self.size = handle, hashlib.sha256(), 0

    def write(self, block):
        self.handle.write(block)
        self.digest.update(block)
        self.size += len(block)
        return len(block)

    def flush(self):
        self.handle.flush()


def archive_members(root, tasks_ds):
    """Every path below the root except video files: parquet, meta, symlinks (views and merged videos), json lists."""
    members = []
    for ds in sorted(tasks_ds):
        for p in sorted((root / ds / 'data').rglob('*')):
            if p.is_file() and not p.name.startswith('.'):
                members.append(p.relative_to(root))
    members.append(pathlib.PurePosixPath('splits.json'))
    for top in (PER_TASK, MERGED):
        for p in sorted((root / top).rglob('*')):
            if p.is_symlink() or (p.is_file() and not p.name.startswith('.')):
                members.append(p.relative_to(root))
    return members


def cmd_archive(a):
    manifest = json.loads((a.out / 'manifest.json').read_text())
    root = a.out / 'root'
    members = archive_members(root, [v['dataset'] for v in manifest['per_task'].values()])
    out_dir = a.out / 'archive'
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / ARCHIVE_NAME
    partial = path.with_name(path.name + '.partial')
    mtime = int(datetime.datetime.fromisoformat(manifest['created']).timestamp())
    listing = []
    started = time.monotonic()

    def read(p):
        full = root / p
        return None if full.is_symlink() else full.read_bytes()

    with open(partial, 'wb') as raw:
        writer = HashingWriter(raw)
        with gzip.GzipFile(filename='', mode='wb', fileobj=writer, compresslevel=a.level, mtime=mtime) as gz:
            with tarfile.open(fileobj=gz, mode='w', format=tarfile.GNU_FORMAT) as tar:
                with cf.ThreadPoolExecutor(max_workers=8) as pool:
                    window, futures = 256, {}
                    for i in range(min(window, len(members))):
                        futures[i] = pool.submit(read, members[i])
                    for i, p in enumerate(members):
                        data = futures.pop(i).result()
                        if i + window < len(members):
                            futures[i + window] = pool.submit(read, members[i + window])
                        info = tarfile.TarInfo(str(p))
                        info.mtime, info.uid, info.gid, info.uname, info.gname = mtime, 0, 0, '', ''
                        if data is None:
                            info.type, info.linkname, info.mode = tarfile.SYMTYPE, os.readlink(root / p), 0o777
                            tar.addfile(info)
                            listing.append({'path': str(p), 'symlink': info.linkname})
                        else:
                            info.size, info.mode = len(data), 0o644
                            tar.addfile(info, fileobj=io.BytesIO(data))
                            listing.append({'path': str(p), 'bytes': len(data), 'sha256': sha_bytes(data)})
                        if i and i % 5000 == 0:
                            print(json.dumps({'event': 'archive_progress', 'members': i, 'of': len(members),
                                              'seconds': round(time.monotonic() - started, 1)}), flush=True)
        writer.flush()
        os.fsync(raw.fileno())
    digest, size = writer.digest.hexdigest(), writer.size
    if sha_file(partial) != digest:
        raise SystemExit('read-back hash of %s differs from the written stream' % partial)
    os.replace(partial, path)
    atomic_write(path.with_name(path.name + '.sha256'), '%s  %s\n' % (digest, path.name))
    atomic_write(out_dir / 'members.json', dumps({'archive': path.name, 'sha256': digest, 'members': listing}))
    # pinned staging plan for stage_robocasa.py: 32 unchanged video tars + this archive, all into one --dest
    packs = json.loads((VIDEO_TARS / 'packs.json').read_text())
    by_task = {t: manifest['per_task'][t]['dataset'] for t in manifest['tasks']}
    archives, expect_videos = [], {}
    for t in manifest['tasks']:
        rec = packs['tasks'][t]
        mem = json.loads((VIDEO_TARS / ('%s.members.json' % t)).read_text())
        prefix = by_task[t] + '/videos/'
        if not all(m['path'].startswith(prefix) for m in mem['members']):
            raise SystemExit('video tar %s has members outside %s' % (t, prefix))
        archives.append({'name': rec['tar'], 'kind': 'videos', 'task': t, 'source': str(VIDEO_TARS / rec['tar']),
                         'bytes': rec['bytes'], 'sha256': rec['sha256'], 'compression': None})
        expect_videos[t] = {'dir': prefix.rstrip('/'), 'files': len(mem['members']),
                            'bytes': sum(m['bytes'] for m in mem['members'])}
    archives.append({'name': path.name, 'kind': 'meta+parquet', 'source': str(path), 'bytes': size, 'sha256': digest,
                     'compression': 'gzip'})
    files = [m for m in listing if 'bytes' in m]
    expect_parquet = {}
    for t in manifest['tasks']:
        pre = by_task[t] + '/data/'
        mine = [m for m in files if m['path'].startswith(pre)]
        expect_parquet[t] = {'dir': pre.rstrip('/'), 'files': len(mine), 'bytes': sum(m['bytes'] for m in mine)}
    store = [m for m in files if m['path'].startswith(MERGED + '/store/data/')]
    expect_merged = {'data_dir': MERGED + '/store/data', 'parquet_files': len(store),
                     'parquet_bytes': sum(m['bytes'] for m in store), 'videos_dir': MERGED + '/store/videos',
                     'video_symlinks': sum(1 for m in listing if m['path'].startswith(MERGED + '/store/videos/'))}
    per_task_sets = {v: json.loads((root / PER_TASK / v / 'datasets.json').read_text()) for v in VIEWS}
    merged_sets = {v: json.loads((root / MERGED / v / 'dataset.json').read_text()) for v in VIEWS}
    local_bytes = sum(v['bytes'] for v in expect_videos.values()) + sum(m['bytes'] for m in files)
    stage = {'version': VERSION, 'name': NAME, 'created': utc_now(), 'archives': archives,
             'expect': {'videos': expect_videos, 'parquet': expect_parquet, 'merged': expect_merged,
                        'per_task_views': {v: {'datasets': s['datasets'], 'episodes': s['episodes'], 'frames': s['frames']}
                                           for v, s in per_task_sets.items()},
                        'merged_views': {v: {'dataset': s['dataset'], 'episodes': s['episodes'], 'frames': s['frames']}
                                         for v, s in merged_sets.items()},
                        'archive_members': len(listing)},
             'local_bytes_extracted': local_bytes, 'archive_bytes': sum(x['bytes'] for x in archives)}
    atomic_write(out_dir / 'stage.json', dumps(stage, 1))
    fragment = {'note': 'merge into a run stage manifest (scripts/w1 stage.py format) and its run.json unpack list; '
                        'every archive unpacks into the same dest, which is then the dataset root; afterwards run '
                        'stage_robocasa.py --dest <dest> --check-only',
                'files': [{'source': x['source'], 'destination': 'groot-archives/' + x['name'], 'bytes': x['bytes'],
                           'sha256': x['sha256']} for x in archives],
                'unpack': [{'archive': 'groot-archives/' + x['name'], 'dest': 'groot-robocasa', 'delete_after': True}
                           for x in archives]}
    atomic_write(out_dir / 'stage-manifest-fragment.json', dumps(fragment, 1))
    manifest['archive'] = {'path': str(path), 'bytes': size, 'sha256': digest, 'members': len(listing),
                           'stage_json': str(out_dir / 'stage.json'), 'local_bytes_extracted': local_bytes}
    atomic_write(a.out / 'manifest.json', dumps(manifest, 1))
    print(json.dumps({'event': 'archived', 'path': str(path), 'bytes': size, 'sha256': digest, 'members': len(listing),
                      'seconds': round(time.monotonic() - started, 1), 'local_bytes_extracted': local_bytes}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=pathlib.Path, default=OUT)
    sub = p.add_subparsers(dest='cmd', required=True)
    q = sub.add_parser('build')
    q.add_argument('--tasks', nargs='*')
    q.add_argument('--workers', type=int, default=5)
    q.add_argument('--force', action='store_true', help='rebuild tasks that already have build/<Task>.json')
    q.add_argument('--no-videos', action='store_true', help='tests only: skip the video hardlinks')
    q = sub.add_parser('merge')
    q.add_argument('--workers', type=int, default=5)
    sub.add_parser('finalize')
    q = sub.add_parser('archive')
    q.add_argument('--level', type=int, default=6)
    a = p.parse_args()
    if not str(a.out.resolve()).startswith(str(OUT)) and not str(a.out).startswith('/tmp/'):
        raise SystemExit('refusing to write outside %s or /tmp' % OUT)
    return {'build': cmd_build, 'merge': cmd_merge, 'finalize': cmd_finalize, 'archive': cmd_archive}[a.cmd](a) or 0


if __name__ == '__main__':
    sys.exit(main())
