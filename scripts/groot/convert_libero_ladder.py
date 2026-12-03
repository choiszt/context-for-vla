#!/usr/bin/env python3
"""Convert the LIBERO text-ladder release into a GR00T LeRobot dataset (LeRobot v2.0 + meta/modality.json).

Source (read-only): datasets/ladder-20260926-v3 (episodes.json, state.npy, actions.npy, prompts-<L>.{json,npy})
plus the corpus HDF5 named in its manifest (image[t, view], view 0 agentview, view 1 wrist, 256x256,
already rotated 180 degrees at generation exactly like the openpi/ladder LIBERO runner and GR00T's libero_env).

Layout written under --out (default /tmp build dir; publish by tar, see CONVERSION.md):
  meta/{info.json, episodes.jsonl, tasks.jsonl, modality.json, stats.json, relative_stats.json, splits.json,
        conversion.json}
  data/chunk-XXX/episode_XXXXXX.parquet
  videos/chunk-XXX/observation.images.{image,wrist_image}/episode_XXXXXX.mp4   (h264 yuv420p 256x256 20 fps)
  views/<COND>-<SUBSET>/meta/...  + relative symlinks data -> ../../data, videos -> ../../videos
  checksums.sha256

Episode order: train subsets as nested prefixes (d010, d025-d010, d050-d025, d100-d050) then validation;
release order inside each block. So d010 = episodes [0,143), d025 = [0,360), d050 = [0,721),
d100 = [0,1442), validation = [1442,1642).

State/action keys follow GR00T's LIBERO_PANDA embodiment (examples/LIBERO/modality.json): state
x,y,z,roll,pitch,yaw (= eef pos + quat2axisangle) and gripper (2 finger qpos); action 6-dof delta eef +
gripper, kept exactly as actions.npy (native LIBERO convention, gripper -1 open / +1 close).

Language: one int column per condition, annotation.human.cond_<L>, indexing meta/tasks.jsonl.
annotation.human.action.task_description (GR00T LIBERO_PANDA language key) and task_index hold the native
instruction (L3). A view's modality.json maps human.action.task_description -> annotation.human.cond_<COND>,
so fine-tuning picks the condition and the episode subset by --dataset-path alone.

Stages: meta parquet videos stats views checksums (or 'all'). Every stage is idempotent; videos resume.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
RELEASE = ROOT / 'datasets/ladder-20260926-v3'
NAME = 'groot-libero-ladder-20261003'
LEVELS = ('L0', 'L3', 'L5', 'L5N')
DEFAULT_LEVEL = 'L3'
SUBSETS = ('d010', 'd025', 'd050', 'd100')  # nested, smallest first
FPS = 20
CHUNK = 1000
CAMERAS = (('image', 0), ('wrist_image', 1))  # (GR00T LIBERO_PANDA video key, corpus view index)
VIDEO = {'codec': 'libx264', 'pix_fmt': 'yuv420p', 'crf': 15, 'preset': 'medium', 'bf': 0, 'g': 20, 'threads': 2}
LANG_KEY = 'annotation.human.action.task_description'  # LIBERO_PANDA language modality key
STATE_NAMES = ['x', 'y', 'z', 'axis_angle1', 'axis_angle2', 'axis_angle3', 'gripper_left_finger', 'gripper_right_finger']
ACTION_NAMES = ['x', 'y', 'z', 'axis_angle1', 'axis_angle2', 'axis_angle3', 'gripper']


def sha_file(path):
    d = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(16 << 20), b''):
            d.update(block)
    return d.hexdigest()


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text)
    os.replace(tmp, path)


def write_json(path, obj, indent=2):
    atomic_text(path, json.dumps(obj, indent=indent) + '\n')


def write_jsonl(path, rows):
    atomic_text(path, ''.join(json.dumps(r) + '\n' for r in rows))


def chunk_of(i):
    return i // CHUNK


def parquet_rel(i):
    return 'data/chunk-%03d/episode_%06d.parquet' % (chunk_of(i), i)


def video_rel(i, cam):
    return 'videos/chunk-%03d/observation.images.%s/episode_%06d.mp4' % (chunk_of(i), cam, i)


# ----------------------------------------------------------------------------------------------- source

class Source:
    """Release tables plus the derived episode order and task table; nothing here touches the HDF5."""

    def __init__(self, release, levels):
        self.release = release
        self.levels = tuple(levels)
        self.manifest = json.loads((release / 'manifest.json').read_text())
        self.corpus = Path(self.manifest['corpus'])
        self.release_eps = json.loads((release / 'episodes.json').read_text())
        self.files = {r['path']: r for r in json.loads((release / 'files.json').read_text())}
        self.state = np.load(release / 'state.npy', mmap_mode='r')
        self.actions = np.load(release / 'actions.npy', mmap_mode='r')
        self.prompt_strings = {L: json.loads((release / ('prompts-%s.json' % L)).read_text()) for L in self.levels}
        self.prompt_index = {L: np.load(release / ('prompts-%s.npy' % L)) for L in self.levels}
        self._check_release()
        self._order()
        self._tasks()

    def _check_release(self):
        m, eps = self.manifest, self.release_eps
        if DEFAULT_LEVEL not in self.levels:
            raise ValueError('The default level %s must be converted' % DEFAULT_LEVEL)
        for L in self.levels:
            if L not in m['levels']:
                raise ValueError('Level not in release: ' + L)
        total = m['frames']
        if self.state.shape != (total, 8) or self.actions.shape != (total, 7):
            raise ValueError('state/actions shape mismatch: %s %s' % (self.state.shape, self.actions.shape))
        if self.state.dtype != np.float32 or self.actions.dtype != np.float32:
            raise ValueError('state/actions must be float32')
        offset = 0
        for e in eps:
            if e['start'] != offset or e['end'] - e['start'] != e['frames']:
                raise ValueError('Release episodes are not contiguous at %d' % e['episode_index'])
            offset = e['end']
        if offset != total or len(eps) != m['eligible_episodes']:
            raise ValueError('Release frame/episode totals differ from manifest')
        for L in self.levels:
            idx = self.prompt_index[L]
            if idx.shape != (total,) or idx.min() < 0 or idx.max() >= len(self.prompt_strings[L]):
                raise ValueError('Bad prompt index table for ' + L)
        for name in SUBSETS:
            sel = [e for e in eps if e['role'] == 'train' and name in e['subsets']]
            want = m['subset_counts'][name]
            if len(sel) != want['episodes'] or sum(e['frames'] for e in sel) != want['frames']:
                raise ValueError('Subset %s differs from manifest' % name)
        val = [e for e in eps if e['role'] == 'validation']
        if len(val) != m['validation']['episodes'] or sum(e['frames'] for e in val) != m['validation']['frames']:
            raise ValueError('Validation differs from manifest')
        if any(e['subsets'] for e in val):
            raise ValueError('Validation episode tagged with a training subset')
        for small, big in zip(SUBSETS, SUBSETS[1:]):
            if any(small in e['subsets'] and big not in e['subsets'] for e in eps):
                raise ValueError('Subsets are not nested: %s not within %s' % (small, big))
        if self.prompt_strings.get('L0') is not None and self.prompt_strings['L0'] != ['']:
            raise ValueError('L0 must be exactly one empty string')

    def _order(self):
        def block(e):
            if e['role'] == 'validation':
                return len(SUBSETS)
            for b, name in enumerate(SUBSETS):
                if name in e['subsets']:
                    return b
            raise ValueError('Train episode without subset: %d' % e['episode_index'])
        positions = sorted(range(len(self.release_eps)), key=lambda p: (block(self.release_eps[p]), p))
        self.episodes = []  # GR00T episode_index -> record
        offset = 0
        for i, p in enumerate(positions):
            e = self.release_eps[p]
            self.episodes.append({
                'episode_index': i, 'release_position': p, 'release_episode_index': e['episode_index'],
                'release_rows': [e['start'], e['end']], 'index_range': [offset, offset + e['frames']],
                'length': e['frames'], 'role': e['role'], 'subsets': sorted(e['subsets'], key=SUBSETS.index),
                'task_id': e['task_id'], 'instruction': e['instruction'], 'suite': e['suite'], 'h5': e['h5']})
            offset += e['frames']
        self.total_frames = offset
        self.ranges = {}
        for name in SUBSETS:
            ids = [r['episode_index'] for r in self.episodes if r['role'] == 'train' and name in r['subsets']]
            if ids != list(range(len(ids))):
                raise ValueError('Subset %s is not a prefix after reordering' % name)
            self.ranges[name] = [0, len(ids)]
        val = [r['episode_index'] for r in self.episodes if r['role'] == 'validation']
        if val != list(range(val[0], len(self.episodes))):
            raise ValueError('Validation is not a suffix after reordering')
        self.ranges['validation'] = [val[0], len(self.episodes)]

    def _tasks(self):
        by_id = sorted({(e['task_id'], e['instruction']) for e in self.release_eps})
        if [t for t, _ in by_id] != list(range(len(by_id))) or len({s for _, s in by_id}) != len(by_id):
            raise ValueError('task_id is not a bijection onto instructions')
        table = {}
        for _, s in by_id:  # native instructions first: task_index == release task_id
            table.setdefault(s, len(table))
        for L in self.levels:
            for s in self.prompt_strings[L]:
                table.setdefault(s, len(table))
        self.tasks = list(table)
        self.remap = {L: np.asarray([table[s] for s in self.prompt_strings[L]], dtype=np.int64) for L in self.levels}
        self.n_native = len(by_id)

    def frame_text_index(self, L, rows):
        """Global tasks.jsonl index per frame for level L over release rows [a, b)."""
        a, b = rows
        return self.remap[L][self.prompt_index[L][a:b]]


# ----------------------------------------------------------------------------------------------- meta

def feature_video():
    return {'dtype': 'video', 'shape': [256, 256, 3], 'names': ['height', 'width', 'rgb'],
            'info': {'video.height': 256, 'video.width': 256, 'video.codec': 'h264', 'video.pix_fmt': VIDEO['pix_fmt'],
                     'video.is_depth_map': False, 'video.fps': FPS, 'video.channels': 3, 'has_audio': False}}


def info_json(src, episodes, splits):
    scalar = {'dtype': 'int64', 'shape': [1], 'names': None}
    features = {
        'observation.images.image': feature_video(),  # agentview, obs["agentview_image"][::-1, ::-1]
        'observation.images.wrist_image': feature_video(),  # wrist, obs["robot0_eye_in_hand_image"][::-1, ::-1]
        'observation.state': {'dtype': 'float32', 'shape': [8], 'names': {'motors': STATE_NAMES}},
        'action': {'dtype': 'float32', 'shape': [7], 'names': {'motors': ACTION_NAMES}},
        'timestamp': {'dtype': 'float32', 'shape': [1], 'names': None},
        'frame_index': dict(scalar), 'episode_index': dict(scalar), 'index': dict(scalar), 'task_index': dict(scalar),
        LANG_KEY: dict(scalar),
    }
    for L in src.levels:
        features['annotation.human.cond_%s' % L] = dict(scalar)
    return {
        'codebase_version': 'v2.0', 'robot_type': 'franka', 'total_episodes': len(episodes),
        'total_frames': int(sum(e['length'] for e in episodes)), 'total_tasks': len(src.tasks),
        'total_videos': len(episodes) * len(CAMERAS), 'total_chunks': chunk_of(len(src.episodes) - 1) + 1,
        'chunks_size': CHUNK, 'fps': FPS, 'splits': splits,
        'data_path': 'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet',
        'video_path': 'videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4',
        'features': features}


def modality_json(src, cond=None):
    span = lambda a, b: {'start': a, 'end': b}  # noqa: E731
    state = {k: span(i, i + 1) for i, k in enumerate(('x', 'y', 'z', 'roll', 'pitch', 'yaw'))}
    state['gripper'] = span(6, 8)
    action = {k: span(i, i + 1) for i, k in enumerate(('x', 'y', 'z', 'roll', 'pitch', 'yaw'))}
    action['gripper'] = span(6, 7)
    annotation = {'human.action.task_description': {} if cond is None
                  else {'original_key': 'annotation.human.cond_%s' % cond}}
    for L in src.levels:
        annotation['human.cond_%s' % L] = {}
    return {'state': state, 'action': action,
            'video': {cam: {'original_key': 'observation.images.%s' % cam} for cam, _ in CAMERAS},
            'annotation': annotation}


def episodes_jsonl(episodes):
    return [{'episode_index': e['episode_index'], 'tasks': [e['instruction']], 'length': e['length']} for e in episodes]


def stage_meta(src, out):
    meta = out / 'meta'
    n = len(src.episodes)
    splits = {'train': '%d:%d' % tuple(src.ranges['d100']), 'validation': '%d:%d' % tuple(src.ranges['validation'])}
    write_json(meta / 'info.json', info_json(src, src.episodes, splits), indent=4)
    write_jsonl(meta / 'episodes.jsonl', episodes_jsonl(src.episodes))
    write_jsonl(meta / 'tasks.jsonl', [{'task_index': i, 'task': s} for i, s in enumerate(src.tasks)])
    write_json(meta / 'modality.json', modality_json(src), indent=4)
    level_index = {}
    for L in src.levels:
        used = sorted({int(x) for x in src.remap[L]})
        level_index[L] = {'tasks_jsonl_indices': [used[0], used[-1]] if used else None, 'unique_strings': len(used)}
    splits_doc = {
        'source_release': src.manifest['release'], 'source_release_dir': str(src.release),
        'source_manifest_sha256': sha_file(src.release / 'manifest.json'),
        'episode_order': 'train subsets as nested prefixes (d010, d025-d010, d050-d025, d100-d050), then '
                         'validation; ladder release order (task, then split order) inside each block',
        'ranges_half_open': src.ranges,
        'train': {name: list(range(*src.ranges[name])) for name in SUBSETS},
        'validation': list(range(*src.ranges['validation'])),
        'counts': {name: {'episodes': src.ranges[name][1] - src.ranges[name][0],
                          'frames': int(sum(e['length'] for e in src.episodes[slice(*src.ranges[name])]))}
                   for name in list(SUBSETS) + ['validation']},
        'levels': {L: {'column': 'annotation.human.cond_%s' % L, **level_index[L]} for L in src.levels},
        'default_language': {'column': LANG_KEY, 'equals': 'annotation.human.cond_%s and task_index' % DEFAULT_LEVEL},
        'mapping_note': 'release_episode_index is the ladder release / corpus episode id (episodes.json '
                        'episode_index, corpus episodes/episode_XXXXXX.h5); release row of frame t = release_rows[0] + t',
        'episodes': [{k: e[k] for k in ('episode_index', 'release_episode_index', 'release_position', 'release_rows',
                                        'index_range', 'length', 'role', 'subsets', 'task_id', 'suite', 'instruction')}
                     for e in src.episodes]}
    write_json(meta / 'splits.json', splits_doc, indent=1)
    print(json.dumps({'stage': 'meta', 'episodes': n, 'frames': src.total_frames, 'tasks': len(src.tasks),
                      'ranges': src.ranges}), flush=True)


# ----------------------------------------------------------------------------------------------- parquet

def episode_table(src, e):
    import pyarrow as pa
    a, b = e['release_rows']
    T = b - a
    state = np.ascontiguousarray(src.state[a:b], dtype=np.float32)
    action = np.ascontiguousarray(src.actions[a:b], dtype=np.float32)

    def lists(x):
        offsets = pa.array(np.arange(0, x.size + 1, x.shape[1], dtype=np.int32))
        return pa.ListArray.from_arrays(offsets, pa.array(x.reshape(-1), type=pa.float32()))

    frame = np.arange(T, dtype=np.int64)
    native = src.frame_text_index(DEFAULT_LEVEL, (a, b))
    if not (native == e['task_id']).all():
        raise ValueError('Native instruction index differs from task_id in episode %d' % e['episode_index'])
    cols = {
        'observation.state': lists(state), 'action': lists(action),
        'timestamp': pa.array((frame / FPS).astype(np.float32), type=pa.float32()),
        'frame_index': pa.array(frame), 'episode_index': pa.array(np.full(T, e['episode_index'], dtype=np.int64)),
        'index': pa.array(e['index_range'][0] + frame), 'task_index': pa.array(native),
        LANG_KEY: pa.array(native)}
    for L in src.levels:
        cols['annotation.human.cond_%s' % L] = pa.array(src.frame_text_index(L, (a, b)))
    return pa.table(cols)


def stage_parquet(src, out):
    import pyarrow.parquet as pq
    started = time.monotonic()
    for e in src.episodes:
        path = out / parquet_rel(e['episode_index'])
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + '.tmp')
        pq.write_table(episode_table(src, e), tmp, compression='snappy')
        os.replace(tmp, path)
    print(json.dumps({'stage': 'parquet', 'files': len(src.episodes), 'elapsed_s': round(time.monotonic() - started, 1)}),
          flush=True)


# ----------------------------------------------------------------------------------------------- videos

def _encode(frames, path):
    from fractions import Fraction
    import av
    tmp = path.with_name(path.name + '.partial.mp4')
    c = av.open(str(tmp), 'w', options={'movflags': '+faststart'})
    s = c.add_stream(VIDEO['codec'], rate=FPS)
    s.width, s.height, s.pix_fmt = frames.shape[2], frames.shape[1], VIDEO['pix_fmt']
    s.time_base = Fraction(1, FPS)
    s.options = {k: str(VIDEO[k]) for k in ('crf', 'preset', 'bf', 'g', 'threads')}
    for i, fr in enumerate(frames):
        vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(fr), format='rgb24')
        vf.pts = i
        for p in s.encode(vf):
            c.mux(p)
    for p in s.encode():
        c.mux(p)
    c.close()
    return tmp


def _decode_compare(path, frames):
    import av
    c = av.open(str(path))
    vs = c.streams.video[0]
    n, sq, ab, mx, worst, bad = 0, 0.0, 0.0, 0, float('inf'), 0
    pts = []
    for f in c.decode(vs):
        x = f.to_ndarray(format='rgb24')
        if n >= len(frames) or x.shape != frames[n].shape:
            n += 1
            bad += 1
            continue
        d = x.astype(np.int16) - frames[n].astype(np.int16)
        mse_f = float(np.mean(d.astype(np.float64) ** 2))
        sq += mse_f
        ab += float(np.mean(np.abs(d)))
        mx = max(mx, int(np.abs(d).max()))
        worst = min(worst, 10 * np.log10(255 ** 2 / mse_f) if mse_f > 0 else 99.0)
        pts.append(float(f.time) if f.time is not None else None)
        n += 1
    meta_frames = vs.frames
    c.close()
    mse = sq / max(n, 1)
    times_ok = len(pts) == len(frames) and all(p is not None and abs(p - i / FPS) < 1e-6 for i, p in enumerate(pts))
    return {'decoded_frames': n, 'container_frames': int(meta_frames), 'timestamps_ok': times_ok, 'bad_frames': bad,
            'mse': mse, 'psnr': 10 * np.log10(255 ** 2 / mse) if mse > 0 else 99.0, 'mae': ab / max(n, 1),
            'max_abs_err': mx, 'worst_frame_psnr': worst}


def encode_episode(job):
    """Worker: read one corpus HDF5 (sha256-checked), encode both cameras, decode back and compare every frame."""
    out, corpus, rec, expect_sha, rows_state, rows_action, work = job
    import h5py
    out, corpus, work = Path(out), Path(corpus), Path(work)
    i = rec['episode_index']
    receipt = work / ('episode_%06d.json' % i)
    paths = {cam: out / video_rel(i, cam) for cam, _ in CAMERAS}
    if receipt.exists():
        r = json.loads(receipt.read_text())
        if all(paths[c].is_file() and paths[c].stat().st_size == r['videos'][c]['bytes'] for c in paths):
            return r
    started = time.monotonic()
    raw = (corpus / rec['h5']).read_bytes()
    src_sha = hashlib.sha256(raw).hexdigest()
    if src_sha != expect_sha:
        raise ValueError('Corpus file sha256 differs from release files.json: %s' % rec['h5'])
    with h5py.File(io.BytesIO(raw), 'r') as f:
        if f.attrs['instruction'] != rec['instruction'] or int(f.attrs['source_episode']) != rec['release_episode_index']:
            raise ValueError('HDF5 attributes disagree: %s' % rec['h5'])
        images = f['image'][()]
        same_state = np.array_equal(f['state'][()], rows_state)
        same_action = np.array_equal(f['actions'][()], rows_action)
    del raw
    if images.shape != (rec['length'], 2, 256, 256, 3) or images.dtype != np.uint8:
        raise ValueError('Unexpected image array %s in %s' % (images.shape, rec['h5']))
    if not (same_state and same_action):
        raise ValueError('HDF5 state/actions differ from release arrays: %s' % rec['h5'])
    result = {'episode_index': i, 'release_episode_index': rec['release_episode_index'], 'length': rec['length'],
              'source_sha256': src_sha, 'videos': {}}
    for cam, view in CAMERAS:
        frames = images[:, view]
        tmp = _encode(frames, paths[cam])
        check = _decode_compare(tmp, frames)
        if (check['decoded_frames'] != rec['length'] or check['container_frames'] != rec['length']
                or not check['timestamps_ok'] or check['bad_frames']):
            raise ValueError('Decode-back mismatch for %s: %s' % (paths[cam], check))
        os.replace(tmp, paths[cam])
        check.update(bytes=paths[cam].stat().st_size, sha256=sha_file(paths[cam]))
        result['videos'][cam] = check
    result['elapsed_s'] = time.monotonic() - started
    atomic_text(receipt, json.dumps(result) + '\n')
    return result


def stage_videos(src, out, work, workers, limit=None):
    work.mkdir(parents=True, exist_ok=True)
    for e in src.episodes:
        for cam, _ in CAMERAS:
            (out / video_rel(e['episode_index'], cam)).parent.mkdir(parents=True, exist_ok=True)
    todo = sorted(src.episodes, key=lambda e: -e['length'])[:limit]
    jobs = []
    for e in todo:
        a, b = e['release_rows']
        sha = src.files[e['h5']]['sha256']
        jobs.append((str(out), str(src.corpus), e, sha, np.asarray(src.state[a:b]), np.asarray(src.actions[a:b]), str(work)))
    started = time.monotonic()
    done, frames = 0, 0
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(encode_episode, j) for j in jobs]
        for fut in as_completed(futures):
            r = fut.result()
            done += 1
            frames += r['length']
            if done % 50 == 0 or done == len(jobs):
                el = time.monotonic() - started
                print(json.dumps({'stage': 'videos', 'episodes': done, 'of': len(jobs), 'frames': frames,
                                  'elapsed_s': round(el, 1), 'frames_per_s': round(frames / max(el, 1e-9), 1)}), flush=True)


# ----------------------------------------------------------------------------------------------- stats

def gr00t_stats(src, episodes):
    """Same quantities as gr00t/data/stats.py calculate_dataset_statistics (float32 vstack, numpy reductions)."""
    order = sorted(episodes, key=lambda e: parquet_rel(e['episode_index']))
    rows = np.concatenate([np.arange(*e['release_rows']) for e in order])
    data = {'observation.state': np.asarray(src.state[rows], dtype=np.float32),
            'action': np.asarray(src.actions[rows], dtype=np.float32),
            'timestamp': np.concatenate([(np.arange(e['length']) / FPS).astype(np.float32) for e in order])[:, None]}
    out = {}
    for k in ('observation.state', 'action', 'timestamp'):
        x = data[k]
        out[k] = {'mean': np.mean(x, axis=0).tolist(), 'std': np.std(x, axis=0).tolist(), 'min': np.min(x, axis=0).tolist(),
                  'max': np.max(x, axis=0).tolist(), 'q01': np.quantile(x, 0.01, axis=0).tolist(),
                  'q99': np.quantile(x, 0.99, axis=0).tolist()}
    return out


def view_specs(src):
    specs = []
    for L in src.levels:
        for name in ('d100', 'd050', 'd025', 'd010', 'validation'):
            a, b = src.ranges[name]
            specs.append(('%s-%s' % (L, 'val' if name == 'validation' else name), L, name, a, b))
    return specs


# GR00T's Config.validate() fills default ABSOLUTE action_configs into the LIBERO_PANDA modality config, so at every
# fine-tuning start gr00t/data/stats.py:generate_rel_stats rewrites <dataset>/meta/relative_stats.json with
# json.dump({}, indent=4) == '{}'. Shipping that exact file keeps content and checksums unchanged by a training start.
RELATIVE_STATS = '{}'


def stage_stats(src, out):
    write_json(out / 'meta' / 'stats.json', gr00t_stats(src, src.episodes), indent=4)
    atomic_text(out / 'meta' / 'relative_stats.json', RELATIVE_STATS)
    print(json.dumps({'stage': 'stats', 'root_frames': src.total_frames}), flush=True)


def stage_views(src, out):
    cache = {}
    for view, L, name, a, b in view_specs(src):
        d = out / 'views' / view
        eps = src.episodes[a:b]
        split = 'validation' if name == 'validation' else 'train'
        write_json(d / 'meta' / 'info.json', info_json(src, eps, {split: '%d:%d' % (a, b)}), indent=4)
        write_jsonl(d / 'meta' / 'episodes.jsonl', episodes_jsonl(eps))
        write_jsonl(d / 'meta' / 'tasks.jsonl', [{'task_index': i, 'task': s} for i, s in enumerate(src.tasks)])
        write_json(d / 'meta' / 'modality.json', modality_json(src, cond=L), indent=4)
        if (a, b) not in cache:
            cache[(a, b)] = gr00t_stats(src, eps)
        write_json(d / 'meta' / 'stats.json', cache[(a, b)], indent=4)
        atomic_text(d / 'meta' / 'relative_stats.json', RELATIVE_STATS)
        write_json(d / 'meta' / 'view.json', {
            'view': view, 'condition': L, 'language_column': 'annotation.human.cond_%s' % L,
            'gr00t_language_key': LANG_KEY, 'episodes': name, 'episode_range_half_open': [a, b],
            'frames': int(sum(e['length'] for e in eps)), 'parent': '../..',
            'stats': 'meta/stats.json computed over this view\'s frames (gr00t/data/stats.py quantities)'})
        for link in ('data', 'videos'):
            p = d / link
            if p.is_symlink() or p.exists():
                if os.readlink(p) != '../../' + link:
                    raise ValueError('Unexpected existing path ' + str(p))
            else:
                os.symlink('../../' + link, p)
    print(json.dumps({'stage': 'views', 'views': len(view_specs(src))}), flush=True)


# ----------------------------------------------------------------------------------------------- provenance

def stage_conversion(src, out, work):
    receipts = [json.loads((work / ('episode_%06d.json' % e['episode_index'])).read_text()) for e in src.episodes]
    summary = {}
    for cam, _ in CAMERAS:
        v = [r['videos'][cam] for r in receipts]
        frames = np.asarray([r['length'] for r in receipts], dtype=np.float64)
        mse = np.asarray([x['mse'] for x in v])
        summary[cam] = {'videos': len(v), 'frames': int(frames.sum()), 'bytes': int(sum(x['bytes'] for x in v)),
                        'psnr_all_frames_db': float(10 * np.log10(255 ** 2 / (np.sum(mse * frames) / frames.sum()))),
                        'mae_all_frames': float(np.sum(np.asarray([x['mae'] for x in v]) * frames) / frames.sum()),
                        'min_video_psnr_db': float(min(x['psnr'] for x in v)),
                        'min_frame_psnr_db': float(min(x['worst_frame_psnr'] for x in v)),
                        'max_abs_err': int(max(x['max_abs_err'] for x in v))}
    here = Path(__file__).resolve()
    doc = {
        'dataset': NAME, 'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        'host': socket.gethostname(), 'converter': str(here), 'converter_sha256': sha_file(here),
        'source': {'release_dir': str(src.release), 'release': src.manifest['release'],
                   'text_version': src.manifest['text_version'],
                   'sha256': {n: sha_file(src.release / n) for n in
                              ['manifest.json', 'episodes.json', 'files.json', 'state.npy', 'actions.npy'] +
                              ['prompts-%s.%s' % (L, x) for L in src.levels for x in ('json', 'npy')]},
                   'corpus': str(src.corpus), 'corpus_identity_sha256': src.manifest['corpus_identity_sha256'],
                   'corpus_files_sha256_verified': len(receipts)},
        'levels': list(src.levels), 'default_level': DEFAULT_LEVEL, 'video_encoding': VIDEO, 'fps': FPS,
        'video_decode_back_check': summary,
        'python': sys.version.split()[0], 'numpy': np.__version__}
    import av
    import pyarrow
    doc.update(pyav=av.__version__, pyarrow=pyarrow.__version__)
    write_json(out / 'meta' / 'conversion.json', doc)
    print(json.dumps({'stage': 'conversion', 'video_check': summary}), flush=True)


def stage_checksums(out):
    lines = []
    paths = []
    for dirpath, dirnames, filenames in os.walk(out, followlinks=False):
        for name in filenames:
            p = Path(dirpath) / name
            if p.is_symlink() or name == 'checksums.sha256' or name.endswith(('.tmp', '.partial.mp4')):
                continue
            paths.append(p)
    for p in sorted(paths):
        lines.append('%s  %s\n' % (sha_file(p), p.relative_to(out).as_posix()))
    atomic_text(out / 'checksums.sha256', ''.join(lines))
    print(json.dumps({'stage': 'checksums', 'files': len(lines)}), flush=True)


def main():
    global NAME  # --name (2026-10-14) replaces the default dataset name for this process
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stages', nargs='+', choices=['meta', 'parquet', 'videos', 'stats', 'views', 'conversion',
                                                 'checksums', 'all'])
    p.add_argument('--release', type=Path, default=RELEASE)
    p.add_argument('--name', default=NAME, help='dataset name (2026-10-14: groot-libero-ladder-20261014 adds UPM/UN from v4)')
    p.add_argument('--out', type=Path, help='build dir (default /tmp/groot-ladder-conv/build/<name>)')
    p.add_argument('--work', type=Path, default=Path('/tmp/groot-ladder-conv/work/videos'))
    p.add_argument('--levels', nargs='+', default=list(LEVELS))
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--limit', type=int, help='videos: only the N longest episodes (probe)')
    a = p.parse_args()
    NAME = a.name  # module global, see the top of main()
    if a.out is None:
        a.out = Path('/tmp/groot-ladder-conv/build') / NAME
    if a.workers > 6:
        raise ValueError('Dev-host policy: at most 6 worker processes')
    if str(a.out.resolve()).startswith(str(a.release.resolve())):
        raise ValueError('Refusing to write inside the source release')
    stages = ['meta', 'parquet', 'videos', 'stats', 'views', 'conversion', 'checksums'] if 'all' in a.stages else a.stages
    src = Source(a.release, a.levels)
    a.out.mkdir(parents=True, exist_ok=True)
    for stage in stages:
        if stage == 'meta':
            stage_meta(src, a.out)
        elif stage == 'parquet':
            stage_parquet(src, a.out)
        elif stage == 'videos':
            stage_videos(src, a.out, a.work, a.workers, a.limit)
        elif stage == 'stats':
            stage_stats(src, a.out)
        elif stage == 'views':
            stage_views(src, a.out)
        elif stage == 'conversion':
            stage_conversion(src, a.out, a.work)
        elif stage == 'checksums':
            stage_checksums(a.out)


if __name__ == '__main__':
    main()
