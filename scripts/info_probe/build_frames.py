#!/usr/bin/env python3
"""Frames for the information probes (CPU only, no model).

One bundle per environment, shared byte for byte by every checkpoint of every family:
  test   every validation episode of the release (no model trained on any of them)
  train  a seeded sample of training episodes outside the 25 % subset (LIBERO: outside the 50 % subset), so the 25 %
         (LIBERO: 10/25/50 %) checkpoints never saw them; only the probes train on this split
Decision points on a STRIDE-row grid from frame 0 (0, 20, 40, ...), every grid point kept by default (optional cap
--test-points / --train-points, evenly spaced, with weight = eligible / kept). STRIDE = 20 is Hy's history spacing
(K = 6 frames, 20 rows apart), so every history frame a decision point needs is itself in the bundle.
RoboCasa images come from the lossless re-render (same relative video paths as the official release): the
clean-protocol runs trained on it, not on the official x264 mp4.

Outputs, prefix --out/<env>:
  .images.npy  F x C x 256 x 256 x 3 uint8, cameras in ENVS[env]['cameras'] order, as the release stores them
               (LIBERO corpus frames already flipped like evaluation; RoboMME JPEG decoded; RoboCasa lossless video)
  .npz         state (F x S), actions (F x 10 x A: the demo window from the frame, final action repeated), row,
               episode (index into the json episode list), local, split (0 train, 1 test), weight
  .json        settings, cameras, episodes (id, task, role, frames, instruction), per-frame prompts of every condition
               the release has, per-frame context record (LIBERO context_json; RoboMME progress / memory / is_completed;
               RoboCasa none: labels come from the official annotation), sha256 of the two arrays

Run with the policy runtime python (h5py, PyAV, PIL, numpy):
  /tmp/context-vla-runtime-20260918/policy/bin/python scripts/info_probe/build_frames.py --env libero --out runs/info-probe/frames-v1
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import datetime
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
sys.path[:0] = [str(ROOT / 'scripts/w1'), str(ROOT / 'scripts/hyvla')]
STRIDE = 20
HORIZON = 10
ENVS = {
    'libero': {'release': 'datasets/ladder-20260926-v2', 'cameras': ('agentview', 'wrist'),
               'conditions': ('L0', 'L1', 'L2', 'L3', 'L4', 'L5', 'L5N'), 'c0': 'L3', 'outside': 'd050'},
    'robomme': {'release': 'datasets/w1-robomme-20260929', 'cameras': ('front', 'wrist'),
                'conditions': ('I', 'I+P', 'I+M', 'I+PM', 'N'), 'c0': 'I', 'outside': 'd025'},
    'robocasa': {'release': 'datasets/w1-robocasa-20260929', 'cameras': ('agentview_left', 'eye_in_hand', 'agentview_right'),
                 'conditions': ('I', 'I+P', 'I+M', 'I+PM', 'N'), 'c0': 'I', 'outside': 'd025',
                 'data_root': 'datasets/w1-robocasa-rerender-20261011/root'},
}


def memory_guard(limit_bytes):
    """Exit before the process runs out of memory."""
    import os

    def watch():
        while True:
            try:
                for line in open('/sys/fs/cgroup/memory/memory.stat'):
                    if line.startswith('total_rss ') and int(line.split()[1]) > limit_bytes:
                        print('MEMORY_GUARD total_rss above %.1f GB: exiting' % (limit_bytes / 1e9), flush=True)
                        os._exit(3)
            except OSError:
                pass
            time.sleep(1)
    threading.Thread(target=watch, daemon=True).start()


def points(frames, cap):
    """Decision points 0, STRIDE, 2*STRIDE, ... < frames; cap 0 keeps all, else at most cap evenly spaced; weight
    eligible/kept."""
    eligible = np.arange(0, frames, STRIDE)
    if not cap or len(eligible) <= cap:
        return eligible, 1.0
    keep = eligible[np.unique(np.linspace(0, len(eligible) - 1, cap).round().astype(int))]
    return keep, len(eligible) / len(keep)


def task_of(env, e):
    return '%s/%s' % (e['suite'], e['task_id']) if env == 'libero' else e['task']


class Source:
    """Rows, arrays, prompts and images of one release, behind one interface for the three environments."""

    def __init__(self, env):
        spec = ENVS[env]
        self.env = env
        self.rel = ROOT / spec['release']
        self.manifest = json.loads((self.rel / 'manifest.json').read_text())
        self.episodes = sorted(json.loads((self.rel / 'episodes.json').read_text()), key=lambda e: e['start'])
        self.state = np.load(self.rel / 'state.npy', mmap_mode='r')
        self.actions = np.load(self.rel / 'actions.npy', mmap_mode='r')
        self.prompts = {}
        for c in spec['conditions']:
            strings, index = self.rel / ('prompts-%s.json' % c), self.rel / ('prompts-%s.npy' % c)
            if strings.is_file() and index.is_file():
                self.prompts[c] = (json.loads(strings.read_text()), np.load(index, mmap_mode='r'))
        if env == 'libero':
            self.images_root = Path(self.manifest['corpus'])
        elif env == 'robomme':
            self.images_root = self.rel
        else:
            import w1_data
            self.images_root = ROOT / spec['data_root']
            self.normalize_camera = w1_data.normalize_camera

    def window(self, e, local):
        row = int(e['start']) + int(local)
        idx = np.minimum(np.arange(row, row + HORIZON), int(e['end']) - 1)
        return row, np.asarray(self.state[row], np.float32), np.asarray(self.actions[idx], np.float32)

    def frames(self, e, locals_):
        """Images (len x C x H x W x 3) and per-frame context records for the given local frame indices."""
        locals_ = [int(x) for x in locals_]
        if self.env == 'libero':
            import h5py
            with h5py.File(self.images_root / e['h5'], 'r') as h:
                images = np.stack([h['image'][t] for t in locals_])
                ctx = [h['context_json'][t] for t in locals_]
            ctx = [json.loads(c.decode() if isinstance(c, bytes) else c) for c in ctx]
            return images, ctx
        if self.env == 'robomme':
            import h5py
            from PIL import Image
            import io
            keys = self.manifest.get('h5_image_keys') or {'front': 'front_jpeg', 'wrist': 'wrist_jpeg'}
            with h5py.File(self.images_root / e['h5'], 'r') as h:
                images = np.stack([np.stack([np.asarray(Image.open(io.BytesIO(bytes(h[keys[c]][t]))).convert('RGB'))
                                             for c in ENVS['robomme']['cameras']]) for t in locals_])
                dec = lambda v: v.decode() if isinstance(v, bytes) else str(v)
                ctx = [{'progress': dec(h['context_progress'][t]), 'memory': dec(h['context_memory'][t]),
                        'is_completed': bool(h['is_completed'][t])} for t in locals_]
            return images, ctx
        import cvla_hyvla_data as hd
        offset = int(e.get('video_frame_offset', 0))
        videos = {self.normalize_camera(k): v for k, v in e['videos'].items()}
        decoded = {c: hd.SegmentDecoder.decode(self.images_root / videos[c], [t + offset for t in locals_])
                   for c in ENVS['robocasa']['cameras']}
        images = np.stack([np.stack([decoded[c][t + offset] for c in ENVS['robocasa']['cameras']]) for t in locals_])
        return images, [None] * len(locals_)


def plan_episodes(src, env, a, rng):
    spec = ENVS[env]
    by_task = {}
    for e in src.episodes:
        by_task.setdefault(task_of(env, e), []).append(e)
    plan = []
    for task in sorted(by_task):
        eps = by_task[task]
        test = sorted((e for e in eps if e['role'] == 'validation'), key=lambda e: e['start'])
        pool = sorted((e for e in eps if e['role'] == 'train' and spec['outside'] not in e['subsets']),
                      key=lambda e: e['start'])
        if a.train_per_task < len(pool):
            pool = [pool[i] for i in sorted(rng.choice(len(pool), size=a.train_per_task, replace=False))]
        plan += [(1, e) for e in test] + [(0, e) for e in pool]
    if a.max_episodes:
        plan = plan[:a.max_episodes]
    return plan


def sharded(a, src, spec, picks, n, summary, prefix, partial):
    """--phase prepare / shard / finalize: the same bundle as --phase all, with the video decoding split over processes
    that write disjoint frame ranges of one preallocated image file."""
    if a.env != 'robocasa':
        raise SystemExit('--phase is for robocasa only (LIBERO / RoboMME read per-frame context records with images)')
    offsets = np.cumsum([0] + [len(p[2]) for p in picks])
    shape = (n, len(spec['cameras']), 256, 256, 3)
    marker = lambda i: Path('%s.shard%d-of-%d.done' % (prefix, i, a.nshards))
    if a.phase == 'prepare':
        np.lib.format.open_memmap(str(partial), mode='w+', dtype=np.uint8, shape=shape).flush()
        for i in range(a.nshards):
            marker(i).unlink(missing_ok=True)
        print(json.dumps({'prepared': str(partial), 'shape': shape}), flush=True)
        return
    if a.phase == 'shard':
        images = np.lib.format.open_memmap(str(partial), mode='r+')
        if images.shape != shape:
            raise SystemExit('image file shape %s, plan needs %s' % (images.shape, shape))
        mine = [k for k in range(len(picks)) if k % a.nshards == a.shard]
        started = time.time()
        for i, k in enumerate(mine):
            imgs, _ = src.frames(picks[k][1], picks[k][2])
            if imgs.shape[1:] != shape[1:]:
                raise SystemExit('episode %d frames %s' % (k, imgs.shape))
            images[offsets[k]:offsets[k + 1]] = imgs
            if i % 10 == 0:
                print(json.dumps({'shard': a.shard, 'done': i, 'of': len(mine),
                                  'elapsed_s': round(time.time() - started, 1)}), flush=True)
        images.flush()
        del images
        marker(a.shard).write_text(datetime.datetime.now(datetime.timezone.utc).isoformat() + '\n')
        return
    missing = [i for i in range(a.nshards) if not marker(i).is_file()]
    if missing:
        raise SystemExit('shards not done: %s' % missing)
    S, A = src.state.shape[1], src.actions.shape[1]
    state = np.zeros((n, S), np.float32)
    actions = np.zeros((n, HORIZON, A), np.float32)
    row = np.zeros(n, np.int64)
    episode = np.zeros(n, np.int32)
    local = np.zeros(n, np.int32)
    split_arr = np.zeros(n, np.int8)
    weight = np.zeros(n, np.float32)
    frames_meta, episodes_meta = [], []
    f = 0
    for k, (split, e, locs, w) in enumerate(picks):
        episodes_meta.append({'episode_id': str(e.get('episode_id', e.get('episode_index'))), 'task': task_of(a.env, e),
                              'role': e['role'], 'frames': int(e['frames']), 'instruction': e.get('instruction'),
                              'subsets': e.get('subsets', [])})
        for t in locs:
            r, st, ac = src.window(e, t)
            state[f], actions[f] = st, ac
            row[f], episode[f], local[f], split_arr[f], weight[f] = r, k, t, split, w
            frames_meta.append({'prompts': {c: p[0][int(p[1][r])] for c, p in src.prompts.items()}, 'context': None})
            f += 1
    partial.rename(str(prefix) + '.images.npy')
    np.savez(str(prefix) + '.npz', state=state, actions=actions, row=row, episode=episode, local=local,
             split=split_arr, weight=weight)
    rec = {'version': 'info-probe-frames-v1', 'at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'env': a.env, 'release': str(src.rel), 'settings': vars(a), 'stride': STRIDE, 'horizon': HORIZON,
           'cameras': list(spec['cameras']), 'c0_condition': spec['c0'], 'summary': summary,
           'images_sha256': sha(str(prefix) + '.images.npy'), 'arrays_sha256': sha(str(prefix) + '.npz'),
           'episodes': episodes_meta, 'frames': frames_meta}
    Path(str(prefix) + '.json').write_text(json.dumps(rec) + '\n')
    print(json.dumps({k: rec[k] for k in ('env', 'summary', 'images_sha256', 'arrays_sha256')}), flush=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(16 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--env', required=True, choices=sorted(ENVS))
    ap.add_argument('--out', required=True, help='output directory; files are <out>/<env>.*')
    ap.add_argument('--test-points', type=int, default=0, help='max decision points per validation episode (0: all)')
    ap.add_argument('--train-points', type=int, default=0, help='max decision points per training episode (0: all)')
    ap.add_argument('--train-per-task', type=int, default=8)
    ap.add_argument('--seed', type=int, default=20261029)
    ap.add_argument('--max-episodes', type=int, default=0, help='debug: stop after this many planned episodes')
    ap.add_argument('--dry-run', action='store_true', help='print the plan size and exit')
    ap.add_argument('--rss-limit-gb', type=float, default=24.0, help='container total_rss guard (dev host)')
    ap.add_argument('--phase', default='all', choices=('all', 'prepare', 'shard', 'finalize'),
                    help='RoboCasa only (no per-frame context records): prepare allocates the image file, shard fills '
                         'the episodes k with k %% nshards == shard (decoding in parallel processes), finalize writes '
                         'the arrays, the json and the sha256 once every shard is done')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    a = ap.parse_args()
    memory_guard(a.rss_limit_gb * 1e9)
    env, spec = a.env, ENVS[a.env]
    src = Source(env)
    plan = plan_episodes(src, env, a, np.random.default_rng(a.seed))
    picks = []
    for split, e in plan:
        locs, w = points(int(e['frames']), a.test_points if split else a.train_points)
        picks.append((split, e, locs, w))
    n = sum(len(p[2]) for p in picks)
    summary = {'env': env, 'episodes': len(plan), 'test_episodes': sum(1 for p in plan if p[0]),
               'frames': n, 'test_frames': sum(len(p[2]) for p in picks if p[0]),
               'image_gb': round(n * len(spec['cameras']) * 256 * 256 * 3 / 1e9, 2)}
    print(json.dumps(summary), flush=True)
    if a.dry_run:
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prefix = out / env
    partial = Path(str(prefix) + '.images.npy.partial')
    if a.phase != 'all':
        return sharded(a, src, spec, picks, n, summary, prefix, partial)
    images = None
    S, A = src.state.shape[1], src.actions.shape[1]
    state = np.zeros((n, S), np.float32)
    actions = np.zeros((n, HORIZON, A), np.float32)
    row = np.zeros(n, np.int64)
    episode = np.zeros(n, np.int32)
    local = np.zeros(n, np.int32)
    split_arr = np.zeros(n, np.int8)
    weight = np.zeros(n, np.float32)
    frames_meta, episodes_meta = [], []
    f, started = 0, time.time()
    for k, (split, e, locs, w) in enumerate(picks):
        imgs, ctx = src.frames(e, locs)
        if images is None:
            images = np.lib.format.open_memmap(str(partial), mode='w+', dtype=np.uint8, shape=(n,) + imgs.shape[1:])
        episodes_meta.append({'episode_id': str(e.get('episode_id', e.get('episode_index'))), 'task': task_of(env, e),
                              'role': e['role'], 'frames': int(e['frames']), 'instruction': e.get('instruction'),
                              'subsets': e.get('subsets', [])})
        for j, t in enumerate(locs):
            r, st, ac = src.window(e, t)
            images[f] = imgs[j]
            state[f], actions[f] = st, ac
            row[f], episode[f], local[f], split_arr[f], weight[f] = r, k, t, split, w
            frames_meta.append({'prompts': {c: p[0][int(p[1][r])] for c, p in src.prompts.items()}, 'context': ctx[j]})
            f += 1
        if k % 25 == 0:
            print(json.dumps({'episode': k, 'of': len(picks), 'frames': f,
                              'elapsed_s': round(time.time() - started, 1)}), flush=True)
    images.flush()
    del images
    partial.rename(str(prefix) + '.images.npy')
    np.savez(str(prefix) + '.npz', state=state, actions=actions, row=row, episode=episode, local=local,
             split=split_arr, weight=weight)
    rec = {'version': 'info-probe-frames-v1', 'at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'env': env, 'release': str(src.rel), 'settings': vars(a), 'stride': STRIDE, 'horizon': HORIZON,
           'cameras': list(spec['cameras']), 'c0_condition': spec['c0'], 'summary': summary,
           'images_sha256': sha(str(prefix) + '.images.npy'), 'arrays_sha256': sha(str(prefix) + '.npz'),
           'episodes': episodes_meta, 'frames': frames_meta}
    Path(str(prefix) + '.json').write_text(json.dumps(rec) + '\n')
    print(json.dumps({k: rec[k] for k in ('env', 'summary', 'images_sha256', 'arrays_sha256')}), flush=True)


if __name__ == '__main__':
    main()
