#!/usr/bin/env python3
"""RoboMME demonstration-video frames for Part 2 (Context-for-VLA, 2026-11-03; a project note
section 7). The memory of the 9 video tasks comes from the video RoboMME plays inside reset(). Neither the W1 release
nor the w8 replay kept those frames: the release stores execution frames only, and w8_replay skips the reset
rendering. This re-renders them.

For every release episode of a video task:
  - build a fresh env as the evaluation runner and w8_replay build it (BenchmarkEnvBuilder(task, dataset 'train',
    action_space 'joint_angle').make_env_for_episode(episode_index));
  - reset once with rendering on (obs_mode rgb; CPU Vulkan / lavapipe on the dev host);
  - keep every reset frame: obs['front_rgb_list'] / obs['wrist_rgb_list'] are the demonstration video and, last, the
    frame the evaluation runner hands the policy first (robomme_eval_w1.py: frames [0, n_reset - 1) are the demo).
Check: the release's frame 0 (its JPEG decoded) against each of the last 5 reset frames, and against the frame 0 of
another release episode of the same task (the control), as the mean absolute difference in grey levels. The re-render
is CPU lavapipe and the release a GPU render, so the frames are close, not equal; a demo belongs to this episode when
one of its last frames matches its own frame 0 clearly better than the other episode's.
Output (staging, never inside a release), resumable:
  <out>/<task>/epNNN.h5  front_jpeg, wrist_jpeg: (n_reset,) JPEG q95 of every reset frame, the release's encoding
                         (the last one is the runner's first policy frame); attrs task, episode_id, episode_index, role,
                         n_reset, n_demo, frame0 (JSON), seconds, host, cpu_model
  <out>/index.jsonl      one line per finished episode
Usage (dev host, RoboMME runtime python):
  source /tmp/context-vla-runtime-20260929/robomme/env.sh
  source scripts/phase0/robomme_vulkan_env.sh cpu /tmp/p2-vk
  $ROBOMME_PY scripts/part2/mme_demo_frames.py --out runs/p2-mme-demo-20261103 [--roles train,validation]
      [--episodes ID,ID] [--per-task N] [--procs 6] [--budget-s S]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import concurrent.futures as cf
import io
import json
import os
from pathlib import Path
import socket
import time
import traceback

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
RELEASE = ROOT / 'datasets/w1-robomme-20260929'
VIDEO_TASKS = ('VideoUnmask', 'VideoUnmaskSwap', 'VideoPlaceButton', 'VideoPlaceOrder', 'VideoRepick', 'MoveCube',
               'InsertPeg', 'PatternLock', 'RouteStick')
JPEG_Q = 95


def _init(render_backend, threads):
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[k] = str(threads)
    import torch
    torch.set_num_threads(threads)
    import gymnasium as gym
    orig = gym.make

    def _make(*a, **k):
        k.setdefault('render_backend', render_backend)
        k['obs_mode'] = 'rgb'
        return orig(*a, **k)
    gym.make = _make


def jpeg(arr):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format='JPEG', quality=JPEG_Q)
    return buf.getvalue()


def decode(jpeg_bytes):
    import numpy as np
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(bytes(jpeg_bytes))).convert('RGB'), dtype=np.int16)


def frame0_check(frames, own0, other0):
    """Mean absolute difference of the release frame 0 to each of the last 5 reset frames (index from the end) and of
    the best of them to another episode's frame 0."""
    import numpy as np
    tail = [(i, np.asarray(frames[i], dtype=np.int16)) for i in range(max(0, len(frames) - 5), len(frames))]
    own = {len(frames) - i: round(float(np.abs(f - own0).mean()), 3) for i, f in tail}
    best = min(own, key=own.get)
    return {'own_by_back': own, 'best_back': best, 'best': own[best],
            'other': round(float(np.abs(np.asarray(frames[len(frames) - best], dtype=np.int16) - other0).mean()), 3)}


def cpu_model():
    try:
        with open('/proc/cpuinfo') as f:
            return next((l.split(':', 1)[1].strip() for l in f if l.startswith('model name')), None)
    except OSError:
        return None


def one(job):
    import h5py
    import numpy as np
    from robomme.env_record_wrapper import BenchmarkEnvBuilder
    out = Path(job['out']) / job['task'] / ('ep%03d.h5' % job['episode_index'])
    if out.is_file():
        return {'episode_id': job['episode_id'], 'skipped': True}
    t0 = time.time()
    rec = {'episode_id': job['episode_id'], 'task': job['task'], 'episode_index': job['episode_index'],
           'role': job['role']}
    try:
        with h5py.File(job['h5'], 'r') as f:
            rel_front0 = decode(f['front_jpeg'][0])
        with h5py.File(job['other_h5'], 'r') as f:
            oth_front0 = decode(f['front_jpeg'][0])
        env = BenchmarkEnvBuilder(env_id=job['task'], dataset='train', action_space='joint_angle',
                                  max_steps=100000).make_env_for_episode(job['episode_index'])
        obs, info = env.reset()
        front, wrist = list(obs['front_rgb_list']), list(obs['wrist_rgb_list'])
        env.close()
        to_np = lambda x: np.ascontiguousarray(x.detach().cpu().numpy() if hasattr(x, 'detach') else np.asarray(x))
        front = [to_np(x).reshape(256, 256, 3).astype(np.uint8) for x in front]
        wrist = [to_np(x).reshape(256, 256, 3).astype(np.uint8) for x in wrist]
        chk = frame0_check(front, rel_front0, oth_front0)
        rec.update(n_reset=len(front), n_demo=len(front) - 1, frame0=chk, seconds=round(time.time() - t0, 1),
                   host=socket.gethostname(), cpu_model=cpu_model())
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix('.h5.partial')
        vlen = h5py.vlen_dtype(np.dtype('uint8'))
        with h5py.File(tmp, 'w') as g:
            for name, frames in (('front_jpeg', front), ('wrist_jpeg', wrist)):
                ds = g.create_dataset(name, (len(frames),), dtype=vlen)
                for i, fr in enumerate(frames):
                    ds[i] = np.frombuffer(jpeg(fr), dtype=np.uint8)
            for k, v in rec.items():
                g.attrs[k] = json.dumps(v) if isinstance(v, (dict, list)) else v
        os.replace(tmp, out)
    except Exception as e:  # noqa: BLE001 -- one bad episode never stops the rest; it is redone on the next run
        rec.update(error='%s: %s' % (type(e).__name__, e), traceback=traceback.format_exc()[-2000:],
                   seconds=round(time.time() - t0, 1))
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--roles', default='train,validation')
    ap.add_argument('--episodes', default='')
    ap.add_argument('--per-task', type=int, default=0)
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--render-backend', default='cpu')
    ap.add_argument('--budget-s', type=float, default=0)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    if str(out).startswith(str((ROOT / 'datasets').resolve())):
        raise SystemExit('staging only: refusing to write into datasets/')
    rows = json.loads((RELEASE / 'episodes.json').read_text())
    roles, want = set(a.roles.split(',')), set(x for x in a.episodes.split(',') if x)
    sel = [r for r in rows if r['task'] in VIDEO_TASKS and r['role'] in roles and (not want or r['episode_id'] in want)]
    if a.per_task:
        per, keep = {}, []
        for r in sorted(sel, key=lambda r: (r['task'], r['role'] != 'validation', r['episode_index'])):
            if per.get(r['task'], 0) < a.per_task:
                per[r['task']] = per.get(r['task'], 0) + 1
                keep.append(r)
        sel = keep
    first_other = {}
    for r in rows:                      # the control: another episode of the same task
        first_other.setdefault(r['task'], []).append(r)
    jobs = [{'out': str(out), 'task': r['task'], 'episode_index': r['episode_index'], 'episode_id': r['episode_id'],
             'role': r['role'], 'h5': str(RELEASE / r['h5']),
             'other_h5': str(RELEASE / next(o for o in first_other[r['task']] if o['episode_id'] != r['episode_id'])['h5'])}
            for r in sel]
    out.mkdir(parents=True, exist_ok=True)
    print('jobs %d, procs %d' % (len(jobs), a.procs), flush=True)
    t0, n = time.time(), 0
    with cf.ProcessPoolExecutor(a.procs, initializer=_init, initargs=(a.render_backend, a.threads)) as pool, \
            (out / 'index.jsonl').open('a') as idx:
        pending, it, stop = set(), iter(jobs), False
        while True:
            while not stop and len(pending) < 2 * a.procs:
                j = next(it, None)
                if j is None or (a.budget_s and time.time() - t0 > a.budget_s):
                    stop = True
                    break
                pending.add(pool.submit(one, j))
            if not pending:
                break
            done, pending = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for f in done:
                r = f.result()
                if r.get('skipped'):
                    continue
                idx.write(json.dumps({k: v for k, v in r.items() if k != 'traceback'}) + '\n')
                idx.flush()
                n += 1
                print(json.dumps({k: r.get(k) for k in ('episode_id', 'n_demo', 'frame0', 'seconds', 'error')}),
                      flush=True)
    print('finished %d episodes in %.0f s' % (n, time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
