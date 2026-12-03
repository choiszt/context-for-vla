#!/usr/bin/env python3
"""Matched RoboCasa demonstration frames for the offline open-loop comparison (2026-10-11, stage-1 closure P1-1b).

Dev host, CPU only, no model: decodes the release mp4 frames the open-loop job feeds to every checkpoint, so all models
see byte-identical inputs. Run with the policy runtime python (PyAV, PIL, numpy):
  /tmp/context-vla-runtime-20260918/policy/bin/python scripts/w1/rc_openloop_frames.py --out runs/shq-openloop/frames-v1

Frame sources (the 16 evaluated target tasks; release datasets/w1-robocasa-20260929, d025b membership from
datasets/w4r-robocasa-subsets-20261003):
  val    every validation demo of the task (5 per task; in no training subset: unseen by every model)
  d025   --demos-per-task training demos of the 25 % subset (trained on by both the 25 % and the 100 % models)
  d025b  --demos-per-task training demos of the disjoint d025b subset (trained on by the 100 % model and the d025b
         model, never by the 25 % model)
  ref    the 24 rows of logs/rc0diag-20261009/pi05-w1-I-s0-29999-k2 (CPU reference predictions of w1-robocasa-I-s0
         29999 with noise seeds default_rng([row, s]).integers(2**62), s = 0, 1): checks the GPU path end to end
Per demo one window of --window consecutive replan anchors t0, t0+5, ... (executing 5 of 10 as the closed loop), so
consecutive chunks can be compared (overlap disagreement, direction reversals) as in the closure doc's action-log
check. Rows: images exactly as the rc0diag reference (cvla_hyvla_data.SegmentDecoder frame-exact PyAV decode, then
resize_with_pad 224, PIL bilinear), state, the 10-step action window (episode end repeated), the I and I+PM prompts,
and --noise-per-frame flow-matching noise seeds (sha256 of source/episode/row/k; ref rows keep their two seeds first),
shared by all models so predictions pair frame by frame and noise by noise.
Outputs (prefix --out): .images.npy (F x 3 x 224 x 224 x 3 uint8, cameras base/wrist/right), .npz (state, gt, rows,
noise_seeds, window/anchor ids), .json (per-frame source/task/episode/prompts, sha256 of the two arrays, settings).
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import datetime
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
sys.path[:0] = [str(ROOT / 'scripts/w1'), str(ROOT / 'scripts/hyvla')]
TASKS = ['RinseSinkBasin', 'ScrubCuttingBoard', 'StirVegetables', 'WashLettuce', 'GetToastedBread', 'PanTransfer',
         'PackIdenticalLunches', 'PortionHotDogs', 'RecycleBottlesByType', 'SeparateFreezerRack', 'StoreLeftoversInBowl',
         'StackBowlsCabinet', 'SteamInMicrowave', 'HeatKebabSandwich', 'WaffleReheat', 'LoadDishwasher']
CAMS = ('agentview_left', 'eye_in_hand', 'agentview_right')   # = observation/image, wrist_image, right_image
REF = ROOT / 'logs/rc0diag-20261009/pi05-w1-I-s0-29999-k2.npz'
REPLAN = 5
HORIZON = 10


def memory_guard(limit_bytes):
    """Exit before the dev host container (32 GiB, shared) gets near its limit."""
    import os
    import threading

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


def noise_seed(source, episode_id, row, k):
    return int.from_bytes(hashlib.sha256(('rc-openloop|%s|%s|%d|%d' % (source, episode_id, row, k)).encode()).digest()[:8],
                          'little') >> 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True, help='output prefix (.images.npy, .npz, .json)')
    ap.add_argument('--release', default=str(ROOT / 'datasets/w1-robocasa-20260929'))
    ap.add_argument('--subsets-release', default=str(ROOT / 'datasets/w4r-robocasa-subsets-20261003'))
    ap.add_argument('--data-root', default=str(ROOT / 'datasets/robocasa365-target/v1.0/target/composite'))
    ap.add_argument('--sources', default='ref,val,d025,d025b')
    ap.add_argument('--tasks', default=','.join(TASKS))
    ap.add_argument('--demos-per-task', type=int, default=4, help='d025 / d025b demos per task (val: all)')
    ap.add_argument('--val-per-task', type=int, default=0, help='0 = every validation demo of the task')
    ap.add_argument('--window', type=int, default=6, help='consecutive replan anchors per demo')
    ap.add_argument('--noise-per-frame', type=int, default=8)
    ap.add_argument('--seed', type=int, default=20261011)
    ap.add_argument('--rss-limit-gb', type=float, default=30.0, help='container total_rss guard (dev host)')
    a = ap.parse_args()
    memory_guard(a.rss_limit_gb * 1e9)
    import w1_data as wd
    import cvla_hyvla_data as hd
    rel = wd.EnvRelease(a.release, 'robocasa', a.data_root)
    arrays = rel.arrays()
    by_id = {e['episode_id']: e for e in rel.episodes}
    d025b_ids = {e['episode_id'] for e in json.loads((Path(a.subsets_release) / 'episodes.json').read_text())
                 if e['role'] == 'train' and 'd025b' in e['subsets']}
    tasks = [t for t in a.tasks.split(',') if t]
    sources = [s for s in a.sources.split(',') if s]
    rng = np.random.default_rng(a.seed)
    plan = []   # (source, episode, [rows], [ref seeds or None])
    if 'ref' in sources:
        ref = np.load(REF)
        rows = list(dict.fromkeys(int(r) for r in ref['row']))
        for row in rows:
            e = rel.episodes[rel.episode_index_of_row(row)]
            seeds = [int(np.random.default_rng([row, s]).integers(1 << 62)) for s in (0, 1)]
            plan.append(('ref', e, [row], [seeds]))
    for task in tasks:
        pools = {'val': [e for e in rel.selection('validation') if e['task'] == task],
                 'd025': [e for e in rel.selection('train', 'd025') if e['task'] == task],
                 'd025b': [by_id[i] for i in sorted(d025b_ids) if by_id[i]['task'] == task]}
        for source in ('val', 'd025', 'd025b'):
            if source not in sources:
                continue
            pool = sorted(pools[source], key=lambda e: e['episode_id'])
            n = a.val_per_task if source == 'val' else a.demos_per_task
            if n and n < len(pool):
                pool = [pool[i] for i in sorted(rng.choice(len(pool), size=n, replace=False))]
            for e in pool:
                frames = int(e['frames'])
                span = REPLAN * (a.window - 1)
                lo, hi = 10, frames - span - HORIZON
                t0 = int(rng.integers(lo, hi)) if hi > lo else max(0, frames - span - 1)
                plan.append((source, e, [int(e['start']) + t0 + REPLAN * k for k in range(a.window)], None))
    n_frames = sum(len(p[2]) for p in plan)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    images = np.lib.format.open_memmap(str(out) + '.images.npy.partial', mode='w+', dtype=np.uint8,
                                       shape=(n_frames, 3, 224, 224, 3))
    state = np.zeros((n_frames, 16), np.float32)
    gt = np.zeros((n_frames, HORIZON, 12), np.float32)
    rows_arr = np.zeros(n_frames, np.int64)
    window_id = np.zeros(n_frames, np.int32)
    anchor = np.zeros(n_frames, np.int32)
    seeds = np.zeros((n_frames, a.noise_per_frame), np.int64)
    meta = []
    f = 0
    started = time.time()
    for w, (source, e, rows, ref_seeds) in enumerate(plan):
        offset = int(e.get('video_frame_offset', 0))
        videos = {wd.normalize_camera(k): v for k, v in e['videos'].items()}
        locs = [r - int(e['start']) for r in rows]
        decoded = {c: hd.SegmentDecoder.decode(rel.data_root / videos[c], [l + offset for l in locs]) for c in CAMS}
        for k, (row, loc) in enumerate(zip(rows, locs)):
            for ci, c in enumerate(CAMS):
                images[f, ci] = np.ascontiguousarray(hd.resize_with_pad(decoded[c][loc + offset]))
            state[f] = np.asarray(arrays['state'][row], np.float32)
            window = np.minimum(np.arange(row, row + HORIZON), int(e['end']) - 1)
            gt[f] = np.asarray(arrays['actions'][window], np.float32)
            rows_arr[f], window_id[f], anchor[f] = row, w, k
            s = [noise_seed(source, e['episode_id'], row, j) for j in range(a.noise_per_frame)]
            if ref_seeds:
                s[:len(ref_seeds[k])] = ref_seeds[k]
            seeds[f] = s
            meta.append({'source': source, 'task': e['task'], 'episode_id': e['episode_id'], 'row': row, 'local': loc,
                         'frames': int(e['frames']), 'window': w, 'anchor': k,
                         'prompt_I': rel.prompt('I', row), 'prompt_I+PM': rel.prompt('I+PM', row)})
            f += 1
        if w % 20 == 0:
            print(json.dumps({'window': w, 'of': len(plan), 'frames': f, 'elapsed_s': round(time.time() - started, 1)}),
                  flush=True)
    images.flush()
    del images
    Path(str(out) + '.images.npy.partial').rename(str(out) + '.images.npy')
    np.savez(str(out) + '.npz', state=state, gt=gt, row=rows_arr, window=window_id, anchor=anchor, noise_seeds=seeds)

    def sha(p):
        h = hashlib.sha256()
        with open(p, 'rb') as fh:
            for b in iter(lambda: fh.read(16 << 20), b''):
                h.update(b)
        return h.hexdigest()
    rec = {'version': 'rc-openloop-frames-v1', 'at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'settings': vars(a), 'n_frames': n_frames, 'n_windows': len(plan), 'cameras': list(CAMS),
           'replan_steps': REPLAN, 'horizon': HORIZON,
           'counts': {s: sum(1 for m in meta if m['source'] == s) for s in sources},
           'images_sha256': sha(str(out) + '.images.npy'), 'arrays_sha256': sha(str(out) + '.npz'),
           'reference': {'file': str(REF), 'note': 'ref rows: noise_seeds[:, :2] are the reference seeds s=0,1'},
           'frames': meta}
    Path(str(out) + '.json').write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps({k: rec[k] for k in ('n_frames', 'n_windows', 'counts', 'images_sha256', 'arrays_sha256')}))


if __name__ == '__main__':
    main()
