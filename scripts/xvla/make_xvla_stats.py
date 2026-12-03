#!/usr/bin/env python3
"""Per-subset action statistics for X-VLA runs (Context-for-VLA 2026-10-06; copy of scripts/hyvla/make_hyvla_stats.py,
same method): per chunk-position mean/std of the H=30-step training windows (pi0.5 window rule, RoboMME arm delta),
over the training rows of the subset only. Writes <out>/<env>-<subset>-h<H>.json with the sha256 of the release
arrays it read. CPU, numpy only.

  python3 make_xvla_stats.py --env robomme --subset d100 [--horizon 30] [--out DIR]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / 'w1'))
import cvla_xvla_data as cd  # noqa: E402

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
RELEASES = {'libero': ROOT / 'datasets/ladder-20260926-v3', 'robomme': ROOT / 'datasets/w1-robomme-20260929',
            'robocasa': ROOT / 'datasets/w1-robocasa-20260929'}
OUT = ROOT / 'datasets/xvla-stats-20261006'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(16 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env', choices=sorted(RELEASES), required=True)
    ap.add_argument('--subset', required=True)
    ap.add_argument('--horizon', type=int, default=30)
    ap.add_argument('--release', type=Path)
    ap.add_argument('--out', type=Path, default=OUT)
    a = ap.parse_args()
    release = a.release or RELEASES[a.env]
    episodes = json.loads((release / 'episodes.json').read_text())
    chosen = sorted((int(e['start']), int(e['end'])) for e in episodes if e['role'] == 'train' and a.subset in e['subsets'])
    if not chosen:
        raise SystemExit('empty selection')
    actions = np.load(release / 'actions.npy', mmap_mode='r')
    state = np.load(release / 'state.npy', mmap_mode='r')
    spec = cd.ENV_SPEC[a.env]
    if actions.shape[1] != spec['action_dim']:
        raise SystemExit('action dim %d != %d' % (actions.shape[1], spec['action_dim']))
    t = time.time()
    stats = cd.compute_stats(actions, state, chosen, a.horizon, spec['delta'])
    stats.update(env=a.env, subset=a.subset, episodes=len(chosen), release=str(release),
                 release_sha256={n: sha(release / n) for n in ('actions.npy', 'state.npy', 'episodes.json')},
                 window_rule='actions[min(t+k, end-1)], k < H (pi0.5 / LIBERO ladder rule)',
                 version=cd.VERSION, seconds=round(time.time() - t, 1))
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / ('%s-%s-h%d.json' % (a.env, a.subset, a.horizon))
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(stats, indent=1) + '\n')
    os.replace(tmp, path)
    std = np.asarray(stats['std'])
    print(json.dumps({'written': str(path), 'rows': stats['rows'], 'episodes': len(chosen), 'seconds': stats['seconds'],
                      'std_min_pos0': float(std[0].min()), 'std_max_last': float(std[-1].max())}))


if __name__ == '__main__':
    main()
