#!/usr/bin/env python3
"""Per-subset action statistics for OpenVLA-OFT runs (Context-for-VLA 2026-10-06): per-dim min/max/mean/std/q01/q99 of
the H=10 training windows (pi0.5 window rule, RoboMME arm minus the current joints), all chunk positions pooled, over the
training rows of the subset only (cvla_oft_data.window_stats). Writes <out>/<env>-<subset>-h10.json with the sha256 of the
release arrays it read and the normalization this environment uses (LIBERO/RoboMME BOUNDS_Q99, RoboCasa BOUNDS).
CPU, numpy only.  python3 make_oft_stats.py --env robomme --subset d100 [--out DIR]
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
import cvla_oft_data as cd  # noqa: E402

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
RELEASES = {'libero': ROOT / 'datasets/ladder-20260926-v3', 'robomme': ROOT / 'datasets/w1-robomme-20260929',
            'robocasa': ROOT / 'datasets/w1-robocasa-20260929'}
OUT = ROOT / 'datasets/oft-stats-20261006'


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
    stats = cd.window_stats(actions, state, chosen, cd.HORIZON, spec['delta'])
    low, high = cd.bounds(stats, spec['norm'])
    stats.update(env=a.env, subset=a.subset, episodes=len(chosen), release=str(release), normalization=spec['norm'],
                 normalization_rule='clip(2 (x - low) / (high - low + 1e-8) - 1, -1, 1); dims with min == max -> 0 '
                                    '(upstream normalize_action_and_proprio); low/high = %s'
                                    % ('q01/q99' if spec['norm'] == 'bounds_q99' else 'min/max'),
                 dead_dims=[i for i in range(len(low)) if stats['min'][i] == stats['max'][i]],
                 release_sha256={n: sha(release / n) for n in ('actions.npy', 'state.npy', 'episodes.json')},
                 window_rule='actions[min(t+k, end-1)], k < 10 (pi0.5 / LIBERO ladder rule)', version=cd.VERSION,
                 seconds=round(time.time() - t, 1))
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / ('%s-%s-h%d.json' % (a.env, a.subset, cd.HORIZON))
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(stats, indent=1) + '\n')
    os.replace(tmp, path)
    print(json.dumps({'written': str(path), 'rows': stats['rows'], 'episodes': len(chosen), 'seconds': stats['seconds'],
                      'norm': spec['norm'], 'low': [round(x, 4) for x in low], 'high': [round(x, 4) for x in high],
                      'frac_outside_q01_q99': [round(x, 4) for x in stats['frac_outside_q01_q99']],
                      'dead_dims': stats['dead_dims'], 'quantiles': stats['quantiles']}))


if __name__ == '__main__':
    main()
