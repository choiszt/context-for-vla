#!/usr/bin/env python3
"""Measured unit factors for NEO's `unify` step (2026-11-07, Context-for-VLA; read-only).

  measure_unit_factors.py RELEASE [--group suite|task_no] [--subset d100]

NEO multiplies stored actions by per-directory unit factors before training (VLAKit/neo_vla/data/actions.py unify):
dpos [cm/step] = a[0:3] * translation_cm_per_unit, drot [rad/step] = a[3:6] * rotation_rad_per_unit. stage_libero's
eval.json lists one pair per LIBERO suite. This fits the same quantities on a ladder-layout release (LIBERO,
LIBERO-Mem): least squares through the origin of the end-effector's motion t -> t+1 on the stored action, over the
training rows of each group whose next row is in the same episode:
  translation: d = 100 * (state[t+1, 0:3] - state[t, 0:3])            (state[0:3] = robot0_eef_pos, metres)
  rotation:    the rotation vector of R(t+1) R(t)^T (spatial; R from the axis-angle state[3:6], Rodrigues)
slope = sum(d . a) / sum(a . a), pooled over the three axes, and per axis."""
import json
import sys
from pathlib import Path

import numpy as np


def rodrigues(v):
    th = np.linalg.norm(v, axis=-1, keepdims=True)
    k = np.where(th > 1e-12, v / np.maximum(th, 1e-12), 0.0)
    K = np.zeros(v.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K[..., 1, 0], K[..., 2, 0], K[..., 2, 1] = k[..., 2], -k[..., 1], k[..., 0]
    s, c = np.sin(th)[..., None], np.cos(th)[..., None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def rotvec(R):
    cos = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    th = np.arccos(cos)
    w = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.sin(th)[..., None]
    return np.where(s > 1e-9, w * (th[..., None] / (2 * np.maximum(s, 1e-9))), w / 2)


def fit(d, a):
    pooled = float((d * a).sum() / (a * a).sum())
    axes = [float((d[:, i] * a[:, i]).sum() / (a[:, i] * a[:, i]).sum()) for i in range(3)]
    resid = d - pooled * a
    r2 = 1 - float((resid ** 2).sum() / ((d - d.mean(0)) ** 2).sum())
    return {'pooled': round(pooled, 4), 'axes': [round(x, 4) for x in axes], 'r2': round(r2, 3)}


def main():
    release = Path(sys.argv[1])
    group = sys.argv[sys.argv.index('--group') + 1] if '--group' in sys.argv else 'suite'
    subset = sys.argv[sys.argv.index('--subset') + 1] if '--subset' in sys.argv else 'd100'
    episodes = json.loads((release / 'episodes.json').read_text())
    state = np.load(release / 'state.npy', mmap_mode='r')
    actions = np.load(release / 'actions.npy', mmap_mode='r')
    groups = {}
    for e in episodes:
        if e['role'] != 'train' or subset not in e['subsets']:
            continue
        groups.setdefault(e[group], []).append((e['start'], e['end']))
    out = {}
    for g, spans in sorted(groups.items(), key=lambda kv: str(kv[0])):
        t = np.concatenate([np.arange(s, e - 1) for s, e in spans])
        s0, s1 = np.asarray(state[t], np.float64), np.asarray(state[t + 1], np.float64)
        a = np.asarray(actions[t], np.float64)
        dpos = 100.0 * (s1[:, 0:3] - s0[:, 0:3])
        R0, R1 = rodrigues(s0[:, 3:6]), rodrigues(s1[:, 3:6])
        drot = rotvec(R1 @ np.swapaxes(R0, -1, -2))
        out[str(g)] = {'rows': int(len(t)), 'translation_cm_per_unit': fit(dpos, a[:, 0:3]),
                       'rotation_rad_per_unit': fit(drot, a[:, 3:6])}
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
