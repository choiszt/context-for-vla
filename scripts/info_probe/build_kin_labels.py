#!/usr/bin/env python3
"""Instruction-independent decision labels from the demo kinematics (information probes, per-content table;
CPU only, no model). The same five labels in every environment, so each content's information is
measured on targets that do not depend on how the instruction or the context is worded:

  move          end-effector displacement over the next 10 rows (the action chunk), 3 axes
  target_pos    end-effector position at the next gripper event (open <-> close; after the last one: the final row),
                3 axes: where the robot goes next
  target_delta  target_pos minus the current position, 3 axes
  events_done   gripper events so far in the episode (progress)
  events_left   gripper events still to come (how much is left; 0 = only the final approach or stop remains)

The two default action labels of the probes are move (displacement over the next 10 steps) and target_delta
(displacement to the next grasp or place, i.e. the next gripper open / close event); the other three are diagnostics.

End-effector position: LIBERO state[:3] (eef pos), RoboCasa state[:3] (eef pos relative to the base), RoboMME the
Panda forward kinematics of state[:7] (the release stores joints only), in the robot base frame. Gripper events: sign
changes of the gripper command that then hold for at least 3 rows. Rows at full resolution from the base release, not
the 20-row decision grid. The probe bins the continuous labels (quantiles over all frames of the bundle).

Outputs <frames>/<env>.kin.npz (F x 3 float32 per vector label, int32 counts, steps_to_event) and .kin.json (summary;
RoboMME: the forward kinematics checked against the gripper position the w8 state text states).

  /tmp/context-vla-runtime-20260918/policy/bin/python scripts/info_probe/build_kin_labels.py --env robomme --frames runs/info-probe/frames-v1
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import datetime
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
GRIPPER = {'libero': 6, 'robomme': 7, 'robocasa': 6}
HORIZON = 10
HOLD = 3
# Franka Panda, modified DH (Craig): a_{i-1}, d_i, alpha_{i-1}; flange 0.107, hand TCP 0.1034 further along z
PANDA = [(0.0, 0.333, 0.0), (0.0, 0.0, -np.pi / 2), (0.0, 0.316, np.pi / 2), (0.0825, 0.0, np.pi / 2),
         (-0.0825, 0.384, -np.pi / 2), (0.0, 0.0, np.pi / 2), (0.088, 0.0, np.pi / 2)]


def panda_tcp(q):
    """q: N x 7 joint angles -> N x 3 TCP position in the base frame."""
    n = len(q)
    T = np.tile(np.eye(4), (n, 1, 1))
    for j, (a, d, al) in enumerate(PANDA + [(0.0, 0.107 + 0.1034, 0.0)]):
        th = q[:, j] if j < 7 else np.zeros(n)
        ct, st, ca, sa = np.cos(th), np.sin(th), np.cos(al), np.sin(al)
        M = np.zeros((n, 4, 4))
        M[:, 0, 0], M[:, 0, 1], M[:, 0, 3] = ct, -st, a
        M[:, 1, 0], M[:, 1, 1], M[:, 1, 2], M[:, 1, 3] = st * ca, ct * ca, -sa, -d * sa
        M[:, 2, 0], M[:, 2, 1], M[:, 2, 2], M[:, 2, 3] = st * sa, ct * sa, ca, d * ca
        M[:, 3, 3] = 1
        T = T @ M
    return T[:, :3, 3]


def events(cmd):
    """Rows (local) where the gripper command changes sign and then holds for HOLD rows (or to the end)."""
    g = np.sign(cmd)
    for i in range(1, len(g)):
        if g[i] == 0:
            g[i] = g[i - 1]
    out = []
    for t in range(1, len(g)):
        if g[t] != g[t - 1] and (g[t:t + HOLD] == g[t]).all():
            out.append(t)
    return np.asarray(out, np.int64)


def ep_id(e):
    return e['episode_id'] if 'episode_id' in e else str(e['episode_index'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--env', required=True, choices=sorted(GRIPPER))
    ap.add_argument('--frames', required=True)
    a = ap.parse_args()
    prefix = Path(a.frames) / a.env
    arr = np.load(str(prefix) + '.npz')
    meta = json.loads(Path(str(prefix) + '.json').read_text())
    rel = Path(meta['release'])
    eps = {ep_id(e): e for e in json.loads((rel / 'episodes.json').read_text())}
    state = np.load(rel / 'state.npy', mmap_mode='r')
    actions = np.load(rel / 'actions.npy', mmap_mode='r')
    n = len(arr['row'])
    out = {k: np.zeros((n, 3), np.float32) for k in ('ee', 'move', 'target_pos', 'target_delta')}
    done, left, steps = (np.zeros(n, np.int32) for _ in range(3))
    per_episode = []
    for i, em in enumerate(meta['episodes']):
        e = eps[em['episode_id']]
        start, T = int(e['start']), int(e['frames'])
        st = np.asarray(state[start:start + T], np.float64)
        ee = panda_tcp(st[:, :7]) if a.env == 'robomme' else st[:, :3]
        ev = events(np.asarray(actions[start:start + T, GRIPPER[a.env]], np.float64))
        per_episode.append(len(ev))
        for f in np.where(arr['episode'] == i)[0]:
            t = int(arr['local'][f])
            if int(arr['row'][f]) != start + t:
                raise SystemExit('row mismatch at frame %d' % f)
            nxt = ev[ev > t]
            c = int(nxt[0]) if len(nxt) else T - 1
            out['ee'][f] = ee[t]
            out['move'][f] = ee[min(t + HORIZON, T - 1)] - ee[t]
            out['target_pos'][f] = ee[c]
            out['target_delta'][f] = ee[c] - ee[t]
            done[f], left[f], steps[f] = int((ev <= t).sum()), len(nxt), c - t
    rec = {'version': 'info-probe-kin-v1', 'at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'env': a.env, 'release': str(rel), 'frames_arrays_sha256': meta['arrays_sha256'],
           'gripper_dim': GRIPPER[a.env], 'hold_rows': HOLD, 'horizon': HORIZON,
           'events_per_episode': {str(k): int(v) for k, v in zip(*np.unique(per_episode, return_counts=True))},
           'events_done': np.bincount(done).tolist(), 'events_left': np.bincount(left).tolist(),
           'axis_std': {k: np.round(v.std(0), 4).tolist() for k, v in out.items()}}
    if a.env == 'robomme':   # check the kinematics against the stated gripper position (w8 state text, metres)
        c = json.loads(Path(str(prefix) + '.contents.json').read_text())
        s = next(x for x in c['sets'] if x['key'] == 'I+St-xy')
        idx = np.load(str(prefix) + '.contents.npz')['I+St-xy']
        stated = np.full((n, 3), np.nan)
        for f in range(n):
            m = re.search(r'x=(-?[\d.]+), y=(-?[\d.]+), z=(-?[\d.]+) m', s['strings'][idx[f]])
            if m:
                stated[f] = [float(v) for v in m.groups()]
        ok = ~np.isnan(stated[:, 0])
        diff = out['ee'][ok] - stated[ok]
        rec['fk_check'] = {'frames': int(ok.sum()), 'offset_mean': np.round(diff.mean(0), 4).tolist(),
                           'residual_std_after_offset': np.round(diff.std(0), 4).tolist(),
                           'corr': [round(float(np.corrcoef(out['ee'][ok, j], stated[ok, j])[0, 1]), 4)
                                    for j in range(3)]}
    np.savez(str(prefix) + '.kin.npz', events_done=done, events_left=left, steps_to_event=steps, **out)
    Path(str(prefix) + '.kin.json').write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps({k: rec[k] for k in rec if k in ('env', 'events_per_episode', 'axis_std', 'fk_check')}))


if __name__ == '__main__':
    main()
