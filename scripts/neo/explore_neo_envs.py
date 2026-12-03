#!/usr/bin/env python3
"""Read-only statistics for the NEO RoboMME / RoboCasa adapters (2026-11-07, Context-for-VLA).

  explore_neo_envs.py robomme RELEASE [--subset d100] [--rows N]
  explore_neo_envs.py robocasa RELEASE [--subset d100] [--rows N]

RoboMME (pd_joint_pos, 8-D): is a[0:7] an absolute joint target (|a[t] - q[t+1]| vs |q[t+1] - q[t]|), the gripper
state / command values and their polarity.
RoboCasa (state eef_pos_rel 3, eef_quat_rel 4 xyzw, base_pos 3, base_quat 4 xyzw, gripper_qpos 2; action eef_pos 3,
eef_rot 3, gripper 1, base_motion 4 = x, y, yaw, torso, control_mode 1): gripper values and polarity; the base motion
per step from the base pose (cm and rad, in the base frame at the step's start and in the world frame) against
a[7:10] at lag 0 and 1 (slope through the origin, R^2), and against control_mode; the arm's unit factors (dpos cm and the
spatial rotation vector of R(t+1) R(t)^T against a[0:6]) on rows whose next row is in the episode, all rows and arm-mode
rows only. Rows are whole episodes drawn at random (seed 0) until about N rows."""
import json
import sys
from pathlib import Path

import numpy as np


def quat_xyzw_to_mat(q):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z); R[..., 0, 1] = 2 * (x * y - z * w); R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w); R[..., 1, 1] = 1 - 2 * (x * x + z * z); R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w); R[..., 2, 1] = 2 * (y * z + x * w); R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def rotvec(R):
    cos = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    th = np.arccos(cos)
    w = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.sin(th)[..., None]
    return np.where(s > 1e-9, w * (th[..., None] / (2 * np.maximum(s, 1e-9))), w / 2)


def fit(d, a):
    d, a = np.asarray(d, np.float64), np.asarray(a, np.float64)
    den = (a * a).sum(0)
    slope = np.where(den > 0, (d * a).sum(0) / np.maximum(den, 1e-30), np.nan)
    resid = d - slope * a
    tot = ((d - d.mean(0)) ** 2).sum(0)
    r2 = np.where(tot > 0, 1 - (resid ** 2).sum(0) / np.maximum(tot, 1e-30), np.nan)
    return {'slope': [round(float(x), 5) for x in np.atleast_1d(slope)], 'r2': [round(float(x), 3) for x in np.atleast_1d(r2)]}


def q(x, ps=(0, 1, 5, 50, 95, 99, 100)):
    return [round(float(v), 5) for v in np.percentile(np.asarray(x, np.float64), ps)]


def pick(release, subset, rows, seed=0):
    episodes = json.loads((Path(release) / 'episodes.json').read_text())
    chosen = [e for e in episodes if e['role'] == 'train' and subset in e['subsets']]
    rng = np.random.default_rng(seed)
    out, n = [], 0
    for i in rng.permutation(len(chosen)):
        e = chosen[i]
        out.append(e)
        n += e['end'] - e['start']
        if n >= rows:
            break
    return out


def robomme(release, subset, rows):
    st = np.load(Path(release) / 'state.npy', mmap_mode='r')
    ac = np.load(Path(release) / 'actions.npy', mmap_mode='r')
    eps = pick(release, subset, rows)
    S = np.concatenate([np.asarray(st[e['start']:e['end']], np.float64) for e in eps])
    A = np.concatenate([np.asarray(ac[e['start']:e['end']], np.float64) for e in eps])
    nxt = np.concatenate([np.r_[np.ones(e['end'] - e['start'] - 1, bool), False] for e in eps])
    t = np.flatnonzero(nxt)
    out = {'rows': int(len(S)), 'episodes': len(eps), 'state_dim': int(S.shape[1]), 'action_dim': int(A.shape[1])}
    out['state_q'] = {i: q(S[:, i]) for i in range(S.shape[1])}
    out['action_q'] = {i: q(A[:, i]) for i in range(A.shape[1])}
    out['gripper_action_values'] = sorted({round(float(v), 4) for v in np.unique(A[:, 7])})[:12]
    out['joint_target_err_vs_next'] = q(np.abs(A[t, 0:7] - S[t + 1, 0:7]).max(1))
    out['joint_step'] = q(np.abs(S[t + 1, 0:7] - S[t, 0:7]).max(1))
    out['joint_target_err_vs_now'] = q(np.abs(A[t, 0:7] - S[t, 0:7]).max(1))
    # gripper polarity: state[7] change after a command
    out['gripper_state_when_cmd'] = {str(v): q(S[t + 1, 7][np.isclose(A[t, 7], v)]) for v in out['gripper_action_values'][:4]}
    out['episode_start_state7'] = q([S[0, 7]] + [s for s in []])
    starts = np.cumsum([0] + [e['end'] - e['start'] for e in eps])[:-1]
    out['state7_at_episode_start'] = q(S[starts, 7])
    out['action7_at_episode_start'] = q(A[starts, 7])
    return out


def robocasa(release, subset, rows):
    st = np.load(Path(release) / 'state.npy', mmap_mode='r')
    ac = np.load(Path(release) / 'actions.npy', mmap_mode='r')
    eps = pick(release, subset, rows)
    S = np.concatenate([np.asarray(st[e['start']:e['end']], np.float64) for e in eps])
    A = np.concatenate([np.asarray(ac[e['start']:e['end']], np.float64) for e in eps])
    nxt = np.concatenate([np.r_[np.ones(e['end'] - e['start'] - 1, bool), False] for e in eps])
    t = np.flatnonzero(nxt)
    starts = np.cumsum([0] + [e['end'] - e['start'] for e in eps])[:-1]
    out = {'rows': int(len(S)), 'episodes': len(eps), 'state_dim': int(S.shape[1]), 'action_dim': int(A.shape[1])}
    out['state_q'] = {i: q(S[:, i]) for i in range(S.shape[1])}
    out['action_q'] = {i: q(A[:, i]) for i in range(A.shape[1])}
    out['action_values'] = {i: sorted({round(float(v), 4) for v in np.unique(A[:, i])})[:8] for i in (6, 10, 11)}
    out['gripper_qpos_at_start'] = [q(S[starts, 14]), q(S[starts, 15])]
    out['gripper_cmd_at_start'] = q(A[starts, 6])
    for v in (-1.0, 1.0):
        sel = t[np.isclose(A[t, 6], v)]
        out['qpos14_after_cmd_%g' % v] = q(S[sel + 1, 14]) if len(sel) else None
    # base motion from the base pose
    R = quat_xyzw_to_mat(S[:, 10:14])
    yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    dp = S[t + 1, 7:10] - S[t, 7:10]
    world = 100.0 * dp[:, :2]
    base = 100.0 * np.einsum('nji,nj->ni', R[t], dp)[:, :2]   # R^T dp: the motion in the base frame at the step start
    dyaw = (yaw[t + 1] - yaw[t] + np.pi) % (2 * np.pi) - np.pi
    m_base = np.c_[base, dyaw]
    m_world = np.c_[world, dyaw]
    a = A[t, 7:10]
    out['base_fit_lag0_base_frame'] = fit(m_base, a)
    out['base_fit_lag0_world_frame'] = fit(m_world, a)
    # lag 1: the command at t moves the base over t+1 -> t+2
    t1 = t[np.isin(t + 1, t)]
    R1 = R[t1 + 1]
    dp1 = S[t1 + 2, 7:10] - S[t1 + 1, 7:10]
    m1 = np.c_[100.0 * np.einsum('nji,nj->ni', R1, dp1)[:, :2],
               (yaw[t1 + 2] - yaw[t1 + 1] + np.pi) % (2 * np.pi) - np.pi]
    out['base_fit_lag1_base_frame'] = fit(m1, A[t1, 7:10])
    moving = np.abs(m_base).max(1) > np.array([0.3, 0.3, 0.003]).max()
    cmd_on = np.abs(a).max(1) > 1e-6
    mode = A[t, 11]
    out['base_moving_share'] = round(float(moving.mean()), 4)
    out['base_cmd_nonzero_share'] = round(float(cmd_on.mean()), 4)
    out['mode_values_share'] = {str(v): round(float(np.isclose(mode, v).mean()), 4) for v in np.unique(np.round(mode, 3))}
    out['mode_vs_cmd'] = {str(v): {'cmd_nonzero': round(float(cmd_on[np.isclose(mode, v)].mean()), 4),
                                   'moving': round(float(moving[np.isclose(mode, v)].mean()), 4),
                                   'arm_cmd_nonzero': round(float((np.abs(A[t, 0:6]).max(1) > 1e-6)[np.isclose(mode, v)].mean()), 4)}
                          for v in np.unique(np.round(mode, 3))}
    out['torso_cmd_q'] = q(A[t, 10])
    out['torso_cmd_nonzero_share'] = round(float((np.abs(A[t, 10]) > 1e-6).mean()), 4)
    out['base_cmd_magnitude_q_when_on'] = [q(np.abs(a[cmd_on, i])) for i in range(3)]
    out['base_motion_q_when_on'] = [q(np.abs(m_base[cmd_on, i])) for i in range(3)]
    # arm unit factors in the base frame (state[0:7] are relative to the base)
    Ra = quat_xyzw_to_mat(S[:, 3:7])
    dpos = 100.0 * (S[t + 1, 0:3] - S[t, 0:3])
    drot = rotvec(Ra[t + 1] @ np.swapaxes(Ra[t], -1, -2))
    arm = np.isclose(mode, mode.min()) if len(np.unique(np.round(mode, 3))) > 1 else np.ones(len(t), bool)
    for label, sel in (('all', np.ones(len(t), bool)), ('arm_mode', arm)):
        out['arm_fit_%s' % label] = {'dpos': fit(dpos[sel], A[t][sel, 0:3]), 'drot': fit(drot[sel], A[t][sel, 3:6]),
                                     'rows': int(sel.sum())}
        d = dpos[sel].reshape(-1); aa = A[t][sel, 0:3].reshape(-1)
        out['arm_fit_%s' % label]['dpos_pooled'] = round(float((d * aa).sum() / (aa * aa).sum()), 5)
        d = drot[sel].reshape(-1); aa = A[t][sel, 3:6].reshape(-1)
        out['arm_fit_%s' % label]['drot_pooled'] = round(float((d * aa).sum() / (aa * aa).sum()), 5)
    return out


def main():
    env, release = sys.argv[1], sys.argv[2]
    subset = sys.argv[sys.argv.index('--subset') + 1] if '--subset' in sys.argv else 'd100'
    rows = int(sys.argv[sys.argv.index('--rows') + 1]) if '--rows' in sys.argv else 200000
    res = robomme(release, subset, rows) if env == 'robomme' else robocasa(release, subset, rows)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
