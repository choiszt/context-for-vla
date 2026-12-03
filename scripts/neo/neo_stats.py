#!/usr/bin/env python3
"""Measured normaliser entries for NEO's new keys (2026-11-07, Context-for-VLA).

  NEO_VLAKIT=<VLAKit + scripts/neo/vlakit_overlay> PYTHONPATH=scripts/neo:scripts/hyvla:scripts:scripts/w1 \
  neo_stats.py CORPUS OUT_DIR [--windows 3000]

The authors' build_stats is not released. This measures what an embodiments v2 entry states, on windows drawn as VLAKit
draws them for the key (RobotDataset.key_windows over the run's own manifest; targets_only mode, no normaliser):
  action  per column over the steps that exist and were read: q01 / q99 (the header's quantiles [1, 99]) of the
          physical targets VLAKit itself builds (RobotDataset.targets: unify, canonical gripper, spatial drot, the turn
          into the drawn frame, joints from their target rule); the gripper 0 / 1; a column never read is absent; a
          column whose q01 equals its q99 is constant there;
  state   position and joint q01 / q99 of the record at t (RobotDataset.state_rows); the 6D and the aperture are not
          range-mapped; dims never read are absent;
  body    the base with VLAKit's base_moving (command rule) and fit_base_scale (symmetric q99 of |x| over the moving
          steps, the header's floor); torso and head as the key declares them (config/embodiments.yaml);
and writes OUT_DIR/<key>.json: {entry, measured, provenance}. The entry's identity fields (slots, joints, hand, action,
state, body, ee_frame_fix, clause) follow the declaration in the overlay's config/embodiments.yaml."""
import datetime
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.environ['NEO_VLAKIT'])
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)   # the dev host's container has 8 cores; per-window tensor ops gain nothing from threads

import cvla_neo_data as nd  # noqa: E402


def none_list(values):
    return [None if (v is None or not np.isfinite(v)) else float(v) for v in values]


def main():
    corpus, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    windows = int(sys.argv[sys.argv.index('--windows') + 1]) if '--windows' in sys.argv else 3000
    from neo_vla.constants import ACTION_DIM, STATE_DIM
    from neo_vla.data import embodiment as E
    from neo_vla.data.prompt.embodiments import _table
    t0 = time.time()
    ds = nd.CvlaNeoDataset(
        cvla_corpus=str(corpus), normaliser=None, mode='targets_only', history_dropout=None, state_noise=None,
        max_grid=(8, 11), pixels_per_token=32, n_views=3, n_slots=2, chunk=30, action_dim=26, gripper_dims=(13,),
        tokenizer_id='neo-2b', max_text_tokens=256, intrinsics_mode='tokens', pixel_convention='neo_native',
        epoch_samples=3840000, seed=0, pin_keeps_other_poses=True)
    entry_m = ds.manifest.entries[0]
    key = entry_m.embodiment.keys[0]
    decl = _table()['keys'][key]
    draws = ds.key_windows(key, windows, seed=0)
    acts = [[] for _ in range(ACTION_DIM)]
    st_vals = [[] for _ in range(STATE_DIM)]
    st_seen = np.zeros(STATE_DIM, dtype=bool)
    base_steps = []
    for d in draws:
        t = ds.targets(d)
        chunk = np.asarray(t.chunk[0], dtype=np.float64)          # [K, 26], arm block of slot 0
        read = np.asarray(t.read[0], dtype=bool) & np.asarray(t.steps_valid[0], dtype=bool)[:, None]
        dims = np.asarray(t.dims_valid[0], dtype=bool) if np.ndim(t.dims_valid) > 1 else np.asarray(t.dims_valid, bool)
        for c in range(ACTION_DIM):
            if dims[c]:
                acts[c].append(chunk[read[:, c], c])
        if entry_m.body is not None:
            body = np.asarray(t.body, dtype=np.float64)
            bread = np.asarray(t.body_read, dtype=bool) & np.asarray(t.steps_valid[0], dtype=bool)[:, None]
            base = np.where(bread[:, 0:3], body[:, 0:3], np.nan)
            base_steps.append(base)
        state, sdims = ds.state_rows(d)
        state, sdims = np.asarray(state[0], dtype=np.float64), np.asarray(sdims[0], dtype=bool)
        st_seen |= sdims
        for c in np.flatnonzero(sdims):
            st_vals[c].append(state[c])
    low, high = [None] * ACTION_DIM, [None] * ACTION_DIM
    constant, absent = [False] * ACTION_DIM, [True] * ACTION_DIM
    counts = {}
    for c in range(ACTION_DIM):
        v = np.concatenate(acts[c]) if acts[c] else np.zeros(0)
        v = v[np.isfinite(v)]
        counts[c] = int(v.size)
        if c == E.GRIPPER_COLUMN:
            low[c], high[c], absent[c] = 0.0, 1.0, False
            continue
        if v.size == 0:
            continue
        lo, hi = float(np.quantile(v, 0.01)), float(np.quantile(v, 0.99))
        absent[c] = False
        if hi - lo <= 1e-12:
            constant[c], low[c], high[c] = True, lo, lo
        else:
            low[c], high[c] = lo, hi
    s_low, s_high = np.full(STATE_DIM, np.nan), np.full(STATE_DIM, np.nan)
    for c in range(STATE_DIM):
        if st_vals[c]:
            v = np.asarray(st_vals[c])
            s_low[c], s_high[c] = np.quantile(v, 0.01), np.quantile(v, 0.99)
    s_absent = [not bool(x) for x in st_seen]
    pos, jnt, hand = slice(7, 10), slice(0, 7), slice(17, 29)
    state = {'position_low': [none_list(s_low[pos])] if not any(s_absent[7:10]) else [[None] * 3],
             'position_high': [none_list(s_high[pos])] if not any(s_absent[7:10]) else [[None] * 3],
             'joint_low': [none_list(s_low[jnt])], 'joint_high': [none_list(s_high[jnt])],
             'hand_low': [[None] * 12], 'hand_high': [[None] * 12],
             'constant': [[False] * STATE_DIM], 'absent': [s_absent]}
    measured = {'windows': len(draws), 'action_rows_per_column': counts,
                'state_dims_seen': [int(x) for x in np.flatnonzero(st_seen)]}
    if entry_m.body is None:
        body_entry = {'declared': 'absent'}
    else:
        steps = np.concatenate(base_steps) if base_steps else np.zeros((0, 3))
        moving = E.base_moving(steps, command=entry_m.body.base == 'command')
        scale = E.fit_base_scale(steps, moving)
        b = scale.bounds()
        torso = decl['body'].get('torso')
        head = decl['body'].get('head')
        torso = None if torso in (None, 'none') else list(torso)
        head = None if head in (None, 'none') else list(head)
        nt, nh = len(torso or []), len(head or [])
        posture_absent = [i >= nt for i in range(3)] + [i >= nh for i in range(2)]
        body_entry = {'declared': 'present', 'base': entry_m.body.base, 'torso': torso, 'head': head,
                      'base_scale_rows': int(scale.rows),
                      'action_low': b['low'] + [None] * 5, 'action_high': b['high'] + [None] * 5,
                      'action_constant': b['constant'] + [False] * 5, 'action_absent': b['absent'] + posture_absent,
                      'state_low': [None] * 8, 'state_high': [None] * 8, 'state_constant': [False] * 8,
                      'state_absent': [True] * 8}
        measured['base'] = {'steps': int(steps.shape[0]), 'moving': int(moving.sum()), 'scale': list(scale.scale),
                            'status': list(scale.status)}
    joints = decl.get('joints')
    entry = {
        'slots': [0],
        'joints': None if joints is None else {'count': joints['count'], 'names': joints['names'],
                                               'unit': joints['unit']},
        'hand': None,
        'action': {'low': [low], 'high': [high], 'constant': [constant], 'absent': [absent], 'mask': list(E.MASK),
                   'gripper_valid': [True], 'from': None},
        'state': state,
        'body': body_entry,
        'ee_frame_fix': None,
        'clause': decl['clause'],
        'stage': 'finetune',
        'reference': {'by': 'scripts/neo/neo_stats.py', 'directories': [e.name for e in ds.manifest.entries],
                      'windows': len(draws), 'corpus': str(corpus),
                      'run': json.loads((corpus / 'processed/cvla/directories.json').read_text())['run'].get('run_id')},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {'entry': entry, 'measured': measured,
           'provenance': {'at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                          'seconds': round(time.time() - t0, 1), 'key': key, 'windows': windows}}
    path = out_dir / ('%s.json' % key)
    tmp = path.with_name('.' + path.name + '.tmp')
    tmp.write_text(json.dumps(out, indent=1) + '\n')
    os.replace(tmp, path)
    print(json.dumps({'key': key, 'path': str(path), 'measured': measured,
                      'action_low': none_list([x if x is not None else np.nan for x in low]),
                      'action_high': none_list([x if x is not None else np.nan for x in high]),
                      'position': [none_list(s_low[pos]), none_list(s_high[pos])],
                      'joints': [none_list(s_low[jnt]), none_list(s_high[jnt])]}, indent=1))


if __name__ == '__main__':
    main()
