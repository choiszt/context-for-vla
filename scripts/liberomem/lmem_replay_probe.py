#!/usr/bin/env python3
"""Replay probe for LIBERO-Mem raw demos in our LIBERO sim runtime (Context-for-VLA, 2026-11-01;
a project note). Read-only on the downloaded data; writes one JSON line per (demo, mode).

Modes
  physics  the authors' collection order: reset, raw init_state, every recorded action from step 0 (no settle steps,
           no filtering), no rendering; after action i the simulator state is compared with the recorded states[i + 1]
           (robosuite's DataCollectionWrapper stores the pre-set_init_state reset state as states[0]) -> how far MuJoCo
           3.2.3 drifts from the authors' MuJoCo 3.2.2 run, and whether the episode still completes its subgoals.
  openpi   our LIBERO corpus procedure (regenerate_posttrain_corpus.py): 10 settle steps with the open-gripper dummy action,
           then the actions with OpenPI's no-op filter; cameras rendered (OSMesa) -> success rate and cost per frame.
  authors  the authors' refine replay (mem_3_refine_demonstration.py): 20 settle steps, leading no-ops removed, 20 zero
           actions appended (gripper 0 -> -1); cameras rendered ('authors-fast': the same without cameras).
  settled  start from the authors' recorded state just before the first moving action (states[lead], objects already
           settled in THEIR physics), then raw actions[lead:] + 20 zero actions; compared step by step with the
           recorded states ('settled-fast': without cameras).
Every mode calls the subgoal tracker as the authors' replay / evaluation does: domain._check_success(inc=True) once per
step before env.step; success = the `done` of the last step (all subgoals of a sequence held, not overshot), and the
first step at which done was true is reported.
Usage (dev host): scripts/liberomem/lmem_simenv.sh scripts/liberomem/lmem_replay_probe.py --tasks 1,7 --demos 0,1 \
                  --modes physics,openpi --out logs/libero-mem-20261101/probe.jsonl
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lmem_common as C  # noqa: E402


def run(task, key, mode, h5data):
    import numpy as np
    g = h5data[key]
    raw = g['actions'][()]
    init = g['init_state'][()]
    states = g['states'][()]
    env = C.make_env(task, camera_obs=mode not in ('physics', 'authors-fast', 'settled-fast'))
    domain = env.env
    started = time.monotonic()
    try:
        C.reset_episode(env, init)
        if mode == 'physics':
            actions = raw
        elif mode == 'openpi':
            for _ in range(C.SETTLE_STEPS):
                env.step(C.DUMMY_ACTION)
            actions = C.filter_noops(raw)
        elif mode in ('authors', 'authors-fast'):
            for _ in range(20):
                env.step(C.DUMMY_ACTION)
            moving = [i for i, a in enumerate(raw) if np.linalg.norm(a[:-1]) >= 1e-4]
            actions = list(raw[moving[0]:] if moving else raw)
            actions += [np.zeros(7)] * 20
            actions = np.asarray(actions)
        elif mode in ('settled', 'settled-fast'):
            lead = next(i for i, a in enumerate(raw) if np.linalg.norm(a[:-1]) >= 1e-4)
            env.set_init_state(states[lead])
            domain.reset_subgoal_progress()
            domain._overshot = False
            offset = lead
            actions = np.asarray(list(raw[lead:]) + [np.zeros(7)] * 20)
        else:
            raise ValueError(mode)
        if mode == 'physics':
            offset = 0
        model = env.sim.model
        free = [int(model.jnt_qposadr[j]) for j in range(model.njnt) if int(model.jnt_type[j]) == 0]
        obj_dev, joint_dev = [], []
        steps0 = time.monotonic()
        first_done, done, drift = None, False, []
        for i, act in enumerate(actions):
            domain._check_success(inc=True)
            act = np.array(act, dtype=np.float64)
            if act[-1] == 0:
                act[-1] = -1
            _, _, done, _ = env.step(act.tolist())
            if first_done is None and len(domain._satisfied_subgoals) >= domain.get_goal_sequence_len():
                first_done = i      # (done alone is also True on the call that appends an intermediate subgoal)
            if mode in ('physics', 'settled', 'settled-fast') and offset + i + 1 < len(states):
                # robosuite's DataCollectionWrapper stores the reset() state (taken BEFORE set_init_state) as states[0]
                # and drops the last post-step state: states[j + 1] is the state after raw action j
                cur = env.sim.get_state().flatten()
                ref = states[offset + i + 1]
                drift.append(float(np.abs(cur[1:] - ref[1:]).max()) if cur.shape == ref.shape else float('nan'))
                q, qr = cur[1:1 + model.nq], ref[1:1 + model.nq]
                joint_dev.append(float(np.abs(q[:9] - qr[:9]).max()))
                obj_dev.append(max(float(np.abs(q[a:a + 3] - qr[a:a + 3]).max()) for a in free))
        steps_s = time.monotonic() - steps0
        goal_len = domain.get_goal_sequence_len()
        out = {'task': task, 'demo': key, 'mode': mode, 'actions': int(len(actions)), 'raw_actions': int(len(raw)),
               'success': bool(done) and first_done is not None and not domain._overshot, 'first_done_step': first_done, 'subgoals': len(domain._satisfied_subgoals),
               'goal_len': goal_len, 'overshot': bool(domain._overshot), 'ms_per_step': round(1000 * steps_s / max(1, len(actions)), 2),
               'wall_s': round(time.monotonic() - started, 2)}
        if obj_dev:
            od, jd = np.asarray(obj_dev), np.asarray(joint_dev)
            out.update({'obj_pos_dev_max': round(float(od.max()), 4), 'joint_dev_max': round(float(jd.max()), 4),
                        'obj_pos_dev_end': round(float(od[-1]), 4),
                        'first_step_obj_dev_gt_1cm': next((i for i, v in enumerate(od) if v > 0.01), None)})
        if mode == 'physics':
            d = np.asarray(drift)
            out.update({'state_dim': int(states.shape[1]), 'drift_max': float(np.nanmax(d)),
                        'drift_at': {str(k): float(d[min(k, len(d) - 1)]) for k in (0, 10, 50, 100, 200, 400, len(d) - 1)},
                        'first_step_drift_gt_1mm': next((i for i, v in enumerate(d) if v > 1e-3), None)})
        return out
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tasks', default='1', help='1-based task numbers, comma separated')
    p.add_argument('--demos', default='0', help='0-based positions in the sorted demo list, comma separated')
    p.add_argument('--modes', default='physics')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    C.setup()
    import h5py
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for t in [int(x) for x in a.tasks.split(',')]:
        task = C.TASKS[t - 1]
        with h5py.File(C.raw_file(task), 'r') as f:
            keys = C.demo_keys(f['data'])
            for d in [int(x) for x in a.demos.split(',')]:
                for mode in a.modes.split(','):
                    try:
                        row = run(task, keys[d], mode, f['data'])
                    except Exception as exc:  # recorded, the probe goes on
                        row = {'task': task, 'demo': keys[d], 'mode': mode, 'error': repr(exc)[:500]}
                    row['task_no'] = t
                    print(json.dumps(row), flush=True)
                    with open(a.out, 'a') as fh:
                        fh.write(json.dumps(row) + '\n')


if __name__ == '__main__':
    main()
