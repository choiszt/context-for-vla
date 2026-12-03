#!/usr/bin/env python3
"""LIBERO-Mem training corpus, re-rendered with OSMesa on CPU (Context-for-VLA, 2026-11-01;
a project note). Finite, resumable, one HDF5 per raw demo; no training is launched.

Protocol (recorded-state rendering, the robomimic dataset_states_to_obs way; probes in
a project note section 2):
  fresh OffScreenRenderEnv (LIBERO-Mem package, 256 x 256 agentview + wrist), seed 0, reset, the raw init_state, the
  subgoal tracker cleared; then for every recorded frame j = lead .. T-1 (lead = leading no-op actions; robosuite's
  DataCollectionWrapper stores the state BEFORE raw action j as states[j] for j >= 1, its states[0] is the pre-
  set_init_state reset state) the authors' recorded simulator state is set (env.set_init_state(states[j]): set state,
  forward, the env's own success check, observables) and the frame is rendered and recorded with raw action j; after the
  last recorded frame the env is stepped in OUR physics with the last raw action and then 20 zero actions with the
  gripper open (the authors' stop tail, mem_3_refine_demonstration.py), those frames rendered from the stepped states.
  Why not a physics replay of the actions: MuJoCo 3.2.3 here vs the authors' 3.2.2 diverges at contacts (objects dropped
  from init_state land elsewhere -- every wine-bottle demo misses the bottle; from the settled recorded state, swaps of
  identical bowls still drift: T7 4/6, T8 0/3 replays complete), while the arm itself tracks the recording to 0.0000 rad.
  Rendering the recorded states keeps all 120 demos per task exactly as demonstrated.
Per frame, before the frame's action (as our LIBERO corpus): both images flipped [::-1, ::-1] (the OpenPI convention),
the 8-d state (eef position, axis-angle, finger joints), the action, and lmem_state.observe() (tracker tick + frame
record). After the episode: success = done of the last step with every subgoal of the sequence satisfied and no
overshoot; first_done = the first frame with every subgoal satisfied (the tracker's done is also True for one call
whenever an intermediate subgoal is appended). Only successful episodes are eligible for a release (lmem_release.py).

Output <out>/episodes/episode_<id>.h5 (id = task_no * 1000 + demo number) with image (T, 2, 256, 256, 3) uint8 gzip-1,
state (T, 8), actions (T, 7), initial_sim_state, context_json (T), attrs; a receipt episode_<id>.json; status.json.
Usage (dev host; heavy work -> flock): flock -w 14400 /tmp/context-vla-heavy.lock scripts/liberomem/lmem_simenv.sh \
  scripts/liberomem/lmem_corpus.py --out datasets/libero-mem-corpus/20261101-v1 --workers 16 [--tasks 1,2] [--demos 0-119]
"""
import argparse
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import socket
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lmem_common as C  # noqa: E402

STOP_TAIL = 20


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data) + '\n')
    tmp.replace(path)


def episode_id(task_no, demo_key):
    return task_no * 1000 + int(demo_key.split('_')[1])


def run_episode(job):
    out, task_no, demo_key = job
    out = Path(out)
    eid = episode_id(task_no, demo_key)
    dest = out / 'episodes' / ('episode_%06d.h5' % eid)
    receipt = dest.with_suffix('.json')
    if receipt.exists() and dest.exists():
        return json.loads(receipt.read_text())
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    C.setup()
    sys.path.insert(0, str(C.ROOT / 'scripts'))           # libero_conditions (projection convention)
    import h5py
    import numpy as np
    from robosuite.utils.transform_utils import quat2axisangle
    import lmem_state as S
    task = C.TASKS[task_no - 1]
    with h5py.File(C.raw_file(task), 'r') as f:
        g = f['data'][demo_key]
        raw = g['actions'][()]
        init = g['init_state'][()]
        states = g['states'][()]
    lead = next(i for i, a in enumerate(raw) if np.linalg.norm(a[:-1]) >= 1e-4)
    if lead < 1:
        raise ValueError('no recorded state before the first moving action')
    rec_n = len(raw) - lead                             # frames rendered from recorded states
    tail = [np.asarray(raw[-1], dtype=np.float64)] + [np.r_[np.zeros(6), -1.0]] * STOP_TAIL
    actions = np.asarray([np.r_[a[:6], -1.0 if a[6] == 0 else a[6]] for a in list(raw[lead:]) + tail[1:]])
    started = time.monotonic()
    env = C.make_env(task)
    try:
        C.reset_episode(env, init)
        domain = env.env
        obs = env.set_init_state(states[lead])
        domain.reset_subgoal_progress()
        domain._overshot = False
        emap = S.EntityMap(env)
        scene = S.scene(env, emap)
        T = len(actions)
        goal_len = domain.get_goal_sequence_len()
        temp = dest.with_suffix('.partial')
        done, first_done, texts = False, None, []
        with h5py.File(temp, 'w') as h:
            img = h.create_dataset('image', shape=(T, 2, C.SIZE, C.SIZE, 3), dtype=np.uint8, compression='gzip',
                                   compression_opts=1, chunks=(1, 1, C.SIZE, C.SIZE, 3))
            state = np.empty((T, 8), dtype=np.float32)
            for i in range(T):
                if 0 < i < rec_n:
                    obs = env.set_init_state(states[lead + i])
                rec = S.observe(env, obs, emap)
                texts.append(S.dumps(rec))
                img[i, 0] = obs['agentview_image'][::-1, ::-1]
                img[i, 1] = obs['robot0_eye_in_hand_image'][::-1, ::-1]
                state[i] = np.r_[obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat']), obs['robot0_gripper_qpos']]
                if i >= rec_n - 1:                      # the last recorded frame's action and the stop tail: our physics
                    obs, _, done, _ = env.step(actions[i].tolist())
                else:
                    done = bool(domain._check_success())
                # the tracker's _check_success() also returns True on the call that appends an INTERMEDIATE subgoal, so
                # completion is counted from the subgoal list, never from a transient done
                if first_done is None and len(domain._satisfied_subgoals) >= goal_len:
                    first_done = i
            h.create_dataset('state', data=state)
            h.create_dataset('actions', data=actions.astype(np.float32))
            h.create_dataset('initial_sim_state', data=states[lead])
            h.create_dataset('context_json', data=np.asarray(texts, dtype=object), dtype=h5py.string_dtype())
            meta = {'instruction': env.language_instruction, 'task': task, 'task_no': task_no, 'demo': demo_key,
                    'episode_index': eid, 'raw_lead_noops': lead, 'recorded_frames': rec_n, 'stop_tail': STOP_TAIL,
                    'success': bool(done) and len(domain._satisfied_subgoals) >= goal_len and not domain._overshot,
                    'first_done': first_done, 'subgoals': len(domain._satisfied_subgoals), 'goal_len': goal_len,
                    'overshot': bool(domain._overshot), 'done_last_step': bool(done)}
            for k, v in meta.items():
                h.attrs[k] = json.dumps(v) if v is None or isinstance(v, (list, dict)) else v
            h.attrs['scene_json'] = json.dumps(scene)
            h.attrs['initialization'] = ('fresh LIBERO-Mem env; seed 0; reset; raw init_state; tracker cleared incl. '
                                         '_overshot; recorded states[lead..T-1] rendered with raw actions[lead..]; last raw '
                                         'action + 20 open-gripper zero actions stepped in this physics')
        temp.replace(dest)
        result = dict(meta, frames=T, elapsed_s=round(time.monotonic() - started, 1), bytes=dest.stat().st_size,
                      host=socket.gethostname(), status='generated_requires_review')
        atomic(receipt, result)
        return result
    finally:
        env.close()


def parse_range(text, n):
    out = []
    for part in text.split(','):
        if '-' in part:
            a, b = part.split('-')
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return [x for x in out if 0 <= x < n]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--tasks', default='1-10')
    p.add_argument('--demos', default='0-119', help='0-based positions in the sorted demo list of each task')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--budget-s', type=float, default=0, help='stop submitting new episodes after this many seconds')
    a = p.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    (a.out / 'episodes').mkdir(parents=True, exist_ok=True)
    code = {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in ('lmem_corpus.py', 'lmem_common.py', 'lmem_state.py')}
    identity = {'code': code, 'libero_mem_commit': C.CODE_COMMIT, 'raw': str(C.RAW), 'renderer': 'OSMesa CPU',
                'runtime': '/tmp/context-vla-runtime-20260918/sim (robosuite 1.4.1, MuJoCo 3.2.3)', 'image_size': C.SIZE,
                'protocol': 'recorded-state rendering of states[lead..T-1] + last raw action and 20 open-gripper zero actions in this physics'}
    ident = a.out / 'identity.json'
    if ident.exists() and json.loads(ident.read_text()) != identity:
        raise SystemExit('corpus identity changed (code or protocol); write a new version: ' + str(ident))
    atomic(ident, identity)
    import h5py
    jobs = []
    for t in parse_range(a.tasks, 11):
        if t < 1:
            continue
        with h5py.File(C.raw_file(C.TASKS[t - 1]), 'r') as f:
            keys = C.demo_keys(f['data'])
        jobs += [(str(a.out), t, keys[d]) for d in parse_range(a.demos, len(keys))]
    # one fresh process per episode (maxtasksperchild=1): a process that builds env after env keeps growing (a probe
    # process reached 2.6 GB RSS after 51 episodes; the dev host's container is capped at 32 GiB)
    done, failed, started = [], [], time.monotonic()
    pending = []
    for job in jobs:            # finished episodes are read from their receipts, not re-spawned
        dest = a.out / 'episodes' / ('episode_%06d.h5' % episode_id(job[1], job[2]))
        receipt = dest.with_suffix('.json')
        if receipt.exists() and dest.exists():
            done.append(json.loads(receipt.read_text()))
        else:
            pending.append(job)
    inflight = {}
    summary = {}
    with multiprocessing.get_context('spawn').Pool(processes=a.workers, maxtasksperchild=1) as pool:
        while pending or inflight:
            while pending and len(inflight) < 2 * a.workers and not (a.budget_s and time.monotonic() - started > a.budget_s):
                job = pending.pop(0)
                inflight[job] = pool.apply_async(run_episode, (job,))
            for job, res in list(inflight.items()):
                if not res.ready():
                    continue
                del inflight[job]
                try:
                    done.append(res.get())
                except Exception as exc:
                    failed.append({'task_no': job[1], 'demo': job[2], 'error': repr(exc)[:400]})
            summary = {'status': 'running', 'completed': len(done), 'successful': sum(r['success'] for r in done),
                       'errors': failed, 'deferred': len(pending), 'total': len(jobs),
                       'frames': sum(r['frames'] for r in done), 'elapsed_s': round(time.monotonic() - started, 1)}
            atomic(a.out / 'status.json', summary)
            if a.budget_s and time.monotonic() - started > a.budget_s and not inflight:
                break
            time.sleep(2)
    summary['status'] = ('complete_requires_review' if len(done) == len(jobs) and not failed
                         else 'stopped_on_budget' if pending else 'complete_with_errors')
    atomic(a.out / 'status.json', summary)
    print(json.dumps({k: summary[k] for k in ('status', 'completed', 'successful', 'total', 'frames', 'elapsed_s')}))


if __name__ == '__main__':
    main()
