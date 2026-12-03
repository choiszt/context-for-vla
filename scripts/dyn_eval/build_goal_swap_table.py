#!/usr/bin/env python3
"""GSWAP pair table and scene checks of the dyn1 LIBERO runner (libero-long-training, Context-for-VLA, 2026-10-26).
LIBERO sim runtime (Python 3.8), CPU, OSMesa; run under the heavy lock on the dev host.

swap   For every libero_goal task s and initial state i (0-19 by default) the settled start is rebuilt exactly as
       run_ladder_eval.run_episode builds it (create_episode_env seeded with stable_seed('environment', 7, 20 + s, i),
       np.random / random / env seeded with the same value, reset, set_init_state(init i), 10 settle steps of
       LIBERO_DUMMY_ACTION; experiment seed 7 = the runner default every worker uses) and the goal of every other
       libero_goal task k (ladder_text.TASKS, the ten tasks share one scene) is evaluated with the domain's own
       _eval_predicate. Pair (s, k) is valid at i iff every entity of k's goal exists in s's scene (reachable) and k's
       goal does not hold at the settled start. The GSWAP target of (s, i) is the i-th valid target in suite order,
       cyclically (valid[i % len(valid)]), so ten initial states cover every valid target of s at least once.
scenes With --scenes: every one of the 40 tasks at init 0 -- the parsed goal equals ladder_text.TASKS (predicate
       identity), the scene's objects / fixtures / articulated joints, ladder_text_dyn1.name() of every scene object (no
       label fallback expected), and one EpisodeAnnotator frame-0 record (smoke).
  MUJOCO_GL=osmesa sim/bin/python build_goal_swap_table.py --work /tmp/dyn-eval-work/swap \
      --out scripts/dyn_eval/assets/goal-swap-pairs-v1.json --report logs/dyneval-20261026/goal-swap-pairs-v1.json --scenes
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime
import hashlib
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import random
import sys
import time
import traceback

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
HERE = Path(__file__).resolve().parent
SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')
SEED = 7  # run_ladder_eval --seed default; no worker passes another


def setup(work):
    lib = ROOT / 'third_party/openpi/third_party/libero/libero/libero'
    cfg = Path(work) / 'libero-config'
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / 'config.yaml').write_text(json.dumps({'benchmark_root': str(lib), 'bddl_files': str(lib / 'bddl_files'),
                                                 'init_states': str(lib / 'init_files'), 'assets': str(lib / 'assets'),
                                                 'datasets': str(work)}))
    os.environ.update(MUJOCO_GL='osmesa', PYOPENGL_PLATFORM='osmesa', LIBERO_CONFIG_PATH=str(cfg),
                      LP_NUM_THREADS='1', OMP_NUM_THREADS='1')
    spec = importlib.util.spec_from_file_location('ladder_text', str(HERE / 'ladder_text_dyn1.py'))
    lt = importlib.util.module_from_spec(spec)
    sys.modules['ladder_text'] = lt
    spec.loader.exec_module(lt)
    sys.path.insert(0, str(ROOT / 'third_party/openpi/third_party/libero'))
    sys.path.insert(0, str(ROOT / 'scripts'))
    sys.path.insert(0, str(HERE))
    import run_libero_condition_pilot as pilot
    official = pilot.load_official(ROOT / 'third_party/openpi')
    return lt, pilot, official


class Args:
    seed = SEED
    request_timeout = 600


def settled(pilot, official, suite, task, init):
    """The runner's settled start of (suite, task, init): env, obs."""
    from libero_conditions import stable_seed
    np = official.np
    bench = official.benchmark.get_benchmark_dict()[suite](task_order_index=0)
    global_task = SUITES.index(suite) * 10 + task
    env, _ = pilot.create_episode_env(official, bench.get_task(task), Args, global_task, init)
    env_seed = stable_seed('environment', SEED, global_task, init)
    np.random.seed(env_seed)
    random.seed(env_seed)
    env.seed(env_seed)
    env.reset()
    obs = env.set_init_state(bench.get_task_init_states(task)[init])
    for _ in range(10):
        obs, _, _, _ = env.step(official.LIBERO_DUMMY_ACTION)
    return env, obs, bench


def swap_job(job):
    work, task, inits = job
    lt, pilot, official = setup(work)
    out = []
    for init in inits:
        env, obs, bench = settled(pilot, official, 'libero_goal', task, init)
        try:
            d = env.env
            tasks = [bench.get_task(k).language for k in range(bench.n_tasks)]
            rec = {'task': task, 'init': init, 'own_goal_holds': bool(d._check_success()), 'targets': {}}
            for k, ins in enumerate(tasks):
                goals = lt.TASKS[ins][3]
                missing = sorted({x for g in goals for x in g[1:]} - set(d.object_states_dict))
                holds = None if missing else all(bool(d._eval_predicate(list(g))) for g in goals)
                rec['targets'][str(k)] = {'missing': missing, 'holds_at_start': holds}
            rec['tasks'] = tasks
            out.append(rec)
        finally:
            env.close()
    return out


def scene_job(job):
    work, suite, task = job
    lt, pilot, official = setup(work)
    import libero_sim_annotations as ann
    env, obs, bench = settled(pilot, official, suite, task, 0)
    try:
        d = env.env
        ins = bench.get_task(task).language
        rec = {'suite': suite, 'task': task, 'instruction': ins}
        try:
            lt.check_goal_identity(ins, d.parsed_problem['goal_state'])
            rec['goal_identity'] = True
        except ValueError as error:
            rec['goal_identity'] = str(error)
        lt.UNMAPPED.clear()
        names = {n: lt.name(ins, n) for n in sorted(set(d.objects_dict) | set(d.fixtures_dict))}
        rec.update(objects=sorted(d.objects_dict), fixtures=sorted(d.fixtures_dict), names=names,
                   unmapped=sorted(lt.UNMAPPED))
        a = ann.EpisodeAnnotator(env, ins)
        rec['frame0'] = a.observe(0, obs)
        rec['joints'] = [{k: j[k] for k in ('owner', 'joint', 'type', 'kind')} for j in a.joints]
        rec['robot_geoms'] = len(a.robot_geoms)
        rec['object_geoms'] = len(a.geom_object)
        return rec
    finally:
        env.close()


def safe(fn, job):
    try:
        return fn(job)
    except Exception:
        return {'job': [str(x) for x in job], 'error': traceback.format_exc()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--inits', default='0-19')
    p.add_argument('--procs', type=int, default=4)
    p.add_argument('--scenes', action='store_true')
    p.add_argument('--force', action='store_true')
    a = p.parse_args()
    if a.out.exists() and not a.force:
        raise SystemExit('refuses to overwrite %s' % a.out)
    lo, _, hi = a.inits.partition('-')
    inits = list(range(int(lo), int(hi or lo) + 1))
    t0 = time.time()
    a.work.mkdir(parents=True, exist_ok=True)
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=a.procs, mp_context=ctx) as pool:
        swap_results = list(pool.map(safe, [swap_job] * 10, [(str(a.work), s, inits) for s in range(10)]))
        scene_results = (list(pool.map(safe, [scene_job] * 40, [(str(a.work), suite, t) for suite in SUITES
                                                                   for t in range(10)])) if a.scenes else [])
    errors = [r for r in swap_results + scene_results if isinstance(r, dict) and 'error' in r]
    if errors:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps({'errors': errors}, indent=1) + '\n')
        raise SystemExit('%d jobs failed; see %s' % (len(errors), a.report))
    recs = [r for chunk in swap_results for r in chunk]
    tasks = recs[0]['tasks']
    valid, targets, pairs, held_at_start, unreachable = {}, {}, {}, [], []
    for r in sorted(recs, key=lambda r: (r['task'], r['init'])):
        s, i = r['task'], r['init']
        if r['tasks'] != tasks:
            raise SystemExit('libero_goal task order differs between processes')
        if r['own_goal_holds']:
            raise SystemExit('task %d init %d: its own goal holds at the settled start' % (s, i))
        ok = []
        for k in range(len(tasks)):
            if k == s:
                continue
            t = r['targets'][str(k)]
            if t['missing']:
                unreachable.append([s, k, i, t['missing']])
            elif t['holds_at_start']:
                held_at_start.append([s, k, i])
            else:
                ok.append(k)
            pairs.setdefault(str(s), {}).setdefault(str(k), 0)
            pairs[str(s)][str(k)] += k in ok
        valid.setdefault(str(s), {})[str(i)] = ok
        if ok:
            targets.setdefault(str(s), {})[str(i)] = ok[i % len(ok)]
    table = {'version': 'goal-swap-pairs-v1', 'tasks': tasks, 'inits': inits, 'experiment_seed': SEED,
             'rule': ('target of (task s, init i) = the i-th valid target in suite order, cyclically; valid = every '
                      'entity of the target goal in the scene and the target goal not holding at the settled start '
                      '(the runner\'s reset, set_init_state, 10 settle steps)'),
             'valid': valid, 'targets': targets}
    payload = json.dumps(table, indent=1, sort_keys=True) + '\n'
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(payload)
    report = {'at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'table': str(a.out),
              'table_sha256': hashlib.sha256(payload.encode()).hexdigest(), 'seconds': round(time.time() - t0, 1),
              'pairs_valid_inits': pairs, 'held_at_start': held_at_start, 'unreachable': unreachable,
              'pairs_valid_at_every_init': sorted([int(s), int(k)] for s, row in pairs.items() for k, n in row.items()
                                                  if n == len(inits)),
              'targets': targets, 'scenes': scene_results,
              'scene_problems': [{'suite': r['suite'], 'task': r['task'], 'goal_identity': r['goal_identity'],
                                  'unmapped': r['unmapped']} for r in scene_results
                                 if r['goal_identity'] is not True or r['unmapped']]}
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: report[k] for k in ('table', 'table_sha256', 'seconds', 'held_at_start', 'unreachable',
                                             'scene_problems')}, indent=1))
    print('valid pairs at every init: %d of 90' % len(report['pairs_valid_at_every_init']))


if __name__ == '__main__':
    main()
