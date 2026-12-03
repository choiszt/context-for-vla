"""Replay recorded evaluation episodes and report which task goals hold at the end (sim runtime, OSMesa).

Usage: ladder_replay_goals.py <run>/<episode_key>[/<pred>,<arg>,<arg> ...] ...
Re-executes the logged action chunks (first 5 of each) after the runner's exact reset sequence;
the replay must reproduce the recorded step count and outcome before its goal checks are trusted.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import json, random, re, sys, types
from pathlib import Path
ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np
import run_libero_condition_pilot as pilot
from libero_conditions import stable_seed
from ladder_casestudy import locate
SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')
official = pilot.load_official(ROOT / 'third_party/openpi')
bench = official.benchmark.get_benchmark_dict()

from libero.libero import get_libero_path
for arg in sys.argv[1:]:
    run, key, *extra = arg.split('/')
    row, base = locate(run, key)
    trace = [json.loads(l) for l in (base / row['trace']).read_bytes().splitlines() if l.strip()]
    suite, task, init = row['suite'], row['suite_task_id'], row['init_id']
    spec = bench[suite](task_order_index=0)
    global_task = SUITES.index(suite) * 10 + task
    env, _ = pilot.create_episode_env(official, spec.get_task(task), types.SimpleNamespace(seed=7, request_timeout=600), global_task, init)
    env_seed = stable_seed('environment', 7, global_task, init)
    np.random.seed(env_seed); random.seed(env_seed); env.seed(env_seed)
    env.reset(); obs = env.set_init_state(spec.get_task_init_states(task)[init])
    for _ in range(10):
        obs, _, _, _ = env.step(official.LIBERO_DUMMY_ACTION)
    steps, done = 0, False
    for event in trace:
        if event.get('event') != 'policy_response':
            continue
        for action in np.asarray(event['actions'], dtype=np.float64)[:5]:
            obs, _, done, _ = env.step(action.tolist())
            steps += 1
            if done or steps >= row['control_steps']:
                break
        if done or steps >= row['control_steps']:
            break
    satisfied = {}
    for t in range(spec.n_tasks):
        other = spec.get_task(t)
        text = (Path(get_libero_path('bddl_files')) / other.problem_folder / other.bddl_file).read_text()
        goal = text[text.index('(:goal'):]
        preds = [[name.lower()] + args.split() for name, args in re.findall(r'\((On|In|Open|Close|TurnOn|TurnOff) ([^()]+)\)', goal)]
        try:
            satisfied[t] = all(bool(env.env._eval_predicate(p)) for p in preds)
        except Exception as error:
            satisfied[t] = 'n/a (%s)' % type(error).__name__
    extras = {}
    for e in extra:
        p = e.split(',')
        try:
            extras[e] = bool(env.env._eval_predicate(p))
        except Exception as error:
            extras[e] = 'n/a (%s)' % type(error).__name__
    print(json.dumps({'episode': key, 'recorded': [row['success'], row['control_steps']], 'replayed': [bool(done), steps],
                      'suite_tasks_whose_goal_holds_at_end': [t for t, v in satisfied.items() if v is True], 'extra': extras}))
    env.close()
