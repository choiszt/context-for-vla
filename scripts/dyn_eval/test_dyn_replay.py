#!/usr/bin/env python3
"""OSMesa CPU replay tests of the dyn1 LIBERO runner (Context-for-VLA, 2026-10-26). Dev host, under the heavy lock;
writes only under --work. Two stages:

  annotate  libero_sim_annotations on corpus replays: demonstrations of DEMO_TASKS replayed as
            scripts/regenerate_posttrain_corpus.py made them (ControlEnv, seed 0, reset, the demo's initial state, 10
            settle steps, its actions); at every frame the goal predicates must equal posttrain_context.produce's
            current_predicates and the held goal objects its held list on the same state (the producer every text
            reads); the corpus annotation of the frame is compared too, for information only (a replay off the corpus
            machine type is not bit-exact: project conventions, w8 replays), and the first interactions are reported.
  runner    the dyn1 runner (the sources installed over the π0.5 v5 bundle's scripts, or --bundle <dyn1 bundle>) against
            replay_stub_server.py (actions of a training demonstration of the prompt's task): the L5 probes, L3, L5,
            on three tasks, and L3 / GSWAP / L0 on three libero_goal tasks x 2 initial states at full horizon. Checks every
            episode completes with its annotations (one record per frame, goals = table), probe records (served /
            correct text per call, equality flags, donor), GSWAP records (stops when the swapped-in goal holds, never at
            the original goal), and that paired conditions share the settled start; prints sample served texts.
  sim python: scripts/dyn_eval/simenv.sh scripts/dyn_eval/test_dyn_replay.py --work /tmp/dyn-eval-work/replay
              [--stage annotate runner] [--bundle runs/lad0926-eval-bundle-v7-u1-v5-dyn1] --report R
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import uuid

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
HERE = Path(__file__).resolve().parent
LIBERO = ROOT / 'third_party/openpi/third_party/libero'
CORPUS = ROOT / 'datasets/libero_context_regenerated/20260920-v1'
RELEASE = ROOT / 'datasets/ladder-20260926-v5'
POLICY_PY = '/tmp/context-vla-runtime-20260918/policy/bin/python'
BASE_BUNDLE = ROOT / 'runs/lad0926-eval-bundle-v7-u1-v5'
DEMO_TASKS = ['open the middle drawer of the cabinet', 'open the top drawer and put the bowl inside',
              'push the plate to the front of the stove', 'turn on the stove', 'put the cream cheese in the bowl',
              'turn on the stove and put the moka pot on it',
              'put the black bowl in the bottom drawer of the cabinet and close it',
              'put the yellow and white mug in the microwave and close it', 'put both moka pots on the stove',
              'pick up the black bowl between the plate and the ramekin and place it on the plate',
              'pick up the alphabet soup and place it in the basket',
              'put the white mug on the plate and put the chocolate pudding to the right of the plate']
L5_TASKS = ['libero_goal:1', 'libero_10:0', 'libero_spatial:0']
L5_CONDITIONS = ['L5', 'L3', 'L5W', 'L5T', 'L5FS', 'L5FP', 'L5FH', 'L5XV', 'L5Z']
GSWAP_TASKS = ['libero_goal:2,4,9']
FORMAT_TASKS = ['libero_goal:1', 'libero_10:0']
FORMAT_LEVELS = ['L5J', 'L5B', 'L3J', 'L3B']
FORMAT_PROBES = ['L5JW', 'L5BW', 'L5JT', 'L5BT', 'L5JFS', 'L5BFP', 'L5JFH', 'L5JXV', 'L5BXV', 'L5JZ', 'L5BZ']
FORMATS_MODULE = ROOT / 'scripts/w8/libero/ladder_text_formats.py'
FORMATS_OVERLAY = ROOT / 'scripts/w8/libero/eval_overlay_formats/run_ladder_eval.py'
RESULTS = []


def record(name, ok, detail=None):
    RESULTS.append({'check': name, 'ok': bool(ok), 'detail': detail})
    print(('PASS ' if ok else 'FAIL ') + name + ('' if detail is None else ' :: %s' % str(detail)[:500]), flush=True)


def libero_config(work):
    lib = LIBERO / 'libero/libero'
    cfg = Path(work) / 'libero-config'
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / 'config.yaml').write_text(json.dumps({'benchmark_root': str(lib), 'bddl_files': str(lib / 'bddl_files'),
                                                 'init_states': str(lib / 'init_files'), 'assets': str(lib / 'assets'),
                                                 'datasets': str(work)}))
    return cfg


# ------------------------------------------------------------------------------------------------ stage annotate
def annotate_job(job):
    work, scripts, instruction = job
    os.environ['LIBERO_CONFIG_PATH'] = str(libero_config(work))
    sys.path[:0] = [str(LIBERO), str(scripts)]
    try:
        import h5py
        import numpy as np
        import libero_sim_annotations as ann
        from posttrain_context import produce
        from libero.libero.envs.env_wrapper import ControlEnv
        episodes = sorted(json.loads((RELEASE / 'episodes.json').read_text()), key=lambda e: e['episode_index'])
        ep = next(e for e in episodes if e['instruction'] == instruction and e['role'] == 'train')
        with h5py.File(CORPUS / ep['h5'], 'r') as f:
            initial = f['initial_sim_state'][()]
            actions = f['actions'][()]
            context = [json.loads(x) for x in f['context_json'][()]]
        lib = LIBERO / 'libero/libero'
        bddl = next(p for p in (lib / 'bddl_files' / ep['suite']).glob('*.bddl')
                    if p.stem.lower().endswith(instruction.replace(' ', '_')))
        import random
        random.seed(0)
        np.random.seed(0)
        env = ControlEnv(bddl_file_name=str(bddl), has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True,
                         camera_heights=256, camera_widths=256)
        try:
            env.seed(0)
            env.reset()
            obs = env.set_init_state(initial)
            for _ in range(10):
                obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
            a = ann.EpisodeAnnotator(env, instruction)
            goal_subjects = {g[1] for g in a.goals}
            mismatch, corpus = [], []
            for i, act in enumerate(actions):
                rec = a.observe(i, obs)
                ref = produce(env, obs)
                held_goal = sorted(set(rec['h']) & goal_subjects)
                want_p = ''.join('1' if v else '0' for v in ref['current_predicates'])
                if rec['p'] != want_p or held_goal != sorted(ref['held']):
                    mismatch.append({'frame': i, 'pred': [rec['p'], want_p], 'held': [rec['h'], ref['held']]})
                corpus_p = ''.join('1' if v else '0' for v in context[i]['current_predicates'])
                if corpus_p != want_p or sorted(context[i]['held']) != sorted(ref['held']):
                    corpus.append(i)
                obs, _, _, _ = env.step(act.tolist())
            a.observe(len(actions), obs)
            s = a.summary()
            first_held = next((i for i, c in enumerate(context) if c['held']), None)
            return {'instruction': instruction, 'episode_index': ep['episode_index'], 'frames': len(actions),
                    'mismatches': len(mismatch), 'first_mismatches': mismatch[:3],
                    'corpus_frames_differing_from_this_replay': corpus, 'first_satisfied': s['first_satisfied'],
                    'all_satisfied_first': s['all_satisfied_first'], 'first_grasp': s['first_grasp'],
                    'corpus_first_goal_held': first_held, 'first_articulation': s['first_articulation'],
                    'first_knob': s['first_knob'], 'first_push': s['first_push'],
                    'first_interaction': s['first_interaction'], 'joints': [(j['owner'], j['kind'], j['first_change'])
                                                                           for j in s['joints']],
                    'held_first': s['held_first'], 'unmapped': s['unmapped']}
        finally:
            env.close()
    except Exception:
        return {'instruction': instruction, 'error': traceback.format_exc()}


def stage_annotate(a, scripts):
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=a.procs, mp_context=ctx) as pool:
        out = list(pool.map(annotate_job, [(str(a.work), str(scripts), t) for t in DEMO_TASKS]))
    for r in out:
        if 'error' in r:
            record('annotate replay %r' % r['instruction'], False, r['error'][-800:])
            continue
        record('annotate replay %r (%d frames): predicates and held goal objects equal produce() at every frame'
               % (r['instruction'][:50], r['frames']), r['mismatches'] == 0, r['first_mismatches'] or {
                   k: r[k] for k in ('first_satisfied', 'first_grasp', 'corpus_first_goal_held', 'first_interaction',
                                     'corpus_frames_differing_from_this_replay')})
    return out


# ------------------------------------------------------------------------------------------------ stage runner
def code_tree(a, work):
    """scripts/ of the π0.5 v5 bundle with the dyn1 files installed (or the built dyn1 bundle's scripts/)."""
    tree = work / 'code'
    if tree.exists():
        shutil.rmtree(tree)
    tree.mkdir(parents=True)
    archive = (a.bundle or BASE_BUNDLE) / 'code.tar.gz'
    subprocess.run(['tar', '-xzf', str(archive), '-C', str(tree), 'scripts'], check=True)
    if a.bundle is None:
        (tree / 'scripts/dyn_assets').mkdir(exist_ok=True)
        for dest, src in {'run_ladder_eval.py': 'run_ladder_eval_dyn1.py', 'ladder_text.py': 'ladder_text_dyn1.py',
                          'libero_dyn_probes.py': 'libero_dyn_probes.py',
                          'libero_sim_annotations.py': 'libero_sim_annotations.py',
                          'dyn_assets/donor-library-v1.json.gz': 'assets/donor-library-v1.json.gz',
                          'dyn_assets/goal-swap-pairs-v1.json': 'assets/goal-swap-pairs-v1.json',
                          'ladder_text_formats.py': str(FORMATS_MODULE)}.items():
            shutil.copyfile(HERE / src, tree / 'scripts' / dest)
    return tree / 'scripts'


def overlay_tree(work):
    """The formats overlay runner (eval_overlay_formats, built from the live runner) over the π0.5 v5 bundle's scripts."""
    tree = work / 'overlay'
    if tree.exists():
        shutil.rmtree(tree)
    tree.mkdir(parents=True)
    subprocess.run(['tar', '-xzf', str(BASE_BUNDLE / 'code.tar.gz'), '-C', str(tree), 'scripts'], check=True)
    shutil.copyfile(FORMATS_OVERLAY, tree / 'scripts/run_ladder_eval.py')
    shutil.copyfile(FORMATS_MODULE, tree / 'scripts/ladder_text_formats.py')
    return tree / 'scripts'


def start_server(work, tasks_json):
    port_file = work / ('server-%s.json' % uuid.uuid4().hex[:8])
    log = open(work / 'stub-server.log', 'a')
    env = dict(os.environ, JAX_PLATFORMS='cpu')
    proc = subprocess.Popen([POLICY_PY, str(HERE / 'replay_stub_server.py'), '--openpi-root',
                             str(ROOT / 'third_party/openpi'), '--port-file', str(port_file), '--instance-id',
                             'dyn1-replay-test', '--tasks-json', str(tasks_json)], stdout=log, stderr=log, env=env)
    return proc, port_file


def run_runner(scripts, out, tasks, inits, conditions, port_file, server_pid, steps, work):
    cmd = [sys.executable, '-u', str(scripts / 'run_ladder_eval.py'), '--openpi-root', str(ROOT / 'third_party/openpi'),
           '--output-dir', str(out), '--tasks'] + tasks + ['--inits', inits, '--conditions'] + conditions + [
           '--port-file', str(port_file), '--server-pid', str(server_pid), '--expect-instance', 'dyn1-replay-test',
           '--connect-timeout', '600', '--request-timeout', '600', '--require-renderer', 'llvmpipe',
           '--wall-budget-minutes', '120']
    if steps:
        cmd += ['--max-steps-override', str(steps)]
    env = dict(os.environ, LIBERO_CONFIG_PATH=str(libero_config(work)),
               PYTHONPATH=str(LIBERO) + (':' + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else ''))
    with open(str(out) + '.log', 'w') as log:
        return subprocess.Popen(cmd, stdout=log, stderr=log, env=env, cwd=str(work))


def read_rows(out):
    path = out / 'episodes.jsonl'
    return [json.loads(x) for x in path.read_text().splitlines()] if path.is_file() else []


def trace_events(out, row):
    return [json.loads(x) for x in (out / row['trace']).read_text().splitlines()]


def check_rows(name, out, samples):
    import ladder_text as lt
    rows = read_rows(out)
    record('%s: episodes written' % name, bool(rows), len(rows))
    pairs = {}
    for row in rows:
        key = row['episode_key']
        ok = row['status'] in ('completed_success', 'completed_failure') and 'dyn1_record_error' not in row
        s = row.get('sim_annotations') or {}
        events = trace_events(out, row) if ok else []
        frames = [f for e in events if e.get('event') == 'sim_frames' for f in e['frames']]
        requests = [e for e in events if e.get('event') == 'policy_request']
        problems = []
        if not ok:
            problems.append(row.get('error') or row.get('dyn1_record_error'))
        if s.get('frames') != row['control_steps'] + 1 or [f['f'] for f in frames] != list(range(row['control_steps'] + 1)):
            problems.append('annotation frames %s / %d' % (s.get('frames'), len(frames)))
        if s.get('goals') != [list(g) for g in lt.TASKS[row['instruction']][3]]:
            problems.append('goals')
        if row['success'] != (s.get('all_satisfied_first') is not None):
            problems.append('success vs annotated goal')
        if any('prompt' in f or 'annotation' in f for f in frames):
            problems.append('annotation frame carries text')
        c = row['condition']
        if c.startswith('L5') and c[2:].lstrip('JB') in ('W', 'T', 'FS', 'FP', 'FH', 'XV', 'Z'):
            p = row.get('dyn_probe') or {}
            if p.get('calls') != row['policy_calls'] or len(requests) != row['policy_calls']:
                problems.append('probe calls')
            for r in requests:
                pi = r.get('probe') or {}
                if pi.get('equal') != (r['prompt'] == r.get('correct_prompt')):
                    problems.append('equal flag at %d' % r['step'])
                    break
                if c in ('L5JZ', 'L5BZ') and 'none' not in r['prompt']:
                    problems.append('format L5Z without none')
                    break
                if c == 'L5Z' and set(x for x in r['prompt'][len(row['instruction']) + 2:].replace('Scene:', ' ')
                                      .replace('Progress:', ' ').replace('Holding:', ' ').replace('done -', ' ')
                                      .replace('remaining -', ' ').replace(';', ' ').replace(',', ' ')
                                      .replace('.', ' ').split()) != {'none'}:
                    problems.append('L5Z value not none')
                    break
                if c in ('L5T', 'L5JT', 'L5BT'):
                    src = max(0, r['step'] - 50)
                    earlier = next((q for q in requests if q['step'] == src), None)
                    if earlier is None or r['prompt'] != earlier['correct_prompt']:
                        problems.append('stale source %d' % r['step'])
                        break
                if c[2:].lstrip('JB') in ('W', 'FS', 'FP', 'FH') and not pi.get('donor'):
                    problems.append('no donor at %d' % r['step'])
                    break
            samples.setdefault(c, [(r['step'], r['prompt'], r.get('correct_prompt'), r.get('probe'))
                                   for r in requests[:12:4]])
        elif c in ('GSWAP', 'GSWAPJ', 'GSWAPB'):
            g = row.get('gswap') or {}
            if not g:
                problems.append('no gswap record')
            elif g['new_goal_success'] and row['control_steps'] != g['new_goal_first_frame']:
                problems.append('did not stop when the new goal held')
            elif not g['new_goal_success'] and row['control_steps'] != 300:
                problems.append('stopped before the horizon without the new goal (%d)' % row['control_steps'])
            import libero_dyn_probes as dp
            if requests and requests[0]['prompt'] != dp.swap_text(c, g.get('target_instruction')):
                problems.append('served text is not the target instruction in the condition\'s format')
            samples.setdefault(c, []).append((row['episode_key'], g.get('target_instruction'),
                                                    g.get('new_goal_first_frame'), g.get('original_first_frame'),
                                                    g.get('first_interaction'), row['control_steps']))
        else:
            samples.setdefault(c, [(r['step'], r['prompt']) for r in requests[:1]])
        pairs.setdefault((row['task_id'], row['init_id']), set()).add(row.get('pairing_state_sha256'))
        record('%s: %s' % (name, key), not problems, problems[:3] or {
            'steps': row['control_steps'], 'success': row['success'],
            'first_interaction': s.get('first_interaction'),
            'probe': {k: (row.get('dyn_probe') or {}).get(k) for k in ('calls', 'calls_differ', 'frames_differ_fraction',
                                                                    'fields_differ') if row.get('dyn_probe')}})
    record('%s: paired conditions share the settled start' % name, all(len(v) == 1 for v in pairs.values()),
           {str(k): len(v) for k, v in pairs.items()})
    return rows


def stage_runner(a, scripts):
    work = a.work
    sys.path.insert(0, str(scripts))
    tasks_json = work / 'tasks.json'
    spec = importlib.util.spec_from_file_location('lt_runner_test', str(scripts / 'ladder_text.py'))
    lt = importlib.util.module_from_spec(spec)
    sys.modules['ladder_text'] = lt
    spec.loader.exec_module(lt)
    os.environ['LIBERO_CONFIG_PATH'] = str(libero_config(work))
    sys.path.insert(0, str(LIBERO))
    from libero.libero import benchmark
    bench = benchmark.get_benchmark_dict()
    order = [bench[s](task_order_index=0).get_task(t).language for s in
             ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10') for t in range(10)]
    tasks_json.write_text(json.dumps(order))
    server, port_file = start_server(work, tasks_json)
    try:
        jobs = {}
        for i, cond in enumerate(L5_CONDITIONS):
            out = work / ('runner-l5-%s' % cond)
            jobs[out] = run_runner(scripts, out, L5_TASKS, '0', [cond], port_file, server.pid, a.l5_steps, work)
            if len(jobs) >= a.procs:
                for o, p in list(jobs.items()):
                    p.wait()
                    del jobs[o]
        out = work / 'runner-goal'
        jobs[out] = run_runner(scripts, out, GSWAP_TASKS, '0-1', ['L3', 'GSWAP', 'L0', 'GSWAPJ', 'GSWAPB'], port_file,
                               server.pid, 0, work)
        for o, p in jobs.items():
            p.wait()
        jobs = {}
        overlay = overlay_tree(work)
        for name, code, conds in (('formats-dyn1', scripts, FORMAT_LEVELS), ('formats-overlay', overlay, FORMAT_LEVELS),
                                  ('formats-probes', scripts, FORMAT_PROBES)):
            jobs[work / name] = run_runner(code, work / name, FORMAT_TASKS, '0', conds, port_file, server.pid,
                                           a.l5_steps, work)
        for o, p in jobs.items():
            p.wait()
        samples = {}
        pairing = {}
        for cond in L5_CONDITIONS:
            for row in check_rows('runner %s' % cond, work / ('runner-l5-%s' % cond), samples):
                pairing.setdefault((row['task_id'], row['init_id']), set()).add(row.get('pairing_state_sha256'))
        record('runner: the nine L5-run conditions (separate output directories) share each settled start',
               all(len(v) == 1 for v in pairing.values()), {str(k): len(v) for k, v in pairing.items()})
        check_rows('runner L3/GSWAP/L0/GSWAPJ/GSWAPB', work / 'runner-goal', samples)
        check_rows('runner formats (dyn1)', work / 'formats-dyn1', samples)
        check_rows('runner format probes', work / 'formats-probes', samples)
        mine = {(r['episode_key'], q['chunk_index']): q['prompt'] for r in read_rows(work / 'formats-dyn1')
                for q in trace_events(work / 'formats-dyn1', r) if q.get('event') == 'policy_request'}
        theirs = {(r['episode_key'], q['chunk_index']): q['prompt'] for r in read_rows(work / 'formats-overlay')
                  for q in trace_events(work / 'formats-overlay', r) if q.get('event') == 'policy_request'}
        record('online L5J / L5B / L3J / L3B texts byte-identical to the formats overlay runner (%d chunks)' % len(mine),
               bool(mine) and mine == theirs, sorted(set(mine) ^ set(theirs))[:5] or
               [k for k in mine if mine[k] != theirs.get(k)][:5])
        man = json.loads((work / 'runner-goal' / 'manifest.json').read_text())['specification']
        record('manifest records the dyn1 modules and tables', bool(man.get('dyn1', {}).get('goal_swap_table_sha256')),
               {k: man['dyn1'].get(k) for k in ('probe_module', 'annotation_module', 'text_module')})
        return samples
    finally:
        server.terminate()
        server.wait(timeout=30)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--stage', nargs='*', default=['annotate', 'runner'])
    p.add_argument('--bundle', type=Path, help='a built dyn1 bundle (default: sources over the π0.5 v5 bundle)')
    p.add_argument('--procs', type=int, default=4)
    p.add_argument('--l5-steps', type=int, default=150)
    p.add_argument('--report', type=Path)
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    scripts = code_tree(a, a.work)
    out = {}
    if 'annotate' in a.stage:
        out['annotate'] = stage_annotate(a, scripts)
    if 'runner' in a.stage:
        out['runner_samples'] = stage_runner(a, scripts)
    ok = all(r['ok'] for r in RESULTS)
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps({'pass': ok, 'seconds': round(time.time() - t0, 1), 'bundle': str(a.bundle),
                                        'results': RESULTS, 'details': out}, indent=1, default=str) + '\n')
    print('DYN1_REPLAY_TEST_%s (%d checks, %.0f s)' % ('PASS' if ok else 'FAIL', len(RESULTS), time.time() - t0))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
