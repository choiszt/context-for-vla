#!/usr/bin/env python3
"""Closed-loop LIBERO-Mem evaluation of text conditions (Context-for-VLA). Python 3.8, the LIBERO sim runtime; the command line, policy protocol and output layout of
scripts/run_ladder_eval.py (its connect() and the pilot helpers are imported), so a supervisor can run it
as a unit's runner script and readers sum eval-*/summary.json as for LIBERO.

Differences from the LIBERO runner (all from the benchmark):
  - environment: the LIBERO-Mem package (lmem_common.setup() before anything imports libero), task suite libero_mem;
  - initial states: a table of recorded initial states (the last 20 raw demos per task, the authors' recorded settled
    state; no settle steps, as the training corpus starts there); --inits indexes those 20;
  - horizon: the authors' max(task length, demo length) per initial state, NEVER stopped early: the benchmark tracker's
    _check_success() is also True on the call that registers an intermediate subgoal, and doing a repetition too many is
    a failure (overshoot) the paper's protocol must see;
  - success = after the last step every subgoal of a sequence registered and no overshoot (also recorded: subgoals done,
    goal length, the first step with all subgoals done, overshoot);
  - text: lmem_state.observe() once per step before the action (the tracker tick + frame record, the corpus's code),
    lmem_text.Memory updated every step; the prompt of a policy call is the current frame's text (I = the instruction;
    I+P / I+M / I+PM the lmem_text template). For I only the tracker ticks (no segmentation renders).
Conditions: I, I+P, I+M, I+PM (C[0], C[0,5], C[0,6]_F[P2], C[0,5,6]_F[P2]).
"""
import argparse
import collections
import faulthandler
import hashlib
import json
import logging
import os
import pathlib
import random
import sys
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import lmem_common as C  # noqa: E402

# The LIBERO-Mem package: LMEM_CODE if set, else the copy beside these scripts
# (scripts/../third_party/libero-mem-0eee0de)
_BUNDLED = HERE.parent.parent / 'third_party' / 'libero-mem-0eee0de'
if os.environ.get('LMEM_CODE'):
    C.CODE = pathlib.Path(os.environ['LMEM_CODE'])
elif (_BUNDLED / 'libero' / 'libero' / 'envs').is_dir():
    C.CODE = _BUNDLED
# The evaluation workers put OpenPI's LIBERO on PYTHONPATH; the top-level 'libero' is a namespace package, so both
# checkouts would merge into libero.__path__ (setup() refuses that): drop every other provider of libero.libero first
sys.path[:] = [p for p in sys.path if not (pathlib.Path(p or '.') / 'libero' / 'libero' / '__init__.py').is_file()]
# One work directory (package link, LIBERO config) per package copy: the serving split sets no LMEM_WORK, one process
# may hold several code copies at once, and make_env() calls setup() again with the environment's value
os.environ.setdefault('LMEM_WORK', '/tmp/liberomem-work-%s'
                      % hashlib.sha256(str(C.CODE.resolve()).encode()).hexdigest()[:12])
C.setup(os.environ['LMEM_WORK'])   # before run_ladder_eval / the official OpenPI module import libero
from libero_conditions import PROTOCOL_VERSION, completed_keys, read_jsonl, stable_seed  # noqa: E402
import run_libero_condition_pilot as pilot  # noqa: E402
import run_ladder_eval as rle  # noqa: E402
import lmem_state as S  # noqa: E402
import lmem_text as T  # noqa: E402

SUITE = 'libero_mem'
CONDITIONS = ('I', 'I+P', 'I+M', 'I+PM')
INITS = HERE / 'lmem_eval_inits.json'
REPLAN = 5


def episode_key(task, init, condition):
    return '%s-task%02d-init%02d-%s' % (SUITE, task, init, condition)


def run_episode(official, client, task_no, init, condition, spec, args, attempt):
    np = official.np
    task = C.TASKS[task_no - 1]
    key = episode_key(task_no - 1, init['init'], condition)
    stem = '%s-attempt%03d' % (key, attempt)
    trace_path = args.output_dir / 'traces' / (stem + '.jsonl')
    video_path = args.output_dir / 'videos' / (stem + '.mp4')
    global_task = task_no - 1
    env_seed = stable_seed('environment', args.seed, global_task, init['init'])
    horizon = args.max_steps_override or init['horizon']
    started = time.perf_counter()
    row = {'episode_key': key, 'suite': SUITE, 'suite_task_id': global_task, 'task_id': global_task, 'task_no': task_no,
           'init_id': init['init'], 'source_demo': init['demo'], 'condition': condition, 'attempt': attempt,
           'started_at': pilot.utc_now(), 'instruction': spec['instruction'], 'experiment_seed': args.seed,
           'env_seed': env_seed, 'horizon': horizon,
           'initial_state_sha256': hashlib.sha256(np.asarray(init['state']).tobytes()).hexdigest(),
           'trace': str(trace_path.relative_to(args.output_dir)), 'video': str(video_path.relative_to(args.output_dir)),
           'status': 'error', 'success': False, 'artifact_complete': False, 'control_steps': 0, 'policy_calls': 0,
           'policy_wall_ms': 0.0, 'text_ms': 0.0}
    writer, frame_count, error_code, env = None, 0, 0, None
    diagnostics = pilot.EpisodeDiagnostics(key, args)
    try:
        np.random.seed(env_seed)
        random.seed(env_seed)
        env = C.make_env(task)
        domain = env.env
        with pilot.deadline(args.request_timeout):
            obs = C.reset_episode(env, np.asarray(init['state']))
        emap = S.EntityMap(env) if condition != 'I' else None
        memory = T.Memory(task_no, S.scene(env, emap)) if emap is not None else None
        if args.renderer_every_episode or attempt == 1 and init['init'] == args.inits[0]:
            graphics = pilot.renderer_diagnostics()
            graphics_path = args.output_dir / 'diagnostics' / (stem + '-renderer.json')
            pilot.atomic_json(graphics_path, graphics)
            row['renderer_diagnostic'] = str(graphics_path.relative_to(args.output_dir))
            if args.require_renderer and args.require_renderer not in str(graphics.get('GL_RENDERER', '')):
                raise pilot.PilotError('Renderer is not %s: %s' % (args.require_renderer, graphics.get('GL_RENDERER')), 6)
        client.reset()
        with pilot.deadline(args.request_timeout):
            reset_reply = client.infer({pilot.CONTROL_KEY: {'protocol': PROTOCOL_VERSION, 'episode_key': key,
                                                            'command': 'reset'}})
        if reset_reply.get('context_audit', {}).get('reset') is not True:
            raise pilot.PilotError('Server did not acknowledge episode reset', 6)
        diagnostics.append(trace_path, {'event': 'reset', 'reply': reset_reply, 'source_demo': init['demo']})
        goal_len = domain.get_goal_sequence_len()
        action_plan = collections.deque()
        recent_step_ms = collections.deque(maxlen=50)
        done, first_complete = False, None
        writer = official.imageio.get_writer(str(video_path), fps=10)
        for step in range(horizon):
            if not action_plan:
                diagnostics.finish_chunk()
                diagnostics.begin_chunk(row['policy_calls'])
            diagnostics.step = step
            t0 = time.perf_counter()
            if memory is None:
                S.tick(env)
            else:
                memory.update(S.observe(env, obs, emap))
            row['text_ms'] += (time.perf_counter() - t0) * 1000
            img, wrist_img, policy_state = pilot.prepare_policy_observation(official, obs)
            writer.append_data(img)
            frame_count += 1
            if not action_plan:
                texts = memory.texts() if memory is not None else None
                prompt = spec['instruction'] if condition == 'I' else T.prompt(condition, spec['instruction'], texts)
                chunk = row['policy_calls']
                element = {'observation/image': img, 'observation/wrist_image': wrist_img,
                           'observation/state': policy_state, 'prompt': prompt,
                           pilot.CONTROL_KEY: {'protocol': PROTOCOL_VERSION, 'episode_key': key, 'command': 'infer',
                                               'experiment_seed': args.seed, 'task_id': global_task,
                                               'init_id': init['init'], 'chunk_index': chunk}}
                diagnostics.append(trace_path, {'event': 'policy_request', 'step': step, 'chunk_index': chunk,
                                                'condition': condition, 'prompt': prompt,
                                                'subgoals': len(domain._satisfied_subgoals), 'state': policy_state.tolist()})
                infer_started = time.perf_counter()
                with pilot.deadline(args.request_timeout):
                    with diagnostics.measure('policy'):
                        result = client.infer(element)
                wall_ms = (time.perf_counter() - infer_started) * 1000
                audit = result.get('context_audit', {})
                action_chunk = np.asarray(result['actions']) if 'actions' in result else None
                diagnostics.append(trace_path, {'event': 'policy_response', 'step': step, 'chunk_index': chunk,
                                                'context_audit': {k: audit.get(k) for k in ('prompt', 'tokens_before_truncation',
                                                                                            'truncated', 'noise_seed')},
                                                'wall_ms': wall_ms, 'actions': pilot.actions_for_trace(action_chunk),
                                                'error': result.get('error')})
                if audit.get('truncated') or result.get('error') == 'prompt_truncated':
                    raise pilot.PilotError('Prompt truncated', 4)
                if result.get('error'):
                    raise pilot.PilotError('Policy adapter error: ' + str(result['error']))
                if audit.get('episode_key') != key or audit.get('chunk_index') != chunk or audit.get('prompt') != prompt:
                    raise pilot.PilotError('Missing/mismatched policy input attestation', 6)
                if audit.get('noise_seed') != stable_seed(args.seed, global_task, init['init'], chunk):
                    raise pilot.PilotError('Noise pairing failed', 5)
                if action_chunk is None or action_chunk.ndim != 2 or action_chunk.shape[1] != 7 \
                        or len(action_chunk) < REPLAN or not np.isfinite(action_chunk).all():
                    raise pilot.PilotError('Invalid action chunk')
                action_plan.extend(action_chunk[:REPLAN])
                row['policy_calls'] += 1
                row['policy_wall_ms'] += wall_ms
                row['max_prompt_tokens'] = max(row.get('max_prompt_tokens', 0), audit.get('tokens_before_truncation') or 0)
            action = action_plan.popleft()
            step_started = time.perf_counter()
            with diagnostics.measure('env_step'):
                obs, _, done, _ = env.step(action.tolist())
            recent_step_ms.append((time.perf_counter() - step_started) * 1000)
            if (args.max_env_step_ms and len(recent_step_ms) == recent_step_ms.maxlen
                    and sum(recent_step_ms) / len(recent_step_ms) > args.max_env_step_ms):
                raise pilot.PilotError('Simulation too slow: mean env.step %.0f ms over %d steps'
                                       % (sum(recent_step_ms) / len(recent_step_ms), len(recent_step_ms)), 7)
            diagnostics.last_completed_step = step
            row['control_steps'] += 1
            if first_complete is None and len(domain._satisfied_subgoals) >= goal_len:
                first_complete = step
        sat = len(domain._satisfied_subgoals)
        row.update(success=bool(done) and sat >= goal_len and not domain._overshot, subgoals=sat, goal_len=goal_len,
                   subgoal_rate=sat / float(goal_len), overshot=bool(domain._overshot), first_complete_step=first_complete,
                   ever_complete=first_complete is not None, done_last_step=bool(done))
        row['status'] = 'completed_success' if row['success'] else 'completed_failure'
    except Exception as error:
        row.update(status='error', success=False,
                   error={'type': type(error).__name__, 'message': str(error), 'traceback': traceback.format_exc()})
        error_code = getattr(error, 'exit_code', 2)
    finally:
        if writer is not None:
            try:
                writer.close()
            except Exception as error:
                row.update(status='error', success=False, error={'type': type(error).__name__, 'message': str(error)})
                error_code = 2
        if env is not None:
            env.close()
        row['frames'] = frame_count
        row['finished_at'] = pilot.utc_now()
        row['wall_seconds'] = time.perf_counter() - started
        if row['status'] != 'error':
            if not video_path.is_file() or video_path.stat().st_size == 0 or frame_count == 0:
                row.update(status='error', success=False, error={'type': 'ArtifactError', 'message': 'Missing video'})
                error_code = 2
            else:
                row['artifact_complete'] = True
        row['diagnostic_totals_ms'] = dict(diagnostics.totals)
        try:
            diagnostics.append(trace_path, {'event': 'episode_end', 'status': row['status'], 'success': row['success'],
                                            'subgoals': row.get('subgoals'), 'error': row.get('error')})
            diagnostics.append(args.output_dir / 'episodes.jsonl', row)
        finally:
            diagnostics.close()
    return row, error_code


def summarize(args, scheduled, rows, exit_code, stopped_reason=None):
    complete = completed_keys(rows, args.output_dir)
    latest = {r['episode_key']: r for r in rows if r['episode_key'] in complete}
    table = {}
    for task, init, condition in scheduled:
        k = episode_key(task, init, condition)
        cell = table.setdefault(SUITE, {}).setdefault(condition, {'completed': 0, 'successes': 0, 'subgoal_rate_sum': 0.0,
                                                                  'ever_complete': 0})
        if k in latest:
            cell['completed'] += 1
            cell['successes'] += int(latest[k]['success'])
            cell['subgoal_rate_sum'] += float(latest[k].get('subgoal_rate') or 0)
            cell['ever_complete'] += int(bool(latest[k].get('ever_complete')))
    summary = {'updated_at': pilot.utc_now(), 'planned_episodes': len(scheduled),
               'completed_episodes': sum(episode_key(*s) in latest for s in scheduled),
               'error_attempts': sum(r['status'] == 'error' for r in rows), 'by_suite_condition': table,
               'exit_code': exit_code, 'stopped_reason': stopped_reason}
    summary['complete'] = summary['completed_episodes'] == len(scheduled)
    pilot.atomic_json(args.output_dir / 'summary.json', summary)
    return summary


def run(args):
    official = pilot.load_official(args.openpi_root)
    inits = json.loads(INITS.read_text())
    by_task = {t['task_no']: t for t in inits['tasks']}
    scheduled = [(task, i, cond) for task in args.tasks for i in args.inits for cond in args.conditions]
    for task, i, _ in scheduled:
        if task + 1 not in by_task or i >= len(by_task[task + 1]['inits']):
            raise pilot.PilotError('No evaluation initial state for task %d init %d' % (task, i), 6)
    client, metadata = rle.connect(official, args)
    spec = json.loads(json.dumps({
        'protocol': PROTOCOL_VERSION, 'evaluation': 'libero-mem-text-conditions-v1', 'text_version': T.VERSION,
        'state_version': S.VERSION, 'tasks': args.tasks, 'inits': args.inits, 'conditions': args.conditions,
        'inits_file_sha256': pilot.sha_file(INITS), 'max_steps_override': args.max_steps_override,
        'experiment_seed': args.seed, 'server_metadata': metadata, 'render_backend': os.environ.get('MUJOCO_GL'),
        'libero_mem_commit': C.CODE_COMMIT, 'replan': REPLAN,
        'success_rule': 'after the full horizon every subgoal of a sequence registered and no overshoot; never stopped early',
        'script_hashes': {p.name: pilot.sha_file(p) for p in (HERE / 'lmem_eval_runner.py', HERE / 'lmem_state.py',
                          HERE / 'lmem_text.py', HERE / 'lmem_common.py', HERE.parent / 'run_ladder_eval.py',
                          HERE.parent / 'run_libero_condition_pilot.py', HERE.parent / 'libero_conditions.py')
                          if p.is_file()}}, sort_keys=True))
    manifest_path = args.output_dir / 'manifest.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text())['specification'] != spec:
            raise pilot.PilotError('Existing output manifest differs; use a new output directory', 6)
    else:
        pilot.atomic_json(manifest_path, {'created_at': pilot.utc_now(), 'specification': spec, 'command': sys.argv})
    episodes = args.output_dir / 'episodes.jsonl'
    pilot.repair_last_append(episodes)
    rows = read_jsonl(episodes)
    complete = completed_keys(rows, args.output_dir)
    exit_code, stopped = 0, None
    deadline = time.monotonic() + args.wall_budget_minutes * 60
    for task, i, condition in scheduled:
        key = episode_key(task, i, condition)
        if key in complete:
            continue
        if time.monotonic() > deadline:
            stopped = 'wall_budget_reached'
            break
        t = by_task[task + 1]
        attempt = pilot.next_attempt(args.output_dir, key, rows)
        row, exit_code = run_episode(official, client, task + 1, t['inits'][i], condition, t, args, attempt)
        rows.append(row)
        summarize(args, scheduled, rows, exit_code)
        logging.info('%s: %s, %d steps, %s/%s subgoals', key, row['status'], row['control_steps'], row.get('subgoals'),
                     row.get('goal_len'))
        if exit_code:
            break
    summary = summarize(args, scheduled, rows, exit_code, stopped)
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary['exit_code']


def parse_tasks(values):
    out = []
    for v in values:
        suite, _, ids = v.partition(':')
        if suite != SUITE:
            raise SystemExit('only %s tasks: %s' % (SUITE, v))
        out += [int(x) for x in ids.split(',') if x != '']
    return out


def main():
    faulthandler.enable(all_threads=True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--openpi-root', type=pathlib.Path, required=True)
    p.add_argument('--output-dir', type=pathlib.Path, required=True)
    p.add_argument('--tasks', nargs='+', required=True, help='libero_mem:id[,id...] (0-based, T1 = 0)')
    p.add_argument('--inits', type=str, default='0-19')
    p.add_argument('--conditions', nargs='+', default=list(CONDITIONS), choices=CONDITIONS)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--connect-timeout', type=float, default=1800)
    p.add_argument('--request-timeout', type=float, default=300)
    p.add_argument('--progress-seconds', type=float, default=60)
    p.add_argument('--stall-dump-seconds', type=float, default=120)
    p.add_argument('--wall-budget-minutes', type=float, default=150)
    p.add_argument('--require-renderer', default='', help='Substring GL_RENDERER must contain, e.g. llvmpipe')
    p.add_argument('--renderer-every-episode', action='store_true')
    p.add_argument('--expect-config', default='pi05_ladder')
    p.add_argument('--expect-run', default='')
    p.add_argument('--expect-step', type=int, default=-1)
    p.add_argument('--port-file', type=pathlib.Path, help='Wait for this job-local file for the server port')
    p.add_argument('--server-pid', type=int, default=0)
    p.add_argument('--expect-instance', default='')
    p.add_argument('--max-env-step-ms', type=float, default=0, help='Stop (exit 7) if 50-step mean env.step exceeds this')
    p.add_argument('--max-steps-override', type=int, default=0, help='Local plumbing tests only; 0 keeps the horizons')
    args = p.parse_args()
    args.tasks = parse_tasks(args.tasks)
    lo, _, hi = args.inits.partition('-')
    args.inits = list(range(int(lo), int(hi or lo) + 1))
    args.require_nvidia = False
    args.openpi_root = args.openpi_root.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in ('traces', 'videos', 'diagnostics'):
        (args.output_dir / name).mkdir(exist_ok=True)
    import fcntl
    with (args.output_dir / '.runner.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise pilot.PilotError('Another runner owns this output directory', 6)
        try:
            return run(args)
        except Exception as error:
            code = getattr(error, 'exit_code', 2)
            pilot.atomic_json(args.output_dir / 'run_error.json', {'at': pilot.utc_now(), 'exit_code': code,
                              'type': type(error).__name__, 'message': str(error), 'traceback': traceback.format_exc()})
            logging.exception('Evaluation stopped')
            return code


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
