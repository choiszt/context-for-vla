#!/usr/bin/env python3
"""Closed-loop LIBERO evaluation of text conditions; run in the Python 3.8 sim env.

Serves any shard of (suite, task, init, condition). Conditions are ladder levels
L0-L5 rendered by ladder_text from the same current-state producer used for the
training corpus, plus SWAP: the native instruction of the next task in the same
suite. Each episode builds a fresh, pre-seeded environment; conditions of one
(task, init) are paired on initial state, images and policy noise exactly as
in the frozen v8 pilot. Exit codes follow run_libero_condition_pilot.py.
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

from libero_conditions import PROTOCOL_VERSION, completed_keys, read_jsonl, stable_seed
import run_libero_condition_pilot as pilot
import ladder_text

SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')
MAX_STEPS = {'libero_spatial': 220, 'libero_object': 280, 'libero_goal': 300, 'libero_10': 520}
# 2026-10-04 GR00T 16-step LIBERO variant (bundle runs/g16lad-eval-bundle-h16 only): LADDER_EXEC_STEPS rows of every chunk
# are executed and any chunk with at least that many rows (7 columns) is accepted; unset = the old behaviour exactly
# (10-row chunks, first 5 executed).
EXEC_STEPS = int(os.environ['LADDER_EXEC_STEPS']) if os.environ.get('LADDER_EXEC_STEPS') else None
# L5S (control): the L5 text rendered from the annotation of the episode's first policy call, never updated.
# L5N: information-free L5-length control text (ladder_text), constant per task.
# L5X (control): L5 layout with every current-state fact made false (ladder_text.render_false_state).
# PS/PL/PR/PI: information-free filler levels (ladder-text-v3), constant per task.
CONDITIONS = ('L0', 'L1', 'L2', 'L3', 'L4', 'L5', 'SWAP', 'L5S', 'L5N', 'L5X', 'PS', 'PL', 'PR', 'PI')


def episode_key(suite, task, init, condition):
    return '%s-task%02d-init%02d-%s' % (suite, task, init, condition)


def condition_text(condition, instruction, swap_instruction, annotation):
    if condition == 'SWAP':
        return swap_instruction
    if condition == 'L5S':
        return ladder_text.render('L5', instruction, annotation)
    if condition == 'L5X':
        return ladder_text.render_false_state(instruction, annotation)
    return ladder_text.render(condition, instruction, annotation)


def connect(official, args):
    """pilot.connect_client with a configurable model identity (official or published ladder checkpoint)."""
    import urllib.request
    expiry = time.monotonic() + args.connect_timeout
    if args.port_file:
        # Job-local port file written by policy_serving once the server listens on its own port.
        while not args.port_file.is_file():
            if args.server_pid and not os.path.exists('/proc/%d' % args.server_pid):
                raise pilot.PilotError('Policy server process exited before listening', 6)
            if time.monotonic() > expiry:
                raise pilot.PilotError('Policy server did not publish its port: %s' % args.port_file)
            time.sleep(2)
        published = json.loads(args.port_file.read_text())
        if args.expect_instance and published.get('instance_id') != args.expect_instance:
            raise pilot.PilotError('Port file belongs to another server instance', 6)
        args.port = int(published['port'])
    url = 'http://%s:%d/healthz' % (args.host, args.port)
    while True:
        try:
            with urllib.request.urlopen(url, timeout=3) as response:
                if response.status == 200:
                    break
        except Exception:
            pass
        if time.monotonic() > expiry:
            raise pilot.PilotError('Policy health endpoint did not become ready: ' + url)
        time.sleep(2)
    with pilot.deadline(args.request_timeout):
        client = official._websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    metadata = client.get_server_metadata()
    audit = metadata.get('context_vla', {})
    # pi05_libero serving (all ladder checkpoints) has no state in the prompt; LADDER_DISCRETE_STATE_INPUT=1 is set
    # only for the pi05_base zero-shot rerun in its native pretraining format (state discretized into the prompt).
    discrete = os.environ.get('LADDER_DISCRETE_STATE_INPUT') == '1'
    if (audit.get('protocol') != PROTOCOL_VERSION or audit.get('config') != args.expect_config
            or audit.get('weights_frozen') is not True or audit.get('discrete_state_input') is not discrete
            or audit.get('action_horizon') != 10 or audit.get('max_token_len') != 200):
        raise pilot.PilotError('Unexpected policy server identity: %s' % json.dumps(audit, sort_keys=True), 6)
    if args.expect_instance and audit.get('instance_id') != args.expect_instance:
        raise pilot.PilotError('Connected to another policy server instance: %s' % audit.get('instance_id'), 6)
    if args.expect_run and (audit.get('run_id') != args.expect_run or audit.get('step') != args.expect_step):
        raise pilot.PilotError('Server checkpoint differs from the shard: %s' % json.dumps(audit, sort_keys=True), 6)
    return client, metadata


def run_episode(official, client, env, suite, task, init, global_task, instruction, swap_instruction,
                condition, initial_state, args, attempt, paired_states):
    np = official.np
    key = episode_key(suite, task, init, condition)
    stem = '%s-attempt%03d' % (key, attempt)
    trace_path = args.output_dir / 'traces' / (stem + '.jsonl')
    video_path = args.output_dir / 'videos' / (stem + '.mp4')
    pair_key = '%d:%d' % (global_task, init)
    env_seed = stable_seed('environment', args.seed, global_task, init)
    started = time.perf_counter()
    row = {'episode_key': key, 'suite': suite, 'suite_task_id': task, 'task_id': global_task, 'init_id': init,
           'condition': condition, 'attempt': attempt, 'started_at': pilot.utc_now(), 'instruction': instruction,
           'experiment_seed': args.seed, 'env_seed': env_seed,
           'initial_state_sha256': hashlib.sha256(np.asarray(initial_state).tobytes()).hexdigest(),
           'trace': str(trace_path.relative_to(args.output_dir)), 'video': str(video_path.relative_to(args.output_dir)),
           'status': 'error', 'success': False, 'artifact_complete': False, 'control_steps': 0,
           'policy_calls': 0, 'producer_ms': 0.0, 'policy_wall_ms': 0.0}
    if EXEC_STEPS is not None:
        row['exec_steps'] = EXEC_STEPS
    writer = None
    frame_count = 0
    error_code = 0
    diagnostics = pilot.EpisodeDiagnostics(key, args)
    try:
        np.random.seed(env_seed)
        random.seed(env_seed)
        env.seed(env_seed)
        with pilot.deadline(args.request_timeout):
            with diagnostics.measure('env_reset'):
                env.reset()
            settle_states = pilot.capture_reset_state(np, env, 'post_reset')
            with diagnostics.measure('set_init_state'):
                obs = env.set_init_state(initial_state)
        settle_states.update(pilot.capture_reset_state(np, env, 'restored'))
        if args.renderer_every_episode or attempt == 1 and init == args.inits[0]:
            graphics = pilot.renderer_diagnostics()
            graphics_path = args.output_dir / 'diagnostics' / (stem + '-renderer.json')
            pilot.atomic_json(graphics_path, graphics)
            row['renderer_diagnostic'] = str(graphics_path.relative_to(args.output_dir))
            if args.require_nvidia and 'NVIDIA' not in str(graphics.get('GL_RENDERER', '')):
                raise pilot.PilotError('Renderer is not NVIDIA: %s' % graphics.get('GL_RENDERER'), 6)
            if args.require_renderer and args.require_renderer not in str(graphics.get('GL_RENDERER', '')):
                raise pilot.PilotError('Renderer is not %s: %s' % (args.require_renderer, graphics.get('GL_RENDERER')), 6)
        control = {'protocol': PROTOCOL_VERSION, 'episode_key': key, 'command': 'reset'}
        client.reset()
        with pilot.deadline(args.request_timeout):
            reset_reply = client.infer({pilot.CONTROL_KEY: control})
        if reset_reply.get('context_audit', {}).get('reset') is not True:
            raise pilot.PilotError('Server did not acknowledge episode reset', 6)
        diagnostics.append(trace_path, {'event': 'reset', 'reply': reset_reply})
        for settle_step in range(10):
            with diagnostics.measure('settle_step'):
                obs, _, _, _ = env.step(official.LIBERO_DUMMY_ACTION)
            settle_states.update(pilot.capture_reset_state(np, env, 'after_step_%02d' % settle_step))
        initial_observation = pilot.prepare_policy_observation(official, obs)
        img, wrist_img, policy_state = initial_observation
        for name, value in (('image', img), ('wrist_image', wrist_img)):
            digest = hashlib.sha256(value.tobytes())
            row['initial_' + name + '_sha256'] = digest.hexdigest()
            settle_states['after_step_09__' + name + '_sha256'] = np.frombuffer(digest.digest(), dtype=np.uint8)
        settle_states['after_step_09__policy_state'] = policy_state.copy()
        pairing_digest = pilot.reset_state_digest(settle_states, 'after_step_09')
        row['pairing_state_sha256'] = pairing_digest
        previous = paired_states.get(pair_key)
        state_path = args.output_dir / 'diagnostics' / (stem + '-settle.npz')
        pilot.save_settle_states(np, state_path, settle_states)
        row['settle_states'] = str(state_path.relative_to(args.output_dir))
        row['settle_states_sha256'] = pilot.sha_file(state_path)
        diagnostics.append(trace_path, {'event': 'settled_state', 'pair_key': pair_key, 'pairing_sha256': pairing_digest,
                                        'anchor_sha256': previous, 'matches_anchor': previous in (None, pairing_digest)})
        if previous is not None and previous != pairing_digest:
            raise pilot.PilotError('Initial state differs across paired conditions: ' + pair_key, 5)
        paired_states[pair_key] = pairing_digest
        action_plan = collections.deque()
        frozen_annotation = None
        recent_step_ms = collections.deque(maxlen=50)
        done = False
        writer = official.imageio.get_writer(str(video_path), fps=10)
        for step in range(args.max_steps_override or MAX_STEPS[suite]):
            if not action_plan:
                diagnostics.finish_chunk()
                diagnostics.begin_chunk(row['policy_calls'])
            diagnostics.step = step
            img, wrist_img, policy_state = (initial_observation if step == 0
                                            else pilot.prepare_policy_observation(official, obs))
            writer.append_data(img)
            frame_count += 1
            if not action_plan:
                annotation = None
                if condition in ('L4', 'L5', 'L5X') or (condition == 'L5S' and frozen_annotation is None):
                    produced = time.perf_counter()
                    from posttrain_context import produce
                    annotation = produce(env, obs)
                    row['producer_ms'] += (time.perf_counter() - produced) * 1000
                    if condition == 'L5S':
                        frozen_annotation = annotation
                elif condition == 'L5S':
                    annotation = frozen_annotation
                prompt = condition_text(condition, instruction, swap_instruction, annotation)
                chunk = row['policy_calls']
                element = {'observation/image': img, 'observation/wrist_image': wrist_img,
                           'observation/state': policy_state, 'prompt': prompt,
                           pilot.CONTROL_KEY: {'protocol': PROTOCOL_VERSION, 'episode_key': key, 'command': 'infer',
                                               'experiment_seed': args.seed, 'task_id': global_task,
                                               'init_id': init, 'chunk_index': chunk}}
                diagnostics.append(trace_path, {'event': 'policy_request', 'step': step, 'chunk_index': chunk,
                                                'condition': condition, 'prompt': prompt,
                                                'annotation': annotation, 'state': policy_state.tolist()})
                infer_started = time.perf_counter()
                with pilot.deadline(args.request_timeout):
                    with diagnostics.measure('policy'):
                        result = client.infer(element)
                wall_ms = (time.perf_counter() - infer_started) * 1000
                audit = result.get('context_audit', {})
                action_chunk = np.asarray(result['actions']) if 'actions' in result else None
                diagnostics.append(trace_path, {'event': 'policy_response', 'step': step, 'chunk_index': chunk,
                                                'context_audit': {k: audit.get(k) for k in ('prompt', 'tokens_before_truncation',
                                                                                            'truncated', 'noise_seed', 'noise_sha256')},
                                                'wall_ms': wall_ms, 'actions': pilot.actions_for_trace(action_chunk),
                                                'error': result.get('error')})
                if audit.get('truncated') or result.get('error') == 'prompt_truncated':
                    raise pilot.PilotError('Prompt truncated', 4)
                if result.get('error'):
                    raise pilot.PilotError('Policy adapter error: ' + str(result['error']))
                if audit.get('episode_key') != key or audit.get('chunk_index') != chunk or audit.get('prompt') != prompt:
                    raise pilot.PilotError('Missing/mismatched policy input attestation', 6)
                if audit.get('noise_seed') != stable_seed(args.seed, global_task, init, chunk):
                    raise pilot.PilotError('Noise pairing failed', 5)
                bad_shape = (action_chunk.shape != (10, 7) if EXEC_STEPS is None else
                             (action_chunk.ndim != 2 or action_chunk.shape[1] != 7 or action_chunk.shape[0] < EXEC_STEPS)) \
                    if action_chunk is not None else True
                if action_chunk is None or bad_shape or not np.isfinite(action_chunk).all():
                    raise pilot.PilotError('Invalid action chunk')
                action_plan.extend(action_chunk[:EXEC_STEPS or 5])
                row['policy_calls'] += 1
                row['policy_wall_ms'] += wall_ms
                row['max_prompt_tokens'] = max(row.get('max_prompt_tokens', 0), audit['tokens_before_truncation'])
            action = action_plan.popleft()
            step_started = time.perf_counter()
            with diagnostics.measure('env_step'):
                obs, reward, done, info = env.step(action.tolist())
            recent_step_ms.append((time.perf_counter() - step_started) * 1000)
            if (args.max_env_step_ms and len(recent_step_ms) == recent_step_ms.maxlen
                    and sum(recent_step_ms) / len(recent_step_ms) > args.max_env_step_ms):
                # Contended rendering (wave-1: ~2.2 s/step vs ~30 ms) cannot finish a shard; release the GPU.
                raise pilot.PilotError('Simulation too slow: mean env.step %.0f ms over %d steps'
                                       % (sum(recent_step_ms) / len(recent_step_ms), len(recent_step_ms)), 7)
            diagnostics.last_completed_step = step
            row['control_steps'] += 1
            if done:
                break
        row['success'] = bool(done)
        row['status'] = 'completed_success' if done else 'completed_failure'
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
                                            'error': row.get('error')})
            diagnostics.append(args.output_dir / 'episodes.jsonl', row)
        finally:
            diagnostics.close()
    return row, error_code


def summarize(args, scheduled, rows, exit_code, stopped_reason=None):
    complete = completed_keys(rows, args.output_dir)
    latest = {r['episode_key']: r for r in rows if r['episode_key'] in complete}
    table = {}
    for suite, task, init, condition in scheduled:
        k = episode_key(suite, task, init, condition)
        cell = table.setdefault(suite, {}).setdefault(condition, {'completed': 0, 'successes': 0})
        if k in latest:
            cell['completed'] += 1
            cell['successes'] += int(latest[k]['success'])
    summary = {'updated_at': pilot.utc_now(), 'planned_episodes': len(scheduled),
               'completed_episodes': sum(episode_key(*s) in latest for s in scheduled),
               'error_attempts': sum(r['status'] == 'error' for r in rows), 'by_suite_condition': table,
               'exit_code': exit_code, 'stopped_reason': stopped_reason}
    summary['complete'] = summary['completed_episodes'] == len(scheduled)
    pilot.atomic_json(args.output_dir / 'summary.json', summary)
    return summary


def run(args):
    official = pilot.load_official(args.openpi_root)
    np = official.np
    benchmark = official.benchmark.get_benchmark_dict()
    scheduled, contexts = [], {}
    for suite, task in args.tasks:
        spec = benchmark[suite](task_order_index=0)
        instruction = spec.get_task(task).language
        swap = spec.get_task((task + 1) % spec.n_tasks).language
        if instruction not in ladder_text.TASKS or swap not in ladder_text.TASKS:
            raise pilot.PilotError('Task text not in the ladder table: %s / %s' % (instruction, swap), 6)
        states = spec.get_task_init_states(task)
        if len(states) <= max(args.inits):
            raise pilot.PilotError('Too few initial states: %s %d' % (suite, task), 6)
        contexts[(suite, task)] = (spec.get_task(task), instruction, swap, states,
                                   SUITES.index(suite) * 10 + task)
        for init in args.inits:
            for condition in args.conditions:
                scheduled.append((suite, task, init, condition))
    client, metadata = connect(official, args)
    root = pathlib.Path(__file__).resolve().parent
    spec = json.loads(json.dumps({
        'protocol': PROTOCOL_VERSION, 'evaluation': 'ladder-text-conditions-v1', 'text_version': ladder_text.VERSION,
        'tasks': [[s, t] for s, t in args.tasks], 'inits': args.inits, 'conditions': args.conditions,
        'max_steps': MAX_STEPS, 'max_steps_override': args.max_steps_override, 'experiment_seed': args.seed, 'server_metadata': metadata,
        'render_backend': os.environ.get('MUJOCO_GL'),
        'openpi_commit': pilot.git_revision(args.openpi_root),
        'script_hashes': {p.name: pilot.sha_file(p) for p in (root / 'run_ladder_eval.py', root / 'ladder_text.py',
                          root / 'posttrain_context.py', root / 'libero_conditions.py', root / 'run_libero_condition_pilot.py',
                          root / 'serve_condition_policy.py', root / 'serve_ladder_policy.py', root / 'policy_serving.py',
                          root / 'egl_device_select.py') if p.is_file()},
        'environment_initialization': 'fresh-domain-seeded-before-construction-v2 (same as v8)',
        'swap_rule': 'native instruction of task (i+1) mod n in the same suite',
        'privileged_conditions': ['L4', 'L5', 'L5S', 'L5X'],
        'control_conditions': {'L5S': 'L5 text from the first policy call annotation, held for the whole episode',
                               'L5X': 'L5 text with every current-state fact made false'}}, sort_keys=True))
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
    paired_states = pilot.load_paired_states(rows, args.output_dir)
    exit_code, stopped = 0, None
    deadline = time.monotonic() + args.wall_budget_minutes * 60
    for suite, task, init, condition in scheduled:
        key = episode_key(suite, task, init, condition)
        if key in complete:
            continue
        if time.monotonic() > deadline:
            stopped = 'wall_budget_reached'
            break
        task_obj, instruction, swap, states, global_task = contexts[(suite, task)]
        env, _ = pilot.create_episode_env(official, task_obj, args, global_task, init)
        try:
            attempt = pilot.next_attempt(args.output_dir, key, rows)
            row, exit_code = run_episode(official, client, env, suite, task, init, global_task, instruction, swap,
                                         condition, states[init], args, attempt, paired_states)
        finally:
            env.close()
        rows.append(row)
        summarize(args, scheduled, rows, exit_code)
        logging.info('%s: %s, %d steps', key, row['status'], row['control_steps'])
        if exit_code:
            break
    summary = summarize(args, scheduled, rows, exit_code, stopped)
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary['exit_code']


def parse_tasks(values):
    tasks = []
    for value in values:
        suite, _, ids = value.partition(':')
        if suite not in SUITES:
            raise argparse.ArgumentTypeError('Unknown suite: ' + suite)
        for part in ids.split(','):
            tasks.append((suite, int(part)))
    return tasks


def main():
    faulthandler.enable(all_threads=True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--openpi-root', type=pathlib.Path, required=True)
    p.add_argument('--output-dir', type=pathlib.Path, required=True)
    p.add_argument('--tasks', nargs='+', required=True, help='suite:id[,id...] e.g. libero_goal:0,1,2')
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
    p.add_argument('--require-nvidia', action='store_true')
    p.add_argument('--require-renderer', default='', help='Substring GL_RENDERER must contain, e.g. llvmpipe')
    p.add_argument('--renderer-every-episode', action='store_true')
    p.add_argument('--expect-config', default='pi05_libero', choices=['pi05_libero', 'pi05_ladder'])
    p.add_argument('--expect-run', default='')
    p.add_argument('--expect-step', type=int, default=-1)
    p.add_argument('--port-file', type=pathlib.Path, help='Wait for this job-local file for the server port')
    p.add_argument('--server-pid', type=int, default=0)
    p.add_argument('--expect-instance', default='')
    p.add_argument('--max-env-step-ms', type=float, default=0, help='Stop (exit 7) if 50-step mean env.step exceeds this')
    p.add_argument('--max-steps-override', type=int, default=0, help='Local plumbing tests only; 0 keeps official horizons')
    args = p.parse_args()
    args.tasks = parse_tasks(args.tasks)
    lo, _, hi = args.inits.partition('-')
    args.inits = list(range(int(lo), int(hi or lo) + 1))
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
