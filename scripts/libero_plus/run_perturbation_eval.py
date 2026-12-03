#!/usr/bin/env python3
"""Closed-loop LIBERO-Plus / LIBERO-PRO perturbation evaluation of one policy server; run in the
fork's own isolated sim venv (prepare_libero_plus_envs.sh), Python 3.8.

Deliverable (b) of the evaluation-only integration (the project notes). Adapted
from run_ladder_eval.py: episode/trace/video/summary conventions, pairing-by-settled-state
mechanics, and most of run_libero_condition_pilot.py's episode plumbing (capture_reset_state,
prepare_policy_observation, EpisodeDiagnostics, atomic_json, next_attempt, ...) are reused as-is.
Two axes are generalized:

  * `condition` (text level, L0-L5/SWAP/...) becomes a single --text-level fixed for the whole
    shard: one shard always serves one checkpoint, evaluated at its own training text level, so
    there is nothing to vary within a run (one server per
    checkpoint). L4/L5/L5N all still call the project's own posttrain_context.produce()
    oracle against whatever environment this shard actually built -- perturbed or not -- exactly
    as ladder eval does; that is what "the same producer, run against perturbed state" means.
    A1 (ladder-text-v4 action hint, code bundle v6, 2026-10-26) uses the same producer plus the
    gripper position of the same observation, as float32 like the training corpus (current_annotation).
  * `(task, init)` becomes a perturbation cell read from --perturbations (JSON list; see
    build_libero_plus_cells.py / build_libero_pro_cells.py). A cell is either `mode: benchmark`
    (suite + 0-based task_id into that fork's own registered benchmark, e.g. LIBERO-Plus's
    2000+-task suites) or `mode: direct` (an explicit bddl_path/init_path pair, for LIBERO-PRO's
    unregistered `_temp_x*/_temp_y*` and `_env` perturbations). Every cell carries a stable
    `pairing_key`; pairing across the checkpoints being compared on one cell is by construction
    (every shard that lists the same cell derives env_seed/noise_seed from --seed + that same
    pairing_key; the policy server's integer task_id/init_id are derived from the pairing_key by
    server_pairing_ids()). Each episode row still records pairing_state_sha256 (same field
    run_ladder_eval.py records), so a pairing check across shards can compare that hash the same
    way run_ladder_eval.py compares it in-process for same-process conditions; no results-analysis
    script exists yet in this integration (out of scope for the deliverables here), so that
    comparison is not yet automated.

Exit codes follow run_libero_condition_pilot.py (PilotError.exit_code; default 2).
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
from common import ensure_libero_config, libero_plus_task_texts, render_with_display_text, training_vocab, vocab_check

MAX_STEPS_BY_SUITE = {'libero_spatial': 220, 'libero_object': 280, 'libero_goal': 300, 'libero_10': 520}
TEXT_LEVELS = ('L0', 'L1', 'L2', 'L3', 'L4', 'L5', 'L5N', 'PS', 'PL', 'PR', 'PI', 'A1')
NEEDS_ANNOTATION = ('L4', 'L5', 'A1')
# The action hint also reads the gripper position. Training took it from the corpus state (float32, state[:, :3] in
# add_ladder_levels_v4.py), so the online value is cast to float32 too: the same simulator state gives the same text.
NEEDS_GRIPPER = ('A1',)


def base_suite(cell):
    return cell.get('base_suite') or cell.get('suite', '').split('_temp_')[0].split('_env')[0].split('_swap')[0]


def resolve_max_steps(cell, override):
    if override:
        return override
    if cell.get('max_steps'):
        return cell['max_steps']
    return MAX_STEPS_BY_SUITE.get(base_suite(cell), 300)


def build_env(official, cell, camera_size, seed):
    """(env, canonical_instruction, display_text, init_states|None, bddl_path) for a benchmark- or
    direct-mode perturbation cell. canonical_instruction is what ladder_text needs for Scene:/
    Progress: formatting; display_text is what the policy is actually shown -- the two differ only
    for a LIBERO-Plus Language Instructions cell (see common.libero_plus_task_texts)."""
    from libero.libero.envs import OffScreenRenderEnv
    from libero.libero.benchmark import grab_language_from_filename
    official.np.random.seed(seed)
    random.seed(seed)
    if cell['mode'] == 'benchmark':
        from libero.libero import benchmark, get_libero_path
        b = benchmark.get_benchmark_dict()[cell['suite']](task_order_index=0)
        task = b.get_task(cell['task_id'])
        bddl_path = pathlib.Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file
        instruction, display_text = libero_plus_task_texts(task, ladder_text.TASKS)
        states = None
        if cell.get('init_index') is not None:
            states = b.get_task_init_states(cell['task_id'])
    elif cell['mode'] == 'direct':
        bddl_path = pathlib.Path(cell['bddl_path'])
        try:
            instruction = grab_language_from_filename(bddl_path.parent.name, bddl_path.name)
        except TypeError:
            instruction = grab_language_from_filename(bddl_path.name)
        display_text = instruction  # LIBERO-PRO position/environment cells keep the file name, so
        states = None               # task.language is already the canonical training instruction.
        if cell.get('init_path') and cell.get('init_index') is not None:
            import torch
            states = torch.load(cell['init_path'])
    else:
        raise pilot.PilotError('Unknown cell mode: ' + cell['mode'], 6)
    env = OffScreenRenderEnv(bddl_file_name=str(bddl_path), camera_heights=camera_size, camera_widths=camera_size)
    return env, instruction, display_text, states, str(bddl_path)


def connect(official, args):
    """run_ladder_eval.py's own connect() (not pilot.connect_client, which has no --port-file/
    --expect-run/--expect-step support): a co-located cluster job's shards share the host network
    namespace, so the server binds an OS-assigned port and publishes {port, pid, instance_id} to
    a job-local file (policy_serving.serve) rather than a fixed port."""
    import urllib.request
    expiry = time.monotonic() + args.connect_timeout
    if args.port_file:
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
    if (audit.get('protocol') != PROTOCOL_VERSION or audit.get('config') != args.expect_config
            or audit.get('weights_frozen') is not True or audit.get('discrete_state_input') is not False
            or audit.get('action_horizon') != 10 or audit.get('max_token_len') != 200):
        raise pilot.PilotError('Unexpected policy server identity: %s' % json.dumps(audit, sort_keys=True), 6)
    if args.expect_instance and audit.get('instance_id') != args.expect_instance:
        raise pilot.PilotError('Connected to another policy server instance: %s' % audit.get('instance_id'), 6)
    if args.expect_run and (audit.get('run_id') != args.expect_run or audit.get('step') != args.expect_step):
        raise pilot.PilotError('Server checkpoint differs from the shard: %s' % json.dumps(audit, sort_keys=True), 6)
    return client, metadata


def current_annotation(text_level, env, obs):
    """posttrain_context.produce() of this observation; the action hint adds the float32 gripper position."""
    from posttrain_context import produce
    annotation = produce(env, obs)
    if text_level in NEEDS_GRIPPER:
        import numpy
        eef = numpy.asarray(obs['robot0_eef_pos'], dtype=numpy.float32)
        annotation = dict(annotation, eef_pos=[float(v) for v in eef])
    return annotation


def perturbation_text(text_level, instruction, display_text, annotation):
    if text_level in NEEDS_ANNOTATION and annotation is None:
        raise pilot.PilotError(text_level + ' requires a current-state annotation', 6)
    return render_with_display_text(ladder_text, text_level, instruction, display_text, annotation)


def server_pairing_ids(cell):
    """(task_id, init_id) integers for the policy server's noise seed.

    The real servers (serve_condition_policy.ConditionPolicy, also used by serve_ladder_policy.py) seed each
    chunk's noise with stable_seed(experiment_seed, task_id, init_id, chunk_index) over integers. A perturbation
    cell has no benchmark-wide integer ids, so both come from its pairing_key: identical for every checkpoint
    evaluated on the cell, which is all the pairing needs (dummy_perturbation_server.py used the key directly).
    """
    return int(hashlib.sha256(cell['pairing_key'].encode('utf-8')).hexdigest()[:8], 16), 0


def episode_key(cell, attempt_scope):
    return '%s-%s' % (cell['pairing_key'], attempt_scope)


def run_episode(official, client, env, cell, instruction, display_text, states, args, attempt, vocab):
    np = official.np
    key = episode_key(cell, args.model_id)
    stem = '%s-attempt%03d' % (key, attempt)
    trace_path = args.output_dir / 'traces' / (stem + '.jsonl')
    video_path = args.output_dir / 'videos' / (stem + '.mp4')
    env_seed = stable_seed('environment', args.seed, cell['pairing_key'], 0)
    started = time.perf_counter()
    row = {'episode_key': key, 'pairing_key': cell['pairing_key'], 'family': cell.get('family'),
           'model_id': args.model_id, 'text_level': args.text_level, 'attempt': attempt,
           'started_at': pilot.utc_now(), 'instruction': instruction, 'display_text': display_text,
           'experiment_seed': args.seed,
           'env_seed': env_seed, 'trace': str(trace_path.relative_to(args.output_dir)),
           'video': str(video_path.relative_to(args.output_dir)), 'status': 'error', 'success': False,
           'artifact_complete': False, 'control_steps': 0, 'policy_calls': 0, 'producer_ms': 0.0,
           'policy_wall_ms': 0.0, 'cell': cell}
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
                obs = env.reset()
            settle_states = pilot.capture_reset_state(np, env, 'post_reset')
            if states is not None and cell.get('init_index') is not None:
                with diagnostics.measure('set_init_state'):
                    obs = env.set_init_state(states[cell['init_index']])
        settle_states.update(pilot.capture_reset_state(np, env, 'restored'))
        if args.require_nvidia or args.require_renderer:
            graphics = pilot.renderer_diagnostics()
            if args.require_nvidia and 'NVIDIA' not in str(graphics.get('GL_RENDERER', '')):
                raise pilot.PilotError('Renderer is not NVIDIA: %s' % graphics.get('GL_RENDERER'), 6)
            if args.require_renderer and args.require_renderer not in str(graphics.get('GL_RENDERER', '')):
                raise pilot.PilotError('Renderer is not %s: %s' % (args.require_renderer, graphics.get('GL_RENDERER')), 6)
        ok_vocab, unknown = vocab_check(env.env, vocab)
        row['vocab_ok'] = ok_vocab
        row['vocab_unknown_names'] = unknown
        # A cell may override the shard-level default: environment-perturbation cells legitimately
        # rename a goal region that embeds the source table's name (the project notes
        # section 3), so build_libero_pro_cells.py marks only those 'warn'; every other cell stays
        # at the shard's own --vocab-check (default 'fail').
        if not ok_vocab and cell.get('vocab_check', args.vocab_check) == 'fail':
            raise pilot.PilotError('Goal entities outside training vocabulary: %s' % unknown, 6)
        pair_task, pair_init = server_pairing_ids(cell)
        row['server_pairing_ids'] = [pair_task, pair_init]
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
        pairing_digest = pilot.reset_state_digest(settle_states, 'after_step_09')
        row['pairing_state_sha256'] = pairing_digest
        state_path = args.output_dir / 'diagnostics' / (stem + '-settle.npz')
        pilot.save_settle_states(np, state_path, settle_states)
        row['settle_states'] = str(state_path.relative_to(args.output_dir))
        diagnostics.append(trace_path, {'event': 'settled_state', 'pairing_sha256': pairing_digest})
        action_plan = collections.deque()
        recent_step_ms = collections.deque(maxlen=50)
        done = False
        writer = official.imageio.get_writer(str(video_path), fps=10)
        max_steps = resolve_max_steps(cell, args.max_steps_override)
        for step in range(max_steps):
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
                if args.text_level in NEEDS_ANNOTATION:
                    produced = time.perf_counter()
                    try:
                        annotation = current_annotation(args.text_level, env, obs)
                    except ValueError as error:
                        if not str(error).startswith('Invalid projected goal entity'):
                            raise
                        # A goal object left the scene (it projects behind the agentview camera): no context text exists
                        # for this state and the task can no longer be completed. End the episode as a failure, flagged,
                        # instead of stopping this runner's remaining cells.
                        row['context_invalid'] = {'step': step, 'message': str(error)}
                        break
                    row['producer_ms'] += (time.perf_counter() - produced) * 1000
                prompt = perturbation_text(args.text_level, instruction, display_text, annotation)
                chunk = row['policy_calls']
                element = {'observation/image': img, 'observation/wrist_image': wrist_img,
                           'observation/state': policy_state, 'prompt': prompt,
                           pilot.CONTROL_KEY: {'protocol': PROTOCOL_VERSION, 'episode_key': key, 'command': 'infer',
                                               'experiment_seed': args.seed, 'pairing_key': cell['pairing_key'],
                                               'task_id': pair_task, 'init_id': pair_init, 'chunk_index': chunk}}
                diagnostics.append(trace_path, {'event': 'policy_request', 'step': step, 'chunk_index': chunk,
                                                'prompt': prompt, 'annotation': annotation})
                infer_started = time.perf_counter()
                with pilot.deadline(args.request_timeout):
                    with diagnostics.measure('policy'):
                        result = client.infer(element)
                wall_ms = (time.perf_counter() - infer_started) * 1000
                audit = result.get('context_audit', {})
                action_chunk = np.asarray(result['actions']) if 'actions' in result else None
                diagnostics.append(trace_path, {'event': 'policy_response', 'step': step, 'chunk_index': chunk,
                                                'wall_ms': wall_ms, 'actions': pilot.actions_for_trace(action_chunk),
                                                'error': result.get('error')})
                if audit.get('truncated') or result.get('error') == 'prompt_truncated':
                    raise pilot.PilotError('Prompt truncated', 4)
                if result.get('error'):
                    raise pilot.PilotError('Policy adapter error: ' + str(result['error']))
                if audit.get('episode_key') != key or audit.get('chunk_index') != chunk or audit.get('prompt') != prompt:
                    raise pilot.PilotError('Missing/mismatched policy input attestation', 6)
                if audit.get('noise_seed') != stable_seed(args.seed, pair_task, pair_init, chunk):
                    raise pilot.PilotError('Noise pairing failed', 5)
                if action_chunk is None or action_chunk.shape != (10, 7) or not np.isfinite(action_chunk).all():
                    raise pilot.PilotError('Invalid action chunk')
                action_plan.extend(action_chunk[:5])
                row['policy_calls'] += 1
                row['policy_wall_ms'] += wall_ms
                row['max_prompt_tokens'] = max(row.get('max_prompt_tokens', 0), audit.get('tokens_before_truncation', 0))
            action = action_plan.popleft()
            step_started = time.perf_counter()
            with diagnostics.measure('env_step'):
                obs, reward, done, info = env.step(action.tolist())
            recent_step_ms.append((time.perf_counter() - step_started) * 1000)
            if (args.max_env_step_ms and len(recent_step_ms) == recent_step_ms.maxlen
                    and sum(recent_step_ms) / len(recent_step_ms) > args.max_env_step_ms):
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
            diagnostics.append(trace_path, {'event': 'episode_end', 'status': row['status'], 'success': row['success']})
            diagnostics.append(args.output_dir / 'episodes.jsonl', row)
        finally:
            diagnostics.close()
    return row, error_code


def summarize(args, scheduled, rows, exit_code, stopped_reason=None):
    complete = completed_keys(rows, args.output_dir)
    latest = {r['episode_key']: r for r in rows if r['episode_key'] in complete}
    table = {}
    for cell in scheduled:
        key = episode_key(cell, args.model_id)
        entry = table.setdefault(cell.get('family', 'unknown'), {'completed': 0, 'successes': 0, 'vocab_flagged': 0})
        if key in latest:
            entry['completed'] += 1
            entry['successes'] += int(latest[key]['success'])
            entry['vocab_flagged'] += int(latest[key].get('vocab_ok') is False)
    summary = {'updated_at': pilot.utc_now(), 'planned_episodes': len(scheduled),
               'completed_episodes': sum(episode_key(c, args.model_id) in latest for c in scheduled),
               'error_attempts': sum(r['status'] == 'error' for r in rows), 'by_family': table,
               'exit_code': exit_code, 'stopped_reason': stopped_reason}
    summary['complete'] = summary['completed_episodes'] == len(scheduled)
    pilot.atomic_json(args.output_dir / 'summary.json', summary)
    return summary


def run(args):
    # Must happen before the first `import libero.libero` anywhere in this process -- including
    # transitively, inside pilot.load_official()'s exec of examples/libero/main.py -- since that
    # module reads LIBERO_CONFIG_PATH at import time and, without a config file already there,
    # both forks block on an interactive prompt neither vanilla LIBERO nor this process has (see
    # the project notes).
    ensure_libero_config(args.fork_repo_root, args.libero_config_dir)
    os.environ['LIBERO_CONFIG_PATH'] = str(args.libero_config_dir)
    official = pilot.load_official(args.openpi_root)
    vocab = training_vocab()
    cells = json.loads(args.perturbations.read_text())
    for cell in cells:
        if 'pairing_key' not in cell:
            raise pilot.PilotError('Perturbation cell missing pairing_key', 6)
    client, metadata = connect(official, args)
    root = pathlib.Path(__file__).resolve().parent
    spec = json.loads(json.dumps({
        'protocol': PROTOCOL_VERSION, 'evaluation': 'libero-plus-pro-perturbation-eval-v1',
        'text_level': args.text_level, 'model_id': args.model_id, 'fork_repo_root': str(args.fork_repo_root),
        'perturbations_sha256': pilot.sha_file(args.perturbations), 'experiment_seed': args.seed,
        'server_metadata': metadata, 'render_backend': os.environ.get('MUJOCO_GL'),
        'script_hashes': {p.name: pilot.sha_file(p) for p in (root / 'run_perturbation_eval.py', root / 'common.py',
                          root.parent / 'ladder_text.py', root.parent / 'posttrain_context.py',
                          root.parent / 'libero_conditions.py', root.parent / 'run_libero_condition_pilot.py')
                          if p.is_file()},
        'vocab_check': args.vocab_check}, sort_keys=True))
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
    for cell in cells:
        key = episode_key(cell, args.model_id)
        if key in complete:
            continue
        if time.monotonic() > deadline:
            stopped = 'wall_budget_reached'
            break
        env, instruction, display_text, states, bddl_path = build_env(
            official, cell, args.camera_size, stable_seed('environment', args.seed, cell['pairing_key'], 0))
        try:
            attempt = pilot.next_attempt(args.output_dir, key, rows)
            row, exit_code = run_episode(official, client, env, cell, instruction, display_text, states,
                                         args, attempt, vocab)
        finally:
            env.close()
        rows.append(row)
        summarize(args, cells, rows, exit_code)
        logging.info('%s: %s, %d steps', key, row['status'], row['control_steps'])
        if exit_code:
            break
    summary = summarize(args, cells, rows, exit_code, stopped)
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary['exit_code']


def main():
    faulthandler.enable(all_threads=True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--openpi-root', type=pathlib.Path, required=True)
    p.add_argument('--fork-repo-root', type=pathlib.Path, required=True)
    p.add_argument('--libero-config-dir', type=pathlib.Path, required=True)
    p.add_argument('--output-dir', type=pathlib.Path, required=True)
    p.add_argument('--perturbations', type=pathlib.Path, required=True)
    p.add_argument('--text-level', required=True, choices=TEXT_LEVELS)
    p.add_argument('--model-id', required=True, help='label recorded in each episode row, e.g. lad0926-L5-d100-s0-k29999')
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--connect-timeout', type=float, default=1800)
    p.add_argument('--request-timeout', type=float, default=300)
    p.add_argument('--wall-budget-minutes', type=float, default=150)
    p.add_argument('--camera-size', type=int, default=256)
    p.add_argument('--require-nvidia', action='store_true')
    p.add_argument('--require-renderer', default='')
    p.add_argument('--expect-config', default='pi05_libero', choices=['pi05_libero', 'pi05_ladder'])
    p.add_argument('--expect-run', default='')
    p.add_argument('--expect-step', type=int, default=-1)
    p.add_argument('--port-file', type=pathlib.Path)
    p.add_argument('--server-pid', type=int, default=0)
    p.add_argument('--expect-instance', default='')
    p.add_argument('--max-env-step-ms', type=float, default=0)
    p.add_argument('--max-steps-override', type=int, default=0)
    p.add_argument('--vocab-check', default='fail', choices=['fail', 'warn'],
                   help='fail: raise if a cell\'s goal entities are outside the training vocabulary (default)')
    args = p.parse_args()
    args.openpi_root = args.openpi_root.resolve()
    args.fork_repo_root = args.fork_repo_root.resolve()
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
