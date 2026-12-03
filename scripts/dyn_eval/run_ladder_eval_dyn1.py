#!/usr/bin/env python3
"""Closed-loop LIBERO evaluation of text conditions; run in the Python 3.8 sim env.

Serves any shard of (suite, task, init, condition). Conditions are ladder levels
L0-L5 rendered by ladder_text from the same current-state producer used for the
training corpus, plus SWAP: the native instruction of the next task in the same
suite. Each episode builds a fresh, pre-seeded environment; conditions of one
(task, init) are paired on initial state, images and policy noise exactly as
in the frozen v8 pilot. Exit codes follow run_libero_condition_pilot.py.

dyn1 (2026-10-26, Context-for-VLA; experiments libero-long-training and libero-primitive-order): this file is the
ladder v5 overlay runner (scripts/w8/libero/make_ladder_v5_overlay.py applied to scripts/run_ladder_eval.py sha256
03887ace..., overlay sha256 c6cee6ed...) plus the changes below; it is installed as scripts/run_ladder_eval.py in the
dyn1 eval bundles (scripts/dyn_eval/build_dyn_eval_bundles.py) and nowhere else. Every condition of the v5 runner keeps
its text and code path; additions:
  * state probes of the C[0,2,5,10,11,12] (L5) runs, libero_dyn_probes.py: L5W (legal wrong value from a donor
    frame), L5T (stale, 50 steps), L5FS / L5FP / L5FH (one field from the donor), L5XV (every fact inverted, from the
    observed annotation; diagnostic), L5Z (the frame's fields with every value 'none'). They keep the observed-annotation
    memory of the v5 levels, compute the correct L5 text every frame and log, per policy call, the served text, the
    correct text, the donor and whether they are equal, and per episode the share of calls / frames whose served text
    differs from the correct one (episodes.jsonl 'dyn_probe').
  * GSWAP (instruction runs): libero_goal only; the instruction of another libero_goal task whose goal is reachable in
    the scene and not satisfied at the settled start (dyn_assets/goal-swap-pairs-v1.json, build_swap_pairs.py: the
    target of (task, init) is the init-th valid target in suite order, cyclically). Both goals are evaluated every
    frame; the episode does not stop at the original goal and ends when the new goal holds or at the horizon;
    'success' stays the original task's (as SWAP), episodes.jsonl 'gswap' has both first-satisfied frames and the
    first interaction.
  * every condition: simulator annotations of every frame (libero_sim_annotations.py; goal predicates, held objects,
    fixture joints, contacts, first interactions; libero_goal episodes also the goals of all ten libero_goal tasks),
    written to the trace as 'sim_frames' events (one per chunk) and summarized in episodes.jsonl 'sim_annotations';
    never sent to the policy. The parsed BDDL goal must equal ladder_text.TASKS (predicate identity, exit 6 otherwise);
    ladder_text is the dyn1 copy (name() never raises; unmapped objects logged).
  * the format levels of libero-text-format (S1j JSON / S1c code; datasets/ladder-20260926-v6-formats), exactly as
    the formats overlay renders them (scripts/w8/libero/make_ladder_formats_overlay.py, sha256 cae1684d...: L5J / L5B
    join the v5 levels and render ladder_text_formats.render(level, instruction, the observed annotation); L3J / L3B are
    constant per task), now also in CONDITIONS so the family runners (choices=rle.CONDITIONS) accept them; the probes
    in those formats (L5J* / L5B*: the same donor, history and facts rendered in the run's format) and GSWAPJ / GSWAPB
    (the swapped-in instruction as L3J / L3B).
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
# L5S (control): the L5 text rendered from the annotation of the episode's first policy call, never updated.
# L5N: information-free L5-length control text (ladder_text), constant per task.
# L5X (control): L5 layout with every current-state fact made false (ladder_text.render_false_state).
# PS/PL/PR/PI: information-free filler levels (ladder-text-v3), constant per task.
# ladder-text-v4 (unified template): UPM/A1/A2/A3 read the current state (A* also the gripper position, added to the
# annotation as eef_pos from the same observation); UN/AN and the K dial are constant per task.
CONDITIONS = ('L0', 'L1', 'L2', 'L3', 'L4', 'L5', 'SWAP', 'L5S', 'L5N', 'L5X', 'PS', 'PL', 'PR', 'PI',
              'UPM', 'UN', 'K1', 'K2', 'K5', 'K10', 'A1', 'A2', 'A3', 'AN',
              'L5J', 'L5B', 'L3J', 'L3B',  # libero-text-format levels (ladder_text_formats, as the formats overlay)
              'L5W', 'L5T', 'L5FS', 'L5FP', 'L5FH', 'L5XV', 'L5Z',
              'L5JW', 'L5JT', 'L5JFS', 'L5JFP', 'L5JFH', 'L5JXV', 'L5JZ',
              'L5BW', 'L5BT', 'L5BFS', 'L5BFP', 'L5BFH', 'L5BXV', 'L5BZ',
              'GSWAP', 'GSWAPJ', 'GSWAPB')  # dyn1 probes (module docstring)
STATE_CONDITIONS = ('L4', 'L5', 'L5X', 'UPM', 'A1', 'A2', 'A3')
# ladder v5 (2026-10-18, observed annotations; scripts/w8/libero/make_ladder_v5_overlay.py): L4 / L5 / UPM / A1-A3 from
# the observed annotation (hidden goal entities at their last observed position), as datasets/ladder-20260926-v5.
import numpy as _np_v5  # noqa: E402
import w8_libero_state as _w8_state  # noqa: E402
import w8_libero_obs as _w8_obs  # noqa: E402
V5_LEVELS = _w8_obs.LEVELS
# ladder formats (2026-10-26, S1j JSON / S1c code levels L5J L5B L3J L3B; make_ladder_formats_overlay.py): L5J / L5B render
# from the same observed annotation as L5 (they join the v5 levels); L3J / L3B are constant per task.
import ladder_text_formats as _fmt  # noqa: E402
V5_LEVELS = tuple(V5_LEVELS) + tuple(_fmt.STATE_LEVELS)
# dyn1: the L5 probes keep the same observed-annotation memory as the v5 levels; annotations of every frame.
import libero_dyn_probes as _dyn  # noqa: E402
import libero_sim_annotations as _ann  # noqa: E402
DYN_L5_PROBES = _dyn.L5_PROBES
SWAP_CONDITIONS = tuple(_dyn.SWAP_LEVEL)  # GSWAP, GSWAPJ, GSWAPB
OBSERVED_CONDITIONS = tuple(V5_LEVELS) + tuple(DYN_L5_PROBES)
SWAP_TABLE = pathlib.Path(__file__).resolve().parent / 'dyn_assets' / 'goal-swap-pairs-v1.json'
_SWAPS = {}


def gswap_target(table, suite, task, init):
    """{'task', 'instruction'} swapped into libero_goal (task, init), or None (other suites; no valid target)."""
    if suite != 'libero_goal':
        return None
    targets = table['targets'].get(str(task), {}).get(str(init))
    if targets is None:
        return None
    return {'task': int(targets), 'instruction': table['tasks'][int(targets)]}


def goal_swaps(path=SWAP_TABLE):
    """dyn1 GSWAP table (build_swap_pairs.py): libero_goal task order and the swapped-in task of every (task, init)."""
    if str(path) not in _SWAPS:
        raw = pathlib.Path(path).read_bytes()
        table = json.loads(raw.decode('utf-8'))
        if table.get('version') != 'goal-swap-pairs-v1':
            raise pilot.PilotError('Unexpected goal swap table: %s' % table.get('version'), 6)
        table['sha256'] = hashlib.sha256(raw).hexdigest()
        _SWAPS[str(path)] = table
    return _SWAPS[str(path)]


def episode_key(suite, task, init, condition):
    return '%s-task%02d-init%02d-%s' % (suite, task, init, condition)


def condition_text(condition, instruction, swap_instruction, annotation):
    if condition in _fmt.LEVELS:  # ladder formats overlay: JSON / code (S1c) texts of the same facts
        return _fmt.render(condition, instruction, annotation)
    if condition in SWAP_CONDITIONS:  # dyn1: swap_instruction is the table's target of (task, init), in L3 / L3J / L3B
        return _dyn.swap_text(condition, swap_instruction)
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
                condition, initial_state, args, attempt, paired_states, swap=None):
    """dyn1: swap = {'task': suite task id, 'instruction': ...} of a GSWAP episode (its swap_instruction)."""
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
    writer = None
    frame_count = 0
    error_code = 0
    annotator = probe = None  # dyn1
    sim_frames = []
    ever_done = False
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
        # dyn1: annotations of every frame (frame 0 = this settled start), the GSWAP goal, the L5 probe
        extra_goals = {}
        if suite == 'libero_goal':
            extra_goals.update(('goal:%d' % k, ladder_text.TASKS[ins][3]) for k, ins in enumerate(goal_swaps()['tasks']))
        if condition in SWAP_CONDITIONS:
            if not swap or swap.get('instruction') != swap_instruction:
                raise pilot.PilotError('GSWAP episode without its table target: ' + key, 6)
            extra_goals['swap'] = ladder_text.TASKS[swap['instruction']][3]
        try:
            annotator = _ann.EpisodeAnnotator(env, instruction, extra_goals)
        except ValueError as error:  # parsed goal != ladder_text.TASKS (predicate identity)
            raise pilot.PilotError(str(error), 6)
        if 'swap' in annotator.unreachable:
            raise pilot.PilotError('GSWAP target not in the scene: %s' % annotator.unreachable['swap'], 6)
        sim_frames.append(annotator.observe(0, obs))
        if condition in SWAP_CONDITIONS and annotator.extra_all_first.get('swap') is not None:
            raise pilot.PilotError('GSWAP target goal already holds at the start: ' + key, 6)
        probe = _dyn.EpisodeProbe(condition, instruction) if condition in DYN_L5_PROBES else None
        checked_annotation = False
        action_plan = collections.deque()
        frozen_annotation = None
        v5_emap = v5_mem = v5_frame = None  # ladder v5 overlay: the episode's observed-annotation memory
        recent_step_ms = collections.deque(maxlen=50)
        done = False
        writer = official.imageio.get_writer(str(video_path), fps=10)
        for step in range(args.max_steps_override or MAX_STEPS[suite]):
            if not action_plan:
                diagnostics.finish_chunk()
                diagnostics.begin_chunk(row['policy_calls'])
            diagnostics.step = step
            if condition in OBSERVED_CONDITIONS:  # ladder v5 overlay (+ dyn1 probes): one memory update per frame
                v5_emap = v5_emap or _w8_state.EntityMap(env)
                v5_mem = v5_mem or _w8_obs.ObservedMemory(instruction)
                v5_frame = _w8_state.frame_record(env, obs, v5_emap)
                v5_mem.update(v5_frame)
            if probe is not None:  # dyn1: the correct text of every frame in the run's format (v5 / formats overlay)
                correct_annotation = v5_mem.annotation(
                    v5_frame, [float(v) for v in _np_v5.asarray(obs['robot0_eef_pos'], dtype=_np_v5.float32)],
                    v5_frame['eef_world'])
                correct = probe.record(step, correct_annotation)
            img, wrist_img, policy_state = (initial_observation if step == 0
                                            else pilot.prepare_policy_observation(official, obs))
            writer.append_data(img)
            frame_count += 1
            if not action_plan:
                annotation = None
                probe_info = None
                if probe is not None:  # dyn1: probe text from the frame's correct text and observed annotation
                    annotation = correct_annotation
                elif condition in V5_LEVELS:  # ladder v5 overlay: the observed annotation of this frame
                    produced = time.perf_counter()
                    annotation = v5_mem.annotation(
                        v5_frame, [float(v) for v in _np_v5.asarray(obs['robot0_eef_pos'], dtype=_np_v5.float32)],
                        v5_frame['eef_world'])
                    row['producer_ms'] += (time.perf_counter() - produced) * 1000
                elif condition in STATE_CONDITIONS or (condition == 'L5S' and frozen_annotation is None):
                    produced = time.perf_counter()
                    from posttrain_context import produce
                    annotation = produce(env, obs)
                    if condition in ('A1', 'A2', 'A3'):
                        annotation = dict(annotation, eef_pos=[float(v) for v in obs['robot0_eef_pos']])
                    row['producer_ms'] += (time.perf_counter() - produced) * 1000
                    if condition == 'L5S':
                        frozen_annotation = annotation
                elif condition == 'L5S':
                    annotation = frozen_annotation
                if annotation is not None and not checked_annotation:  # dyn1: fact order + predicate identity
                    try:
                        ladder_text.check_annotation(instruction, annotation, annotator.goal_state)
                    except ValueError as error:
                        raise pilot.PilotError(str(error), 6)
                    checked_annotation = True
                if probe is not None:
                    prompt, probe_info = probe.serve(step, annotation)
                else:
                    prompt = condition_text(condition, instruction, swap_instruction, annotation)
                chunk = row['policy_calls']
                element = {'observation/image': img, 'observation/wrist_image': wrist_img,
                           'observation/state': policy_state, 'prompt': prompt,
                           pilot.CONTROL_KEY: {'protocol': PROTOCOL_VERSION, 'episode_key': key, 'command': 'infer',
                                               'experiment_seed': args.seed, 'task_id': global_task,
                                               'init_id': init, 'chunk_index': chunk}}
                diagnostics.append(trace_path, {'event': 'sim_frames', 'through_step': step, 'frames': sim_frames})
                sim_frames = []
                request = {'event': 'policy_request', 'step': step, 'chunk_index': chunk,
                           'condition': condition, 'prompt': prompt,
                           'annotation': annotation, 'state': policy_state.tolist()}
                if probe is not None:
                    request.update(correct_prompt=correct, probe=probe_info)
                diagnostics.append(trace_path, request)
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
                if action_chunk is None or action_chunk.shape != (10, 7) or not np.isfinite(action_chunk).all():
                    raise pilot.PilotError('Invalid action chunk')
                action_plan.extend(action_chunk[:5])
                row['policy_calls'] += 1
                row['policy_wall_ms'] += wall_ms
                row['max_prompt_tokens'] = max(row.get('max_prompt_tokens', 0), audit['tokens_before_truncation'])
            if probe is not None:
                probe.compare(step)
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
            with diagnostics.measure('sim_annotation'):
                sim_frames.append(annotator.observe(step + 1, obs))
            ever_done = ever_done or bool(done)
            if condition in SWAP_CONDITIONS:  # dyn1: never stop at the original goal; stop once the new goal holds
                if annotator.extra_all_first.get('swap') is not None:
                    break
                continue
            if done:
                break
        if condition in SWAP_CONDITIONS:
            done = ever_done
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
        try:  # dyn1: the remaining annotated frames and the episode summaries (never fail the episode record)
            if sim_frames:
                diagnostics.append(trace_path, {'event': 'sim_frames', 'through_step': row['control_steps'],
                                                'frames': sim_frames})
            if annotator is not None:
                summary = annotator.summary()
                row['sim_annotations'] = summary
                row['unmapped_objects'] = summary['unmapped']
                if condition in SWAP_CONDITIONS and 'swap' in summary.get('extra', {}):
                    new = summary['extra']['swap']
                    row['gswap'] = {'target_suite_task_id': swap['task'], 'target_instruction': swap['instruction'],
                                    'target_goal': new['goals'], 'new_goal_first_frame': new['all_satisfied_first'],
                                    'new_goal_success': new['all_satisfied_first'] is not None,
                                    'original_first_frame': summary['all_satisfied_first'],
                                    'original_success': summary['all_satisfied_first'] is not None,
                                    'first_interaction': summary['first_interaction'],
                                    'first_interaction_relates_new': new['first_interaction_relates'],
                                    'first_interaction_relates_original': summary['first_interaction_goal']}
            if probe is not None:
                row['dyn_probe'] = probe.summary()
        except Exception as error:
            row['dyn1_record_error'] = {'type': type(error).__name__, 'message': str(error),
                                        'traceback': traceback.format_exc()}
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
            if condition in SWAP_CONDITIONS:  # dyn1: the swapped-in goal beside the original task's success
                cell['new_goal_successes'] = cell.get('new_goal_successes', 0) + int(
                    bool((latest[k].get('gswap') or {}).get('new_goal_success')))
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
    swaps = goal_swaps()  # dyn1
    goal_spec = benchmark['libero_goal'](task_order_index=0)
    if [goal_spec.get_task(i).language for i in range(goal_spec.n_tasks)] != swaps['tasks']:
        raise pilot.PilotError('libero_goal task order differs from the goal swap table', 6)
    skipped_gswap = []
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
                if condition in SWAP_CONDITIONS and gswap_target(swaps, suite, task, init) is None:
                    skipped_gswap.append([suite, task, init])  # not libero_goal, or no valid target at this init
                    continue
                scheduled.append((suite, task, init, condition))
    if set(args.conditions) & set(SWAP_CONDITIONS) and not any(s[3] in SWAP_CONDITIONS for s in scheduled):
        logging.warning('GSWAP: no libero_goal (task, init) with a valid target in this shard')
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
        'privileged_conditions': ['L4', 'L5', 'L5S', 'L5X', 'UPM', 'A1', 'A2', 'A3'] + list(_fmt.STATE_LEVELS)
                                 + list(DYN_L5_PROBES),
        'formats_text_version': _fmt.VERSION,
        'control_conditions': {'L5S': 'L5 text from the first policy call annotation, held for the whole episode',
                               'L5X': 'L5 text with every current-state fact made false'},
        'dyn1': {'probes': {c: _dyn.description(c) for c in DYN_L5_PROBES},
                 'gswap': 'libero_goal: the init-th valid target (reachable, not satisfied at the settled start) of '
                          'the goal swap table; both goals every frame; no stop at the original goal',
                 'probe_module': _dyn.VERSION, 'annotation_module': _ann.VERSION, 'text_module': ladder_text.MODULE,
                 'donor_library_sha256': (_dyn.library().sha256 if set(args.conditions) & set(_dyn.DONOR_PROBES)
                                          else None),
                 'goal_swap_table_sha256': swaps['sha256'], 'gswap_skipped': skipped_gswap,
                 'module_hashes': {p.name: pilot.sha_file(p) for p in (
                     root / 'libero_dyn_probes.py', root / 'libero_sim_annotations.py', root / 'w8_libero_obs.py',
                     root / 'w8_libero_state.py', root / 'w8_libero_text.py', root / 'ladder_text_formats.py')
                     if p.is_file()}}}, sort_keys=True))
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
        target = gswap_target(swaps, suite, task, init) if condition in SWAP_CONDITIONS else None  # dyn1
        if target is not None:
            swap = target['instruction']
        env, _ = pilot.create_episode_env(official, task_obj, args, global_task, init)
        try:
            attempt = pilot.next_attempt(args.output_dir, key, rows)
            row, exit_code = run_episode(official, client, env, suite, task, init, global_task, instruction, swap,
                                         condition, states[init], args, attempt, paired_states, swap=target)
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
