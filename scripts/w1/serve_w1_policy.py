#!/usr/bin/env python3
"""Serve one published W1 checkpoint for one environment (Context-for-VLA Wave 1, 2026-09-29).

Policy runtime (/tmp/context-vla-runtime-20260918/policy, JAX 0.5.3) with the staged OpenPI pin, e.g.
  OPENPI_DATA_HOME=<dir with big_vision/paligemma_tokenizer.model> XLA_PYTHON_CLIENT_PREALLOCATE=false \
  policy/bin/python serve_w1_policy.py --openpi-root <pin src copy> --checkpoint <.../checkpoints/30000> \
      --run-json <.../run.json> --env robomme --condition I+PM --port-file <job-local>/server.json \
      --instance-id <unique> [--probe wrong --donor-release <release dir>]
The server binds an OS-assigned port (co-located cluster jobs share the host network) and only after the model is
loaded and two warm-up inferences have compiled writes {port, pid, instance_id, ready_unix} atomically to
--port-file. The websocket metadata carries the identity (w1_policy.describe) that runners verify: protocol,
instance id, run, step, checkpoint hashes, horizon 10, max_token_len 256, no state input, normalization.
--condition is the prompt template the runner must send (the run's own condition, or I for the drop-context probe);
--probe wrong serves the run's own condition with the field lines swapped for a training demo's (w1_policy.Donor).
--stub-model {zeros,noise} replaces the network (CPU checks only; identity says stub_model=true).
"""
import argparse
import json
import logging
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
PIN = '215abfb217dbac7d5f1273282331b9b1866c0479'


def serve(adapter, metadata, port_file, host):
    from openpi.serving import websocket_policy_server as wps
    import websockets.asyncio.server as _server
    path = pathlib.Path(port_file)

    class Server(wps.WebsocketPolicyServer):
        async def run(self):
            async with _server.serve(self._handler, self._host, 0, compression=None, max_size=None,
                                     process_request=wps._health_check) as server:
                port = next(iter(server.sockets)).getsockname()[1]
                tmp = path.with_name(path.name + '.tmp')
                tmp.write_text(json.dumps({'port': port, 'pid': os.getpid(), 'host': host, 'ready_unix': time.time(),
                                           'instance_id': metadata['context_vla']['instance_id']}) + '\n')
                os.replace(tmp, path)
                logging.info('SERVER_READY port=%d instance=%s', port, metadata['context_vla']['instance_id'])
                await server.serve_forever()

    Server(adapter, host=host, port=0, metadata=metadata).serve_forever()


def openpi_commit(root):
    try:
        return subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None  # staged source archive without .git


def warmup_element(env):
    import numpy as np
    if env == 'robomme':
        element = {'observation/image': np.zeros((256, 256, 3), np.uint8),
                   'observation/wrist_image': np.zeros((256, 256, 3), np.uint8),
                   'observation/state': np.zeros(8, np.float32)}
    else:
        element = {k: np.zeros((224, 224, 3), np.uint8) for k in ('observation/image', 'observation/wrist_image',
                                                                 'observation/right_image')}
        element['observation/state'] = np.zeros(16, np.float32)
    return element


def warmup_prompt(condition, env=None):
    """The warm-up request's prompt: the served condition's template with 'none' values. The subgoal line takes the
    served env's own name (2026-10-01, w1_policy.SUBGOAL_LINE_W2: RoboCasa C/C+PM write 'subtask', which the audit
    requires); every other (env, condition), and a call without env, gets the same text as before."""
    import w1_data as wd
    import w1_policy
    fields = w1_policy.expected_fields(condition)
    line = w1_policy.SUBGOAL_LINE_W2.get((env, wd.canonical_condition(condition)), 'subgoal')
    return '\n'.join(['warm up'] + ['%s: none' % (line if f == 'subgoal' else f) for f in fields])


def build(a):
    """Everything but the websocket loop (also used by w1_policy_check.py)."""
    import w1_data as wd
    import w1_policy as wp
    from openpi.models.tokenizer import PaligemmaTokenizer
    run = json.loads(pathlib.Path(a.run_json).read_text())
    cfg = wp.model_config(run.get('max_token_len'))  # the run's training max_token_len (inputs identical to training)
    norm, norm_info = wp.load_checkpoint_norm(a.checkpoint, run, a.env)
    if a.probe == 'wrong' and a.condition != run['condition']:
        raise SystemExit('probe wrong serves the run\'s own condition %s, not %s' % (run['condition'], a.condition))
    pipeline = wp.W1Pipeline(a.env, norm, cfg, jpeg_quality=a.jpeg_quality)
    started = time.perf_counter()
    model = wp.W1Model(cfg, params_dir=pathlib.Path(a.checkpoint) / 'params', stub=a.stub_model)
    load_s = time.perf_counter() - started
    donor = wp.Donor(a.donor_release, run['condition']) if a.probe == 'wrong' else None
    sp = PaligemmaTokenizer(cfg.max_token_len)._tokenizer
    adapter = wp.W1Adapter(a.env, pipeline, model, sp, a.condition, probe=a.probe, donor=donor,
                           allow_truncation=a.allow_truncation)
    step = a.step if a.step is not None else int(pathlib.Path(a.checkpoint).resolve().name)
    identity = wp.describe(a.env, run, step, a.checkpoint, cfg, norm_info, adapter, pipeline, a.stub_model)
    identity.update(instance_id=a.instance_id, load_seconds=round(load_s, 1),
                    adapter_sha256=wp.module_sha256(HERE / 'w1_policy.py', HERE / 'w1_data.py', HERE / 'serve_w1_policy.py'),
                    **xla_command_buffer_state())
    return adapter, identity


def xla_command_buffer_state():
    """XLA command buffers (CUDA graphs) next to EGL/Vulkan contexts on one GPU are the suspected cause of the
    p0929 grp-04 read_pixels hangs; eval probes disable them (--xla_gpu_enable_command_buffer=, as LIBERO)."""
    flags = os.environ.get('XLA_FLAGS', '').split()
    values = [f.split('=', 1)[1] if '=' in f else None for f in flags if f.split('=', 1)[0] == '--xla_gpu_enable_command_buffer']
    state = 'disabled' if values and values[-1] == '' else 'default' if not values else 'custom:' + str(values[-1])
    return {'xla_flags': ' '.join(flags), 'xla_command_buffer': state}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--openpi-root', type=pathlib.Path, required=True, help='pin checkout or staged src archive root')
    p.add_argument('--checkpoint', type=pathlib.Path, required=True, help='published step dir (params/, assets/)')
    p.add_argument('--run-json', type=pathlib.Path, required=True, help="the training run's run.json")
    p.add_argument('--step', type=int, help='default: the checkpoint directory name')
    p.add_argument('--env', choices=['robomme', 'robocasa'], required=True)
    p.add_argument('--condition', required=True, help='prompt template the runner sends (I, I+M, I+P, I+PM, N)')
    p.add_argument('--probe', choices=['wrong'], default=None)
    p.add_argument('--donor-release', type=pathlib.Path, help='release dir with episodes.json + prompt tables (probe wrong)')
    p.add_argument('--port-file', type=pathlib.Path, required=True)
    p.add_argument('--instance-id', required=True)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--jpeg-quality', type=int, default=95, help='RoboMME JPEG round trip (0 disables)')
    p.add_argument('--stub-model', choices=['zeros', 'noise'], default=None)
    p.add_argument('--require-gpu', action='store_true')
    p.add_argument('--no-warmup', action='store_true')
    p.add_argument('--allow-truncation', action='store_true')
    p.add_argument('--require-command-buffer-disabled', action='store_true',
                   help='refuse to start unless XLA_FLAGS disables XLA command buffers')
    p.add_argument('--audit-log', type=pathlib.Path, help='probe wrong: JSONL of the served (substituted) text per change')
    a = p.parse_args()
    root = a.openpi_root.resolve()
    for extra in (root / 'packages/openpi-client/src', root / 'src', HERE):
        sys.path.insert(0, str(extra))
    import jax
    import openpi
    import openpi_client
    for module in (openpi, openpi_client):
        pathlib.Path(module.__file__).resolve().relative_to(root)  # never a stray installed copy
    if a.require_gpu and not any(d.platform == 'gpu' for d in jax.devices()):
        raise SystemExit('JAX did not find a GPU: %s' % jax.devices())
    if a.probe == 'wrong' and not a.donor_release:
        raise SystemExit('--probe wrong needs --donor-release')
    if a.require_command_buffer_disabled and xla_command_buffer_state()['xla_command_buffer'] != 'disabled':
        raise SystemExit('XLA command buffers are not disabled (XLA_FLAGS=%r)' % os.environ.get('XLA_FLAGS', ''))
    import w1_data as wd
    a.condition = wd.canonical_condition(a.condition)
    adapter, identity = build(a)
    warmup = None
    if not a.no_warmup:
        warmup = []
        element = warmup_element(a.env)
        for i in range(2):
            t0 = time.perf_counter()
            key = 'warmup-%d' % i
            if a.env == 'robomme':
                control = {'protocol': adapter.protocol, 'command': 'infer', 'episode_key': key, 'chunk_index': 0,
                           'task': 'warmup', 'episode': i, 'step': 0}
                adapter.infer({'_context_vla': {'protocol': adapter.protocol, 'command': 'reset', 'episode_key': key, 'seed': 0}})
            else:
                control = {'protocol': adapter.protocol, 'command': 'infer', 'episode_key': 'warmup|target|%d' % i,
                           'chunk_index': 0, 'replan_steps': 5, 'noise_seed': i}
            probe, adapter.probe = adapter.probe, None  # warm-up prompts have no donor task
            try:
                out = adapter.infer({**element, 'prompt': warmup_prompt(adapter.condition, adapter.env),
                                     '_context_vla': control})
            finally:
                adapter.probe = probe
            if 'error' in out:
                raise SystemExit('warm-up refused: %s' % out)
            warmup.append({'seconds': round(time.perf_counter() - t0, 2), 'actions_shape': list(out['actions'].shape)})
        adapter.episodes.clear()
        adapter.requests = adapter.resets = 0
    if a.audit_log and adapter.probe:
        adapter.audit_log = open(a.audit_log, 'a', buffering=1)
    identity.update(warmup=warmup, jax_devices=[str(d) for d in jax.devices()], openpi_root=str(root),
                    openpi_commit=openpi_commit(root) or PIN, openpi_file=openpi.__file__)
    metadata = {'context_vla': identity}
    logging.info('W1_SERVER_IDENTITY %s', json.dumps(identity, sort_keys=True, default=str))
    serve(adapter, metadata, a.port_file, a.host)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    main()
