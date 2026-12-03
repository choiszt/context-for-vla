#!/usr/bin/env python3
"""Serve one published OpenVLA-OFT checkpoint for one environment behind the existing evaluation protocol
(Context-for-VLA, 2026-10-06; project notes, adapter: oft_policy.py). A copy of
scripts/hyvla/serve_hyvla_policy.py with the model swapped.

Drop-in for scripts/w1/serve_w1_policy.py (RoboMME / RoboCasa runners) and scripts/serve_ladder_policy.py (LIBERO
runner): OS-assigned port, atomic port file {port, pid, host, instance_id, ready_unix} written only after the model is
loaded and two warm-up inferences ran, the OpenPI pin's WebsocketPolicyServer (msgpack-numpy frames, metadata first,
/healthz, traceback frame on exceptions), same control block / audits / refusals. OFT runtime, e.g.
  $OFT_PY serve_oft_policy.py --openpi-root /tmp/context-vla-openpi-215abfb --checkpoint <ckpt/<step>> \
      --run-json <ckpt/run.json> --env robomme --condition I+PM --exec-steps 5 --port-file <job-local>/server.json \
      --instance-id <unique> [--probe wrong --donor-release <donor/<env>>] \
      [--paligemma-tokenizer <cache/big_vision/paligemma_tokenizer.model>]
--exec-steps (default 5; W1E_EXEC in the W1 probe) is what the runner executes per chunk (checked per request).
--no-merge serves the LoRA adapter unmerged (the training-time computation); the default merges it into the base on
the serving GPU, as upstream evaluates merged checkpoints. --stub-model zeros (no torch import) for CPU tests.

+blind version (2026-11-05, a project note; scripts/oft/blind/): scripts/oft/
serve_oft_policy.py (v1, sha256 9130f636...) plus the run-driven switch: build() reads run.json "blind" (oft_policy.run_blind:
refused when the checkpoint sidecar's "blind" differs) and serves through OftAdapter(blind=...), which replaces every
runner frame by the all-zero image before the serving image pipeline. No command-line switch: the run decides.
"""
import argparse
import json
import logging
import os
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.dont_write_bytecode = True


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


def warmup_prompt(env, condition, wp):
    if env == 'libero':
        return 'warm up'
    fields = wp.expected_fields(condition)
    line = wp.SUBGOAL_LINE_W2.get((env, wp.wd.canonical_condition(condition)), 'subgoal')
    return '\n'.join(['warm up'] + ['%s: none' % (line if f == 'subgoal' else f) for f in fields])


def warmup_requests(sp, env, condition, wp, adapter):
    import numpy as np
    element = {k: np.zeros(shape, np.uint8) for k, shape in sp.REQUEST_IMAGES[env].items()}
    element['observation/state'] = np.zeros(sp.STATE_DIM[env], np.float32)
    element['prompt'] = warmup_prompt(env, condition, wp)
    out = []
    for i in range(2):
        key = 'warmup-%d' % i
        if env == 'robomme':
            adapter.infer({sp.CONTROL_KEY: {'protocol': adapter.protocol, 'command': 'reset', 'episode_key': key, 'seed': 0}})
            control = {'protocol': adapter.protocol, 'command': 'infer', 'episode_key': key, 'chunk_index': 0,
                       'task': 'warmup', 'episode': i, 'step': 0}
        elif env == 'robocasa':
            adapter.infer({sp.CONTROL_KEY: {'protocol': adapter.protocol, 'command': 'reset',
                                            'episode_key': 'warmup|target|%d' % i}})
            control = {'protocol': adapter.protocol, 'command': 'infer', 'episode_key': 'warmup|target|%d' % i,
                       'chunk_index': 0, 'replan_steps': adapter.exec_steps, 'noise_seed': i}
        else:
            adapter.infer({sp.CONTROL_KEY: {'protocol': adapter.protocol, 'command': 'reset', 'episode_key': key}})
            control = {'protocol': adapter.protocol, 'command': 'infer', 'episode_key': key, 'chunk_index': 0,
                       'experiment_seed': 0, 'task_id': 0, 'init_id': i}
        out.append({**element, sp.CONTROL_KEY: control})
    return out


def build(a):
    """Everything except the websocket loop (also used by oft_policy_check.py and the smoke serving checks)."""
    import oft_policy as sp
    run = json.loads(pathlib.Path(a.run_json).read_text())
    env = a.env
    mode = sp.run_mode(run, env)
    if env not in sp.MODES.get(mode, ()):
        raise SystemExit('run %s (mode %s) was not trained on %s' % (run.get('run_id'), mode, env))
    if not sp.is_oft(run):
        raise SystemExit('run %s is model family %r, not OpenVLA-OFT' % (run.get('run_id'), sp.run_family(run)))
    wp = None
    if env != 'libero':
        import w1_policy as wp
        a.condition = wp.wd.canonical_condition(a.condition)
        if a.probe == 'wrong' and a.condition != wp.wd.canonical_condition(sp.run_condition(run)):
            raise SystemExit("probe wrong serves the run's own condition %s, not %s" % (sp.run_condition(run), a.condition))
    info = sp.read_checkpoint(a.checkpoint)
    try:  # +blind: the run decides (run.json "blind"), checked against the checkpoint sidecar
        blind = sp.run_blind(run, None if a.stub_model else info.get('sidecar'))
    except ValueError as error:
        raise SystemExit('blind switch: %s' % error)
    exec_steps = a.exec_steps or sp.EXEC_STEPS[env]
    if a.stub_model is None:
        problems = sp.checkpoint_problems(info, env, exec_steps)
        if problems and not (a.base_dir and all(p.startswith('missing base/') for p in problems)):
            raise SystemExit('checkpoint problems: %s' % problems)
    budget = a.max_token_len or run.get('max_token_len') or sp.PROMPT_BUDGET[mode]
    budget_source = '--max-token-len' if a.max_token_len else 'run.json max_token_len' if run.get('max_token_len') \
        else 'default for mode %s' % mode
    counter, why = sp.try_paligemma(a.paligemma_tokenizer)
    if counter is None and a.require_prompt_budget:
        raise SystemExit('PaliGemma prompt budget required but unavailable: %s' % why)
    started = time.perf_counter()
    if a.stub_model:
        model = sp.StubOft(env, a.stub_model, statistics=info.get('stats'),
                           norm=(info.get('sidecar') or {}).get('normalization'))
    else:
        model = sp.OftModel(a.checkpoint, env, device=a.device, merge=not a.no_merge, base_dir=a.base_dir)
    load_s = time.perf_counter() - started
    donor = wp.Donor(a.donor_release, sp.run_condition(run)) if a.probe == 'wrong' else None
    adapter = sp.OftAdapter(env, model, a.condition, budget, exec_steps, counter=counter, probe=a.probe, donor=donor,
                            allow_truncation=a.allow_truncation, w1_policy=wp, center_crop=not a.no_center_crop,
                            blind=blind)
    step = a.step if a.step is not None else int(pathlib.Path(a.checkpoint).resolve().name)
    run_view = dict(run, run_id=a.run_id or run.get('run_id'))
    identity = sp.describe(env, run_view, step, a.checkpoint, adapter, model, budget_source, info)
    identity.update(instance_id=a.instance_id, load_seconds=round(load_s, 1), paligemma_unavailable=why,
                    adapter_sha256=sp.module_sha256(HERE / 'oft_policy.py', HERE / 'serve_oft_policy.py',
                                                    HERE / 'oft_model.py', HERE / 'cvla_oft_data.py',
                                                    HERE / 'w1_policy.py', HERE / 'w1_data.py'))
    return adapter, identity, wp


def runtime_versions():
    out = {'python': sys.version.split()[0]}
    for name in ('numpy', 'torch', 'transformers', 'peft', 'timm', 'websockets', 'msgpack', 'PIL'):
        module = sys.modules.get(name)
        if module is None and name in ('websockets', 'msgpack', 'numpy'):
            try:
                module = __import__(name)
            except ImportError:
                module = None
        if module is not None:
            out[name] = str(getattr(module, '__version__', getattr(module, 'version', '?')))
    out['oft_repo'] = os.environ.get('OFT_REPO')
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--openpi-root', type=pathlib.Path, required=True, help='pin src copy (openpi-client + serving)')
    p.add_argument('--checkpoint', type=pathlib.Path, required=True, help='published OFT step dir')
    p.add_argument('--run-json', type=pathlib.Path, required=True)
    p.add_argument('--run-id', default=None)
    p.add_argument('--step', type=int)
    p.add_argument('--env', choices=['robomme', 'robocasa', 'libero'], required=True)
    p.add_argument('--condition', required=True)
    p.add_argument('--probe', choices=['wrong'], default=None)
    p.add_argument('--donor-release', type=pathlib.Path)
    p.add_argument('--port-file', type=pathlib.Path, required=True)
    p.add_argument('--instance-id', required=True)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--device', default='cuda')
    p.add_argument('--max-token-len', type=int, default=0)
    p.add_argument('--paligemma-tokenizer', type=pathlib.Path)
    p.add_argument('--require-prompt-budget', action='store_true')
    p.add_argument('--oft-repo', type=pathlib.Path, default=pathlib.Path(os.environ.get(
        'OFT_REPO', '/tmp/context-vla-oft-20261006/openvla-oft')))
    p.add_argument('--base-dir', type=pathlib.Path, help='base weights dir (default: <checkpoint>/base)')
    p.add_argument('--exec-steps', type=int, default=0, help='steps the runner executes per chunk (default 5)')
    p.add_argument('--no-merge', action='store_true', help='serve the LoRA adapter unmerged')
    p.add_argument('--no-center-crop', action='store_true', help='diagnostics only (training used random crops)')
    p.add_argument('--stub-model', choices=['zeros'], default=None)
    p.add_argument('--require-gpu', action='store_true')
    p.add_argument('--no-warmup', action='store_true')
    p.add_argument('--allow-truncation', action='store_true')
    p.add_argument('--audit-log', type=pathlib.Path)
    a = p.parse_args()
    for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'):
        os.environ.setdefault(key, '1')
    os.environ['OFT_REPO'] = str(a.oft_repo)
    root = a.openpi_root.resolve()
    for extra in [root / 'packages/openpi-client/src', root / 'src', HERE]:
        sys.path.insert(0, str(extra))
    sys.path.append(str(HERE.parent / 'w1'))
    sys.path.append(str(HERE.parent / 'hyvla'))
    import openpi_client
    from openpi.serving import websocket_policy_server  # noqa: F401
    pathlib.Path(openpi_client.__file__).resolve().relative_to(root)
    if a.probe == 'wrong' and not a.donor_release:
        raise SystemExit('--probe wrong needs --donor-release')
    if a.require_gpu:
        import torch
        if not torch.cuda.is_available():
            raise SystemExit('torch did not find a GPU')
    adapter, identity, wp = build(a)
    import oft_policy as sp
    warmup = None
    if not a.no_warmup:
        warmup = []
        probe, adapter.probe = adapter.probe, None
        try:
            for element in warmup_requests(sp, a.env, adapter.condition, wp, adapter):
                t0 = time.perf_counter()
                out = adapter.infer(element)
                if 'error' in out:
                    raise SystemExit('warm-up refused: %s' % out)
                warmup.append({'seconds': round(time.perf_counter() - t0, 2), 'actions_shape': list(out['actions'].shape)})
        finally:
            adapter.probe = probe
        adapter.episodes.clear()
        adapter.requests = adapter.resets = 0
    if a.audit_log and adapter.probe:
        adapter.audit_log = open(a.audit_log, 'a', buffering=1)
    identity.update(warmup=warmup, openpi_root=str(root), openpi_client_file=openpi_client.__file__,
                    runtime=runtime_versions())
    metadata = {'context_vla': sp.jsonable(identity)}
    logging.info('OFT_SERVER_IDENTITY %s', json.dumps(metadata['context_vla'], sort_keys=True))
    serve(adapter, metadata, a.port_file, a.host)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    main()
