#!/usr/bin/env python3
"""Serve one published GR00T N1.6 checkpoint for one environment behind the existing evaluation protocol
(Context-for-VLA, 2026-10-03; design: scripts/groot/EVAL_DESIGN.md, adapter: groot_policy.py).

Drop-in for scripts/w1/serve_w1_policy.py (RoboMME / RoboCasa runners) and scripts/serve_ladder_policy.py (LIBERO
runner): same OS-assigned port, same atomic port file {port, pid, host, instance_id, ready_unix} written only after
the model is loaded and two warm-up inferences ran, same websocket server class (the OpenPI pin's
WebsocketPolicyServer: msgpack-numpy frames, metadata first, /healthz, traceback frame on exceptions), same control
block / audits / refusals. GR00T runtime (Python 3.10, torch), e.g.
  $GROOT_PY serve_groot_policy.py --openpi-root /tmp/context-vla-openpi-215abfb --checkpoint <ckpt/<step>> \
      --run-json <ckpt/run.json> --env robocasa --condition I+PM --port-file <job-local>/server.json \
      --instance-id <unique> [--io-spec groot-io.json] [--probe wrong --donor-release <donor/<env>>] \
      [--paligemma-tokenizer <cache/big_vision/paligemma_tokenizer.model>] [--pylib <dir with websockets>]
--stub-model {zeros,noise} replaces GR00T (no torch/gr00t import; identity stub_model=true) for CPU protocol tests.
"""
import argparse
import json
import logging
import os
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.dont_write_bytecode = True  # may import scripts/w1 and the OpenPI pin read-only: never leave caches there


def serve(adapter, metadata, port_file, host):
    """serve_w1_policy.serve: bind port 0, publish the port atomically once listening, serve forever."""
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
    """serve_w1_policy.warmup_prompt (served condition's template, 'none' values); LIBERO: plain text."""
    if env == 'libero':
        return 'warm up'
    fields = wp.expected_fields(condition)
    line = wp.SUBGOAL_LINE_W2.get((env, wp.wd.canonical_condition(condition)), 'subgoal')
    return '\n'.join(['warm up'] + ['%s: none' % (line if f == 'subgoal' else f) for f in fields])


def warmup_requests(gp, env, condition, wp, adapter):
    import numpy as np
    element = {k: np.zeros(shape, np.uint8) for k, shape in gp.REQUEST_IMAGES[env].items()}
    element['observation/state'] = np.zeros(gp.STATE_DIM[env], np.float32)
    element['prompt'] = warmup_prompt(env, condition, wp)
    out = []
    for i in range(2):
        key = 'warmup-%d' % i
        if env == 'robomme':
            adapter.infer({gp.CONTROL_KEY: {'protocol': adapter.protocol, 'command': 'reset', 'episode_key': key, 'seed': 0}})
            control = {'protocol': adapter.protocol, 'command': 'infer', 'episode_key': key, 'chunk_index': 0,
                       'task': 'warmup', 'episode': i, 'step': 0}
        elif env == 'robocasa':
            control = {'protocol': adapter.protocol, 'command': 'infer', 'episode_key': 'warmup|target|%d' % i,
                       'chunk_index': 0, 'replan_steps': 5, 'noise_seed': i}
        else:
            adapter.infer({gp.CONTROL_KEY: {'protocol': adapter.protocol, 'command': 'reset', 'episode_key': key}})
            control = {'protocol': adapter.protocol, 'command': 'infer', 'episode_key': key, 'chunk_index': 0,
                       'experiment_seed': 0, 'task_id': 0, 'init_id': i}
        out.append(({**element, gp.CONTROL_KEY: control}))
    return out


def build(a):
    """Everything except the websocket loop (also used by groot_policy_check.py)."""
    import groot_policy as gp
    run = json.loads(pathlib.Path(a.run_json).read_text())
    env = a.env
    mode = gp.run_mode(run, env)
    if env not in gp.MODES.get(mode, ()):
        raise SystemExit('run %s (mode %s) was not trained on %s' % (run.get('run_id'), mode, env))
    if not gp.is_groot(run):
        raise SystemExit('run %s is model family %r, not GR00T N1.6' % (run.get('run_id'), gp.run_family(run)))
    wp = None
    if env != 'libero':
        import w1_policy as wp  # template audit + wrong-context Donor, byte-identical to the pi0.5 server's
        a.condition = wp.wd.canonical_condition(a.condition)
        if a.probe == 'wrong' and a.condition != wp.wd.canonical_condition(gp.run_condition(run)):
            raise SystemExit("probe wrong serves the run's own condition %s, not %s" % (gp.run_condition(run), a.condition))
    io = gp.IOSpec.load(env, a.io_spec)
    if run.get('embodiment_tag') and str(run['embodiment_tag']).lower() != io.embodiment_tag and a.stub_model is None:
        raise SystemExit('run.json embodiment_tag %s != io spec %s' % (run['embodiment_tag'], io.embodiment_tag))
    info = gp.read_checkpoint(a.checkpoint)
    settings = gp.processor_settings(info.get('processor_config.json'))
    if a.stub_model is None:
        problems = gp.checkpoint_problems(info, io, allow_formalize=a.allow_formalize_language)
        if problems:
            raise SystemExit('checkpoint/io spec problems: %s' % problems)
    budget = a.max_token_len or run.get('max_token_len') or gp.PROMPT_BUDGET[mode]
    budget_source = '--max-token-len' if a.max_token_len else 'run.json max_token_len' if run.get('max_token_len') \
        else 'default for mode %s' % mode
    counter, why = gp.try_paligemma(a.paligemma_tokenizer)
    if counter is None and a.require_prompt_budget:
        raise SystemExit('PaliGemma prompt budget required but unavailable: %s' % why)
    started = time.perf_counter()
    if a.stub_model:
        model = gp.stub_for(info, io, a.stub_model)
    else:
        model = gp.GrootModel(a.checkpoint, io, device=a.device)
        if model.formalize_language and not a.allow_formalize_language:
            raise SystemExit('checkpoint processor formalize_language=True: prompts would not reach GR00T verbatim')
    load_s = time.perf_counter() - started
    donor = wp.Donor(a.donor_release, gp.run_condition(run)) if a.probe == 'wrong' else None
    adapter = gp.GrootAdapter(env, io, model, a.condition, budget, counter=counter, probe=a.probe, donor=donor,
                              allow_truncation=a.allow_truncation, w1_policy=wp)
    step = a.step if a.step is not None else int(pathlib.Path(a.checkpoint).resolve().name)
    run_view = dict(run, run_id=a.run_id or run.get('run_id'))
    identity = gp.describe(env, run_view, step, a.checkpoint, adapter, model, io, settings, budget_source)
    identity.update(instance_id=a.instance_id, load_seconds=round(load_s, 1), paligemma_unavailable=why,
                    adapter_sha256=gp.module_sha256(HERE / 'groot_policy.py', HERE / 'serve_groot_policy.py',
                                                    HERE / 'w1_policy.py', HERE / 'w1_data.py'))
    return adapter, identity, wp


def runtime_versions():
    out = {'python': sys.version.split()[0]}
    for name in ('numpy', 'torch', 'transformers', 'gr00t', 'websockets', 'msgpack', 'cv2', 'PIL', 'flash_attn'):
        module = sys.modules.get(name)
        if module is None and name in ('websockets', 'msgpack', 'numpy'):
            try:
                module = __import__(name)
            except ImportError:
                module = None
        if module is not None:
            out[name] = str(getattr(module, '__version__', getattr(module, 'version', '?')))
    root = pathlib.Path(sys.modules['gr00t'].__file__).resolve().parents[1] if 'gr00t' in sys.modules else None
    if root is not None and (root / 'GIT_COMMIT').is_file():
        out['gr00t_commit'] = (root / 'GIT_COMMIT').read_text().strip()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--openpi-root', type=pathlib.Path, required=True, help='pin src copy (openpi-client + serving)')
    p.add_argument('--checkpoint', type=pathlib.Path, required=True, help='published GR00T step dir')
    p.add_argument('--run-json', type=pathlib.Path, required=True)
    p.add_argument('--run-id', default=None, help='identity run_id (LIBERO worker passes the training run name)')
    p.add_argument('--step', type=int)
    p.add_argument('--env', choices=['robomme', 'robocasa', 'libero'], required=True)
    p.add_argument('--condition', required=True, help='prompt template the runner sends (RoboMME/RoboCasa) or level')
    p.add_argument('--probe', choices=['wrong'], default=None)
    p.add_argument('--donor-release', type=pathlib.Path)
    p.add_argument('--io-spec', type=pathlib.Path, default=None, help='runner<->GR00T key map (default built in)')
    p.add_argument('--port-file', type=pathlib.Path, required=True)
    p.add_argument('--instance-id', required=True)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--device', default='cuda')
    p.add_argument('--max-token-len', type=int, default=0, help='protocol prompt budget (default: run.json / mode)')
    p.add_argument('--paligemma-tokenizer', type=pathlib.Path, help='enables the pi0.5-identical budget refusal')
    p.add_argument('--require-prompt-budget', action='store_true')
    p.add_argument('--pylib', action='append', default=[], help='extra sys.path entries (e.g. websockets)')
    p.add_argument('--stub-model', choices=['zeros', 'noise'], default=None)
    p.add_argument('--require-gpu', action='store_true')
    p.add_argument('--no-warmup', action='store_true')
    p.add_argument('--allow-truncation', action='store_true')
    p.add_argument('--allow-formalize-language', action='store_true')
    p.add_argument('--audit-log', type=pathlib.Path, help='probe wrong: JSONL of the served (substituted) text per change')
    a = p.parse_args()
    for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'NO_ALBUMENTATIONS_UPDATE'):  # eval jobs never download
        os.environ.setdefault(key, '1')
    root = a.openpi_root.resolve()
    for extra in [root / 'packages/openpi-client/src', root / 'src', HERE] + [pathlib.Path(x) for x in a.pylib]:
        sys.path.insert(0, str(extra))
    sys.path.append(str(HERE.parent / 'w1'))  # repo layout: scripts/w1/w1_policy.py (bundles stage it next to this file)
    import openpi_client
    from openpi.serving import websocket_policy_server  # noqa: F401  (fail before loading the model)
    pathlib.Path(openpi_client.__file__).resolve().relative_to(root)  # never a stray installed copy
    if a.probe == 'wrong' and not a.donor_release:
        raise SystemExit('--probe wrong needs --donor-release')
    if a.require_gpu:
        import torch
        if not torch.cuda.is_available():
            raise SystemExit('torch did not find a GPU')
    adapter, identity, wp = build(a)
    import groot_policy as gp
    warmup = None
    if not a.no_warmup:
        warmup = []
        probe, adapter.probe = adapter.probe, None  # warm-up prompts have no donor task
        try:
            for element in warmup_requests(gp, a.env, adapter.condition, wp, adapter):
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
    metadata = {'context_vla': gp.jsonable(identity)}
    logging.info('GROOT_SERVER_IDENTITY %s', json.dumps(metadata['context_vla'], sort_keys=True))
    serve(adapter, metadata, a.port_file, a.host)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    main()
