#!/usr/bin/env python3
"""LIBERO-Plus / LIBERO-PRO perturbation evaluation of a GR00T N1.6 or Hy-Embodied-0.5-VLA checkpoint with the unchanged
pi0.5 perturbation runner (Context-for-VLA, 2026-10-06; project notes).

Runs where run_perturbation_eval.py runs (the fork's own Python 3.8 venv, PYTHONPATH = fork repo root, scripts/,
scripts/libero_plus). Everything is run_perturbation_eval.py itself -- cell schedule, fresh pre-seeded environment per
cell, settle steps, pairing digest, ladder_text prompts with the LIBERO-Plus display-text splice (a rewritten instruction
replaces only the instruction segment; Scene:/Progress: suffixes are rendered from the canonical task as for pi0.5),
10-row chunks of which 5 are executed, noise seed stable_seed(seed, sha256(pairing_key)[:8], 0, chunk) verified on
every chunk, episodes.jsonl / traces / videos / summary.json -- except connect(): the identity check accepts the GR00T
server (serve_groot_policy.py --env libero: config groot_n16_ladder, model_family groot-n1.6) or the Hy server
(serve_hyvla_policy.py --env libero: config hyvla_ladder, model_family hy-vla / hy-vla-k1, exec_steps 5) instead of
pi05_ladder, exactly as scripts/groot/run_ladder_eval_groot.py and scripts/hyvla/run_ladder_eval_hyvla.py do for the
standard LIBERO runner, and keeps every other check (protocol, weights_frozen, no discrete state, action_horizon 10,
max_token_len 200, instance id, run id and step). Same command line as run_perturbation_eval.py plus --model-family.
Writes <output-dir>/xmodel.json (wrapper sha256, family, expected identity) before the run.
"""
import argparse
import datetime
import faulthandler
import hashlib
import json
import logging
import os
import pathlib
import sys
import time
import traceback

sys.dont_write_bytecode = True  # imports the perturbation runner modules read-only
import run_perturbation_eval as rpe  # noqa: E402
from libero_conditions import PROTOCOL_VERSION  # noqa: E402

pilot = rpe.pilot
# family -> served identity (config: the identity 'config' field; families: accepted model_family values;
# exec_steps: required identity exec_steps (the Hy history buffer assumes the runner executes exactly 5 of 10 rows))
FAMILIES = {
    'groot': {'config': 'groot_n16_ladder', 'families': ('groot-n1.6',), 'exec_steps': None},
    'hyvla': {'config': 'hyvla_ladder', 'families': ('hy-vla', 'hy-vla-k1'), 'exec_steps': 5},
}
RUNNER_EXEC_STEPS = 5  # run_perturbation_eval.run_episode executes action_chunk[:5]


def connect(official, args):
    """run_perturbation_eval.connect with the GR00T / Hy identity (same port-file wait, health check and client)."""
    import urllib.request
    family = FAMILIES[args.model_family]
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
            or audit.get('model_family') not in family['families'] or audit.get('weights_frozen') is not True
            or (family['exec_steps'] is not None and audit.get('exec_steps') != family['exec_steps'])
            or audit.get('discrete_state_input') is not False or audit.get('action_horizon') != 10
            or audit.get('max_token_len') != 200):
        raise pilot.PilotError('Unexpected policy server identity: %s' % json.dumps(audit, sort_keys=True), 6)
    if args.require_real_model and audit.get('stub_model') is not False:
        raise pilot.PilotError('Policy server is a stub model: %s' % audit.get('stub_mode'), 6)
    if args.expect_instance and audit.get('instance_id') != args.expect_instance:
        raise pilot.PilotError('Connected to another policy server instance: %s' % audit.get('instance_id'), 6)
    if args.expect_run and (audit.get('run_id') != args.expect_run or audit.get('step') != args.expect_step):
        raise pilot.PilotError('Server checkpoint differs from the shard: %s' % json.dumps(audit, sort_keys=True), 6)
    return client, metadata


def sha_file(path):
    h = hashlib.sha256()
    with open(str(path), 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    """run_perturbation_eval.main with the GR00T / Hy expect-config; run_perturbation_eval.run() then uses connect()."""
    faulthandler.enable(all_threads=True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model-family', required=True, choices=sorted(FAMILIES))
    p.add_argument('--openpi-root', type=pathlib.Path, required=True)
    p.add_argument('--fork-repo-root', type=pathlib.Path, required=True)
    p.add_argument('--libero-config-dir', type=pathlib.Path, required=True)
    p.add_argument('--output-dir', type=pathlib.Path, required=True)
    p.add_argument('--perturbations', type=pathlib.Path, required=True)
    p.add_argument('--text-level', required=True, choices=rpe.TEXT_LEVELS)
    p.add_argument('--model-id', required=True, help='label recorded in each episode row, e.g. g16-libero-L5-d100-s0-k20000')
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--connect-timeout', type=float, default=1800)
    p.add_argument('--request-timeout', type=float, default=300)
    p.add_argument('--wall-budget-minutes', type=float, default=150)
    p.add_argument('--camera-size', type=int, default=256)
    p.add_argument('--require-nvidia', action='store_true')
    p.add_argument('--require-renderer', default='')
    p.add_argument('--expect-config', default='', help='default: the family config (groot_n16_ladder / hyvla_ladder)')
    p.add_argument('--expect-run', default='')
    p.add_argument('--expect-step', type=int, default=-1)
    p.add_argument('--port-file', type=pathlib.Path)
    p.add_argument('--server-pid', type=int, default=0)
    p.add_argument('--expect-instance', default='')
    p.add_argument('--max-env-step-ms', type=float, default=0)
    p.add_argument('--max-steps-override', type=int, default=0, help='local plumbing tests only; 0 keeps the cell horizons')
    p.add_argument('--require-real-model', action='store_true', help='refuse a --stub-model server (production)')
    p.add_argument('--vocab-check', default='fail', choices=['fail', 'warn'],
                   help="fail: raise if a cell's goal entities are outside the training vocabulary (default)")
    args = p.parse_args()
    family = FAMILIES[args.model_family]
    args.expect_config = args.expect_config or family['config']
    if args.expect_config != family['config']:
        raise SystemExit('--expect-config %s does not match --model-family %s (%s)'
                         % (args.expect_config, args.model_family, family['config']))
    if args.seed != 7:
        raise SystemExit('--seed must stay 7: the pi0.5 LIBERO-Plus/PRO episodes (env and noise seeds) used 7')
    args.openpi_root = args.openpi_root.resolve()
    args.fork_repo_root = args.fork_repo_root.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in ('traces', 'videos', 'diagnostics'):
        (args.output_dir / name).mkdir(exist_ok=True)
    rpe.connect = connect  # the only change: run() looks connect up in its module at call time
    import fcntl
    with (args.output_dir / '.runner.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise pilot.PilotError('Another runner owns this output directory', 6)
        here = pathlib.Path(__file__).resolve()
        record = {'at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'model_family': args.model_family,
                  'expect_config': args.expect_config, 'accepted_model_families': list(family['families']),
                  'expect_exec_steps': family['exec_steps'], 'runner_exec_steps': RUNNER_EXEC_STEPS,
                  'wrapper': str(here), 'wrapper_sha256': sha_file(here),
                  'runner_sha256': sha_file(pathlib.Path(rpe.__file__).resolve()), 'argv': sys.argv}
        tmp = args.output_dir / 'xmodel.json.tmp'
        tmp.write_text(json.dumps(record, indent=1) + '\n')
        os.replace(str(tmp), str(args.output_dir / 'xmodel.json'))
        try:
            return rpe.run(args)
        except Exception as error:
            code = getattr(error, 'exit_code', 2)
            pilot.atomic_json(args.output_dir / 'run_error.json', {'at': pilot.utc_now(), 'exit_code': code,
                              'type': type(error).__name__, 'message': str(error), 'traceback': traceback.format_exc()})
            logging.exception('Evaluation stopped')
            return code


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
