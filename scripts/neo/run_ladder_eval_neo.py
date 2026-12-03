#!/usr/bin/env python3
"""LIBERO ladder evaluation of a NEO-VLA step with the bundle's ladder runner (2026-11-07, Context-for-VLA;
copy of scripts/xvla/run_ladder_eval_xvla.py with the NEO identity and the 16-step protocol).

Runs in the LIBERO sim runtime (Python 3.8) with the bundle's scripts/ on sys.path. Everything is the bundle's
run_ladder_eval.py -- schedule, fresh pre-seeded environment per episode, settle steps, pairing digests, ladder_text
prompts, noise-seed verification, episodes.jsonl / traces / videos -- patched by scripts/neo/neo_h16_patch.py to execute
LADDER_EXEC_STEPS rows of each chunk (16 for NEO: the authors' horizon; the history gap must reach min_gap 8), except
connect(): the identity check accepts the NEO server (serve_neo_policy.py: config neo_ladder or neo_lmem, model_family
neo-vla, exec_steps = LADDER_EXEC_STEPS, at least that many rows served) instead of pi05_ladder and keeps every other
check (protocol, weights_frozen, no discrete state, max_token_len 200, instance id, run id and step). Refuses to run
without LADDER_EXEC_STEPS or with a runner that does not read it. Same command line as run_ladder_eval.py.
scripts/liberomem/lmem_eval_runner_neo.py takes connect() from here for LIBERO-Mem.
"""
import argparse
import faulthandler
import json
import logging
import os
import pathlib
import sys
import time
import traceback

sys.dont_write_bytecode = True  # imports the ladder runner modules read-only
import run_ladder_eval as rle  # noqa: E402
from libero_conditions import PROTOCOL_VERSION  # noqa: E402

pilot = rle.pilot
NEO_CONFIGS = ('neo_ladder', 'neo_lmem')
NEO_FAMILIES = ('neo-vla',)
EXEC_STEPS = int(os.environ['LADDER_EXEC_STEPS']) if os.environ.get('LADDER_EXEC_STEPS') else None


def connect(official, args):
    """run_ladder_eval.connect with the NEO identity (same port-file wait, health check and client)."""
    import urllib.request
    if EXEC_STEPS is None:
        raise pilot.PilotError('NEO evaluation needs LADDER_EXEC_STEPS (16)', 6)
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
    horizon = audit.get('action_horizon')
    if (audit.get('protocol') != PROTOCOL_VERSION or audit.get('config') != args.expect_config
            or audit.get('model_family') not in NEO_FAMILIES or audit.get('weights_frozen') is not True
            or audit.get('exec_steps') != EXEC_STEPS or not isinstance(horizon, int) or horizon < EXEC_STEPS
            or audit.get('discrete_state_input') is not False or audit.get('max_token_len') != 200):
        raise pilot.PilotError('Unexpected policy server identity: %s' % json.dumps(audit, sort_keys=True), 6)
    if args.expect_instance and audit.get('instance_id') != args.expect_instance:
        raise pilot.PilotError('Connected to another policy server instance: %s' % audit.get('instance_id'), 6)
    if args.expect_run and (audit.get('run_id') != args.expect_run or audit.get('step') != args.expect_step):
        raise pilot.PilotError('Server checkpoint differs from the shard: %s' % json.dumps(audit, sort_keys=True), 6)
    return client, metadata


def main():
    """run_ladder_eval.main with the NEO expect-config; run_ladder_eval.run() then uses connect() above."""
    faulthandler.enable(all_threads=True)
    if EXEC_STEPS is None or getattr(rle, 'EXEC_STEPS', None) != EXEC_STEPS:
        raise SystemExit('NEO evaluation needs LADDER_EXEC_STEPS and a runner patched to read it '
                         '(scripts/neo/neo_h16_patch.py); runner EXEC_STEPS=%r, env %r'
                         % (getattr(rle, 'EXEC_STEPS', None), os.environ.get('LADDER_EXEC_STEPS')))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--openpi-root', type=pathlib.Path, required=True)
    p.add_argument('--output-dir', type=pathlib.Path, required=True)
    p.add_argument('--tasks', nargs='+', required=True, help='suite:id[,id...] e.g. libero_goal:0,1,2')
    p.add_argument('--inits', type=str, default='0-19')
    p.add_argument('--conditions', nargs='+', default=list(rle.CONDITIONS), choices=rle.CONDITIONS)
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
    p.add_argument('--expect-config', default='neo_ladder', choices=list(NEO_CONFIGS))
    p.add_argument('--expect-run', default='')
    p.add_argument('--expect-step', type=int, default=-1)
    p.add_argument('--port-file', type=pathlib.Path, help='Wait for this job-local file for the server port')
    p.add_argument('--server-pid', type=int, default=0)
    p.add_argument('--expect-instance', default='')
    p.add_argument('--max-env-step-ms', type=float, default=0, help='Stop (exit 7) if 50-step mean env.step exceeds this')
    p.add_argument('--max-steps-override', type=int, default=0, help='Local plumbing tests only; 0 keeps official horizons')
    args = p.parse_args()
    args.tasks = rle.parse_tasks(args.tasks)
    lo, _, hi = args.inits.partition('-')
    args.inits = list(range(int(lo), int(hi or lo) + 1))
    args.openpi_root = args.openpi_root.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in ('traces', 'videos', 'diagnostics'):
        (args.output_dir / name).mkdir(exist_ok=True)
    rle.connect = connect  # the only change: run() looks connect up in its module at call time
    import fcntl
    with (args.output_dir / '.runner.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise pilot.PilotError('Another runner owns this output directory', 6)
        try:
            return rle.run(args)
        except Exception as error:
            code = getattr(error, 'exit_code', 2)
            pilot.atomic_json(args.output_dir / 'run_error.json', {'at': pilot.utc_now(), 'exit_code': code,
                              'type': type(error).__name__, 'message': str(error), 'traceback': traceback.format_exc()})
            logging.exception('Evaluation stopped')
            return code


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
