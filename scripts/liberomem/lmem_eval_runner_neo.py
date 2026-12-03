#!/usr/bin/env python3
"""LIBERO-Mem closed-loop evaluation of a NEO-VLA step (2026-11-07, Context-for-VLA; as
lmem_eval_runner_groot.py). Everything is lmem_eval_runner.py itself -- environment, initial states, horizons, success
rule, Memory and prompts, request format, noise pairing, outputs -- except two things:
  * connect() from scripts/neo/run_ladder_eval_neo.py: the identity check accepts the NEO server (serve_neo_policy.py
    --env liberomem: config neo_lmem, model_family neo-vla) and keeps every other check;
  * REPLAN = LADDER_EXEC_STEPS (16): NEO executes 16 rows of each chunk (the authors' horizon; the server refuses a
    history closer than the step's min_gap 8, so the runner's 5 cannot be served). Refuses to run without it.
Same command line as lmem_eval_runner.py; --expect-config defaults to neo_lmem. Writes <output-dir>/runner-family.json.
"""
import argparse
import importlib.util
import logging
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lmem_eval_runner as L  # noqa: E402  (first: the LIBERO-Mem setup() before anything imports libero)

NEO_RUNNER = HERE.parent / 'neo' / 'run_ladder_eval_neo.py'
_spec = importlib.util.spec_from_file_location('run_ladder_eval_neo', NEO_RUNNER)
N = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(N)   # imports the same run_ladder_eval module lmem_eval_runner uses
NEO_CONFIG = 'neo_lmem'


def main():
    if N.EXEC_STEPS is None:
        raise SystemExit('NEO LIBERO-Mem evaluation needs LADDER_EXEC_STEPS (16); got %r'
                         % os.environ.get('LADDER_EXEC_STEPS'))
    if not any(a == '--expect-config' or a.startswith('--expect-config=') for a in sys.argv[1:]):
        sys.argv += ['--expect-config', NEO_CONFIG]
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--output-dir', type=pathlib.Path)
    known, _ = p.parse_known_args()
    if known.output_dir is not None:
        known.output_dir.mkdir(parents=True, exist_ok=True)
        L.pilot.atomic_json(known.output_dir / 'runner-family.json', {
            'at': L.pilot.utc_now(), 'family': 'neo-vla', 'config': NEO_CONFIG, 'replan': N.EXEC_STEPS,
            'runner': 'scripts/liberomem/lmem_eval_runner_neo.py', 'runner_sha256': L.pilot.sha_file(pathlib.Path(__file__)),
            'connect_from': 'scripts/neo/run_ladder_eval_neo.py', 'connect_sha256': L.pilot.sha_file(NEO_RUNNER),
            'episode_runner_sha256': L.pilot.sha_file(HERE / 'lmem_eval_runner.py')})
    L.REPLAN = N.EXEC_STEPS   # read by run_episode at call time
    L.rle.connect = N.connect   # lmem_eval_runner.run() looks connect up in run_ladder_eval at call time
    return L.main()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
