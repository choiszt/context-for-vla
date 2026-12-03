#!/usr/bin/env python3
"""LIBERO-Mem closed-loop evaluation of a GR00T N1.6 checkpoint (Context-for-VLA, 2026-11-01; a project note section 6). Everything is lmem_eval_runner.py itself -- environment, initial states, horizons, success rule,
Memory and prompts, request format, 10-step chunks of which 5 are executed, noise pairing, outputs -- except connect(), as
scripts/groot/run_ladder_eval_groot.py does for scripts/run_ladder_eval.py: the identity check accepts the GR00T server
(serve_groot_policy.py --env libero: config groot_n16_ladder, model_family groot-n1.6, the same protocol; prompts verbatim)
and keeps every other check. Same command line as lmem_eval_runner.py; --expect-config defaults to groot_n16_ladder (the
serving split passes the unit's expect_config). Writes <output-dir>/runner-family.json (this wrapper's and the GR00T
runner's sha256: lmem_eval_runner.py's run spec lists its own scripts only).
"""
import argparse
import importlib.util
import logging
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lmem_eval_runner as L  # noqa: E402  (first: the LIBERO-Mem setup() before anything imports libero)

GROOT_RUNNER = HERE.parent / 'groot' / 'run_ladder_eval_groot.py'
_spec = importlib.util.spec_from_file_location('run_ladder_eval_groot', GROOT_RUNNER)
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)   # imports the same run_ladder_eval module lmem_eval_runner uses


def main():
    if not any(a == '--expect-config' or a.startswith('--expect-config=') for a in sys.argv[1:]):
        sys.argv += ['--expect-config', G.GROOT_CONFIG]
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--output-dir', type=pathlib.Path)
    known, _ = p.parse_known_args()
    if known.output_dir is not None:
        known.output_dir.mkdir(parents=True, exist_ok=True)
        L.pilot.atomic_json(known.output_dir / 'runner-family.json', {
            'at': L.pilot.utc_now(), 'family': G.GROOT_FAMILY, 'config': G.GROOT_CONFIG,
            'runner': 'scripts/liberomem/lmem_eval_runner_groot.py', 'runner_sha256': L.pilot.sha_file(pathlib.Path(__file__)),
            'connect_from': 'scripts/groot/run_ladder_eval_groot.py', 'connect_sha256': L.pilot.sha_file(GROOT_RUNNER),
            'episode_runner_sha256': L.pilot.sha_file(HERE / 'lmem_eval_runner.py')})
    L.rle.connect = G.connect   # the only change: lmem_eval_runner.run() looks connect up in run_ladder_eval at call time
    return L.main()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
