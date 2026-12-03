#!/usr/bin/env python3
"""LIBERO-Mem closed loop of a GR00T N1.6 checkpoint with another training demonstration's text at the same step
(Context-for-VLA, 2026-11-10; an evaluation request). Everything is lmem_eval_runner_groot.py (and through
it lmem_eval_runner.py) -- command line, GR00T connect(), environment, initial states, horizons, success rule, outputs --
except the prompt's field lines, replaced in memory by scripts/liberomem/lmem_donor.py."""
import argparse
import logging
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lmem_eval_runner_groot as GW  # noqa: E402  (imports lmem_eval_runner first, as the GR00T runner does)
import lmem_donor  # noqa: E402


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--output-dir', type=pathlib.Path)
    known, _ = p.parse_known_args()
    lmem_donor.install(GW.L, known.output_dir)
    return GW.main()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
