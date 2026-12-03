#!/usr/bin/env python3
"""LIBERO-Mem closed loop of a pi0.5 checkpoint with another training demonstration's text at the same step (Context-for-VLA, 2026-11-10; an evaluation request). Everything is lmem_eval_runner.py itself -- command line,
environment, initial states, horizons, success rule, request format, outputs -- except the prompt's field lines, replaced
in memory by scripts/liberomem/lmem_donor.py (its docstring has the rule)."""
import argparse
import logging
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lmem_eval_runner as L  # noqa: E402  (first: the LIBERO-Mem setup() before anything imports libero)
import lmem_donor  # noqa: E402


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--output-dir', type=pathlib.Path)
    known, _ = p.parse_known_args()
    lmem_donor.install(L, known.output_dir)
    return L.main()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
