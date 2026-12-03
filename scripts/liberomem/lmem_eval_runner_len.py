#!/usr/bin/env python3
"""LIBERO-Mem closed loop of a pi0.5 checkpoint on the length conditions (Context-for-VLA, 2026-11-11).
Everything is lmem_eval_runner.py itself -- command line, environment, initial states, horizons, success rule, request
format, outputs -- with condition I+PM-L4 added in memory by scripts/liberomem/lmem_len_runner.py (its docstring has the
rule) and the handshake reading the condition's server cap (I+PM-L4 448, every other condition 200)."""
import argparse
import logging
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lmem_eval_runner as L  # noqa: E402  (first: the LIBERO-Mem setup() before anything imports libero)
import lmem_len_runner  # noqa: E402


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--output-dir', type=pathlib.Path)
    known, _ = p.parse_known_args()
    lmem_len_runner.install(L, known.output_dir)
    return L.main()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
