#!/usr/bin/env python3
"""LIBERO-Mem closed loop of a GR00T N1.6 checkpoint on the length conditions (Context-for-VLA, 2026-11-11).
Everything is lmem_eval_runner_groot.py (and through it lmem_eval_runner.py) -- command line, GR00T connect(),
environment, initial states, horizons, success rule, outputs -- with condition I+PM-L4 added in memory by
scripts/liberomem/lmem_len_runner.py and the GR00T handshake reading the condition's server cap (the shard's train-run.json
max_token_len: I+PM-L4 448; every other condition 200 as before)."""
import argparse
import logging
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lmem_eval_runner_groot as GW  # noqa: E402  (imports lmem_eval_runner first, as the GR00T runner does)
import lmem_len_runner  # noqa: E402


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--output-dir', type=pathlib.Path)
    known, _ = p.parse_known_args()
    # GW.main() sets run_ladder_eval.connect = GW.G.connect at its start: wrap GW.G.connect itself
    lmem_len_runner.install(GW.L, known.output_dir, connect_owner=GW.G)
    return GW.main()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
