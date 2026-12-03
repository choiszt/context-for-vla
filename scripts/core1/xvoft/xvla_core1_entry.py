#!/usr/bin/env python3
"""Core wave 1 X-VLA training entry (Context-for-VLA, 2026-10-17; project notes).

run.json xvla.entry of the core-wave-1 X-VLA runs. Registers the core condition names in this process's w1_data.SLUGS
(core1_conds.register: additive and idempotent -- the slugs scripts/w7l/w7l_data.py, scripts/w7/w7_data.py and
scripts/w4/w4_data.py add for pi0.5) and then runs the unchanged X-VLA entry train_xvla_ctx.main() from the same code/
directory. w1_data is the run's own copy (code/w1_data.py), the module cvla_hyvla_data.W1Source imports; DataLoader
workers are forked from this process and inherit the registration. Nothing else differs from an xv run.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import w1_data  # noqa: E402
import core1_conds  # noqa: E402

core1_conds.register(w1_data)
import train_xvla_ctx  # noqa: E402

if __name__ == '__main__':
    train_xvla_ctx.main()
