#!/usr/bin/env python3
"""Batch-2 X-VLA training entry (Context-for-VLA, 2026-10-18; project notes): the core-wave-1
entry scripts/core1/xvoft/xvla_core1_entry.py with the batch-2 registry. run.json xvla.entry of the batch-2 X-VLA
RoboMME runs. Registers the w8 condition names in this process's w1_data.SLUGS (b2_conds.register: additive and
idempotent -- the slugs scripts/w8/w8_data.py adds for pi0.5) and then runs the unchanged X-VLA entry
train_xvla_ctx.main() from the same code/ directory. w1_data is the run's own copy (code/w1_data.py), the module
cvla_hyvla_data.W1Source imports; DataLoader workers are forked from this process and inherit the registration.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import w1_data  # noqa: E402
import b2_conds  # noqa: E402

b2_conds.register(w1_data)
import train_xvla_ctx  # noqa: E402

if __name__ == '__main__':
    train_xvla_ctx.main()
