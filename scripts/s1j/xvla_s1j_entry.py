#!/usr/bin/env python3
"""S1j X-VLA training entry (Context-for-VLA, 2026-10-26; the experiment record): scripts/core1/b2/mme/xvla_b2_entry.py
with the S1j registry. run.json xvla.entry of the S1j X-VLA RoboMME run. Registers I+PM-J in this process's
w1_data.SLUGS (s1j_conds.register: additive and idempotent -- the slug of the S1j eval overlay's w1_data.py) and then runs
the unchanged X-VLA entry train_xvla_ctx.main() from the same code/ directory. w1_data is the run's own copy
(code/w1_data.py), the module cvla_hyvla_data.W1Source imports; DataLoader workers are forked from this process and
inherit the registration.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import w1_data  # noqa: E402
import s1j_conds  # noqa: E402

s1j_conds.register(w1_data)
import train_xvla_ctx  # noqa: E402

if __name__ == '__main__':
    train_xvla_ctx.main()
