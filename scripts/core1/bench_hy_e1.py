#!/usr/bin/env python3
"""Hy E1 memory / speed bench (core wave 1, 2026-10-17): scripts/hyvla/bench_hyvla_train.py (1 GPU, real UMI weights,
forward + backward on synthetic batches of the real shapes, no optimizer / DeepSpeed) with the RoboMME text cap set to
BENCH_MAX_TEXT_TOKENS and the prompts of BENCH_PROMPTS (real E1 table strings). Hy right-pads every prompt to the cap,
so the cap, not the prompt, sets the language sequence length. Arguments are bench_hyvla_train.py's.
"""
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cvla_hyvla_data as cd  # noqa: E402

cap = int(os.environ['BENCH_MAX_TEXT_TOKENS'])
cd.ENV_SPEC['robomme'] = dict(cd.ENV_SPEC['robomme'], max_text_tokens=cap)
import bench_hyvla_train as bench  # noqa: E402

if os.environ.get('BENCH_PROMPTS'):
    bench.PROMPTS = json.loads(Path(os.environ['BENCH_PROMPTS']).read_text())
print('CORE1_BENCH ' + json.dumps({'max_text_tokens': cap, 'prompts': len(bench.PROMPTS),
                                    'prompt_chars': [len(p) for p in bench.PROMPTS]}), flush=True)
bench.main()
