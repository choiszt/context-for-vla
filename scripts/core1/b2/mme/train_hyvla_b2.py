#!/usr/bin/env python3
"""Training entry of the batch-2 Hy RoboMME runs (Context-for-VLA, 2026-10-18; project notes):
b2_hy_data.install() (the w8 condition names), then the unchanged train_hyvla_ctx.main() with the same command line
(run.json hyvla.entry points here; hyvla_train.py launches it with accelerate exactly like train_hyvla_ctx.py) -- the
pattern of scripts/core1/train_hyvla_core1.py without the text mix. Local rank 0 logs the condition and the text cap
(hyvla_model.tokenize refuses a prompt over the cap, never truncating; the preparation's job-view data check
check_b2_hy_data.py verified the whole table against the cap).
"""
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def run_json():
    argv = sys.argv[1:]
    return json.loads(Path(argv[argv.index('--run-json') + 1]).read_text())


def main():
    import b2_hy_data
    version = b2_hy_data.install()
    run = run_json()
    if os.environ.get('LOCAL_RANK', '0') == '0':
        print('B2_HY_ENTRY ' + json.dumps({'version': version, 'condition': run['condition'],
                                            'max_text_tokens': run['hyvla']['max_text_tokens'],
                                            'b2': {k: (run.get('b2') or {}).get(k) for k in ('key', 'names', 'text_release')}}),
              flush=True)
    import train_hyvla_ctx
    train_hyvla_ctx.main()


if __name__ == '__main__':
    main()
