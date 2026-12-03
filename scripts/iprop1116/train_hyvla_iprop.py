#!/usr/bin/env python3
"""Training entry of the RoboMME C[0,9] (I+Prop) Hy run (Context-for-VLA, 2026-11-16; a copy of
scripts/core1/b2/mme/train_hyvla_b2.py): iprop_hy_data.install() (the I+Prop condition name), then the unchanged
train_hyvla_ctx.main() with the same command line (run.json hyvla.entry points here; hyvla_train.py launches it with
accelerate exactly like train_hyvla_ctx.py). Local rank 0 logs the condition and the text cap (hyvla_model.tokenize
refuses a prompt over the cap, never truncating; the preparation's job-view data check check_iprop_hy_data.py verified
the whole table against the cap).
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
    import iprop_hy_data
    version = iprop_hy_data.install()
    run = run_json()
    if os.environ.get('LOCAL_RANK', '0') == '0':
        print('IPROP_HY_ENTRY ' + json.dumps({'version': version, 'condition': run['condition'],
                                               'max_text_tokens': run['hyvla']['max_text_tokens'],
                                               'b2': {k: (run.get('b2') or {}).get(k) for k in ('key', 'names', 'text_release')}}),
              flush=True)
    import train_hyvla_ctx
    train_hyvla_ctx.main()


if __name__ == '__main__':
    main()
