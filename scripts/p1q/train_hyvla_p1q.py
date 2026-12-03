#!/usr/bin/env python3
"""Training entry of the p1q Hy RoboMME run (Context-for-VLA, 2026-10-26; the experiment record):
p1q_hy_data.install() (the I+PM-g2 condition name), then the unchanged train_hyvla_ctx.main() with the same command line
(run.json hyvla.entry points here; hyvla_train.py launches it with accelerate exactly like train_hyvla_ctx.py) -- the
pattern of scripts/core1/b2/mme/train_hyvla_b2.py. Local rank 0 logs the condition and the text cap (hyvla_model.tokenize
refuses a prompt over the cap, never truncating; the preparation's job-view data check check_p1q_hy_data.py verified the
whole table against the cap).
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
    import p1q_hy_data
    version = p1q_hy_data.install()
    run = run_json()
    if os.environ.get('LOCAL_RANK', '0') == '0':
        print('P1Q_HY_ENTRY ' + json.dumps({'version': version, 'condition': run['condition'],
                                             'max_text_tokens': run['hyvla']['max_text_tokens'],
                                             'core1': {k: (run.get('core1') or {}).get(k) for k in ('key', 'names')},
                                             'text_release': (run.get('text_release') or {}).get('release')}), flush=True)
    import train_hyvla_ctx
    train_hyvla_ctx.main()


if __name__ == '__main__':
    main()
