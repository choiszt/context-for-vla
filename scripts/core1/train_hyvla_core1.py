#!/usr/bin/env python3
"""Training entry of the core-wave-1 Hy runs (Context-for-VLA, 2026-10-17; project notes):
core1_hy_data.install() (condition names; per-sample text mix from run.json 'text_mix'), then the unchanged
train_hyvla_ctx.main() with the same command line (run.json hyvla.entry points here; hyvla_train.py launches it with
accelerate exactly like train_hyvla_ctx.py). Before training, local rank 0 recomputes the run.json text_mix record
(decision-sequence sha256 over the whole run, as the pi0.5 w7 job does) and refuses to train on any mismatch.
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


def check_text_mix(run):
    tm = run.get('text_mix')
    if not tm:
        return None
    import w7_data
    w7_data.validate_text_mix(tm, run['seed'])
    total = (int(run['recipe']['steps']) + 1) * int(run['recipe']['global_batch_size'])
    if int(tm['sample_count']) != total:
        raise SystemExit('text_mix sample_count %s != (steps + 1) x global batch %d' % (tm['sample_count'], total))
    if run['condition'] != 'I+PM' or run['env'] != 'robomme':
        raise SystemExit('text_mix is defined for RoboMME runs of nominal condition I+PM')
    fresh = w7_data.text_mix_record(tm['mode'], run['seed'], tm['sample_count'], tm.get('p'))
    keys = ('mask_sha256', 'affected', 'threshold_63') if tm['mode'] in ('unk', 'wrong') else ('sequence_sha256', 'counts')
    bad = {k: (tm.get(k), fresh.get(k)) for k in keys if tm.get(k) != fresh.get(k)}
    if bad:
        raise SystemExit('text_mix record differs from the recomputation: %s' % bad)
    return {k: fresh[k] for k in keys}


def main():
    import core1_hy_data
    version = core1_hy_data.install()
    run = run_json()
    if os.environ.get('LOCAL_RANK', '0') == '0':
        checked = check_text_mix(run)
        print('CORE1_HY_ENTRY ' + json.dumps({'version': version, 'condition': run['condition'],
                                               'text_mix': (run.get('text_mix') or {}).get('mode'),
                                               'text_mix_check': checked,
                                               'max_text_tokens': run['hyvla']['max_text_tokens']}), flush=True)
    import train_hyvla_ctx
    train_hyvla_ctx.main()


if __name__ == '__main__':
    main()
