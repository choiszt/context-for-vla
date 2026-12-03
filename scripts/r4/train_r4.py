#!/usr/bin/env python3
"""R4 training entry (Context-for-VLA, 2026-11-08, Context-for-VLA): scripts/w1/train_w1.py's main() with two
additions, the pattern of scripts/w7/train_w7.py. train_w1.py is shared training code and is not edited; this entry
imports it and replaces two of its module functions before calling its unchanged main(argv):

  make_dataset  returns r4_data.R4Dataset (a W1Dataset; identity, arrays and images inherited unchanged). For the run's
                own condition (I+PM) it applies run.json text_mix (the R4 writer noise, frozen plan
                scripts/r4/data/r4-plan.json); every other dataset (the condition-invariance peers) has none.
  prechecks     runs train_w1's prechecks unchanged, then the R4 checks (r4_checks.py: plan vs staged release, segment
                classes, the first 64 batches' prompts, sporadic / jitter rates, token bound, resume equality), written
                to <attempt>/r4-precheck.json and the 'r4' key of the precheck record.
Everything else -- recipe, native OpenPI loop, stream fingerprint and resume checks, save hook, publisher, metrics -- is
train_w1's.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE.parent / 'w1', HERE):  # scripts, scripts/w1, scripts/r4 (first)
    sys.path.insert(0, str(_p))
import r4_data  # noqa: E402
import r4_checks  # noqa: E402
import train_w1 as tw  # noqa: E402

VERSION = 'r4-train-v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_config(argv):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--run-json', type=Path)
    a, _ = p.parse_known_args(argv)
    if a.run_json is None:
        raise SystemExit('train_r4.py needs --run-json (R4 settings live in run.json)')
    return json.loads(a.run_json.read_text())


def install(run):
    tm = r4_data.validate_text_mix(run.get('text_mix'), run.get('seed'))
    if tm is None:
        raise SystemExit('train_r4.py: run.json has no R4 text_mix')
    original_prechecks = tw.prechecks

    def make_dataset(releases, a, condition, sample_count=None, start_sample=0):
        count = sample_count if sample_count is not None else (a.steps + 1) * a.batch_size
        return r4_data.R4Dataset(releases, a.mode, condition, a.subset, a.seed, count, a.batch_size,
                                 start_sample=start_sample, text_mix=tm if condition == a.condition else None)

    def prechecks(a, releases, sp):
        record, dataset = original_prechecks(a, releases, sp)
        started = time.monotonic()
        r4 = {'version': VERSION, 'text_mix': r4_checks.check_text_mix(dataset, tm, sp, a.max_token_len),
              'text_mix_resume': None}
        if a.resume_step is not None:
            r4['text_mix_resume'] = r4_checks.check_text_mix_resume(tw.training_dataset(releases, a), dataset)
        r4['seconds'] = round(time.monotonic() - started, 1)
        record['r4'] = r4
        (a.attempt_dir / 'r4-precheck.json').write_text(json.dumps(r4, indent=2, default=str) + '\n')
        print('R4_PRECHECK_PASS ' + json.dumps({
            'condition': a.condition, 'plan_sha256': tm['plan_sha256'], 'resume_step': a.resume_step,
            'samples': r4['text_mix']['samples']['kinds'], 'token_bound': r4['text_mix']['token_bound'],
            'seconds': r4['seconds']}), flush=True)
        return record, dataset

    tw.make_dataset = make_dataset
    tw.prechecks = prechecks
    return tm


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    run = run_config(argv)
    tm = install(run)
    entry = {'version': VERSION, 'run_id': run.get('run_id'), 'condition': run.get('condition'),
             'text_mix': {k: v for k, v in tm.items() if k != 'rule'},
             'code_sha256': {n: sha(HERE / n) for n in ('train_r4.py', 'r4_data.py', 'r4_checks.py', 'r4_noise.py',
                                                        'r4_params.py', 'data/r4-plan.json', 'data/r4-params.json')},
             'train_w1_sha256': sha(Path(tw.__file__))}
    print('R4_TRAIN_ENTRY ' + json.dumps(entry), flush=True)
    attempt = argparse.ArgumentParser(add_help=False)
    attempt.add_argument('--attempt-dir', type=Path)
    known, _ = attempt.parse_known_args(argv)
    if known.attempt_dir is not None:
        known.attempt_dir.mkdir(parents=True, exist_ok=True)
        (known.attempt_dir / 'r4-entry.json').write_text(json.dumps(entry, indent=2) + '\n')
    tw.main(argv)


if __name__ == '__main__':
    main()
