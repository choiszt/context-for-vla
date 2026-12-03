#!/usr/bin/env python3
"""W4 training entry (Context-for-VLA, 2026-10-03): scripts/w1/train_w1.py's main() with two additions.

train_w1.py is shared training code and is not edited; this entry imports it and replaces two of its module
functions before calling its unchanged main(argv):

  make_dataset  returns w4_data.W4Dataset (a W1Dataset; identity, arrays and images inherited unchanged). For the
                run's own condition it applies run.json field_dropout (wave w4f); every other dataset (the
                condition-invariance peers) has none.
  prechecks     runs train_w1's prechecks unchanged, then the W4 checks (w4_checks.py) and writes them to
                <attempt>/w4-precheck.json and the 'w4' key of w1-precheck.json:
                  field dropout   the whole-run mask equals the prepared one (sha256 over every sample), the rate
                                  matches p, dropped prompts are exactly the bare instruction ('I' table = the
                                  evaluation drop probe's prompt), kept prompts are the run condition's; on resume,
                                  the resumed decisions equal the uninterrupted run's;
                  nocoord (w4n)   every row of the run's nc table equals w4_nocoord.nocoord_prompt of that row's
                                  I+PM fields, no coordinate, progress 'none' at every episode start, token bound.
Importing w4_data registers the nocoord condition names (I+PM-nc, I+M-nc) with w1_data.canonical_condition before
train_w1 parses run.json. Everything else -- recipe, native OpenPI loop, stream fingerprint and resume checks, save
hook, publisher, metrics -- is train_w1's.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE.parent / 'w1', HERE):  # scripts, scripts/w1, scripts/w4 (first)
    sys.path.insert(0, str(_p))
import w4_data  # noqa: E402  (registers the nocoord conditions first)
import w4_checks  # noqa: E402
import train_w1 as tw  # noqa: E402

VERSION = 'w4-train-v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_config(argv):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--run-json', type=Path)
    a, _ = p.parse_known_args(argv)
    if a.run_json is None:
        raise SystemExit('train_w4.py needs --run-json (W4 settings live in run.json)')
    return json.loads(a.run_json.read_text())


def install(run):
    fd = w4_data.validate_dropout(run.get('field_dropout'), run.get('seed'))
    nocoord = run.get('condition') in w4_data.NOCOORD_CONDITIONS
    base_sha = (run.get('w4') or {}).get('base_release_manifest_sha256')
    original_prechecks = tw.prechecks

    def make_dataset(releases, a, condition, sample_count=None, start_sample=0):
        count = sample_count if sample_count is not None else (a.steps + 1) * a.batch_size
        return w4_data.W4Dataset(releases, a.mode, condition, a.subset, a.seed, count, a.batch_size,
                                 start_sample=start_sample, field_dropout=fd if condition == a.condition else None)

    def prechecks(a, releases, sp):
        record, dataset = original_prechecks(a, releases, sp)
        started = time.monotonic()
        w4 = {'version': VERSION, 'field_dropout': None, 'dropout_resume': None, 'nocoord': None}
        if fd is not None:
            w4['field_dropout'] = w4_checks.check_field_dropout(dataset, fd, sp, a.max_token_len)
            if a.resume_step is not None:
                w4['dropout_resume'] = w4_checks.check_dropout_resume(tw.training_dataset(releases, a), dataset)
        if nocoord:
            w4['nocoord'] = {env: w4_checks.check_nocoord_release(release, a.condition, sp, a.max_token_len, base_sha)
                             for env, release in releases.items()}
        w4['seconds'] = round(time.monotonic() - started, 1)
        record['w4'] = w4
        (a.attempt_dir / 'w4-precheck.json').write_text(json.dumps(w4, indent=2, default=str) + '\n')
        print('W4_PRECHECK_PASS ' + json.dumps({
            'condition': a.condition, 'field_dropout_p': fd and fd['p'],
            'run_fraction': w4['field_dropout'] and w4['field_dropout']['run_fraction'],
            'resume_step': a.resume_step, 'nocoord': nocoord, 'seconds': w4['seconds']}), flush=True)
        return record, dataset

    tw.make_dataset = make_dataset
    tw.prechecks = prechecks
    return fd, nocoord


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    run = run_config(argv)
    fd, nocoord = install(run)
    entry = {'version': VERSION, 'run_id': run.get('run_id'), 'condition': run.get('condition'),
             'field_dropout': fd, 'nocoord': nocoord,
             'code_sha256': {n: sha(HERE / n) for n in ('train_w4.py', 'w4_data.py', 'w4_checks.py', 'w4_nocoord.py')},
             'train_w1_sha256': sha(Path(tw.__file__))}
    print('W4_TRAIN_ENTRY ' + json.dumps(entry), flush=True)
    attempt = argparse.ArgumentParser(add_help=False)
    attempt.add_argument('--attempt-dir', type=Path)
    known, _ = attempt.parse_known_args(argv)
    if known.attempt_dir is not None:
        known.attempt_dir.mkdir(parents=True, exist_ok=True)
        (known.attempt_dir / 'w4-entry.json').write_text(json.dumps(entry, indent=2) + '\n')
    tw.main(argv)


if __name__ == '__main__':
    main()
