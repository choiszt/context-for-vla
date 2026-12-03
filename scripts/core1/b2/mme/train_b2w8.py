#!/usr/bin/env python3
"""Batch-2 pi0.5 RoboMME training entry for the w8 text conditions (Context-for-VLA, 2026-10-18;
project notes): scripts/w1/train_w1.py's main() plus the w8 checks, the pattern of
scripts/w7/train_w7.py and scripts/w7l/train_w7l.py. train_w1.py is shared training code and is not edited; this entry
imports it and replaces two of its module functions before calling its unchanged main(argv):

  make_dataset  returns b2w8_data.W8Dataset (= W1Dataset, defined in b2w8_data so the spawn loader workers import the
                w8 condition registration when they unpickle it; identity, arrays, images and prompts unchanged)
  prechecks     train_w1's prechecks unchanged (for a text-extension condition: the staged w8 release narrowed to the run's
                condition + 'I', manifest sha256 = run.json text_release_manifest_sha256, every prompt <= max_token_len,
                alignment sample, norm, stream fingerprint, condition invariance), then the batch-2 checks, written to
                <attempt>/b2w8-precheck.json and the 'b2w8' key of w1-precheck.json:
                  recipe        batch 256 on 4 GPUs, steps = run.json, max_token_len = run.json (the W1 recipe; only
                                max_token_len may differ from 120, and only in masked padding positions)
                  w8 release    b2w8_checks.check_w8_release: extends the W1 release, declares the condition, gate
                                passed, run_max_token_len = the job's, every row parses (w8_text.split_lines) with the I
                                row's instruction, longest text within max_token_len
Importing b2w8_data registers the w8 condition names with w1_data.canonical_condition before train_w1 parses run.json.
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
SCRIPTS = HERE.parents[2]          # code/scripts (HERE = code/scripts/core1/b2/mme)
for _p in (SCRIPTS, SCRIPTS / 'w1', SCRIPTS / 'w8', HERE):
    sys.path.insert(0, str(_p))
import b2w8_data  # noqa: E402  (registers the w8 conditions first)
import b2w8_checks  # noqa: E402
import train_w1 as tw  # noqa: E402

VERSION = 'b2w8-train-v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_config(argv):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--run-json', type=Path)
    a, _ = p.parse_known_args(argv)
    if a.run_json is None:
        raise SystemExit('train_b2w8.py needs --run-json (the b2 settings live in run.json)')
    return json.loads(a.run_json.read_text())


def install(run):
    b2 = run.get('b2') or {}
    w8_condition = run.get('condition') in b2w8_data.W8_CONDITIONS
    base_sha = b2.get('base_release_manifest_sha256')
    original_prechecks = tw.prechecks

    def make_dataset(releases, a, condition, sample_count=None, start_sample=0):
        count = sample_count if sample_count is not None else (a.steps + 1) * a.batch_size
        return b2w8_data.W8Dataset(releases, a.mode, condition, a.subset, a.seed, count, a.batch_size,
                                   start_sample=start_sample)

    def prechecks(a, releases, sp):
        started = time.monotonic()
        import w1_checks as wc
        rec = {'version': VERSION, 'condition': a.condition, 'w8_condition': w8_condition}
        wc.require(int(a.batch_size) == 256 and int(a.fsdp_devices) == 4 and int(a.steps) == int(run['steps']),
                   'b2w8 keeps the W1 recipe: batch 256 on 4 GPUs, run.json steps (got batch %s, fsdp %s, steps %s)'
                   % (a.batch_size, a.fsdp_devices, a.steps))
        wc.require(int(a.max_token_len) == int(run['max_token_len']),
                   'job max_token_len %s != run.json %s' % (a.max_token_len, run['max_token_len']))
        record, dataset = original_prechecks(a, releases, sp)
        if w8_condition:
            rec['release'] = {env: b2w8_checks.check_w8_release(release, a.condition, sp, a.max_token_len, base_sha)
                              for env, release in releases.items()}
        rec['recipe'] = {'max_token_len': int(a.max_token_len), 'batch_size': int(a.batch_size),
                         'fsdp_devices': int(a.fsdp_devices), 'steps': int(a.steps)}
        rec['seconds'] = round(time.monotonic() - started, 1)
        record['b2w8'] = rec
        (a.attempt_dir / 'b2w8-precheck.json').write_text(json.dumps(rec, indent=2, default=str) + '\n')
        print('B2W8_PRECHECK_PASS ' + json.dumps({'condition': a.condition, 'max_token_len': int(a.max_token_len),
                                                   'resume_step': a.resume_step, 'seconds': rec['seconds']}), flush=True)
        return record, dataset

    tw.make_dataset = make_dataset
    tw.prechecks = prechecks
    return w8_condition


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    run = run_config(argv)
    w8_condition = install(run)
    entry = {'version': VERSION, 'run_id': run.get('run_id'), 'condition': run.get('condition'),
             'w8_condition': w8_condition,
             'code_sha256': {n: sha(HERE / n) for n in ('train_b2w8.py', 'b2w8_data.py', 'b2w8_checks.py')},
             'w8_sha256': {n: sha(SCRIPTS / 'w8' / n) for n in ('w8_data.py', 'w8_text.py')},
             'train_w1_sha256': sha(Path(tw.__file__))}
    print('B2W8_TRAIN_ENTRY ' + json.dumps(entry), flush=True)
    attempt = argparse.ArgumentParser(add_help=False)
    attempt.add_argument('--attempt-dir', type=Path)
    known, _ = attempt.parse_known_args(argv)
    if known.attempt_dir is not None:
        known.attempt_dir.mkdir(parents=True, exist_ok=True)
        (known.attempt_dir / 'b2w8-entry.json').write_text(json.dumps(entry, indent=2) + '\n')
    tw.main(argv)


if __name__ == '__main__':
    main()
