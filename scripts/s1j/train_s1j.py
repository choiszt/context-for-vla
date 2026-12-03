#!/usr/bin/env python3
"""S1j pi0.5 RoboMME training entry (Context-for-VLA, 2026-10-26; the experiment record): scripts/w1/train_w1.py's main()
plus the S1j checks, the pattern of scripts/core1/b2/mme/train_b2w8.py. train_w1.py is shared training code and is not
edited; this entry imports it and replaces two of its module functions before calling its unchanged main(argv):

  make_dataset  returns s1j_data.S1jDataset (= W1Dataset, defined in s1j_data so the spawn loader workers import the
                S1j condition registration when they unpickle it; identity, arrays, images and prompts unchanged)
  prechecks     train_w1's prechecks unchanged (for a text-extension condition: the staged S1j release narrowed to the
                run's condition + 'I', manifest sha256 = run.json text_release_manifest_sha256, every prompt <=
                max_token_len, alignment sample, norm, stream fingerprint, condition invariance), then the S1j checks,
                written to <attempt>/s1j-precheck.json and the 's1j' key of w1-precheck.json:
                  recipe      batch 256 on 4 GPUs, steps = run.json, max_token_len = run.json (the W1 recipe: 120)
                  S1j release s1j_checks.check_s1j_release: extends the W1 release, declares I+PM-J, run_max_token_len =
                              the job's, every row decodes to the I+PM row's W1 fields and is their canonical S1j text,
                              longest text within max_token_len
Importing s1j_data registers I+PM-J with w1_data.canonical_condition before train_w1 parses run.json. Everything else --
recipe, native OpenPI loop, stream fingerprint and resume checks, save hook, publisher, metrics -- is train_w1's.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent              # code/scripts (HERE = code/scripts/s1j)
for _p in (SCRIPTS, SCRIPTS / 'w1', HERE):
    sys.path.insert(0, str(_p))
import s1j_data  # noqa: E402  (registers the S1j condition first)
import s1j_checks  # noqa: E402
import train_w1 as tw  # noqa: E402

VERSION = 's1j-train-v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_config(argv):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--run-json', type=Path)
    a, _ = p.parse_known_args(argv)
    if a.run_json is None:
        raise SystemExit('train_s1j.py needs --run-json (the b2 settings live in run.json)')
    return json.loads(a.run_json.read_text())


def install(run):
    b2 = run.get('b2') or {}
    s1j_condition = run.get('condition') in s1j_data.S1J_CONDITIONS
    base_sha = b2.get('base_release_manifest_sha256')
    original_prechecks = tw.prechecks

    def make_dataset(releases, a, condition, sample_count=None, start_sample=0):
        count = sample_count if sample_count is not None else (a.steps + 1) * a.batch_size
        return s1j_data.S1jDataset(releases, a.mode, condition, a.subset, a.seed, count, a.batch_size,
                                   start_sample=start_sample)

    def prechecks(a, releases, sp):
        started = time.monotonic()
        import w1_checks as wc
        rec = {'version': VERSION, 'condition': a.condition, 's1j_condition': s1j_condition}
        wc.require(int(a.batch_size) == 256 and int(a.fsdp_devices) == 4 and int(a.steps) == int(run['steps']),
                   'S1j keeps the W1 recipe: batch 256 on 4 GPUs, run.json steps (got batch %s, fsdp %s, steps %s)'
                   % (a.batch_size, a.fsdp_devices, a.steps))
        wc.require(int(a.max_token_len) == int(run['max_token_len']),
                   'job max_token_len %s != run.json %s' % (a.max_token_len, run['max_token_len']))
        record, dataset = original_prechecks(a, releases, sp)
        if s1j_condition:
            rec['release'] = {env: s1j_checks.check_s1j_release(release, a.condition, sp, a.max_token_len, base_sha)
                              for env, release in releases.items()}
        rec['recipe'] = {'max_token_len': int(a.max_token_len), 'batch_size': int(a.batch_size),
                         'fsdp_devices': int(a.fsdp_devices), 'steps': int(a.steps)}
        rec['seconds'] = round(time.monotonic() - started, 1)
        record['s1j'] = rec
        (a.attempt_dir / 's1j-precheck.json').write_text(json.dumps(rec, indent=2, default=str) + '\n')
        print('S1J_PRECHECK_PASS ' + json.dumps({'condition': a.condition, 'max_token_len': int(a.max_token_len),
                                                  'resume_step': a.resume_step, 'seconds': rec['seconds']}), flush=True)
        return record, dataset

    tw.make_dataset = make_dataset
    tw.prechecks = prechecks
    return s1j_condition


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    run = run_config(argv)
    s1j_condition = install(run)
    entry = {'version': VERSION, 'run_id': run.get('run_id'), 'condition': run.get('condition'),
             's1j_condition': s1j_condition,
             'code_sha256': {n: sha(HERE / n) for n in ('train_s1j.py', 's1j_data.py', 's1j_checks.py', 's1j_conds.py',
                                                        'robomme_s1j.py')},
             'train_w1_sha256': sha(Path(tw.__file__))}
    print('S1J_TRAIN_ENTRY ' + json.dumps(entry), flush=True)
    attempt = argparse.ArgumentParser(add_help=False)
    attempt.add_argument('--attempt-dir', type=Path)
    known, _ = attempt.parse_known_args(argv)
    if known.attempt_dir is not None:
        known.attempt_dir.mkdir(parents=True, exist_ok=True)
        (known.attempt_dir / 's1j-entry.json').write_text(json.dumps(entry, indent=2) + '\n')
    tw.main(argv)


if __name__ == '__main__':
    main()
