#!/usr/bin/env python3
"""W7L training entry (Context-for-VLA, 2026-10-16, experiment E1): scripts/w1/train_w1.py's main() plus the E1 checks.

train_w1.py is shared training code and is not edited; this entry imports it and replaces two of its module functions
before calling its unchanged main(argv), exactly as scripts/w4/train_w4.py does:

  make_dataset  returns w7l_data.W7LDataset (= W1Dataset, defined in w7l_data so spawn loader workers import the E1
                condition names before they resolve the condition; identity, arrays, images and prompts unchanged)
  prechecks     train_w1's prechecks unchanged (for an E1 text condition: its release narrowed to the run's own
                condition + 'I', every prompt <= max_token_len, alignment rows re-checked against the online audit
                text), then the W7L checks written to <attempt>/w7l-precheck.json and the 'w7l' key of w1-precheck.json:
                  recipe        run.json max_token_len == the E1 limit (1032) and the job trains with it; 4-GPU FSDP,
                                batch 256 (the W1 recipe; only max_token_len differs, and only in masked positions)
                  E1 condition  w7l_checks.check_w7l_release: the staged table is, row for row, w7l_text.transform of
                                the same row's base I+PM / N string, recomputed from the release's own lookup tables and
                                padding blocks (sha256 re-verified), no unchecked source, all prompts within the limit
                The short control (condition I+PM, the W1 release) gets only the recipe checks.
Everything else -- recipe, native OpenPI loop, stream fingerprint and resume checks, save hook, publisher, metrics,
gpu-memory.json -- is train_w1's.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE.parent / 'w1', HERE):  # scripts, scripts/w1, scripts/w7l (first)
    sys.path.insert(0, str(_p))
import w7l_data  # noqa: E402  (registers the E1 conditions first)
import w7l_checks  # noqa: E402
import w7l_text  # noqa: E402
import train_w1 as tw  # noqa: E402

VERSION = 'w7l-train-v1'
E1_MAX_TOKEN_LEN = 1032


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_config(argv):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--run-json', type=Path)
    a, _ = p.parse_known_args(argv)
    if a.run_json is None:
        raise SystemExit('train_w7l.py needs --run-json (W7L settings live in run.json)')
    return json.loads(a.run_json.read_text())


def install(run):
    w7l = run.get('w7l') or {}
    text_condition = run.get('condition') in w7l_data.W7L_CONDITIONS
    base_sha = w7l.get('base_release_manifest_sha256')
    original_prechecks = tw.prechecks

    def make_dataset(releases, a, condition, sample_count=None, start_sample=0):
        count = sample_count if sample_count is not None else (a.steps + 1) * a.batch_size
        return w7l_data.W7LDataset(releases, a.mode, condition, a.subset, a.seed, count, a.batch_size,
                                   start_sample=start_sample)

    def prechecks(a, releases, sp):
        started = time.monotonic()
        w = {'version': VERSION, 'condition': a.condition, 'text_condition': text_condition}
        import w1_checks as wc
        wc.require(int(a.max_token_len) == E1_MAX_TOKEN_LEN == int(run.get('max_token_len', -1)),
                   'E1 runs train with max_token_len %d (run.json %s, job %s)' % (E1_MAX_TOKEN_LEN, run.get('max_token_len'),
                                                                                  a.max_token_len))
        wc.require(int(a.batch_size) == 256 and int(a.fsdp_devices) == 4 and int(a.steps) == int(run['steps']),
                   'E1 keeps the W1 recipe: batch 256 on 4 GPUs (got batch %s, fsdp %s)' % (a.batch_size, a.fsdp_devices))
        record, dataset = original_prechecks(a, releases, sp)
        if text_condition:
            w['release'] = {env: w7l_checks.check_w7l_release(release, a.condition, sp, a.max_token_len, base_sha)
                            for env, release in releases.items()}
        w['recipe'] = {'max_token_len': int(a.max_token_len), 'batch_size': int(a.batch_size),
                       'fsdp_devices': int(a.fsdp_devices), 'steps': int(a.steps)}
        w['seconds'] = round(time.monotonic() - started, 1)
        record['w7l'] = w
        (a.attempt_dir / 'w7l-precheck.json').write_text(json.dumps(w, indent=2, default=str) + '\n')
        print('W7L_PRECHECK_PASS ' + json.dumps({'condition': a.condition, 'text_condition': text_condition,
                                                 'max_token_len': a.max_token_len, 'seconds': w['seconds']}), flush=True)
        return record, dataset

    tw.make_dataset = make_dataset
    tw.prechecks = prechecks
    return text_condition


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    run = run_config(argv)
    text_condition = install(run)
    entry = {'version': VERSION, 'run_id': run.get('run_id'), 'condition': run.get('condition'),
             'text_condition': text_condition, 'max_token_len': run.get('max_token_len'),
             'code_sha256': dict(w7l_text.code_sha256(), **{n: sha(HERE / n) for n in
                                                            ('train_w7l.py', 'w7l_data.py', 'w7l_checks.py')}),
             'train_w1_sha256': sha(Path(tw.__file__))}
    print('W7L_TRAIN_ENTRY ' + json.dumps(entry), flush=True)
    attempt = argparse.ArgumentParser(add_help=False)
    attempt.add_argument('--attempt-dir', type=Path)
    known, _ = attempt.parse_known_args(argv)
    if known.attempt_dir is not None:
        known.attempt_dir.mkdir(parents=True, exist_ok=True)
        (known.attempt_dir / 'w7l-entry.json').write_text(json.dumps(entry, indent=2) + '\n')
    tw.main(argv)


if __name__ == '__main__':
    main()
