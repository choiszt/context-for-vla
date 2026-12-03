#!/usr/bin/env python3
"""Wave w7 training entry (Context-for-VLA, 2026-10-16): scripts/w1/train_w1.py's main() with two additions, the pattern of
scripts/w4/train_w4.py. train_w1.py is shared training code and is not edited; this entry imports it and replaces two of
its module functions before calling its unchanged main(argv):

  make_dataset  returns w7_data.W7Dataset (a W1Dataset; identity, arrays and images inherited unchanged). For the run's own
                condition it applies run.json text_mix (E4a unk, E4b wrong, E6 mix4); every other dataset (the
                condition-invariance peers) has none.
  prechecks     runs train_w1's prechecks unchanged, then the w7 checks (w7_checks.py), written to
                <attempt>/w7-precheck.json and the 'w7' key of w1-precheck.json:
                  text_mix       whole-run decision sha256 equals the prepared one; rates; every prompt of the first 64
                                 batches is the expected text (marker / donor construction / mixture table); token
                                 bound; on resume, the resumed decisions equal the uninterrupted run's;
                  w7 table       (SP-1 / PL-1) the run's w7 table differs from its base table only where it should
                                 (spatial phrases / filled subgoal slots), token bound.
Importing w7_data registers the w7 condition names (I+PM-unk, I+M-ord, I+M-met, I+M-g2, G2) with w1_data.canonical_condition before
train_w1 parses run.json. Everything else -- recipe, native OpenPI loop, stream fingerprint and resume checks, save hook,
publisher, metrics -- is train_w1's.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE.parent / 'w1', HERE.parent / 'w4', HERE):  # scripts, scripts/w1, scripts/w4, scripts/w7 (first)
    sys.path.insert(0, str(_p))
import w7_data  # noqa: E402  (registers the w7 conditions first)
import w7_checks  # noqa: E402
import w7_text  # noqa: E402
import train_w1 as tw  # noqa: E402

VERSION = 'w7-train-v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_config(argv):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--run-json', type=Path)
    a, _ = p.parse_known_args(argv)
    if a.run_json is None:
        raise SystemExit('train_w7.py needs --run-json (w7 settings live in run.json)')
    return json.loads(a.run_json.read_text())


def install(run):
    tm = w7_data.validate_text_mix(run.get('text_mix'), run.get('seed'))
    memory = run.get('condition') in w7_text.FRAME_CONDITIONS
    base_sha = (run.get('w7') or {}).get('base_release_manifest_sha256')
    original_prechecks = tw.prechecks

    def make_dataset(releases, a, condition, sample_count=None, start_sample=0):
        count = sample_count if sample_count is not None else (a.steps + 1) * a.batch_size
        return w7_data.W7Dataset(releases, a.mode, condition, a.subset, a.seed, count, a.batch_size,
                                 start_sample=start_sample, text_mix=tm if condition == a.condition else None)

    def prechecks(a, releases, sp):
        record, dataset = original_prechecks(a, releases, sp)
        started = time.monotonic()
        w7 = {'version': VERSION, 'text_mix': None, 'text_mix_resume': None, 'memory': None}
        if tm is not None:
            w7['text_mix'] = w7_checks.check_text_mix(dataset, tm, sp, a.max_token_len)
            if a.resume_step is not None:
                w7['text_mix_resume'] = w7_checks.check_text_mix_resume(tw.training_dataset(releases, a), dataset)
        if memory:
            w7['memory'] = {env: w7_checks.check_w7_release(release, a.condition, sp, a.max_token_len, base_sha)
                            for env, release in releases.items()}
        w7['seconds'] = round(time.monotonic() - started, 1)
        record['w7'] = w7
        (a.attempt_dir / 'w7-precheck.json').write_text(json.dumps(w7, indent=2, default=str) + '\n')
        print('W7_PRECHECK_PASS ' + json.dumps({
            'condition': a.condition, 'text_mix': tm and tm['mode'], 'resume_step': a.resume_step, 'memory': memory,
            'seconds': w7['seconds']}), flush=True)
        return record, dataset

    tw.make_dataset = make_dataset
    tw.prechecks = prechecks
    return tm, memory


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    run = run_config(argv)
    tm, memory = install(run)
    entry = {'version': VERSION, 'run_id': run.get('run_id'), 'condition': run.get('condition'),
             'text_mix': tm and {k: v for k, v in tm.items() if k != 'rule'}, 'memory_condition': memory,
             'code_sha256': {n: sha(HERE / n) for n in ('train_w7.py', 'w7_data.py', 'w7_checks.py', 'w7_text.py')},
             'train_w1_sha256': sha(Path(tw.__file__))}
    print('W7_TRAIN_ENTRY ' + json.dumps(entry), flush=True)
    attempt = argparse.ArgumentParser(add_help=False)
    attempt.add_argument('--attempt-dir', type=Path)
    known, _ = attempt.parse_known_args(argv)
    if known.attempt_dir is not None:
        known.attempt_dir.mkdir(parents=True, exist_ok=True)
        (known.attempt_dir / 'w7-entry.json').write_text(json.dumps(entry, indent=2) + '\n')
    tw.main(argv)


if __name__ == '__main__':
    main()
