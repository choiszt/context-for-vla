#!/usr/bin/env python3
"""RoboMME C[0,9] (I+Prop) pi0.5 training entry, eight GPUs (Context-for-VLA, 2026-11-16): scripts/fmt1112/train_s1c_g8.py
(the s5x / s1c / pc2x2 g8 method: W1 trainer, global batch 256 = 32 a GPU on 8 GPUs) with the iprop registry and checks.
train_w1.py is shared training code and is not edited; this entry imports it and replaces two of its module functions
before calling its unchanged main(argv):

  make_dataset  returns iprop_pi05_data.IpropDataset (= W1Dataset, defined there so the spawn loader workers import the
                I+Prop registration when they unpickle it; identity, arrays, images, prompts, stream unchanged)
  prechecks     train_w1's prechecks unchanged, then: recipe (global batch 256 on 8 GPUs, run.json steps / max_token_len),
                (first: iprop_pi05_checks.inherit_consistency_audit, see INHERIT there), then
                iprop_pi05_checks.check_iprop_release (extends the W1 release, renderer sha, every row decodes to its I
                row + properties line, longest text fits max_token_len = the release run_max_token_len 120); written to
                <attempt>/iprop-precheck.json and the 'iprop' key of w1-precheck.json.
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
SCRIPTS = HERE.parent              # code/scripts (HERE = code/scripts/iprop1116)
for _p in (SCRIPTS, SCRIPTS / 'w1', HERE):
    sys.path.insert(0, str(_p))
import iprop_pi05_data  # noqa: E402  (registers I+Prop first)
import iprop_pi05_checks  # noqa: E402
import train_w1 as tw  # noqa: E402

VERSION = 'iprop-pi05-train-g8-v2'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_config(argv):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--run-json', type=Path)
    a, _ = p.parse_known_args(argv)
    if a.run_json is None:
        raise SystemExit('train_iprop_pi05.py needs --run-json')
    return json.loads(a.run_json.read_text())


def install(run):
    b2 = run.get('b2') or {}
    base_sha = b2.get('base_release_manifest_sha256')
    original_prechecks = tw.prechecks

    def make_dataset(releases, a, condition, sample_count=None, start_sample=0):
        count = sample_count if sample_count is not None else (a.steps + 1) * a.batch_size
        return iprop_pi05_data.IpropDataset(releases, a.mode, condition, a.subset, a.seed, count, a.batch_size,
                                            start_sample=start_sample)

    def prechecks(a, releases, sp):
        started = time.monotonic()
        import w1_checks as wc
        rec = {'version': VERSION, 'condition': a.condition}
        wc.require(int(a.batch_size) == 256 and int(a.fsdp_devices) == 8 and int(a.steps) == int(run['steps']),
                   'iprop keeps the W1 recipe: global batch 256 on 8 GPUs, run.json steps (got batch %s, fsdp %s, steps %s)'
                   % (a.batch_size, a.fsdp_devices, a.steps))
        wc.require(int(a.max_token_len) == int(run['max_token_len']),
                   'job max_token_len %s != run.json %s' % (a.max_token_len, run['max_token_len']))
        wc.require(a.condition in iprop_pi05_data.IPROP_CONDITIONS, 'not an iprop condition: %s' % a.condition)
        rec['consistency_audit_inheritance'] = iprop_pi05_checks.inherit_consistency_audit(releases, run)
        record, dataset = original_prechecks(a, releases, sp)
        rec['release'] = {env: iprop_pi05_checks.check_iprop_release(release, a.condition, sp, a.max_token_len, base_sha)
                          for env, release in releases.items()}
        rec['recipe'] = {'max_token_len': int(a.max_token_len), 'batch_size': int(a.batch_size),
                         'fsdp_devices': int(a.fsdp_devices), 'steps': int(a.steps)}
        rec['seconds'] = round(time.monotonic() - started, 1)
        record['iprop'] = rec
        (a.attempt_dir / 'iprop-precheck.json').write_text(json.dumps(rec, indent=2, default=str) + '\n')
        print('IPROP_PRECHECK_PASS ' + json.dumps({'condition': a.condition, 'max_token_len': int(a.max_token_len),
                                                    'resume_step': a.resume_step, 'seconds': rec['seconds']}), flush=True)
        return record, dataset

    tw.make_dataset = make_dataset
    tw.prechecks = prechecks


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    run = run_config(argv)
    install(run)
    entry = {'version': VERSION, 'run_id': run.get('run_id'), 'condition': run.get('condition'),
             'code_sha256': {n: sha(HERE / n) for n in ('train_iprop_pi05.py', 'iprop_pi05_data.py', 'iprop_pi05_checks.py',
                                                        'iprop_conds.py', 'robomme_iprop.py')},
             'train_w1_sha256': sha(Path(tw.__file__))}
    print('IPROP_TRAIN_ENTRY ' + json.dumps(entry), flush=True)
    attempt = argparse.ArgumentParser(add_help=False)
    attempt.add_argument('--attempt-dir', type=Path)
    known, _ = attempt.parse_known_args(argv)
    if known.attempt_dir is not None:
        known.attempt_dir.mkdir(parents=True, exist_ok=True)
        (known.attempt_dir / 'iprop-entry.json').write_text(json.dumps(entry, indent=2) + '\n')
    tw.main(argv)


if __name__ == '__main__':
    main()
