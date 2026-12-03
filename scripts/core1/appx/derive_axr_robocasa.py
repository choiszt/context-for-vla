#!/usr/bin/env python3
"""Derive datasets/axr-robocasa-subsets-20261017 (Context-for-VLA, 2026-10-17, appendix-ready RoboCasa clean data ladder;
project notes): the W1 RoboCasa release with the nested subsets d010 and d050 added by the
release builder's own rule (scripts/w1/build_robocasa_release.py: per task, the train demos in the fixed hash order
'hash_rank', subset f = the first ceil(f * n_train) of them), so d010 c d025 c d050 c d100. The rule must reproduce the
existing d025 / d100 tags exactly (checked). Every file except episodes.json / manifest.json is a hard link to
datasets/w1-robocasa-20260929; the data root (official videos for the alignment sample) is unchanged.

Also writes the re-rendered video stage lists of the new subsets, rerender-stage-d010.json / rerender-stage-d050.json
(format of datasets/w1-robocasa-rerender-20261011/stage-<tier>.json): the entries of that release's stage-d100.json
(source, destination data/robocasa/<official relative path>, bytes, sha256 -- copied, never recomputed) of the subset's
training demos x 3 cameras; checked: every training demo has its 3 videos, d010 c stage-d025 c d050 c stage-d100.

Checks (else nothing is renamed into place): rule reproduces d025 / d100; EnvRelease.validate_layout (nesting chain);
the seed-0 robocasa d025 / d100 training streams reproduce runs/w1-train-bundle's fingerprints; subset counts.
Run on the dev host under flock /tmp/context-vla-heavy.lock with /tmp/context-vla-runtime-20260918/policy/bin/python.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
sys.path.insert(0, str(ROOT / 'scripts/w1'))
import w1_data as wd  # noqa: E402

SRC = ROOT / 'datasets/w1-robocasa-20260929'
DST = ROOT / 'datasets/axr-robocasa-subsets-20261017'
RR = ROOT / 'datasets/w1-robocasa-rerender-20261011'
FRACTIONS = {'d100': 1.0, 'd050': 0.5, 'd025': 0.25, 'd010': 0.1}
NEW = ('d050', 'd010')
STEPS = 30000


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(16 << 20), b''):
            h.update(block)
    return h.hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def derive(episodes):
    train = collections.defaultdict(list)
    for e in episodes:
        if e['role'] == 'train':
            train[e['task']].append(e)
    member = {}
    for task, eps in train.items():
        eps = sorted(eps, key=lambda e: e['hash_rank'])
        for name, f in FRACTIONS.items():
            for e in eps[:math.ceil(f * len(eps))]:
                member.setdefault(str(e['episode_id']), set()).add(name)
    out, bad = [], []
    for e in episodes:
        e = dict(e)
        if e['role'] == 'train':
            got = member[str(e['episode_id'])]
            if set(e['subsets']) != got & {'d100', 'd025'}:
                bad.append((e['task'], e['episode_id'], e['subsets'], sorted(got)))
            e['subsets'] = list(e['subsets']) + [n for n in NEW if n in got]
        out.append(e)
    if bad:
        raise SystemExit('the builder rule does not reproduce d025 / d100: %d demos, e.g. %s' % (len(bad), bad[:3]))
    counts = {n: {'episodes': sum(e['role'] == 'train' and n in e['subsets'] for e in out),
                  'frames': sum(e['frames'] for e in out if e['role'] == 'train' and n in e['subsets'])} for n in FRACTIONS}
    per_task = {t: {n: sum(1 for e in out if e['task'] == t and e['role'] == 'train' and n in e['subsets'])
                    for n in FRACTIONS} for t in sorted(train)}
    return out, counts, per_task


def stage_lists(episodes):
    s100 = json.loads((RR / 'stage-d100.json').read_text())
    s025 = json.loads((RR / 'stage-d025.json').read_text())
    by_dest = {f['destination']: f for f in s100['files']}
    d025 = {f['destination'] for f in s025['files']}
    out = {}
    prev = None
    for n in ('d010', 'd050'):
        files, missing = [], []
        eps = [e for e in episodes if e['role'] == 'train' and n in e['subsets']]
        for e in eps:
            for cam in sorted(e['videos']):
                d = 'data/robocasa/' + e['videos'][cam]
                if d not in by_dest:
                    missing.append(d)
                else:
                    files.append(dict(by_dest[d]))
        if missing:
            raise SystemExit('%s: %d videos not in the re-rendered stage-d100.json, e.g. %s' % (n, len(missing), missing[:2]))
        dests = {f['destination'] for f in files}
        if len(dests) != len(files) or len(files) != 3 * len(eps):
            raise SystemExit('%s: %d files for %d demos' % (n, len(files), len(eps)))
        if n == 'd010' and not dests <= d025:
            raise SystemExit('d010 videos are not a subset of stage-d025.json')
        if n == 'd050' and not d025 <= dests:
            raise SystemExit('stage-d025.json is not a subset of the d050 videos')
        if prev is not None and not prev <= dests:
            raise SystemExit('d010 c d050 violated')
        prev = dests
        out[n] = {'tier': n, 'created': now(), 'episodes': len(eps), 'files': files,
                  'bytes': sum(f['bytes'] for f in files),
                  'derived_from': {'stage_list': str(RR / 'stage-d100.json'), 'sha256': sha(RR / 'stage-d100.json'),
                                   'release': str(DST), 'rule': 'the subset training demos x 3 cameras'}}
    return out


def verify(release_dir):
    rel = wd.EnvRelease(release_dir, 'robocasa', json.loads((release_dir / 'manifest.json').read_text())['data_root'])
    rep = {'layout': rel.validate_layout()}
    rec = json.loads((ROOT / 'runs/w1-train-bundle/bundle.json').read_text())['streams']['fingerprints']
    fps = {}
    for subset in ('d025', 'd100', 'd010', 'd050'):
        ds = wd.W1Dataset({'robocasa': rel}, 'robocasa', 'I', subset, 0, (STEPS + 1) * 256, 256)
        fps[subset] = wd.stream_fingerprint(ds)
        want = rec.get('robocasa/%s/s0' % subset)
        if want is not None and fps[subset] != want:
            raise SystemExit('robocasa/%s/s0 stream differs from the W1 bundle' % subset)
    rep['stream_fingerprints'] = fps
    m = rel.manifest
    for s in FRACTIONS:
        sel = rel.selection('train', s)
        if m['subset_counts'][s] != {'episodes': len(sel), 'frames': sum(e['frames'] for e in sel)}:
            raise SystemExit('subset_counts of %s disagree with the selection' % s)
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check-only', action='store_true')
    a = ap.parse_args()
    episodes = json.loads((SRC / 'episodes.json').read_text())
    manifest = json.loads((SRC / 'manifest.json').read_text())
    if set(manifest['subsets']) != {'d100', 'd025'}:
        raise SystemExit('source declares %s' % manifest['subsets'])
    new_eps, counts, per_task = derive(episodes)
    for n in ('d100', 'd025'):
        if manifest['subset_counts'][n] != counts[n]:
            raise SystemExit('%s counts %s differ from the source %s' % (n, counts[n], manifest['subset_counts'][n]))
    if DST.exists() or a.check_only:
        print(json.dumps({'counts': counts, 'exists': DST.exists(), **(verify(DST) if DST.exists() else {})}, indent=1))
        return
    partial = DST.with_name(DST.name + '.partial')
    if partial.exists():
        raise SystemExit('%s exists (interrupted?); inspect and remove it first' % partial)
    partial.mkdir()
    linked = 0
    for p in sorted(SRC.iterdir()):
        if p.is_file() and p.name not in ('episodes.json', 'manifest.json'):
            os.link(p, partial / p.name)
            linked += 1
        elif not p.is_file():
            raise SystemExit('unexpected non-file %s in the source release' % p)
    (partial / 'episodes.json').write_text(json.dumps(new_eps, indent=1))
    m = dict(manifest)
    m['release'] = DST.name
    m['subsets'] = dict(FRACTIONS)
    m['subset_counts'] = counts
    m['derived_from'] = {'release': manifest['release'], 'path': str(SRC), 'manifest_sha256': sha(SRC / 'manifest.json'),
                         'episodes_sha256': sha(SRC / 'episodes.json'), 'at': now(),
                         'by': 'scripts/core1/appx/derive_axr_robocasa.py',
                         'rule': 'build_robocasa_release.py: per task, train demos by hash_rank, subset f = first '
                                 'ceil(f * n_train); d025 / d100 reproduced exactly; d050 / d010 appended; every other '
                                 'file a hard link to the source release',
                         'per_task_train_demos': per_task}
    (partial / 'manifest.json').write_text(json.dumps(m, indent=1))
    lists = stage_lists(new_eps)
    for n, obj in lists.items():
        (partial / ('rerender-stage-%s.json' % n)).write_text(json.dumps(obj, indent=1))
    rep = verify(partial)
    partial.rename(DST)
    rec = {'release': str(DST), 'hard_links': linked, 'manifest_sha256': sha(DST / 'manifest.json'),
           'episodes_sha256': sha(DST / 'episodes.json'), 'counts': counts,
           'stage_lists': {n: {'file': str(DST / ('rerender-stage-%s.json' % n)), 'files': len(o['files']),
                               'bytes': o['bytes'], 'episodes': o['episodes'],
                               'sha256': sha(DST / ('rerender-stage-%s.json' % n))} for n, o in lists.items()},
           **rep, 'at': now()}
    (ROOT / 'logs/core-wave1-20261017/axr-robocasa-derive.json').write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps(rec, indent=1))


if __name__ == '__main__':
    main()
