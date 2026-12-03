#!/usr/bin/env python3
"""Derive datasets/w3-robomme-subsets-20261002 from datasets/w1-robomme-20260929 (2026-10-02, RoboMME data ladder).

Adds the training subsets d050 and d010 by the release builder's own rule (build_robomme_release.py: per task, the
train episodes in their split order -- the row order of episodes.json -- first max(1, int(round(n * f))) of them),
so d010 c d025 c d050 c d100. The rule must reproduce the existing d100/d025 tags exactly (checked). Every data file
is a hard link to the source release (byte-identical, no copy); only episodes.json and manifest.json are new files.
An existing destination is refused.

Checks (also with --check-only, which writes nothing):
  - d100/d025 tags of the source are exactly what the rule gives;
  - the derived release passes EnvRelease.validate_layout (nesting chain d010 c d025 c d050 c d100);
  - its d100/d025 training streams (seed 0) reproduce the fingerprints runs/w1-train-bundle recorded;
  - per-subset episode/frame counts (written into the manifest's subset_counts).
Run on the dev host: python3 scripts/w1/derive_robomme_subsets.py [--check-only]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import datetime
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
sys.path.insert(0, str(ROOT / 'scripts/w1'))
import w1_data as wd  # noqa: E402

SRC = ROOT / 'datasets/w1-robomme-20260929'
DST = ROOT / 'datasets/w3-robomme-subsets-20261002'
TRAIN_BUNDLE = ROOT / 'runs/w1-train-bundle'
FRACTIONS = {'d100': 1.0, 'd050': 0.5, 'd025': 0.25, 'd010': 0.1}
NEW_FILES = ('episodes.json', 'manifest.json')
STEPS = 30000


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(16 << 20), b''):
            h.update(block)
    return h.hexdigest()


def derive(episodes):
    """(new episodes list, counts): tags d050/d010 appended to each train episode's subsets by the builder rule."""
    rows = sorted(episodes, key=lambda e: e['start'])
    train = collections.defaultdict(list)
    for e in rows:
        if e['role'] == 'train':
            train[e['task']].append(e)
    member = {}
    for task, eps in train.items():
        for name, f in FRACTIONS.items():
            k = max(1, int(round(len(eps) * f)))
            for e in eps[:k]:
                member.setdefault(str(e['episode_id']), set()).add(name)
    out, mismatches = [], []
    for e in episodes:
        e = dict(e)
        if e['role'] == 'train':
            got = member[str(e['episode_id'])]
            if set(e['subsets']) != got & {'d100', 'd025'}:
                mismatches.append((e['task'], e['episode_id'], e['subsets'], sorted(got)))
            e['subsets'] = list(e['subsets']) + [n for n in ('d050', 'd010') if n in got]
        out.append(e)
    if mismatches:
        raise SystemExit('the builder rule does not reproduce the source d100/d025 tags: %d episodes, e.g. %s'
                         % (len(mismatches), mismatches[:3]))
    counts = {n: {'episodes': sum(e['role'] == 'train' and n in e['subsets'] for e in out),
                  'frames': sum(e['frames'] for e in out if e['role'] == 'train' and n in e['subsets'])}
              for n in FRACTIONS}
    per_task = {t: {n: sum(1 for e in out if e['task'] == t and e['role'] == 'train' and n in e['subsets'])
                    for n in FRACTIONS} for t in sorted(train)}
    return out, counts, per_task


def link_tree(src, dst):
    n = 0
    for dirpath, dirnames, filenames in os.walk(src):
        rel = Path(dirpath).relative_to(src)
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for name in filenames:
            if rel == Path('.') and name in NEW_FILES:
                continue
            s, d = Path(dirpath) / name, dst / rel / name
            if s.is_symlink():
                os.symlink(os.readlink(s), d)
            else:
                os.link(s, d)
            n += 1
    return n


def fingerprints(release_dir):
    rel = wd.EnvRelease(release_dir, 'robomme', release_dir)
    rel.validate_layout()
    out = {}
    for subset in ('d100', 'd025'):
        ds = wd.W1Dataset({'robomme': rel}, 'robomme', 'I', subset, 0, (STEPS + 1) * 256, 256)
        out['robomme/%s/s0' % subset] = wd.stream_fingerprint(ds)
    return rel, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check-only', action='store_true')
    a = ap.parse_args()
    episodes = json.loads((SRC / 'episodes.json').read_text())
    manifest = json.loads((SRC / 'manifest.json').read_text())
    if set(manifest.get('subsets', {})) != {'d100', 'd025'}:
        raise SystemExit('source release declares %s, expected d100/d025' % manifest.get('subsets'))
    new_episodes, counts, per_task = derive(episodes)
    for n in ('d100', 'd025'):
        if manifest['subset_counts'][n] != counts[n]:
            raise SystemExit('%s counts %s differ from the source manifest %s' % (n, counts[n], manifest['subset_counts'][n]))
    recorded = json.loads((TRAIN_BUNDLE / 'bundle.json').read_text())['streams']['fingerprints']
    print(json.dumps({'counts': counts, 'per_task_min': {n: min(v[n] for v in per_task.values()) for n in FRACTIONS}}))
    if a.check_only:
        _, fp = fingerprints(SRC)
        print(json.dumps({'source_fingerprints_match_bundle': {k: v == recorded.get(k) for k, v in fp.items()}}))
        return
    if DST.exists():
        raise SystemExit('%s exists; releases are immutable' % DST)
    partial = DST.with_name(DST.name + '.partial')
    if partial.exists():
        raise SystemExit('%s exists (interrupted run?); inspect and remove it first' % partial)
    linked = link_tree(SRC, partial)
    (partial / 'episodes.json').write_text(json.dumps(new_episodes, indent=1))
    m = dict(manifest)
    m['release'] = DST.name
    m['subsets'] = dict(FRACTIONS)
    m['subset_counts'] = counts
    m['derived_from'] = {
        'release': manifest.get('release'), 'path': str(SRC), 'manifest_sha256': sha(SRC / 'manifest.json'),
        'episodes_sha256': sha(SRC / 'episodes.json'), 'at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'by': 'scripts/w1/derive_robomme_subsets.py',
        'rule': 'per task, train episodes in episodes.json row order (the source split order); subset f = first '
                'max(1, int(round(n * f))) of them, as build_robomme_release.py; d100/d025 tags reproduced exactly; '
                'd050 and d010 appended; every other file is a hard link to the source release',
        'per_task_train_episodes': per_task}
    (partial / 'manifest.json').write_text(json.dumps(m, indent=1))
    rel, fp = fingerprints(partial)
    bad = {k: (v, recorded.get(k)) for k, v in fp.items() if v != recorded.get(k)}
    if bad:
        raise SystemExit('derived streams differ from the W1 bundle: %s' % bad)
    for n in FRACTIONS:
        if len(rel.selection('train', n)) != counts[n]['episodes']:
            raise SystemExit('selection of %s disagrees with its count' % n)
    partial.rename(DST)
    print(json.dumps({'release': str(DST), 'hard_links': linked, 'manifest_sha256': sha(DST / 'manifest.json'),
                      'episodes_sha256': sha(DST / 'episodes.json'), 'fingerprints_match_w1_bundle': sorted(fp)}))


if __name__ == '__main__':
    main()
