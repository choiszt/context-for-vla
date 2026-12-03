#!/usr/bin/env python3
"""Derive datasets/axr-robomme-subsets-w2t-20261017 (Context-for-VLA, 2026-10-17, appendix-ready data ladder;
project notes): the RoboMME release that has both the nested data-ladder subsets of
datasets/w3-robomme-subsets-20261002 (d010 c d025 c d050 c d100; scripts/w1/derive_robomme_subsets.py) and the
W2-text prompt tables of datasets/w2-robomme-text-20260929 (C, C+PM, I+PM-KV, D0..D100), so the current-step condition
C (C[0,1]_F[P0]) and the key-value text can be trained at 10 / 25 / 50 % data. Nothing is regenerated: every file is a
hard link to one of the two source releases (both derive from w1-robomme-20260929 with byte-identical arrays):

  w3 release (hard links): episodes/ (HDF5), episodes.json (subset tags d100/d050/d025/d010), files.json, state.npy,
                           actions.npy, audit/, prompts-{I,I+P,I+M,I+PM,N}.{json,npy}
  W2-text release (hard links): prompts-{D0,D25,D50,D100,C,C+PM,I+PM-KV}.{json,npy}, alignment-sample.json (the W1
                           sample's 64 (episode, row) identities with every W2 condition's text; W2 runs trained with it)
  manifest.json (new):     the w3 manifest + conditions / token_audit / W2 text keys of the W2 manifest (no 'extends',
                           no 'data_root': the data root is this directory) + derived_from

Checks (all must pass, else nothing is renamed into place): the five base prompt tables, state, actions and files.json
of W2 equal w3's byte for byte; W2 episodes.json equals the W1 release's and w3's differs from it only by the added
d050/d010 tags; the W2 token audit equals W1's on the five base conditions; EnvRelease.validate_layout (nesting chain);
the seed-0 training streams of d010/d025/d050/d100 reproduce the fingerprints of runs/w3-train-bundle (d010, d050) and
runs/w1-train-bundle (d025, d100); w1_checks.check_release on every subset for I, I+P, I+M, I+PM, C, I+PM-KV
(policy runtime python: sentencepiece, h5py). An existing destination is only re-verified (--check-only behaviour).

Run on the dev host under flock /tmp/context-vla-heavy.lock with /tmp/context-vla-runtime-20260918/policy/bin/python.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
sys.path.insert(0, str(ROOT / 'scripts/w1'))
import w1_data as wd  # noqa: E402

W1 = ROOT / 'datasets/w1-robomme-20260929'
W3 = ROOT / 'datasets/w3-robomme-subsets-20261002'
W2 = ROOT / 'datasets/w2-robomme-text-20260929'
DST = ROOT / 'datasets/axr-robomme-subsets-w2t-20261017'
BASE = ('I', 'I+P', 'I+M', 'I+PM', 'N')
W2_NEW = ('D0', 'D25', 'D50', 'D100', 'C', 'C+PM', 'I+PM-KV')
W2_KEYS = ('conditions_new', 'conditions_reused_byte_identical', 'cpm_guard', 'dose_template', 'format_new',
           'item_universe', 'runtime_max_token_len', 'subgoal_source', 'w2_text_version')
CHECK_CONDS = ('I', 'I+P', 'I+M', 'I+PM', 'C', 'I+PM-KV')
STEPS = 30000
FP_SOURCES = {'d010': ROOT / 'runs/w3-train-bundle', 'd050': ROOT / 'runs/w3-train-bundle',
              'd025': ROOT / 'runs/w1-train-bundle', 'd100': ROOT / 'runs/w1-train-bundle'}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(16 << 20), b''):
            h.update(block)
    return h.hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def source_checks():
    out = {}
    for c in BASE:
        for ext in ('json', 'npy'):
            n = 'prompts-%s.%s' % (c, ext)
            if sha(W2 / n) != sha(W3 / n):
                raise SystemExit('W2 %s differs from w3' % n)
    for n in ('state.npy', 'actions.npy', 'files.json'):
        if sha(W2 / n) != sha(W3 / n):
            raise SystemExit('W2 %s differs from w3' % n)
    if sha(W2 / 'episodes.json') != sha(W1 / 'episodes.json'):
        raise SystemExit('W2 episodes.json differs from W1')
    e1 = json.loads((W1 / 'episodes.json').read_text())
    e3 = json.loads((W3 / 'episodes.json').read_text())
    if len(e1) != len(e3):
        raise SystemExit('episode counts differ')
    for a, b in zip(e1, e3):
        extra = [s for s in b['subsets'] if s not in a['subsets']]
        if {k: v for k, v in a.items() if k != 'subsets'} != {k: v for k, v in b.items() if k != 'subsets'} \
                or list(b['subsets'][:len(a['subsets'])]) != list(a['subsets']) or set(extra) - {'d050', 'd010'}:
            raise SystemExit('w3 episode %s differs from W1 beyond the added subset tags' % a['episode_id'])
    m1 = json.loads((W1 / 'manifest.json').read_text())
    m2 = json.loads((W2 / 'manifest.json').read_text())
    for c in BASE:
        if m1['token_audit'][c] != m2['token_audit'][c]:
            raise SystemExit('W2 token audit of %s differs from W1' % c)
    if m2['extends']['manifest_sha256'] != sha(W1 / 'manifest.json'):
        raise SystemExit('W2 does not extend this W1 manifest')
    a1 = json.loads((W1 / 'alignment-sample.json').read_text())
    a2 = json.loads((W2 / 'alignment-sample.json').read_text())
    ids1 = [(str(r['episode_id']), r['row']) for r in a1['rows']]
    ids2 = [(str(r['episode_id']), r['row']) for r in a2['rows']]
    if ids1 != ids2:
        raise SystemExit('W2 alignment sample has other (episode, row) identities than W1')
    out['alignment_rows'] = len(ids2)
    return out


def build(partial):
    linked = 0
    for dirpath, dirnames, filenames in os.walk(W3):
        rel = Path(dirpath).relative_to(W3)
        (partial / rel).mkdir(parents=True, exist_ok=True)
        for name in filenames:
            if rel == Path('.') and name in ('manifest.json', 'alignment-sample.json'):
                continue
            s, d = Path(dirpath) / name, partial / rel / name
            if s.is_symlink():
                os.symlink(os.readlink(s), d)
            else:
                os.link(s, d)
            linked += 1
    for c in W2_NEW:
        for ext in ('json', 'npy'):
            n = 'prompts-%s.%s' % (c, ext)
            os.link(W2 / n, partial / n)
            linked += 1
    os.link(W2 / 'alignment-sample.json', partial / 'alignment-sample.json')
    linked += 1
    m3 = json.loads((W3 / 'manifest.json').read_text())
    m2 = json.loads((W2 / 'manifest.json').read_text())
    m = dict(m3)
    m['release'] = DST.name
    m['conditions'] = list(m2['conditions'])
    m['token_audit'] = dict(m2['token_audit'])
    for k in W2_KEYS:
        if k in m2:
            m[k] = m2[k]
    m['w2_code'] = m2.get('code')
    m['spec'] = '%s; text tables of %s (%s)' % (m3.get('spec'), W2.name, m2.get('spec'))
    m['derived_from'] = {
        'by': 'scripts/core1/appx/derive_axr_robomme.py', 'at': now(),
        'subsets_release': {'release': m3['release'], 'path': str(W3), 'manifest_sha256': sha(W3 / 'manifest.json'),
                            'episodes_sha256': sha(W3 / 'episodes.json'), 'derived_from': m3.get('derived_from')},
        'text_release': {'release': m2['release'], 'path': str(W2), 'manifest_sha256': sha(W2 / 'manifest.json'),
                         'extends': m2.get('extends'), 'data_root': m2.get('data_root')},
        'rule': 'hard links only: w3 data + subset tags + base prompt tables; W2 new prompt tables + alignment sample; '
                'manifest = w3 manifest + W2 conditions / token audit / text keys (extends and data_root dropped: the '
                'data root is this directory, its episodes/ are hard links to the W1 HDF5 files)'}
    (partial / 'manifest.json').write_text(json.dumps(m, indent=1))
    return linked


def verify(release_dir, full=True):
    rel = wd.EnvRelease(release_dir, 'robomme', release_dir)
    rep = {'layout': rel.validate_layout()}
    fps = {}
    for subset, bdir in FP_SOURCES.items():
        recorded = json.loads((bdir / 'bundle.json').read_text())['streams']['fingerprints']['robomme/%s/s0' % subset]
        ds = wd.W1Dataset({'robomme': rel}, 'robomme', 'I', subset, 0, (STEPS + 1) * 256, 256)
        fp = wd.stream_fingerprint(ds)
        if fp != recorded:
            raise SystemExit('stream robomme/%s/s0 differs from %s: %s vs %s' % (subset, bdir.name, fp[:16], recorded[:16]))
        fps[subset] = fp
    rep['stream_fingerprints'] = fps
    m = rel.manifest
    for s in ('d010', 'd025', 'd050', 'd100'):
        sel = rel.selection('train', s)
        if m['subset_counts'][s] != {'episodes': len(sel), 'frames': sum(e['frames'] for e in sel)}:
            raise SystemExit('subset_counts of %s disagree with the selection' % s)
    if full:
        import sentencepiece
        import w1_checks
        sp = sentencepiece.SentencePieceProcessor(model_file=str(ROOT / 'cache/big_vision/paligemma_tokenizer.model'))
        rep['check_release'] = {}
        for s in ('d050', 'd025', 'd010'):  # d050 with the data files and the alignment sample (it contains the others)
            full_s = s == 'd050'
            r = w1_checks.check_release(rel, s, sp, conditions=CHECK_CONDS, max_tokens=120, check_files=full_s,
                                        require_alignment=full_s)
            rep['check_release'][s] = {'train_episodes': r.get('train_episodes'), 'train_frames': r.get('train_frames'),
                                       'tokens': {c: v.get('max') for c, v in (r.get('tokens') or {}).items()}}
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--quick', action='store_true', help='skip check_release (layout + streams only)')
    a = ap.parse_args()
    src = source_checks()
    if DST.exists() or a.check_only:
        if not DST.exists():
            print(json.dumps({'sources': src, 'destination': 'absent'}))
            return
        rep = verify(DST, not a.quick)
        rep['manifest_sha256'] = sha(DST / 'manifest.json')
        print(json.dumps({'release': str(DST), 'exists': True, **rep}, indent=1))
        return
    partial = DST.with_name(DST.name + '.partial')
    if partial.exists():
        raise SystemExit('%s exists (interrupted run?); inspect and remove it first' % partial)
    linked = build(partial)
    rep = verify(partial, not a.quick)
    partial.rename(DST)
    rec = {'release': str(DST), 'hard_links': linked, 'manifest_sha256': sha(DST / 'manifest.json'),
           'episodes_sha256': sha(DST / 'episodes.json'), 'sources': src, **rep, 'at': now()}
    (ROOT / 'logs/core-wave1-20261017').mkdir(parents=True, exist_ok=True)
    (ROOT / 'logs/core-wave1-20261017/axr-robomme-derive.json').write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps(rec, indent=1))


if __name__ == '__main__':
    main()
