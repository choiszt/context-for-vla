#!/usr/bin/env python3
"""Per-content context texts on the frame bundles (information probes, per-content table).

For every content set below (one condition of one released prompt table), the text each decision point of the bundle
<frames>/<env>.{npz,json} would have been given, minus the C[0] prompt of the same release (the instruction), so a probe
can measure what each content adds over the instruction alone. The releases share the bundle's base release rows: the
script checks, for every bundle episode, that the content release has the same episode at the same start row and length,
and that every content prompt starts with the release's own C[0] prompt. The texts built here feed the text-only
read-out V_text (= I(C), the information of the text alone) and the per-content feature read-outs (I_feat).

Kinds: single (one content, the default writing), precision (the same content written at another precision), combo
(several contents together; on RoboMME the w8 combo release also leaves one content out at a time), control (the same
length filled with none or with irrelevant true facts: no information about the episode by construction).

Outputs, prefix <frames>/<env>:
  .contents.json  sets (key, release, condition, name, contents, kind, unique strings, examples), checks
  .contents.npz   per set: int32 per frame, index into that set's strings

  python3 scripts/info_probe/build_contents.py --env robomme --frames runs/info-probe/frames-v1
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import datetime
import hashlib
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
BASE = {'libero': ('ladder-20260926-v2', 'L3'), 'robomme': ('w1-robomme-20260929', 'I'),
        'robocasa': ('w1-robocasa-20260929', 'I')}
LIB6 = 'ladder-20260926-v6-objinfo'
W8 = 'w8-robomme-%s-20261018'
# key, release, condition, name, contents, kind
SETS = {
    'libero': [
        ('ST1', LIB6, 'ST1', 'C[0,1]_F[P0]', [1], 'single'),
        ('RP2', LIB6, 'RP2', 'C[0,2]', [2], 'single'),
        ('A2', LIB6, 'A2', 'C[0,4]_F[P2·cm]', [4], 'single'),
        ('A3', LIB6, 'A3', 'C[0,4]_F[P2·米]', [4], 'precision'),
        ('A1', LIB6, 'A1', 'C[0,4]_F[P1]', [4], 'precision'),
        ('UPM', LIB6, 'UPM', 'C[0,5]', [5], 'single'),
        ('OB2', LIB6, 'OB2', 'C[0,8]_F[L2]', [8], 'single'),
        ('OB3', LIB6, 'OB3', 'C[0,8]_F[L3]', [8], 'precision'),
        ('OB4', LIB6, 'OB4', 'C[0,8]_F[L4]', [8], 'precision'),
        ('L4', LIB6, 'L4', 'C[0,10,11]', [10, 11], 'single'),
        ('L5', LIB6, 'L5', 'C[0,2,5,10,11,12]', [2, 5, 10, 11, 12], 'combo'),
        ('AN', LIB6, 'AN', 'C[0,4]∅', [], 'control'),
        ('UN', LIB6, 'UN', 'C[0,5]∅', [], 'control'),
        ('L5N', LIB6, 'L5N', 'C[0,2,5,10,11,12]∅', [], 'control'),
    ],
    'robomme': [
        ('C', 'w7-robomme-spatial-20261016', 'C', 'C[0,1]_F[P0]', [1], 'single'),
        ('G2', 'w7-robomme-spatial-20261016', 'G2', 'C[0,1]_F[P2]', [1], 'precision'),
        ('G-ord', W8 % 'step', 'G-ord', 'C[0,1]_F[P1·ord]', [1], 'precision'),
        ('I+Plan', W8 % 'plan', 'I+Plan', 'C[0,2]', [2], 'single'),
        ('I+Mot', W8 % 'motion', 'I+Mot', 'C[0,3]', [3], 'single'),
        ('I+Disp', W8 % 'plan', 'I+Disp', 'C[0,4]_F[P2·cm]', [4], 'single'),
        ('I+Disp-p1', W8 % 'plan', 'I+Disp-p1', 'C[0,4]_F[P1]', [4], 'precision'),
        ('I+Disp-p0', W8 % 'plan', 'I+Disp-p0', 'C[0,4]_F[P0]', [4], 'precision'),
        ('I+Disp-st', W8 % 'plan', 'I+Disp-st', 'C[0,4]_F[st]', [4], 'precision'),
        ('I+P', 'w1-robomme-20260929', 'I+P', 'C[0,5]', [5], 'single'),
        ('I+M', 'w1-robomme-20260929', 'I+M', 'C[0,6,7]_F[P2]', [6, 7], 'single'),
        ('I+M-met', 'w7-robomme-spatial-20261016', 'I+M-met', 'C[0,6,7]_F[P2·cm]', [6, 7], 'precision'),
        ('I+M-g2', 'w7-robomme-spatial-20261016', 'I+M-g2', 'C[0,6,7]_F[P1·2×2]', [6, 7], 'precision'),
        ('I+M-ord', 'w7-robomme-spatial-20261016', 'I+M-ord', 'C[0,6,7]_F[P1·ord]', [6, 7], 'precision'),
        ('I+M-nc', 'w4-robomme-nocoord-20261003', 'I+M-nc', 'C[0,6,7]_F[P0]', [6, 7], 'precision'),
        ('I+St', W8 % 'state', 'I+St', 'C[0,10,11,12]_F[P1·2×2]', [10, 11, 12], 'single'),
        ('I+St-xy', W8 % 'state', 'I+St-xy', 'C[0,10,11,12]_F[P2]', [10, 11, 12], 'precision'),
        ('I+PM', 'w1-robomme-20260929', 'I+PM', 'C[0,5,6,7]_F[P2]', [5, 6, 7], 'combo'),
        ('C01234567', W8 % 'combo', 'C01234567', 'C[0,1,2,3,4,5,6,7]', [1, 2, 3, 4, 5, 6, 7], 'combo'),
        ('C0234567', W8 % 'combo', 'C0234567', 'C[0,2,3,4,5,6,7]', [2, 3, 4, 5, 6, 7], 'combo'),
        ('C0134567', W8 % 'combo', 'C0134567', 'C[0,1,3,4,5,6,7]', [1, 3, 4, 5, 6, 7], 'combo'),
        ('C0124567', W8 % 'combo', 'C0124567', 'C[0,1,2,4,5,6,7]', [1, 2, 4, 5, 6, 7], 'combo'),
        ('C0123567', W8 % 'combo', 'C0123567', 'C[0,1,2,3,5,6,7]', [1, 2, 3, 5, 6, 7], 'combo'),
        ('C0123467', W8 % 'combo', 'C0123467', 'C[0,1,2,3,4,6,7]', [1, 2, 3, 4, 6, 7], 'combo'),
        ('C012345', W8 % 'combo', 'C012345', 'C[0,1,2,3,4,5]', [1, 2, 3, 4, 5], 'combo'),
        ('C012567', W8 % 'combo', 'C012567', 'C[0,1,2,5,6,7]', [1, 2, 5, 6, 7], 'combo'),
        ('N', 'w1-robomme-20260929', 'N', 'C[0,5,6,7]∅', [], 'control'),
        ('I-fact1k', W8 % 'state', 'I-fact1k', 'C[0]_F[Lpad]', [], 'control'),
    ],
    'robocasa': [
        ('C', 'w2-robocasa-text-20260929-v2', 'C', 'C[0,1]', [1], 'single'),
        ('I+P', 'w1-robocasa-20260929', 'I+P', 'C[0,5]', [5], 'single'),
        ('I+M', 'w1-robocasa-20260929', 'I+M', 'C[0,6]_F[P0]', [6], 'single'),
        ('I+PM', 'w1-robocasa-20260929', 'I+PM', 'C[0,5,6]_F[P0]', [5, 6], 'combo'),
        ('C+PM', 'w2-robocasa-text-20260929-v2', 'C+PM', 'C[0,1,5,6]_F[P0]', [1, 5, 6], 'combo'),
        ('N', 'w1-robocasa-20260929', 'N', 'C[0,5,6]∅', [], 'control'),
    ],
}


# --group variants: RoboMME sets of the same facts at another information level, read in one
# run of their own with the single contents they combine (written to <env>.contents-variants.*, so the main contents and
# the main run's readout fit stay as they were). The length / format variants (L2, L4, Lpad, S1, S1j, D100) are not
# here: a separate check shows they state the facts of C[0,5,6,7]_F[P2] on every frame.
W2 = 'w2-robomme-text-20260929'
GROUPS = {'variants': {'robomme': [
    ('I+P', 'w1-robomme-20260929', 'I+P', 'C[0,5]', [5], 'single'),
    ('I+M', 'w1-robomme-20260929', 'I+M', 'C[0,6,7]_F[P2]', [6, 7], 'single'),
    ('C', 'w7-robomme-spatial-20261016', 'C', 'C[0,1]_F[P0]', [1], 'single'),
    ('I+PM', 'w1-robomme-20260929', 'I+PM', 'C[0,5,6,7]_F[P2]', [5, 6, 7], 'combo'),
    ('C+PM', W2, 'C+PM', 'C[0,1,5,6,7]_F[P2]', [1, 5, 6, 7], 'combo'),
    ('I+PM-nc', 'w4-robomme-nocoord-20261003', 'I+PM-nc', 'C[0,5,6,7]_F[P0]', [5, 6, 7], 'precision'),
    ('I+PM-g2', 'p1q-robomme-pmg2-20261026', 'I+PM-g2', 'C[0,5,6,7]_F[P1·2×2]', [5, 6, 7], 'precision'),
    ('D0', W2, 'D0', 'C[0,5,6,7]_F[P2]@0%', [5, 6, 7], 'dose'),
    ('D25', W2, 'D25', 'C[0,5,6,7]_F[P2]@25%', [5, 6, 7], 'dose'),
    ('D50', W2, 'D50', 'C[0,5,6,7]_F[P2]@50%', [5, 6, 7], 'dose'),
    ('D100', W2, 'D100', 'C[0,5,6,7]_F[P2]@100%', [5, 6, 7], 'dose'),
]},
    # --group v24: the RoboCasa365 texts of the corrected generators (the ones the RoboCasa runs train on): progress and
    # memory of the v2.4 release (segmentation-based visibility; same strings as the -c5-r2 / -c6-r2 releases), the visible
    # state C10-C12 and the intrinsic properties C9. The old I+P / I+M / I+PM sets of the main group stay as they were
    # (retired texts; their read-outs are not cited).
    'v24': {'robocasa': [
        ('I+P', 'robocasa-v24-c5c6-20261101-r2', 'I+P', 'C[0,5]', [5], 'single'),
        ('I+M', 'robocasa-v24-c5c6-20261101-r2', 'I+M', 'C[0,6]_F[P0]', [6], 'single'),
        ('I+PM', 'robocasa-v24-c5c6-20261101-r2', 'I+PM', 'C[0,5,6]_F[P0]', [5, 6], 'combo'),
        ('I+St', 'robocasa-c4c10-st-20261101', 'I+St', 'C[0,10,11,12]', [10, 11, 12], 'single'),
        ('I+Prop', 'robocasa-c8c9-c9-20261101', 'I+Prop', 'C[0,9]', [9], 'single'),
    ]},
    # --group act: the RoboCasa365 action-level texts (current step as a causal estimate, remaining plan of the objects
    # seen so far, displacement in cm on 58.73 % of the frames). Read after their runs were evaluated in all three
    # families, so their read-outs are a post-hoc check, not a prediction.
    'act': {'robocasa': [
        ('I+Step', 'robocasa-c1-20261102', 'I+Step', 'C[0,1]', [1], 'single'),
        ('I+Plan', 'robocasa-c2-20261102', 'I+Plan', 'C[0,2]', [2], 'single'),
        ('I+Disp', 'robocasa-c4c10-disp-20261102', 'I+Disp', 'C[0,4]_F[P2·cm]', [4], 'single'),
    ]}}
# the dose texts are padded to one length with repeated 'none'; the padding states nothing, so it is dropped (otherwise
# every padding length would be a template of its own)
PAD = re.compile(r'(?:\s*\bnone\b){2,}\s*$')


def ep_id(e):
    return e['episode_id'] if 'episode_id' in e else str(e['episode_index'])   # LIBERO ladder: episode_index


def table(release, cond):
    d = ROOT / 'datasets' / release
    return json.loads((d / ('prompts-%s.json' % cond)).read_text()), np.load(d / ('prompts-%s.npy' % cond), mmap_mode='r')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--env', required=True, choices=sorted(SETS))
    ap.add_argument('--frames', required=True)
    ap.add_argument('--group', default='', choices=[''] + sorted(GROUPS),
                    help='another list of sets, written to <env>.contents-<group>.{json,npz}')
    a = ap.parse_args()
    prefix = Path(a.frames) / a.env
    out = Path(str(prefix) + '.contents' + ('-' + a.group if a.group else ''))
    todo = GROUPS[a.group][a.env] if a.group else SETS[a.env]
    arr = np.load(str(prefix) + '.npz')
    meta = json.loads(Path(str(prefix) + '.json').read_text())
    base_rel, c0 = BASE[a.env]
    if Path(meta['release']).name != base_rel:
        raise SystemExit('bundle release %s is not %s' % (meta['release'], base_rel))
    rows = arr['row'].astype(np.int64)
    base_eps = {ep_id(e): e for e in json.loads((ROOT / 'datasets' / base_rel / 'episodes.json').read_text())}
    bundle_ids = [e['episode_id'] for e in meta['episodes']]
    checked, sets, index = {}, [], {}
    for key, release, cond, name, contents, kind in todo:
        if release not in checked:   # same episodes at the same rows as the base release
            eps = {ep_id(e): e for e in json.loads((ROOT / 'datasets' / release / 'episodes.json').read_text())}
            bad = [i for i in bundle_ids if i not in eps or (eps[i]['start'], eps[i]['frames'])
                   != (base_eps[i]['start'], base_eps[i]['frames'])]
            if bad:
                raise SystemExit('%s: %d bundle episodes differ from %s, e.g. %s' % (release, len(bad), base_rel, bad[:3]))
            checked[release] = table(release, c0)
        c0_strings, c0_index = checked[release]
        strings, idx = table(release, cond)
        full = [strings[int(i)] for i in idx[rows]]
        inst = [c0_strings[int(i)] for i in c0_index[rows]]
        mismatch = sum(not f.startswith(q) for f, q in zip(full, inst))
        if mismatch:
            raise SystemExit('%s/%s: %d prompts do not start with the C[0] prompt' % (release, cond, mismatch))
        text = [f[len(q):] for f, q in zip(full, inst)]
        if kind == 'dose':
            text = [PAD.sub('', t) for t in text]
        uniq = sorted(set(text))
        pos = {s: i for i, s in enumerate(uniq)}
        index[key] = np.asarray([pos[s] for s in text], np.int32)
        lengths = np.asarray([len(s) for s in text])
        pick = np.linspace(0, len(text) - 1, 4).astype(int)
        sets.append({'key': key, 'release': release, 'condition': cond, 'name': name, 'contents': contents,
                     'kind': kind, 'strings': uniq, 'n_unique': len(uniq),
                     'chars_mean': round(float(lengths.mean()), 1), 'empty_or_none': int(sum(
                         s.strip(' ./').lower() in ('', 'none') for s in text)),
                     'examples': [text[i][:300] for i in pick]})
        print(json.dumps({'key': key, 'name': name, 'unique': len(uniq), 'chars': sets[-1]['chars_mean'],
                          'example': text[pick[2]][:240]}, ensure_ascii=False), flush=True)
    np.savez(str(out) + '.npz', **index)
    h = hashlib.sha256(open(str(out) + '.npz', 'rb').read()).hexdigest()
    rec = {'version': 'info-probe-contents-v1', 'at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'env': a.env, 'group': a.group or 'main', 'base_release': base_rel, 'c0': c0,
           'frames_arrays_sha256': meta['arrays_sha256'], 'contents_sha256': h, 'releases_checked': sorted(checked),
           'sets': sets}
    Path(str(out) + '.json').write_text(json.dumps(rec, ensure_ascii=False, indent=1) + '\n')


if __name__ == '__main__':
    main()
