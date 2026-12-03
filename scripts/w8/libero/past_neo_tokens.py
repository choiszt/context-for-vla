#!/usr/bin/env python3
"""NEO-VLA prompt token counts of LIBERO prompt tables (Context-for-VLA, 2026-11-16; project notes).
Read-only. The counting of scripts/neo/neo_token_audit.py (imported, unchanged): NEO's own tokenizer (VLAKit
load_chat_tokenizer on weights/NEO-VLA/stage2_backbone), every string counted inside the policy prompt it is sent in --
render_prompt('libero_franka_sim', 'camera:1', 20.0, text) split at the text into head and tail, head + text + tail encoded with
add_special_tokens=False -- against max_text_tokens: LIBERO NEO runs use 256 (run.json neo.max_text_tokens of
runs/neo-libero-*-d100-s0); VLAKit refuses a longer prompt instead of truncating it. Per table: max over every string, frame
statistics over the training rows (episodes.json role train, subset d100) and the smallest cap of neo_token_audit.CAPS that
holds the table.
  NEO_VLAKIT=$ROOT/third_party/NEO-57e21d6b/VLAKit /tmp/context-vla-neo-20261107/venv/bin/python \\
      scripts/w8/libero/past_neo_tokens.py --release datasets/ladder-20260926-v8-past:L3,PAST [--release ...] --out OUT.json
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
BACKBONE = ROOT / 'weights/NEO-VLA/stage2_backbone'
LIBERO_NEO_CAP = 256
os.environ.setdefault('NEO_VLAKIT', str(ROOT / 'third_party/NEO-57e21d6b/VLAKit'))
sys.path.insert(0, str(ROOT / 'scripts/neo'))
import neo_token_audit as NTA  # noqa: E402  (puts NEO_VLAKIT on sys.path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--release', action='append', required=True, help='DIR:COND[,COND...] (DIR relative to ROOT ok)')
    p.add_argument('--backbone', default=str(BACKBONE))
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    from neo_vla.data.understanding import load_chat_tokenizer
    from neo_vla.serve.prompt import render_prompt
    tok = load_chat_tokenizer(a.backbone)
    marker = '\u0000TASK\u0000'
    head, tail = render_prompt('libero_franka_sim', 'camera:1', 20.0, marker).split(marker)
    head = head.replace(NTA.LIBERO_CLAUSE, NTA.CLAUSES['libero']).replace(NTA.FRAME_CLAUSE['camera'],
                                                                           NTA.FRAME_CLAUSE[NTA.FRAME['libero']])
    head_tokens = len(tok(head + tail, add_special_tokens=False)['input_ids'])
    rows = []
    for spec in a.release:
        d, _, conds = spec.partition(':')
        rel = Path(d) if Path(d).is_absolute() else ROOT / d
        eps = json.loads((rel / 'episodes.json').read_text())
        train = np.zeros(max(e['end'] for e in eps), bool)
        for e in eps:
            if e['role'] == 'train' and 'd100' in e['subsets']:
                train[e['start']:e['end']] = True
        for cond in conds.split(','):
            strings = json.loads((rel / ('prompts-%s.json' % cond)).read_text())
            idx = np.load(rel / ('prompts-%s.npy' % cond))
            counts = []
            for i in range(0, len(strings), 4096):
                enc = tok([head + s + tail for s in strings[i:i + 4096]], add_special_tokens=False)['input_ids']
                counts.extend(len(x) for x in enc)
            counts = np.asarray(counts)
            per = counts[idx[train[:len(idx)]]] if train[:len(idx)].any() else counts[idx]
            mx = int(counts.max())
            srt = np.sort(per)
            longest = strings[int(counts.argmax())]
            rec = {'release': rel.name, 'condition': cond, 'strings': len(strings), 'head_tokens': head_tokens,
                   'max': mx, 'text_max_without_head': mx - head_tokens,
                   'p50_train_frames': int(srt[max(0, math.ceil(0.5 * len(srt)) - 1)]),
                   'p99_train_frames': int(srt[max(0, math.ceil(0.99 * len(srt)) - 1)]),
                   'mean_train_frames': round(float(per.mean()), 2), 'over_256': int((counts > 256).sum()),
                   'smallest_cap': next((c for c in NTA.CAPS if c >= mx), None), 'libero_cap': LIBERO_NEO_CAP,
                   'fits_libero_cap': mx <= LIBERO_NEO_CAP, 'longest': longest}
            rows.append(rec)
            print(json.dumps({k: v for k, v in rec.items() if k != 'longest'}), flush=True)
    out = {'tokenizer': a.backbone, 'vlakit': os.environ['NEO_VLAKIT'], 'counted': 'head + text + tail (render_prompt '
           'libero_franka_sim / camera:1 / 20 Hz), add_special_tokens=False, as scripts/neo/neo_token_audit.py',
           'libero_cap_source': 'runs/neo-libero-*-d100-s0/run.json neo.max_text_tokens = 256', 'rows': rows}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + '\n')
    print('NEO_TOKENS %s' % ('FIT' if all(r['fits_libero_cap'] for r in rows) else 'OVER'))


if __name__ == '__main__':
    main()
