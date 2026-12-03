#!/usr/bin/env python3
"""Hy tokenizer lengths of release prompt tables (Context-for-VLA 2026-10-06, project notes).

For every unique string of prompts-<cond>.json in the given releases: the Hy-Embodied-0.5-VLA tokenizer of the UMI
checkpoint (the tokenizer every Hy checkpoint saves byte-identically) counts prompt + assistant tag exactly as
hyvla_model.tokenize does (add_special_tokens False, no truncation), checks the decode is verbatim (prompt + tag), and
reports max / mean / p99 per condition against max_text_tokens (RoboMME 128; longer prompts are refused, never
truncated). Also the frames: how many training/validation rows use a string above a threshold.
Usage (dev host, Hy runtime): /tmp/context-vla-hyvla-20261004/venv/bin/python scripts/hyvla/hy_text_lengths.py \
    --release DIR:COND,COND --release DIR:COND ... [--limit 128] --out FILE
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
from pathlib import Path
import time

import numpy as np

TAG = '<｜hy_Assistant｜>'  # = hyvla_model.TAG
WEIGHTS = Path(('$CVLA_ROOT/weights/Hy-Embodied-0.5-VLA-UMI').replace("$CVLA_ROOT", CVLA_ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--release', action='append', required=True, help='DIR:COND[,COND...]')
    ap.add_argument('--limit', type=int, default=128)
    ap.add_argument('--tokenizer', type=Path, default=WEIGHTS)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(a.tokenizer), trust_remote_code=False)
    out = {'tokenizer': str(a.tokenizer), 'tokenizer_class': type(tok).__name__, 'tag': TAG, 'limit': a.limit,
           'conditions': {}}
    t0 = time.time()
    for spec in a.release:
        d, conds = spec.rsplit(':', 1)
        d = Path(d)
        episodes = json.loads((d / 'episodes.json').read_text())
        role = np.zeros(sum(e['end'] - e['start'] for e in episodes), dtype=np.int8)  # 1 train, 2 validation
        for e in episodes:
            role[e['start']:e['end']] = 1 if e['role'] == 'train' else 2
        for cond in conds.split(','):
            strings = json.loads((d / ('prompts-%s.json' % cond)).read_text())
            index = np.load(d / ('prompts-%s.npy' % cond))
            enc = tok([s + TAG for s in strings], add_special_tokens=False, padding=False, truncation=False)['input_ids']
            lens = np.array([len(x) for x in enc])
            bad = [i for i, ids in enumerate(enc) if tok.decode(ids) != strings[i] + TAG]
            used = np.bincount(index, minlength=len(strings))
            train_rows = np.bincount(index[role == 1], minlength=len(strings))
            over = lens > a.limit
            longest = int(np.argmax(lens))
            out['conditions'][cond] = {
                'release': d.name, 'unique_strings': len(strings), 'frames': int(len(index)),
                'max_tokens': int(lens.max()), 'mean_tokens': round(float(lens.mean()), 2),
                'p99_tokens': int(np.percentile(lens, 99)), 'min_tokens': int(lens.min()),
                'over_limit_strings': int(over.sum()), 'over_limit_frames': int(used[over].sum()),
                'over_limit_train_frames': int(train_rows[over].sum()),
                'unused_strings': int((used == 0).sum()), 'not_verbatim': len(bad), 'not_verbatim_examples': bad[:3],
                'longest': strings[longest][:400], 'headroom_to_limit': int(a.limit - lens.max())}
            print(json.dumps({cond: {k: out['conditions'][cond][k] for k in ('unique_strings', 'max_tokens', 'mean_tokens',
                                                                             'over_limit_strings', 'not_verbatim')}}),
                  flush=True)
    out['seconds'] = round(time.time() - t0, 1)
    out['ok'] = all(c['over_limit_strings'] == 0 and c['not_verbatim'] == 0 for c in out['conditions'].values())
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')
    print('HY_TEXT_LENGTHS %s' % ('PASS' if out['ok'] else 'FAIL'), flush=True)


if __name__ == '__main__':
    main()
