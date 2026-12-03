#!/usr/bin/env python3
"""Hy-Embodied-0.5-VLA token lengths of release prompt tables, chunked (core wave 1, 2026-10-17;
project notes). Same counting as scripts/hyvla/hy_text_lengths.py and
hyvla_model.tokenize: prompt + '<｜hy_Assistant｜>', add_special_tokens False, no truncation, exact decode round trip.
Chunked (that tool encodes a whole table at once; the ~1k-token E1 tables would hold ~45M token ids in memory).

Usage (dev host, Hy runtime python):
  /tmp/context-vla-hyvla-20261004/venv/bin/python scripts/core1/hy_token_lengths.py \
      --release DIR:COND[,COND..] [--release ...] --out FILE [--chunk 2000]
Also --wrong DIR (E4b): upper bound of own instruction + donor field lines over every (instruction, field part)
pair of a task (the per-task max instruction length + max field part length + 1, an upper bound because the
newline joining them is its own token in this tokenizer; checked on the longest pair).
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
from pathlib import Path
import time

import numpy as np

TAG = '<｜hy_Assistant｜>'
WEIGHTS = Path(('$CVLA_ROOT/weights/Hy-Embodied-0.5-VLA-UMI').replace("$CVLA_ROOT", CVLA_ROOT))


def lengths(tok, strings, chunk):
    out = np.zeros(len(strings), dtype=np.int32)
    bad = []
    for lo in range(0, len(strings), chunk):
        part = strings[lo:lo + chunk]
        enc = tok([s + TAG for s in part], add_special_tokens=False, padding=False, truncation=False)['input_ids']
        for k, ids in enumerate(enc):
            out[lo + k] = len(ids)
            if len(bad) < 3 and tok.decode(ids) != part[k] + TAG:
                bad.append(lo + k)
    return out, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--release', action='append', default=[], help='DIR:COND[,COND...]')
    ap.add_argument('--wrong', help='release DIR whose I and I+PM tables bound the E4b wrong-field prompts')
    ap.add_argument('--tokenizer', type=Path, default=WEIGHTS)
    ap.add_argument('--chunk', type=int, default=2000)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(a.tokenizer), trust_remote_code=False)
    out = {'tokenizer': str(a.tokenizer), 'tokenizer_class': type(tok).__name__, 'tag': TAG, 'conditions': {}}
    t0 = time.time()
    for spec in a.release:
        d, conds = spec.rsplit(':', 1)
        d = Path(d)
        episodes = json.loads((d / 'episodes.json').read_text())
        role = np.zeros(max(e['end'] for e in episodes), dtype=np.int8)
        for e in episodes:
            role[e['start']:e['end']] = 1 if e['role'] == 'train' else 2
        for cond in conds.split(','):
            strings = json.loads((d / ('prompts-%s.json' % cond)).read_text())
            index = np.load(d / ('prompts-%s.npy' % cond))
            lens, bad = lengths(tok, strings, a.chunk)
            used = np.bincount(index, minlength=len(strings))
            train_used = np.bincount(index[role[:len(index)] == 1], minlength=len(strings))
            frame_lens = lens[index]
            longest = int(np.argmax(np.where(used > 0, lens, -1)))
            rec = {'release': d.name, 'unique_strings': len(strings), 'frames': int(len(index)),
                   'max_tokens_used': int(lens[used > 0].max()), 'max_tokens_train': int(lens[train_used > 0].max()),
                   'max_tokens_all_strings': int(lens.max()), 'min_tokens_used': int(lens[used > 0].min()),
                   'frame_p50': int(np.percentile(frame_lens, 50)), 'frame_p99': int(np.percentile(frame_lens, 99)),
                   'not_verbatim_examples': bad, 'longest_used': strings[longest][:300],
                   'seconds': round(time.time() - t0, 1)}
            out['conditions'][cond] = rec
            print(json.dumps({cond: {k: rec[k] for k in ('unique_strings', 'max_tokens_used', 'max_tokens_train',
                                                          'frame_p50', 'frame_p99', 'not_verbatim_examples')}}),
                  flush=True)
    if a.wrong:
        d = Path(a.wrong)
        episodes = json.loads((d / 'episodes.json').read_text())
        ipm_s = json.loads((d / 'prompts-I+PM.json').read_text())
        ipm_i = np.load(d / 'prompts-I+PM.npy')
        per_task = {}
        for e in episodes:
            if e['role'] != 'train':
                continue
            t = per_task.setdefault(e['task'], {'instr': set(), 'fields': set()})
            for s in {ipm_s[int(i)] for i in np.unique(ipm_i[e['start']:e['end']])}:
                head, _, rest = s.partition('\n')
                t['instr'].add(head)
                t['fields'].add(rest)
        bound = {}
        for task, t in sorted(per_task.items()):
            instr = sorted(t['instr'])
            fields = sorted(t['fields'])
            li, _ = lengths(tok, instr, a.chunk)
            # field part measured with the newline in front, as it appears after the instruction
            lf = np.array([len(tok('\n' + f, add_special_tokens=False)['input_ids']) for f in fields], dtype=np.int32)
            worst = instr[int(np.argmax(li))] + '\n' + fields[int(np.argmax(lf))]
            exact, _ = lengths(tok, [worst], 1)
            bound[task] = {'instructions': len(instr), 'field_parts': len(fields),
                           'upper_bound': int(li.max() + lf.max() + 1), 'longest_pair_exact': int(exact[0])}
        out['wrong_upper_bound'] = {'release': d.name, 'max': max(v['upper_bound'] for v in bound.values()),
                                    'max_exact_longest_pair': max(v['longest_pair_exact'] for v in bound.values()),
                                    'per_task': bound}
        print(json.dumps({'wrong_upper_bound': out['wrong_upper_bound']['max'],
                          'longest_pair_exact': out['wrong_upper_bound']['max_exact_longest_pair']}), flush=True)
    out['seconds'] = round(time.time() - t0, 1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
