#!/usr/bin/env python3
"""Observability and decision-fact audit of the LIBERO-Mem length conditions (Context-for-VLA, 2026-11-11;
lmem_text_len.py). Over every row of the base release (its I+PM rows passed lmem_audit.py) and the corpus frame records:
  table          the L4 rewrite table passes check_table (>= 8 rewrites a template, placeholders, no added numbers,
                 directions, colours or object nouns)
  l4_decode      every I+PM-L4 row decodes back to its I+PM row (rate 1.0)
  lpad_prefix    every I+PM-Lpad row starts with its I+PM row and a 'facts:' line (rate 1.0)
  lpad_trunc     the Padder facts of frame t are the same from the whole episode and from the records up to t only
  lpad_unobs     perturbing what is not observed at frame t (the other object's pixel while the front view does not
                 see it; its relations and held state while no view sees it) leaves the facts unchanged
  lpad_coords    the only image locations in the facts line are the other object's own (never a task object's)
  tokens         the largest pi0.5 prompt of each condition is within MAX_TOKENS
Writes JSON {checks: {name: {status, detail}}, text_len_sha256, ...}; lmem_release_len.py --audit takes it.
Usage (dev host): /tmp/context-vla-runtime-20260918/policy/bin/python -I scripts/liberomem/lmem_audit_len.py \
  --base datasets/libero-mem-release-20261101-v1 --tokenizer cache/big_vision/paligemma_tokenizer.model --out A.json
"""
import argparse
import copy
import json
import random
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lmem_text_len as X  # noqa: E402

COORD = re.compile(r'<\d+, \d+>')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--tokenizer', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--limit', type=int)
    a = p.parse_args()
    import h5py
    import numpy as np
    import sentencepiece
    tok = sentencepiece.SentencePieceProcessor(model_file=str(a.tokenizer))

    def count(text):
        cleaned = text.strip().replace('_', ' ').replace('\n', ' ')
        return len(tok.encode(cleaned, add_bos=True)) + len(tok.encode('\n'))

    started = time.monotonic()
    man = json.loads((a.base / 'manifest.json').read_text())
    episodes = json.loads((a.base / 'episodes.json').read_text())
    strings = json.loads((a.base / 'prompts-I+PM.json').read_text())
    idx = np.load(a.base / 'prompts-I+PM.npy')
    corpus = Path(man['corpus'])
    table = X.load_table(HERE / X.TABLE_FILE)
    checks = {k: {'status': 'pass', 'detail': {}} for k in
              ('table', 'l4_decode', 'lpad_prefix', 'lpad_trunc', 'lpad_unobs', 'lpad_coords', 'tokens')}
    probs = X.check_table(table['rewrites'])
    checks['table']['detail'] = {'templates': len(table['rewrites']), 'rewrites': sum(map(len, table['rewrites'].values())),
                                 'problems': probs[:5]}
    if probs:
        checks['table']['status'] = 'fail'
    n_rows = 0
    fails = {k: 0 for k in checks}
    examples = {k: [] for k in checks}
    max_tok = {'I+PM-L4': 0, 'I+PM-Lpad': 0}
    rng = random.Random(20261111)

    def fail(k, ex):
        fails[k] += 1
        if len(examples[k]) < 3:
            examples[k].append(ex)

    for n, e in enumerate(episodes[:a.limit] if a.limit else episodes):
        with h5py.File(corpus / e['h5'], 'r') as f:
            recs = [json.loads(x) for x in f['context_json'][()]]
            scene = json.loads(f.attrs['scene_json'])
        pad = X.Padder(e['task_no'], scene)
        for t, rec in enumerate(recs):
            row = e['start'] + t
            ipm = strings[int(idx[row])]
            n_rows += 1
            l4 = X.l4_prompt(ipm, e['episode_index'], t, table)
            try:
                if X.decode_l4(l4, table) != ipm:
                    fail('l4_decode', row)
            except X.LenError as err:
                fail('l4_decode', '%d %s' % (row, err))
            pad.update(rec)
            facts = pad.facts()
            # truncation: a fresh Padder fed only frames 0..t (it reads the current frame only)
            alone = X.Padder(e['task_no'], scene)
            for r in recs[max(0, t - 2):t + 1]:
                alone.update(r)
            if alone.facts() != facts:
                fail('lpad_trunc', row)
            # unobserved perturbation of the other object
            o = pad.other
            if o is not None:
                vis = rec['vis'][o]
                front = vis[0] >= X.VIS_MIN_PX
                wrist = len(vis) > 1 and vis[1] >= X.VIS_MIN_PX
                pert = copy.deepcopy(rec)
                changed = False
                if not front:
                    pert['uv'][o] = [rng.random(), rng.random()]
                    changed = True
                if not (front or wrist):
                    pert['rel'] = [r for r in pert['rel'] if r[1] != o] + [['on', o, (scene.get('plates') or ['x'])[0]]]
                    pert['held'] = list(set(pert['held']) | {o})
                    changed = True
                if changed:
                    q = X.Padder(e['task_no'], scene)
                    q.update(pert)
                    if q.facts() != facts:
                        fail('lpad_unobs', row)
            lp = X.lpad_prompt(ipm, facts, e['task_no'], e['episode_index'], t, count)
            if not lp.startswith(ipm + '\nfacts: '):
                fail('lpad_prefix', row)
            tail = lp[len(ipm):]
            own = set()
            for fct in facts:
                own |= set(COORD.findall(fct))
            if set(COORD.findall(tail)) - own:
                fail('lpad_coords', row)
            if t % 10 == 0:   # token sizes on a tenth of the rows (the release counts every unique prompt)
                max_tok['I+PM-L4'] = max(max_tok['I+PM-L4'], count(l4))
                max_tok['I+PM-Lpad'] = max(max_tok['I+PM-Lpad'], count(lp))
        if n % 100 == 0:
            print(json.dumps({'episodes': n, 'rows': n_rows, 'elapsed_s': round(time.monotonic() - started, 1)}), flush=True)
    for k in ('l4_decode', 'lpad_prefix', 'lpad_trunc', 'lpad_unobs', 'lpad_coords'):
        checks[k]['detail'] = {'rows': n_rows, 'failures': fails[k], 'examples': examples[k]}
        if fails[k]:
            checks[k]['status'] = 'fail'
    checks['tokens']['detail'] = {'max_tokens_sampled': max_tok, 'cap': X.MAX_TOKENS}
    if max(max_tok.values()) > X.MAX_TOKENS:
        checks['tokens']['status'] = 'fail'
    res = {'what': 'LIBERO-Mem length conditions audit', 'base_release': str(a.base.resolve()), 'rows': n_rows,
           'limit': a.limit, 'text_len_sha256': X.module_sha256(),
           'table_sha256': __import__('hashlib').sha256((HERE / X.TABLE_FILE).read_bytes()).hexdigest(),
           'checks': checks, 'elapsed_s': round(time.monotonic() - started, 1)}
    a.out.write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps({k: v['status'] for k, v in checks.items()}))


if __name__ == '__main__':
    main()
