#!/usr/bin/env python3
"""New content fixtures against the bundles' W1 fixture: same rows, same arrays, base conditions' expectations at 152
unchanged, prompts and expectations for every length present. usage: compare_fixture.py OUT_DIR ORIGINAL_STEM"""
import json
import sys
from pathlib import Path

import numpy as np

out, orig = Path(sys.argv[1]), Path(sys.argv[2])
o = json.loads(orig.with_suffix('.json').read_text())
oa = np.load(orig.with_suffix('.npz'))
for d in sorted(p for p in out.iterdir() if (p / 'w1-policy-fixture.json').is_file()):
    n = json.loads((d / 'w1-policy-fixture.json').read_text())
    na = np.load(d / 'w1-policy-fixture.npz')
    bad = []
    if [r['row'] for r in n['rows']] != [r['row'] for r in o['rows']]:
        bad.append('rows differ')
    for k in oa.files:
        if k.startswith('jpeg/'):
            continue
        if k not in na.files or not np.array_equal(oa[k], na[k]):
            bad.append('array ' + k)
    if n['envs']['robocasa']['norm_stats_sha256'] != o['envs']['robocasa']['norm_stats_sha256']:
        bad.append('norm sha')
    conds = set()
    for ro, rn in zip(o['rows'], n['rows']):
        for c in ro['prompts']:
            if ro['prompts'][c] != rn['prompts'].get(c):
                bad.append('prompt %s %s' % (ro['name'], c))
            want = (ro.get('expected_by_len') or {}).get('152') or ro['expected']
            if want[c] != rn['expected_by_len']['152'][c]:
                bad.append('expected152 %s %s' % (ro['name'], c))
        conds |= set(rn['prompts'])
        for L in ('152', '160', '168'):
            if set(rn['expected_by_len'].get(L, {})) != set(rn['prompts']):
                bad.append('by_len %s %s' % (L, rn['name']))
    print('compare', d.name, 'conditions', sorted(conds), 'token_samples', sorted(n['envs']['robocasa']['token_samples']),
          'OK' if not bad else 'PROBLEMS %s' % bad[:6])
