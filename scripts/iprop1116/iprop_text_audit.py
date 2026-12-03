#!/usr/bin/env python3
"""Text-length audit of the RoboMME C[0,9] (I+Prop) table for X-VLA / OpenVLA-OFT (Context-for-VLA, 2026-11-16; a copy of
scripts/pc2x2/pc_text_audit.py with the iprop registry, iprop_conds; itself the batch-2 audit of 2026-10-18,
project notes): scripts/core1/xvoft/core1_text_audit.py's counters (imported, unchanged) over
the b2_conds conditions, in the same report format (prepare_xvoft.prepare_one reads 'conditions'[cond] max_tokens /
p99_rows and 'worst_case_online'[cond]).

Per condition: unique strings, d100 training rows, max over all strings / over strings used by training rows,
row-weighted p50 / p99, rows over 256 / 332 (X-VLA's position limit), and with --pali the PaliGemma count (the protocol
budget, w1_data.token_count). 'worst_case_online': the w8 texts are rendered per frame (the eval runner renders the same
function on the live frame), so the release table holds every text of the training frames; an evaluation episode can
show other object constellations, so the online bound is taken as the table maximum + ONLINE_MARGIN family tokens
(the generator's PaliGemma rule: + 8) -- recorded, and the per-condition cap must cover it.
Usage (dev host, the family runtime's python; CPU only):
  iprop_text_audit.py --family x-vla --out logs/iprop-20261116/text-audit-xvla.json --pali
  iprop_text_audit.py --family openvla-oft --out logs/iprop-20261116/text-audit-oft.json --pali
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
sys.path[:0] = [str(HERE), str(ROOT / "scripts/core1/xvoft"), str(ROOT / "scripts/core1/b2/mme")]
import iprop_conds as bcd  # noqa: E402  (2026-11-16 iprop copy: the iprop registry)
import core1_text_audit as cta  # noqa: E402  (counter / pali_counter / weighted_quantile, unchanged)

ONLINE_MARGIN = 8


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--family', choices=['x-vla', 'openvla-oft'], required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--pali', action='store_true')
    ap.add_argument('--conds', help='comma list (default: every b2_conds condition whose release exists)')
    a = ap.parse_args()
    t0 = time.time()
    count_many, info = cta.counter(a.family)
    pali = cta.pali_counter() if a.pali else None
    eps = json.loads((Path(bcd.BASE_RELEASE) / 'episodes.json').read_text())
    train = np.zeros(max(e['end'] for e in eps), bool)
    for e in eps:
        if e['role'] == 'train' and 'd100' in e['subsets']:
            train[e['start']:e['end']] = True
    conds = a.conds.split(',') if a.conds else [c for c in bcd.ORDER
                                                if (Path(bcd.RELEASES[bcd.CONDITIONS[c]['release']]) / 'manifest.json').is_file()]
    report = json.loads(a.out.read_text()) if a.out.is_file() else {}
    report.update({'family': a.family, 'at_unix': time.time(), 'counter': info, 'train_rows': int(train.sum()),
                   'online_margin': ONLINE_MARGIN, 'b2_conds_version': bcd.VERSION})
    report.setdefault('conditions', {})
    report.setdefault('worst_case_online', {})
    for cond in conds:
        t = time.time()
        rel = Path(bcd.RELEASES[bcd.CONDITIONS[cond]['release']])
        strings = json.loads((rel / ('prompts-%s.json' % cond)).read_text())
        index = np.load(rel / ('prompts-%s.npy' % cond))
        used = np.bincount(np.asarray(index)[train[:len(index)]], minlength=len(strings))
        n = np.asarray(count_many(strings))
        trained = used > 0
        rec = {'release': rel.name, 'table': str(rel / ('prompts-%s.json' % cond)),
               'manifest_sha256': hashlib.sha256((rel / 'manifest.json').read_bytes()).hexdigest(),
               'unique_strings': len(strings), 'strings_in_training_rows': int(trained.sum()),
               'max_tokens': int(n.max()), 'max_tokens_trained': int(n[trained].max()),
               'p50_rows': cta.weighted_quantile(n[trained], used[trained], 0.5),
               'p99_rows': cta.weighted_quantile(n[trained], used[trained], 0.99),
               'rows_over_256': int(used[n > 256].sum()), 'rows_over_332': int(used[n > 332].sum()),
               'longest': strings[int(np.argmax(n))][:400], 'seconds': round(time.time() - t, 1)}
        if pali is not None:
            p = np.asarray(pali(strings))
            rec.update(paligemma_max=int(p.max()), paligemma_max_trained=int(p[trained].max()),
                       family_over_paligemma_max_ratio=round(float((n / np.maximum(p, 1)).max()), 3))
        report['conditions'][cond] = rec
        report['worst_case_online'][cond] = {'max_tokens': int(n.max()) + ONLINE_MARGIN,
                                             'rule': 'table maximum + %d (per-frame texts; see the module doc)' % ONLINE_MARGIN}
        print(json.dumps({cond: {k: rec[k] for k in ('unique_strings', 'max_tokens', 'p50_rows', 'p99_rows',
                                                      'rows_over_256', 'rows_over_332', 'seconds')}}), flush=True)
    report['seconds'] = round(time.time() - t0, 1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1) + '\n')
    print('B2_TEXT_AUDIT_DONE %s %.0fs' % (a.out, time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
