#!/usr/bin/env python3
"""Diversity and framing measures of the length rewrites, first pass (L2 / L4) against the in-sentence pass
(L2i / L4i); dev host, 2026-10-18.

  python capapi_diversity.py            # -> OUT/scores/diversity.json and a markdown summary on stdout

For each variant, over the accepted rewrites (all, and the first-ranked one per template as in the tables):
  prefix5_shared   share of rewrites whose first five words (slots written {s}) are also the first five words of a
                   rewrite of another template: a constant preamble shows up here
  top_prefixes     the most common first-five-word prefixes and how many templates use them
  outside          added words before the first / after the last content anchor, as a share of all added words
                   (templates with >= 2 anchors): mean, median, share above 0.5
  insentence_ok    share that passes the in-sentence rules (meta-phrase ban, appearance / manner words, span)
  family           pi0.5 / GR00T / Hy token ratios at the most frequent fill: median and share within +-10 %
"""
import collections
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capapi_core as C  # noqa: E402
import capapi_run as R  # noqa: E402


def main():
    ts = R.inventory()
    sc = R.load_scores()
    tables = {}
    for env in ('robomme', 'robocasa', 'libero'):
        p = C.OUT / 'tables' / ('%s.json' % env)
        if p.exists():
            tables[env] = json.load(open(p))['templates']
    out = {}
    lines = ['| 改写 | 模板 | 通过的改写 | 首 5 词与别的模板相同 | 首选改写中相同 | 新增词在内容之外（均值 / 中位 / >0.5） | 过“句内”规则 | π0.5 / GR00T / Hy 倍数中位 | 三族都在 ±10 % |',
             '|---|---|---|---|---|---|---|---|---|']
    for var in ('L2', 'L4', 'L2i', 'L4i'):
        target = R.RATIO[var]
        acc = []
        for tid, v in sc.items():
            t = ts.get(tid)
            if t is None or not R.in_scope(t, var):
                continue
            for c in v.get(var, []):
                if c['accepted'] and not R.rev_failed(tid, var, c['rewrite']):
                    acc.append((tid, c))
        firsts = []
        for env, entries in tables.items():
            for tid, e in entries.items():
                lst = (e.get('variants') or {}).get(var) or []
                if lst:
                    firsts.append((tid, lst[0]['text']))
        pre_t = collections.defaultdict(set)
        for tid, c in acc:
            pre_t[C.prefix5(c['rewrite'])].add(tid)
        shared = sum(1 for tid, c in acc if len(pre_t[C.prefix5(c['rewrite'])]) >= 2)
        pre_f = collections.defaultdict(set)
        for tid, text in firsts:
            pre_f[C.prefix5(text)].add(tid)
        shared_f = sum(1 for tid, text in firsts if len(pre_f[C.prefix5(text)]) >= 2)
        outs, ins_ok, fam = [], 0, collections.defaultdict(list)
        for tid, c in acc:
            t = ts[tid]
            frac, nk = C.outside_fraction(t['skeleton'], c['rewrite'])
            if nk >= 2:
                outs.append(frac)
            ins_ok += int(not C.check_insentence(t, c['rewrite']))
        for tid, text in firsts:
            t = ts.get(tid)
            if t is None:
                continue
            for name, r in C.family_ratios(t, text).items():
                fam[name].append(r)
        top = sorted(((len(x), p) for p, x in pre_t.items()), reverse=True)[:6]
        within = 0
        n_f = len(fam.get('paligemma', []))
        if n_f:
            for i in range(n_f):
                ok = all(abs(fam[name][i] - target) <= 0.1 * target for name in fam)
                within += int(ok)
        rec = {'templates_with_rewrite': len({tid for tid, _ in acc}), 'accepted': len(acc),
               'prefix5_shared': round(shared / max(1, len(acc)), 3),
               'prefix5_shared_first': round(shared_f / max(1, len(firsts)), 3),
               'top_prefixes': [[p, n] for n, p in top],
               'outside_mean': round(statistics.mean(outs), 3) if outs else None,
               'outside_median': round(statistics.median(outs), 3) if outs else None,
               'outside_over_half': round(sum(1 for x in outs if x > 0.5) / max(1, len(outs)), 3),
               'insentence_ok': round(ins_ok / max(1, len(acc)), 3),
               'family_median': {k: round(statistics.median(v), 2) for k, v in fam.items()},
               'family_within_all': round(within / max(1, n_f), 3)}
        out[var] = rec
        lines.append('| %s | %d | %d | %.1f %% | %.1f %% | %s / %s / %.0f %% | %.1f %% | %s | %.1f %% |' % (
            var, rec['templates_with_rewrite'], rec['accepted'], 100 * rec['prefix5_shared'],
            100 * rec['prefix5_shared_first'], rec['outside_mean'], rec['outside_median'],
            100 * rec['outside_over_half'], 100 * rec['insentence_ok'],
            ' / '.join(str(rec['family_median'].get(k)) for k in ('paligemma', 'eagle', 'hy')),
            100 * rec['family_within_all']))
    json.dump(out, open(C.OUT / 'scores' / 'diversity.json', 'w'), indent=1, ensure_ascii=False)
    print('\n'.join(lines))
    for var in ('L4', 'L4i'):
        print('\n%s 最常见的首 5 词：' % var + '；'.join('`%s` %d' % (p, n) for p, n in out[var]['top_prefixes']))


if __name__ == '__main__':
    main()
