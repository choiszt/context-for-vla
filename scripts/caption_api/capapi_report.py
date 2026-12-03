#!/usr/bin/env python3
"""Markdown tables for the caption API report (2026-10-18; dev host). Reads OUT/templates/inventory.json,
OUT/scores/candidates.json, OUT/responses/*.jsonl, OUT/verify/*.json, OUT/scores/revcheck.json.

  python capapi_report.py > OUT/report-tables.md
"""
import collections
import glob
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capapi_core as C  # noqa: E402
import capapi_run as R  # noqa: E402

OUT = C.OUT


def pct(a, b):
    return '%.1f%%' % (100.0 * a / b) if b else '-'


def main():
    inv = json.load(open(OUT / 'templates/inventory.json'))
    ts = {t['id']: t for t in inv['templates']}
    sc = json.load(open(OUT / 'scores/candidates.json'))
    # 1. inventory
    print('### 模板清单\n')
    print('| 环境 | 内容 | 模板 | 其中只由代码推出 |')
    print('|---|---|---|---|')
    rows = collections.defaultdict(lambda: [0, 0])
    for t in ts.values():
        k = (t['env'], ','.join(t['contents']))
        rows[k][0] += 1
        rows[k][1] += int(t['source'] != 'observed')
    for (env, cont), (n, syn) in sorted(rows.items()):
        print('| %s | %s | %d | %d |' % (env, cont, n, syn))
    print('| 合计 | | %d | %d |\n' % (sum(v[0] for v in rows.values()), sum(v[1] for v in rows.values())))
    # 2. coverage
    print('### 覆盖（至少 1 条 / 达到目标条数 / 范围内模板；目标 L2、L4、L2i、L4i 各 2 条，训练改写 4 条，留出改写 3 条）\n')
    vs = ('L2', 'L4', 'L2i', 'L4i', 'P_train', 'P_heldout')
    print('| 环境 | 内容 | 模板 | %s |' % ' | '.join(vs))
    print('|---|---|---|%s' % ('---|' * len(vs)))
    cov = R.coverage(ts, sc)
    tot = collections.Counter()
    for (env, cont), r in sorted(cov.items()):
        print('| %s | %s | %d | %s |' % (env, cont, r['templates'], ' | '.join(
            ('%d / %d / %d' % (r[v + '_any'], r[v + '_need'], r[v + '_n'])) if r[v + '_n'] else '—' for v in vs)))
        tot.update(r)
    n = tot['templates']
    print('| 合计 | | %d | %s |\n' % (n, ' | '.join('%d / %d / %d（%s）' % (tot[v + '_any'], tot[v + '_need'],
                                                                       tot[v + '_n'], pct(tot[v + '_any'], tot[v + '_n']))
                                                  for v in vs)))
    # 3. pass rates per variant
    print('### 每条候选的通过率（全量，全部轮次）\n')
    print('| 改写 | 候选 | 槽位 | 词法 | 解码 | 规则全过 | 长度 | 全部通过 |')
    print('|---|---|---|---|---|---|---|---|')
    for var in ('L2', 'L4', 'L2i', 'L4i', 'P_train', 'P_heldout'):
        cands = [c for v in sc.values() for c in v.get(var, [])]
        if not cands:
            continue
        m = len(cands)
        print('| %s | %d | %s | %s | %s | %s | %s | %s |' % (
            var, m, pct(sum(c['slots_ok'] for c in cands), m),
            pct(sum(not c['lexical'] and not c.get('insentence') for c in cands), m),
            pct(sum(not c['decode'] for c in cands), m),
            pct(sum(not c['lexical'] and not c['decode'] and not c.get('insentence') for c in cands), m),
            pct(sum(c['len_ok_top'] for c in cands), m), pct(sum(c['accepted'] for c in cands), m)))
    rej = collections.Counter(b.split(':')[0] for v in sc.values() for xs in v.values() for c in xs
                              for b in c['lexical'] + [x for x in c['decode'] if not x.startswith('skipped')])
    print('\n拒绝原因（条次，一条候选可有多条）：' + '，'.join('%s %d' % kv for kv in rej.most_common(12)) + '\n')
    # 4. throughput per limit
    print('### 并发档位\n')
    print('| 并发上限 | 请求 | 成功 | 失败尝试 / 尝试 | 延迟中位 / p90（s） | 时长（min） | 请求/分钟 | 通过的改写/分钟 |')
    print('|---|---|---|---|---|---|---|---|')
    acc_by_req = collections.Counter(c['request'] for v in sc.values() for xs in v.values() for c in xs if c['accepted'])
    by = collections.defaultdict(list)
    for f in sorted(glob.glob(str(OUT / 'responses/*.jsonl'))):
        for r in C.read_jsonl(Path(f)):
            by[r.get('level') or 'fixed'].append(r)
    for lvl, rs in sorted(by.items(), key=lambda kv: (str(kv[0]).isdigit() and int(kv[0]) or 0)):
        t0 = min(r['t_start'] for r in rs)
        t1 = max(r['t_end'] for r in rs)
        busy = sum(r['t_end'] - r['t_start'] for r in rs) / max(1, int(lvl) if str(lvl).isdigit() else 1) / 60
        att = sum(r.get('attempts') or 1 for r in rs)
        fail = sum(len(r.get('errors') or []) for r in rs)
        lat = sorted(r['latency_s'] for r in rs if r.get('ok') and r.get('latency_s'))
        span = busy or (t1 - t0) / 60
        print('| %s | %d | %d | %d / %d（%s） | %s / %s | %.1f | %.1f | %.1f |' % (
            lvl, len(rs), sum(1 for r in rs if r.get('ok')), fail, att, pct(fail, att),
            '%.0f' % statistics.median(lat) if lat else '-', '%.0f' % lat[int(0.9 * (len(lat) - 1))] if lat else '-',
            span, len(rs) / span if span else 0, sum(acc_by_req[r['id']] for r in rs) / span if span else 0))
    # 5. tokens
    print('\n### token\n')
    print('| 请求类 | 请求 | 输入 token | 输出 token | 其中推理 | 每请求输出 |')
    print('|---|---|---|---|---|---|')
    kinds = collections.defaultdict(lambda: [0, 0, 0, 0])
    for rs in by.values():
        for r in rs:
            if not r.get('ok') or not r.get('usage'):
                continue
            m = (r.get('meta') or {})
            k = m.get('kind', 'app') + ('-' + m['set'] if m.get('set') else '')
            u = r['usage']
            kinds[k][0] += 1
            kinds[k][1] += u.get('prompt_tokens') or 0
            kinds[k][2] += u.get('completion_tokens') or 0
            kinds[k][3] += (u.get('completion_tokens_details') or {}).get('reasoning_tokens') or 0
    for k, (nr, pt, ct, rt) in sorted(kinds.items()):
        print('| %s | %d | %d | %d | %d | %.0f |' % (k, nr, pt, ct, rt, ct / max(1, nr)))
    acc_total = sum(1 for v in sc.values() for xs in v.values() for c in xs if c['accepted'])
    ct_total = sum(v[2] for k, v in kinds.items() if k != 'app')
    print('\n文字请求合计输出 %d token，通过的改写 %d 条，每条通过的改写约 %.0f 个输出 token。\n' % (
        ct_total, acc_total, ct_total / max(1, acc_total)))
    # 6. line-level verification
    vf = sorted(glob.glob(str(OUT / 'verify/*-lines.json')))
    if vf:
        print('### 整行组合核对（真实生成器文字的抽样行，单元逐个查表、连接符按长度放大）\n')
        print('| 环境 | 改写 | 抽样行 | 无改写 | 长度合格（有改写的行中） | 关键值一致 |')
        print('|---|---|---|---|---|---|')
        for f in vf:
            env = Path(f).name.split('-')[0]
            d = json.load(open(f))
            for var, r in d.items():
                have = r['lines'] - r['no_rewrite']
                print('| %s | %s | %d | %d | %s | %s |' % (env, var, r['lines'], r['no_rewrite'],
                                                          pct(r['length_ok'], have), pct(r['facts_ok'], have)))
    rv = OUT / 'scores/revcheck.json'
    if rv.exists():
        d = json.load(open(rv))
        print('\n### 反向抽取（抽样）\n')
        print('| 改写 | 条数 | 写回原句完全一致 |')
        print('|---|---|---|')
        for var, (nn, ok) in sorted(d['by_variant'].items()):
            print('| %s | %d | %s |' % (var, nn, pct(ok, nn)))


if __name__ == '__main__':
    main()
