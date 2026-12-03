#!/usr/bin/env python3
"""Summary of the caption lookup tables for the project notes (Context-for-VLA, 2026-10-11; dev host).

  python3 report_tables.py [--tables $ROOT/runs/caption-gen-20261011/tables] [--out report-final]

Reads tables/<env>-<len>[-rule][-<family>].json and tables/<env>-candidates.json (written by verify_assemble.py) and
writes tables/<out>.json plus tables/<out>.md (markdown tables):
  1. entry / frame pass rates per env x length x condition x source (llm / rule) x selection (shared / family),
     min-max over the three styles; for the family tables the family's own tokenizer decides;
  2. template level: candidates, unique, accepted per env and per template family (field + item kind), and the main
     rejection reasons;
  3. whole-prompt tokens (max and p95 over all variants) of the family tables against each family's text limit.
Standard library only.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import json
import re
from pathlib import Path

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
TABLES = ROOT / 'runs/caption-gen-20261011/tables'
ENVS = ('libero', 'robomme', 'robocasa')
FAMILIES = ('paligemma', 'eagle', 'hy')
FAMILY_MODEL = {'paligemma': 'pi0.5', 'eagle': 'GR00T N1.6', 'hy': 'Hy'}
# text limits of the trained models (whole prompt; pi0.5 counts BOS + text + newline): pi0.5 max_token_len per env
# (LIBERO ladder 200, W1 RoboMME 120, RoboCasa 152); Hy checkpoint max_text_tokens (LIBERO / RoboMME 128, RoboCasa 192);
# GR00T N1.6 does not truncate (no limit set)
LIMITS = {'paligemma': {'libero': 200, 'robomme': 120, 'robocasa': 152},
          'hy': {'libero': 128, 'robomme': 128, 'robocasa': 192},
          'eagle': {'libero': None, 'robomme': None, 'robocasa': None}}


def kind_of(env, field, skeleton):
    """Template family: field + item kind."""
    s = skeleton
    if s in ('none', 'nothing') or s.endswith(' - none'):
        return '%s: none' % field
    if env == 'robomme':
        if field == 'progress':
            if s.startswith('put into the bin'):
                return 'progress: bin counts'
            if '{n1}' in s:
                return 'progress: counts'
            return 'progress: single action'
        if 'hidden under the container' in s:
            return 'memory: unmask fact'
        if s.startswith('highlighted cubes'):
            return 'memory: highlighted cubes'
        if s.startswith('pattern in the video') or s.startswith('path in the video'):
            return 'memory: pattern / path'
        if 'picked up in the video' in s:
            return 'memory: repick cube'
        return 'memory: video sequence'
    if env == 'robocasa':
        if field == 'memory':
            return 'memory: last location' + (' (closed)' if '(closed)' in s else '')
        if s.startswith(('picked', 'put ', '{obj1} moved')):
            return 'progress: pick / place / move'
        if 'touched' in s or 'under water' in s or 'spout' in s or 'earlier steps' in s:
            return 'progress: counters'
        return 'progress: fixture state'
    if field == 'scene':
        return 'scene: ' + ('relation' if '{rel1}' in s else 'state' if '{state1}' in s else 'outside image')
    return field


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def table_name(env, length, rule, fam):
    return '%s-%s%s%s.json' % (env, length, '-rule' if rule else '', ('-' + fam) if fam else '')


def pass_rates(tables):
    rows = []
    for env in ENVS:
        for rule in (False, True):
            for fam in (None,) + FAMILIES:
                for length in ('x2', 'x4'):
                    d = load(tables / table_name(env, length, rule, fam))
                    if not d:
                        continue
                    for cond, vs_all in d['conditions'].items():
                        mix = {k: v for k, v in vs_all.items() if k.endswith('.mix')}
                        vs = {k: v for k, v in vs_all.items() if not k.endswith('.mix')}
                        er = [v['entry_pass_rate'] for v in vs.values()]
                        fr = [v['frame_pass_rate'] for v in vs.values()]
                        pt = {t: max((v.get('prompt_tokens_new') or {}).get(t, {}).get('max', 0) for v in vs.values())
                              for t in FAMILIES}
                        p95 = {t: max((v.get('prompt_tokens_new') or {}).get(t, {}).get('p95', 0) for v in vs.values())
                               for t in FAMILIES}
                        ctx = {t: [(v.get('context_ratio_by_tokenizer') or {}).get(t, {}).get('p50') for v in vs.values()]
                               for t in FAMILIES}
                        rows.append({'env': env, 'source': 'rule' if rule else 'llm', 'select': fam or 'shared',
                                     'length': length, 'condition': cond, 'entries': next(iter(vs.values()))['entries'],
                                     'entry_min': min(er), 'entry_max': max(er), 'frame_min': min(fr),
                                     'frame_max': max(fr), 'prompt_tokens_max': pt, 'prompt_tokens_p95': p95,
                                     'context_ratio_p50': ctx,
                                     'mix_entry': max([v['entry_pass_rate'] for v in mix.values()] or [None]),
                                     'mix_frame': max([v['frame_pass_rate'] for v in mix.values()] or [None]),
                                     'reasons': collections.Counter(
                                         {k: n for v in vs.values() for k, n in v['reasons'].items()}).most_common(4)})
    return rows


def candidate_stats(tables, templates_dir):
    out = {}
    for env in ENVS:
        rep = load(tables / ('%s-candidates.json' % env))
        tdoc = load(templates_dir / ('%s.json' % env))
        if not rep or not tdoc:
            continue
        trec = {t['id']: t for t in tdoc['templates']}
        fam = collections.defaultdict(collections.Counter)
        reasons = collections.defaultdict(collections.Counter)
        for key, r in rep['pools'].items():
            tid = key.split('|')[0]
            t = trec.get(tid)
            if not t:
                continue
            k = kind_of(env, t['field'], t['skeleton'])
            dup = r['rejected'].get('duplicate', 0)
            fam[k]['candidates'] += r['candidates']
            fam[k]['unique'] += r['candidates'] - dup
            fam[k]['accepted'] += r['accepted']
            fam[k]['pools'] += 1
            fam[k]['empty_pools'] += r['accepted'] == 0
            for rk, n in r['rejected'].items():
                if rk != 'duplicate':
                    reasons[k][rk] += n
        tot = collections.Counter()
        for c in fam.values():
            tot.update(c)
        out[env] = {'total': dict(tot), 'rejections': rep.get('rejections'),
                    'families': {k: {**dict(v), 'acceptance_of_unique': round(v['accepted'] / max(v['unique'], 1), 3),
                                     'top_rejections': reasons[k].most_common(4)} for k, v in sorted(fam.items())}}
    return out


def pct(x):
    return '%.0f' % (100 * x) if x is not None else '–'


def markdown(rows, cands):
    md = ['## Entry pass rates (min–max over 3 styles; frames weighted in brackets)', '']
    md.append('| env | length | condition | entries | LLM shared | LLM π0.5 | LLM GR00T | LLM Hy | rule π0.5 | rule GR00T | rule Hy |')
    md.append('|---|---|---|---|---|---|---|---|---|---|---|')
    idx = {(r['env'], r['source'], r['select'], r['length'], r['condition']): r for r in rows}
    conds = []
    for r in rows:
        k = (r['env'], r['length'], r['condition'])
        if k not in conds:
            conds.append(k)
    for env, length, cond in conds:
        cells = []
        for src, sel in (('llm', 'shared'), ('llm', 'paligemma'), ('llm', 'eagle'), ('llm', 'hy'),
                         ('rule', 'paligemma'), ('rule', 'eagle'), ('rule', 'hy')):
            r = idx.get((env, src, sel, length, cond))
            cells.append('%s–%s (%s–%s)' % (pct(r['entry_min']), pct(r['entry_max']), pct(r['frame_min']),
                                           pct(r['frame_max'])) if r else '–')
        n = next(r['entries'] for r in rows if (r['env'], r['length'], r['condition']) == (env, length, cond))
        md.append('| %s | %s | %s | %s | %s |' % (env, length, cond, f'{n:,}', ' | '.join(cells)))
    md += ['', '## LLM family tables, mixed style (per entry the first style that passes): entries (frames)', '']
    md.append('| env | length | condition | π0.5 | GR00T | Hy |')
    md.append('|---|---|---|---|---|---|')
    for env, length, cond in conds:
        cells = []
        for sel in ('paligemma', 'eagle', 'hy'):
            r = idx.get((env, 'llm', sel, length, cond))
            cells.append('%s (%s)' % (pct(r['mix_entry']), pct(r['mix_frame'])) if r and r.get('mix_entry') is not None
                         else '–')
        md.append('| %s | %s | %s | %s |' % (env, length, cond, ' | '.join(cells)))
    md += ['', '## Template level (LLM candidates)', '']
    md.append('| env | template family | pools | candidates | unique | accepted | accepted / unique | empty pools | main rejections |')
    md.append('|---|---|---|---|---|---|---|---|---|')
    for env, c in cands.items():
        for k, v in c['families'].items():
            md.append('| %s | %s | %d | %d | %d | %d | %s%% | %d | %s |' % (
                env, k, v['pools'], v['candidates'], v['unique'], v['accepted'], pct(v['acceptance_of_unique']),
                v['empty_pools'], ', '.join('%s %d' % x for x in v['top_rejections'])))
        t = c['total']
        md.append('| %s | **all** | %d | %d | %d | %d | %s%% | %d | |' % (
            env, t['pools'], t['candidates'], t['unique'], t['accepted'], pct(t['accepted'] / max(t['unique'], 1)),
            t['empty_pools']))
    md += ['', '## Whole-prompt tokens of the family tables (max over styles and conditions) vs text limit', '']
    md.append('| env | length | π0.5 (PaliGemma) max / limit | GR00T (Eagle) max | Hy max / limit |')
    md.append('|---|---|---|---|---|')
    for env in ENVS:
        for length in ('x2', 'x4'):
            vals = {}
            for fam in FAMILIES:
                for src in ('llm', 'rule'):
                    for r in rows:
                        if (r['env'], r['source'], r['select'], r['length']) == (env, src, fam, length):
                            vals[fam] = max(vals.get(fam, 0), r['prompt_tokens_max'][fam])
            md.append('| %s | %s | %s / %s | %s | %s / %s |' % (
                env, length, vals.get('paligemma', '–'), LIMITS['paligemma'][env], vals.get('eagle', '–'),
                vals.get('hy', '–'), LIMITS['hy'][env]))
    return '\n'.join(md) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tables', type=Path, default=TABLES)
    ap.add_argument('--templates', type=Path, default=TABLES.parent / 'templates')
    ap.add_argument('--out', default='report-final')
    a = ap.parse_args()
    rows = pass_rates(a.tables)
    cands = candidate_stats(a.tables, a.templates)
    (a.tables / (a.out + '.json')).write_text(json.dumps({'pass_rates': rows, 'candidates': cands,
                                                          'limits': LIMITS}, indent=1) + '\n')
    md = markdown(rows, cands)
    (a.tables / (a.out + '.md')).write_text(md)
    print(md)


if __name__ == '__main__':
    main()
