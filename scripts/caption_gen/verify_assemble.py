#!/usr/bin/env python3
"""Verify LLM rewrites of the slot templates, assemble lookup tables, and build the rule-based (no LLM) control
(Context-for-VLA, 2026-10-11; dev host).

  assemble  --env E [--models qwen3.8-27b,...] [--select-for all|paligemma|eagle|hy] [--emit-retry --stage DIR]
  rules     --env E [--select-for ...]
  gap-retry --env E --stage DIR --retry-tag r1     # requests for the length gaps of the per-family tables
  selftest
Run with the Hy runtime python, which has sentencepiece and transformers for all three tokenizers:
  source /tmp/context-vla-hyvla-20261004/env.sh
  /tmp/context-vla-hyvla-20261004/venv/bin/python scripts/caption_gen/verify_assemble.py assemble --env robomme

Inputs ($ROOT/runs/caption-gen-20261011): templates/<env>.json (build_requests.py) and
outputs/<model>/<env>/<chunk>.jsonl (capgen worker rows: {"id", "outputs": [...], "error", "meta": {template, length,
style, rung, ...}, "model", ...}; OpenAI-style "choices" are read too).  Every model directory is one source; a
variant is "<model>.<style>" (3 styles), the rule control's variants are "rule.<style>".

1. Template level, every candidate (caption_slots.check_rewrite): same slots in the same order, each once; no digits,
   number words, colours, direction words, negation, time order (unless the template is a sequence), modal / plan /
   judgement / restating words; same entity nouns (none added, none dropped); no on/off, open/closed, pick/put,
   up/down, done/remaining flips and the status word kept; plus a coarse length sanity check.
2. Selection: for every template, variant and fill signature (slot values; digits of counts / positions /
   durations reduced to their shape), the accepted candidate (LLM) or frame plan (rule) that keeps the most fills
   within the length rule for all three tokenizers; a total-characters map is the fallback for unseen values.
3. Entry level, every distinct prompt of every condition table x variant x length (caption_slots.expand_fields, the
   same lookup the evaluation uses), units re-joined with the scaled joiner, then
     decode: caption_slots.decode_facts of every rewritten field must equal the original's (coordinates, numbers,
             colours in order; number words, directions, entity nouns, status words, negation as sets);
     length: the entry's rewritten fields together (instruction and labels excluded) within ratio x the original
             fields' tokens +- max(10 %, 1 token), per tokenizer (per-field ratios are reported too).
   status "ok" = decode passed and the length rule passed for every tokenizer in --accept (default all three); the
   status file also lists, per entry, the tokenizers whose length rule passed, so each model family can use its own
   mask.  Texts that fail the decode (or have no candidate) are null; --emit-retry writes new requests for the
   (template, length, style) pools with fewer than 2 accepted rewrites, with the rejection reasons as feedback.
4. Output: tables/<env>-<length>[-rule].json (accepted rewrites per template and variant = the lookup table used by
   caption_slots.expand_prompt at evaluation; per-condition pass rates; length statistics) and, per condition and
   variant, tables/<env>-<length>[-rule]/<cond>.<variant>.json: a list aligned with the release's prompts-<cond>.json
   (drop-in with the release's .npy frame index; null = no text) plus <cond>.<variant>.status.json.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import caption_slots as cs  # noqa: E402

RUN = cs.ROOT / 'runs/caption-gen-20261011'
TOKENIZERS = ('paligemma', 'eagle', 'hy')


def log(*a):
    print(*a, flush=True)


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


# ------------------------------------------------------------------------------------------------ outputs
THINK = re.compile(r'<think>.*?</think>', re.S)


def extract_text(raw) -> str:
    """One rewrite from a raw model output (plain line expected; tolerate JSON, preambles, think blocks)."""
    if raw is None:
        return ''
    t = THINK.sub('', str(raw)).strip()
    if t.startswith('{') or t.startswith('['):
        try:
            obj = json.loads(t)
            if isinstance(obj, dict):
                obj = obj.get('rewrite') or obj.get('rewrites') or obj.get('text') or ''
            if isinstance(obj, list):
                obj = obj[0] if obj else ''
            t = str(obj)
        except ValueError:
            pass
    lines = [ln.strip() for ln in t.split('\n') if ln.strip()]
    lines = [ln for ln in lines if not (ln.endswith(':') and len(ln) < 80)]
    if not lines:
        return ''
    with_slot = [ln for ln in lines if '{' in ln]
    return (with_slot or lines)[0]


def fix_braces(text: str) -> str:
    return re.sub(r'\{\s*([A-Za-z]+)\s*(\d+)\s*\}', lambda m: '{%s%s}' % (m.group(1).lower(), m.group(2)), text)


def read_outputs(run: Path, env: str, models=None, extra_globs=()) -> tuple:
    """-> (candidates: {(template, length, style, model): [(rung, sample, text)]}, info).  extra_globs: more result
    files (relative to run, '{env}' replaced), e.g. the benchmark rows outputs/qwen3.8-27b/smoke-bench/real-{env}-*."""
    cands = collections.defaultdict(list)
    info = {'files': [], 'rows': 0, 'row_errors': 0, 'samples': 0, 'truncated': 0}
    root = run / 'outputs'
    sources = []
    for mdir in sorted(p for p in root.glob('*') if p.is_dir()):
        if models and mdir.name not in models:
            continue
        sources += [(mdir, f) for f in sorted((mdir / env).glob('*.jsonl'))]
    for g in extra_globs:
        for f in sorted(run.glob(g.replace('{env}', env))):
            sources.append((f.parent.parent, f))
    for mdir, f in sources:
        info['files'].append(str(f.relative_to(run)))
        for line in open(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            info['rows'] += 1
            meta = row.get('meta') or {}
            if row.get('error') or not meta.get('template'):
                info['row_errors'] += 1
                continue
            model = str(row.get('model') or mdir.name)
            outs = row.get('outputs')
            if outs is None and row.get('choices'):
                outs = [(c.get('message') or {}).get('content') or c.get('text') for c in row['choices']]
            if outs is None and row.get('text') is not None:
                outs = [row['text']]
            fins = row.get('finish_reasons') or []
            for j, o in enumerate(outs or []):
                info['samples'] += 1
                if j < len(fins) and fins[j] == 'length':
                    info['truncated'] += 1
                    continue
                cands[(meta['template'], meta['length'], meta['style'], model)].append(
                    (int(meta.get('rung', 0)), j, o))
    return cands, info


# ------------------------------------------------------------------------------------------- template level
def build_pools(env: str, tdoc: dict, cands: dict, pc) -> tuple:
    """-> (pools {tid: {variant: [skeleton rewrites]}}, per-pool report)."""
    lex = set(tdoc['lexicon'])
    trec = {t['id']: t for t in tdoc['templates']}
    pools = collections.defaultdict(dict)
    report = {}
    for (tid, length, style, model), items in sorted(cands.items()):
        rec = trec.get(tid)
        if rec is None:
            continue
        variant = '%s.%s' % (model, style)
        sk = rec['skeleton']
        fills = [tuple(v) for v, _ in rec['top_fills']] or [None]
        ok, reasons, seen = [], collections.Counter(), set()
        for rung, j, raw in sorted(items):
            text = cs.repair_rewrite(env, sk, cs.normalize_rewrite(fix_braces(extract_text(raw))))
            if text in seen:
                reasons['duplicate'] += 1
                continue
            seen.add(text)
            bad = cs.check_rewrite(env, rec['field'], sk, text, lex)
            if not bad and fills[0] is not None:
                r = cs.RATIOS[length]
                o, n = pc(cs.fill(sk, fills[0])), pc(cs.fill(text, fills[0]))
                if not (0.5 * r * o <= n <= 1.8 * r * o + 2):
                    bad = ['length-off:%d/%d' % (n, o)]
            if bad:
                for b in bad:
                    reasons[b.split(':')[0]] += 1
            else:
                ok.append(text)
        pools[tid].setdefault(length, {})[variant] = ok
        report['%s|%s|%s' % (tid, length, variant)] = {'candidates': len(items), 'accepted': len(ok),
                                                       'rejected': dict(reasons)}
    return pools, report


# ---------------------------------------------------------------------------------------------- entry level
def collect_fills(env: str, tdoc: dict) -> tuple:
    """Every distinct fill of every template over all condition tables, and every parsed entry."""
    fills = collections.defaultdict(set)
    parsed = {}
    for cond, cinfo in tdoc['conditions'].items():
        prompts = cs.load_json(cs.ROOT / cinfo['table'])
        parsed[cond] = prompts
        for p in prompts:
            _, fu = cs.prompt_units(env, cond, p)
            for _, units in fu:
                for u in units:
                    fills[cs.template_id(env, u.field, u.skeleton)].add(u.values)
    return fills, parsed


def synthetic_fill_values(t: dict, kind_pool: dict, k: int = 6) -> list:
    out = [tuple(v) for v, _ in t['top_fills']]
    if out:
        return out
    per = [(kind_pool.get(kind) or ['X']) for _, kind in t['slots']]
    for j in range(k):
        out.append(tuple(v[(j + i) % len(v)] for i, v in enumerate(per)))
    return list(dict.fromkeys(out))


def score_texts(pairs, counters, ratio) -> tuple:
    """pairs: [(original unit text, rewritten unit text)] -> (passes over pairs x tokenizers, -summed normalized
    deviation, -cases below the target): the most passes first, then the choice nearest the centre of every
    tokenizer's window, then the longer one (a 1-token unit left as it is would pass its own +-1 window but leave the
    entry short), so that the per-unit errors of a multi-unit field do not add up to a miss."""
    passes, total, short = 0, 0.0, 0
    for name, c in counters.items():
        o = c.batch([x for x, _ in pairs])
        n = c.batch([y for _, y in pairs])
        for a_, b_ in zip(o, n):
            tgt = ratio * a_
            dev = abs(b_ - tgt) / cs.tolerance(tgt)
            passes += dev <= 1.0 + 1e-9
            total += dev
            short += b_ < tgt
    return passes, -round(total, 6), -short


def compute_selection(env, tdoc, fills, pools, variants, counters, length, rule, plans=None, max_per_key=40) -> dict:
    """{tid: {'select_exact': {variant: {signature: choice}}, 'select': {variant: {total chars: choice}},
    'variants': {variant: [candidates]}}} for one length.  choice = candidate index (llm) or plan index (rule).
    Each group of fills (same signature; for the fallback map, same total characters) gets the choice that keeps the
    most (fill, tokenizer) pairs within the length rule; ties: the smaller summed deviation, then the smaller index."""
    ratio = cs.RATIOS[length]
    kind_pool = collections.defaultdict(list)
    for t in tdoc['templates']:
        for v, _ in t['top_fills']:
            for (_, kind), val in zip(t['slots'], v):
                if val not in kind_pool[kind]:
                    kind_pool[kind].append(val)
    pc = counters.get('paligemma') or next(iter(counters.values()))
    added_cache = {}

    def best_choice(variant, sk, vals, cands):
        if len(vals) > max_per_key:
            step = len(vals) / max_per_key
            vals = [vals[int(i * step)] for i in range(max_per_key)]
        origs = [cs.fill(sk, v) for v in vals]
        if rule:   # only the plans whose added length is near the PaliGemma need (plans are ordered by length)
            if variant not in added_cache:
                added_cache[variant] = [pc(cs.rule_text('x', variant, pl)) - 1 for pl in plans[variant]]
            added = added_cache[variant]
            o_med = sorted(pc(o) for o in origs)[len(origs) // 2]
            want = (ratio - 1.0) * o_med
            choices = sorted((j for j in range(len(added)) if added[j] > 0 or ratio <= 1),
                             key=lambda j: abs(added[j] - want))[:10]   # never the unit unchanged
        else:
            choices = list(range(len(cands)))
        best = None
        for c in choices:
            news = [cs.rule_text(o, variant, plans[variant][c]) for o in origs] if rule else \
                [cs.fill(cands[c], v) for v in vals]
            sc = score_texts(list(zip(origs, news)), counters, ratio)
            if best is None or sc > best[0] or (sc == best[0] and c < best[1]):
                best = (sc, c)
        return best[1]

    out = {}
    for t in tdoc['templates']:
        tid, sk = t['id'], t['skeleton']
        fl = sorted(fills.get(tid) or synthetic_fill_values(t, kind_pool))
        by_sig, by_chars = collections.defaultdict(list), collections.defaultdict(list)
        for v in fl:
            by_sig[cs.fill_signature(sk, v)].append(v)
            by_chars[cs.fill_key(v)].append(v)
        rec = {'skeleton': sk, 'field': t['field'], 'select_exact': {}, 'select': {}, 'variants': {}}
        for variant in variants:
            cands = None
            if not rule:
                cands = ((pools.get(tid) or {}).get(length) or {}).get(variant) or []
                rec['variants'][variant] = cands
                if not cands:
                    continue
            rec['select_exact'][variant] = {sig: best_choice(variant, sk, vals, cands) for sig, vals in by_sig.items()}
            rec['select'][variant] = {key: best_choice(variant, sk, vals, cands) for key, vals in by_chars.items()}
        out[tid] = rec
    return out


def length_check(pairs_list, counters, ratio, accept):
    """pairs_list: [{field: (orig, new)}] -> per entry: (ok?, {tok: ok}, {tok: [per-field ratios]}, {tok: ratio}).
    The rule applies to the entry's rewritten fields together (instruction and field labels excluded): their summed
    tokens must be within ratio x the original fields' tokens +- max(10 %, 1 token), per tokenizer.  A one-token
    field such as "Holding: nothing" cannot be 2x +- 10 % on its own; the context it belongs to can."""
    texts = sorted({t for pairs in pairs_list for o, n in pairs.values() for t in (o, n)})
    counts = {}
    for name, c in counters.items():
        counts[name] = dict(zip(texts, c.batch(texts)))
    out = []
    for pairs in pairs_list:
        per_tok, ratios, totals = {}, {}, {}
        for name in counters:
            so = sum(counts[name][o] for o, _ in pairs.values())
            sn = sum(counts[name][n] for _, n in pairs.values())
            ratios[name] = [counts[name][n] / max(counts[name][o], 1) for o, n in pairs.values()]
            totals[name] = sn / max(so, 1)
            per_tok[name] = cs.within(sn, ratio * so)
        out.append((all(per_tok[t] for t in accept), per_tok, ratios, totals))
    return out


def prompt_tokens(prompts, counters):
    """Whole-prompt counts as the models see them: PaliGemma BOS + text + newline; Eagle text; Hy text + tag."""
    res = {}
    for name, c in counters.items():
        add = {'paligemma': 2, 'eagle': 0, 'hy': 1}[name]
        res[name] = [v + add for v in c.batch(prompts)]
    return res


def quant(xs):
    if not xs:
        return {}
    a = np.asarray(xs, dtype=float)
    return {'n': int(a.size), 'mean': round(float(a.mean()), 3), 'p05': round(float(np.percentile(a, 5)), 3),
            'p50': round(float(np.percentile(a, 50)), 3), 'p95': round(float(np.percentile(a, 95)), 3),
            'min': round(float(a.min()), 3), 'max': round(float(a.max()), 3)}


def run_tables(env, tdoc, pools, variants, counters, accept, rule, out_dir: Path, tag: str, extra_meta: dict,
               templates_file: Path, select_for: str = 'all') -> dict:
    """select_for 'all': one text per entry for every family, chosen to satisfy all three tokenizers.  A family name
    (paligemma / eagle / hy): texts chosen with that family's tokenizer only (tables get the suffix -<family>); the
    other tokenizers are still measured and reported."""
    sel_counters = counters if select_for == 'all' else {select_for: counters[select_for]}
    lex = set(tdoc['lexicon'])
    fills, parsed = collect_fills(env, tdoc)
    log('%s: %d templates with fills, %d distinct fills' % (env, len(fills), sum(len(v) for v in fills.values())))
    summary = {}
    for length in cs.LENGTHS:
        plans = {v: cs.rule_plans(v, counters['paligemma']) for v in variants} if rule else None
        sel = compute_selection(env, tdoc, fills, pools, variants, sel_counters, length, rule, plans)
        table = {'env': env, 'length': length, 'ratio': cs.RATIOS[length], 'source': 'rule' if rule else 'llm',
                 'templates': sel, 'rule_plans': plans}
        rule_bad = {}
        if rule:   # the rule texts must pass the same template-level rules as LLM rewrites
            for tid, rec in sel.items():
                for variant, m in rec['select'].items():
                    for k in sorted(set(m.values()) | set(rec['select_exact'].get(variant, {}).values())):
                        rw = cs.rule_text(rec['skeleton'], variant, plans[variant][k])
                        bad = cs.check_rewrite(env, rec['field'], rec['skeleton'], rw, lex)
                        if bad:
                            rule_bad['%s|%s|%d' % (tid, variant, k)] = [rw, bad]
        side_dir = out_dir / ('%s-%s%s' % (env, length, tag))
        decode_cache = {}

        def dec(text):
            d = decode_cache.get(text)
            if d is None:
                d = cs.decode_facts(env, text, lex)
                if len(decode_cache) < 2_000_000:
                    decode_cache[text] = d
            return d

        cond_stats = {}
        for cond, cinfo in tdoc['conditions'].items():
            prompts = parsed[cond]
            idx = np.asarray(np.load(cs.ROOT / cinfo['index'], mmap_mode='r'))
            frames = np.bincount(idx, minlength=len(prompts))
            vstats = {}
            for variant in variants:
                new_prompts, status, pairs_list, pair_pos = [None] * len(prompts), ['?'] * len(prompts), [], []
                for i, p in enumerate(prompts):
                    try:
                        instr, fields = cs.expand_fields(env, cond, p, table, variant)
                    except cs.ParseError as e:
                        status[i] = 'no-candidate'
                        continue
                    bad = None
                    for f, (o, n) in fields.items():
                        diff = cs.compare_facts(env, f, dec(o), dec(n))
                        if diff:
                            bad = 'decode:' + diff[0].split(':')[0]
                            break
                    if bad:
                        status[i] = bad
                        continue
                    status[i] = 'ok'
                    new_prompts[i] = cs.render_prompt(env, cond, instr, {f: n for f, (_, n) in fields.items()})
                    pairs_list.append(fields)
                    pair_pos.append(i)
                checks = length_check(pairs_list, counters, cs.RATIOS[length], accept)
                tok_pass = collections.Counter()
                ratio_all = collections.defaultdict(list)
                tok_flags = [None] * len(prompts)
                ratio_ctx = collections.defaultdict(list)
                for (ok, per_tok, ratios, totals), i in zip(checks, pair_pos):
                    tok_flags[i] = ''.join(t[0] for t in counters if per_tok[t])
                    for t, v in per_tok.items():
                        tok_pass[t] += int(v)
                        ratio_all[t] += ratios[t]
                        ratio_ctx[t].append(totals[t])
                    if not ok:
                        status[i] = 'length:' + ','.join(t for t in accept if not per_tok[t])
                kept_pos = [i for i in range(len(prompts)) if status[i] == 'ok']
                ptoks = prompt_tokens([new_prompts[i] for i in kept_pos], counters) if kept_pos else {}
                otoks = prompt_tokens([prompts[i] for i in kept_pos], counters) if kept_pos else {}
                ok_mask = np.array([s == 'ok' for s in status])
                reasons = collections.Counter(s for s in status if s != 'ok')
                fname = '%s.%s.json' % (cond, variant)
                cs.dump_json(new_prompts, side_dir / fname)
                cs.dump_json({'status': status, 'tokenizers_within': tok_flags,
                              'legend': 'texts list: the rewrite of every entry that passed the decode check (null: no '
                                        'rewrite or decode failure). status: ok = decode and the length rule of every '
                                        'tokenizer in accept_tokenizers passed. tokenizers_within: initials of the '
                                        'tokenizers whose length rule passed (p = paligemma / pi0.5, e = eagle / '
                                        'GR00T, h = hy); a family uses the entries whose flags contain its initial.'},
                             side_dir / ('%s.%s.status.json' % (cond, variant)))
                top = [int(i) for i in np.argsort(-frames)[:400] if status[int(i)] == 'ok'][:3]
                fam = {t: np.array([bool(tok_flags[i]) and t[0] in tok_flags[i] for i in range(len(prompts))])
                       for t in counters}
                vstats[variant] = {
                    'entries': len(prompts), 'entries_ok': int(ok_mask.sum()),
                    'entry_pass_rate': round(float(ok_mask.mean()), 4) if len(prompts) else None,
                    'frames': int(frames.sum()), 'frames_ok': int(frames[ok_mask].sum()),
                    'frame_pass_rate': round(float(frames[ok_mask].sum() / max(frames.sum(), 1)), 4),
                    'reasons': dict(reasons.most_common(12)),
                    'length_pass_rate_by_tokenizer': {t: round(tok_pass[t] / max(len(checks), 1), 4) for t in counters},
                    'usable_by_tokenizer': {t: {'entries': round(float(m.mean()), 4),
                                                'frames': round(float(frames[m].sum() / max(frames.sum(), 1)), 4)}
                                            for t, m in fam.items()},
                    'context_ratio_by_tokenizer': {t: quant(ratio_ctx[t]) for t in counters},
                    'field_ratio_by_tokenizer': {t: quant(ratio_all[t]) for t in counters},
                    'prompt_tokens_new': {t: quant(v) for t, v in ptoks.items()},
                    'prompt_tokens_orig': {t: quant(v) for t, v in otoks.items()},
                    'prompt_ratio': {t: quant([x / max(y, 1) for x, y in zip(ptoks[t], otoks[t])]) for t in ptoks},
                    'file': str((side_dir / fname).relative_to(cs.ROOT)),
                    'examples': [[prompts[i], new_prompts[i]] for i in top],
                }
                log('%s %s %-7s %-22s entries %6d/%6d ok (%.4f)  frames %.4f  len-pass %s  reasons %s' % (
                    env, length, cond, variant, vstats[variant]['entries_ok'], len(prompts),
                    vstats[variant]['entry_pass_rate'] or 0, vstats[variant]['frame_pass_rate'],
                    vstats[variant]['length_pass_rate_by_tokenizer'], dict(reasons.most_common(3))))
            if not rule and len(variants) > 1:   # mixed: per entry the first style whose text passed (s0, s1, s2 order)
                by_model = collections.defaultdict(list)
                for v in variants:
                    by_model[v.rsplit('.', 1)[0]].append(v)
                for model, vs in by_model.items():
                    texts = {v: cs.load_json(side_dir / ('%s.%s.json' % (cond, v))) for v in vs}
                    stats_ = {v: cs.load_json(side_dir / ('%s.%s.status.json' % (cond, v)))['status'] for v in vs}
                    mix, used = [None] * len(prompts), [None] * len(prompts)
                    for i in range(len(prompts)):
                        for v in vs:
                            if stats_[v][i] == 'ok':
                                mix[i], used[i] = texts[v][i], v.rsplit('.', 1)[1]
                                break
                    name = '%s.mix' % model
                    cs.dump_json(mix, side_dir / ('%s.%s.json' % (cond, name)))
                    cs.dump_json({'style_used': used, 'legend': 'per entry the first of %s whose text passed '
                                  '(decode + length for %s); null = none passed' % (vs, ','.join(accept))},
                                 side_dir / ('%s.%s.status.json' % (cond, name)))
                    ok = np.array([u is not None for u in used])
                    vstats[name] = {'entries': len(prompts), 'entries_ok': int(ok.sum()),
                                    'entry_pass_rate': round(float(ok.mean()), 4) if len(prompts) else None,
                                    'frames': int(frames.sum()), 'frames_ok': int(frames[ok].sum()),
                                    'frame_pass_rate': round(float(frames[ok].sum() / max(frames.sum(), 1)), 4),
                                    'reasons': {}, 'style_counts': dict(collections.Counter(u for u in used if u)),
                                    'file': str((side_dir / ('%s.%s.json' % (cond, name))).relative_to(cs.ROOT))}
                    log('%s %s %-7s %-22s entries %6d/%6d ok (%.4f)  frames %.4f  styles %s' % (
                        env, length, cond, name, int(ok.sum()), len(prompts), vstats[name]['entry_pass_rate'] or 0,
                        vstats[name]['frame_pass_rate'], vstats[name]['style_counts']))
            cond_stats[cond] = vstats
        table.update({
            'created_utc': now(), 'version': cs.VERSION,
            'code_sha256': {'caption_slots.py': cs.module_sha256(), 'verify_assemble.py': cs.sha256_file(__file__)},
            'templates_file': str(templates_file), 'templates_sha256': cs.sha256_file(templates_file),
            'variants': list(variants), 'accept_tokenizers': list(accept), 'select_for': select_for,
            'joiners': cs.JOINERS,
            'tolerance': 'max(0.1 * target, 1 token) on the sum of the rewritten fields of an entry (instruction and '
                         'labels excluded); target = ratio x the original fields\' tokens; per tokenizer',
            'selection': 'per unit: select[variant][fill_key] (fill_key = total characters of the slot values; nearest '
                         'key if unseen) -> candidate index (llm) or number of frames (rule); chosen to keep the most '
                         'fills within the length rule for all tokenizers; caption_slots.expand_prompt',
            'style_fallback': None if rule else 'a template whose pool is empty for the variant uses the other styles '
                                                'of the same model in table order (caption_slots.unit_rewrite)',
            'rule_frames': cs.RULE_FRAMES if rule else None, 'rule_check_failures': rule_bad if rule else None,
            'conditions': cond_stats, **extra_meta})
        path = out_dir / ('%s-%s%s.json' % (env, length, tag))
        cs.dump_json(table, path, indent=1)
        summary[length] = {c: {v: {k: s_[k] for k in ('entry_pass_rate', 'frame_pass_rate', 'entries_ok')}
                               for v, s_ in vs.items()} for c, vs in cond_stats.items()}
        if rule and rule_bad:
            log('RULE CHECK FAILURES: %d, e.g. %s' % (len(rule_bad), list(rule_bad.items())[:2]))
        log('wrote %s' % path)
    return summary


# ------------------------------------------------------------------------------------------------ retries
def emit_retry(env, tdoc, pool_report, stage: Path, round_tag: str, min_ok: int = 2):
    """New requests (new ids and chunk names) for (template, length, style) pools with fewer than min_ok accepted
    rewrites for a model, with the main rejection reasons as feedback."""
    import build_requests as br
    trec = {t['id']: t for t in tdoc['templates']}
    pool = collections.defaultdict(collections.Counter)
    recs = {}
    for t in tdoc['templates']:
        fills = collections.Counter({tuple(v): n for v, n in t['top_fills']})
        rec = {'id': t['id'], 'field': t['field'], 'skeleton': t['skeleton'], 'slots': [s[0] for s in t['slots']],
               'fills': fills, 'frames': collections.Counter(t['frames']), 'observed': t['observed'],
               'length': t['length']}
        recs[t['id']] = rec
        for v, n in fills.items():
            for name, val in zip(rec['slots'], v):
                pool[cs.slot_kind(name)][val] += n
    rows = []
    for key, rep in sorted(pool_report.items()):
        tid, length, variant = key.split('|')
        if rep['accepted'] >= min_ok or tid not in recs:
            continue
        style = variant.rsplit('.', 1)[1]
        rec = recs[tid]
        top = ', '.join('%s (%d)' % (k, n) for k, n in sorted(rep['rejected'].items(), key=lambda x: -x[1])[:4])
        for k, words in enumerate(rec['length'][length]):
            rid = '%s.%s.%s.k%d.%s' % (tid, length, style, k, round_tag)
            up = br.user_prompt_cal(env, rec, length, style, words, pool)
            up += ('\nEarlier rewrites of this template were rejected by the checker for: %s. Follow the hard rules '
                   'strictly.' % top) if top else ''
            rows.append({'id': rid, 'model': None,
                         'messages': [{'role': 'system', 'content': br.SYSTEM_PROMPT}, {'role': 'user', 'content': up}],
                         'max_tokens': int(max(160, 96 + 3 * words)), 'temperature': 0.9,
                         'presence_penalty': br.PRESENCE_PENALTY, 'seed': br.stable_seed('%s/%s' % (env, rid)),
                         'n': br.N_SAMPLES + 2,
                         'meta': {'env': env, 'template': tid, 'field': rec['field'], 'skeleton': rec['skeleton'],
                                  'length': length, 'ratio': cs.RATIOS[length], 'style': style, 'rung': k,
                                  'target_words': words, 'observed': rec['observed'], 'retry': round_tag,
                                  'feedback': top, 'builder': cs.VERSION, 'set': 'tpl1-%s' % round_tag,
                                  'requested': list(br.calibrated_length(words))}})
    if rows:
        files = br.write_chunks(stage / 'requests' / env, rows, prefix='tpl1-%s-' % round_tag)
        log('retry requests: %d rows in %s' % (len(rows), files))
    else:
        log('no retry needed')
    return len(rows)


def gap_retry(env, tdoc, tables_dir: Path, stage: Path, tag: str, families=('paligemma', 'eagle', 'hy'),
              n_samples=3, max_rungs=4) -> dict:
    """Length-gap retry: for every per-family table (tables/<env>-<len>-<family>.json) find the unit fills whose chosen
    rewrite misses the length window of that family's tokenizer (or has no rewrite), estimate the template length (in
    words, slots counted as one) that would hit the window, and request rewrites at those lengths (calibrated prompt;
    for 4x targets above 16 words also a chained request from the two accepted 2x rewrites nearest 2x).  Feedback:
    the pool's main rejection reasons.  Writes stage/requests/<env>/tpl1-<tag>-NNN.jsonl; place with
    build_requests.py --place (or build_requests.place)."""
    import build_requests as br
    trec = {t['id']: t for t in tdoc['templates']}
    counters = cs.load_counters(families)
    fills, _ = collect_fills(env, tdoc)
    cand_report = {}
    for f in sorted(tables_dir.glob('%s-candidates*.json' % env)):
        cand_report.update((cs.load_json(f).get('pools') or {}))
    need = collections.defaultdict(list)     # (tid, length, style) -> needed template words
    seen_missing = set()
    for length in cs.LENGTHS:
        r = cs.RATIOS[length]
        for fam in families:
            path = tables_dir / ('%s-%s-%s.json' % (env, length, fam))
            if not path.exists():
                continue
            tab = cs.load_json(path)
            c = counters[fam]
            for tid, t in trec.items():
                fl = sorted(fills.get(tid) or [])
                for variant in tab['variants']:
                    style = variant.rsplit('.', 1)[1]
                    for vals in fl:
                        u = cs.Unit(t['field'], t['skeleton'], vals)
                        txt = cs.unit_rewrite(env, u, tab, variant)
                        if txt is None:
                            if (tid, length, style) not in seen_missing:
                                seen_missing.add((tid, length, style))
                                need[(tid, length, style)] += list(t['length'][length])
                            continue
                        o, n = c(u.text), c(txt)
                        if cs.within(n, r * o):
                            continue
                        cand_sk = txt
                        for v in vals:          # back to the skeleton of the chosen candidate (slots once, in order)
                            cand_sk = cand_sk.replace(v, '\x00', 1)
                        m = len(vals)
                        w_c = len(cand_sk.split())
                        sl = sum(c(v) for v in vals)
                        fixed_now, fixed_want = max(n - sl, 1), max(r * o - sl, 1)
                        need[(tid, length, style)].append(max(m + 1, int(round(m + (w_c - m) * fixed_want / fixed_now))))
    pools = {}
    for f in sorted(tables_dir.glob('%s-x2.json' % env)):
        for tid, t in cs.load_json(f)['templates'].items():
            pools[tid] = t.get('variants') or {}
    kind_pool = collections.defaultdict(collections.Counter)
    recs = {}
    for t in tdoc['templates']:
        fc = collections.Counter({tuple(v): n for v, n in t['top_fills']})
        rec = {'id': t['id'], 'field': t['field'], 'skeleton': t['skeleton'], 'slots': [x[0] for x in t['slots']],
               'fills': fc, 'frames': collections.Counter(t['frames']), 'observed': t['observed'], 'length': t['length']}
        recs[t['id']] = rec
        for v, n in fc.items():
            for name, val in zip(rec['slots'], v):
                kind_pool[cs.slot_kind(name)][val] += n
    rows = []
    for (tid, length, style), ws in sorted(need.items()):
        rec = recs[tid]
        ws = sorted(ws)
        if len(set(ws)) <= max_rungs:
            rungs = sorted(set(ws))
        else:
            rungs = sorted({ws[min(len(ws) - 1, int(q * len(ws)))] for q in (0.1, 0.4, 0.7, 0.95)})
        rep = cand_report.get('%s|%s|qwen3.8-27b.%s' % (tid, length, style)) or {}
        top = ', '.join('%s (%d)' % (k, n) for k, n in sorted((rep.get('rejected') or {}).items(),
                                                             key=lambda x: -x[1]) if k != 'duplicate')
        fb = ('\nEarlier rewrites of this template were rejected by the checker for: %s. Follow the hard rules '
              'strictly.' % top) if top else ''
        for k, words in enumerate(rungs):
            rid = '%s.%s.%s.g%d.%s' % (tid, length, style, k, tag)
            up = br.user_prompt_cal(env, rec, length, style, words, kind_pool) + fb
            rows.append(_retry_row(br, env, rec, rid, up, length, style, 200 + k, words, n_samples, tag, None))
            mids = sorted((pools.get(tid) or {}).get('qwen3.8-27b.%s' % style) or [],
                          key=lambda x: len(x))[-2:] if length == 'x4' and words > 16 else []
            for j, mid in enumerate(mids):
                rid = '%s.%s.%s.g%dc%d.%s' % (tid, length, style, k, j, tag)
                base = br.user_prompt_cal(env, rec, 'x4', style, words, kind_pool).split('\n')
                out = []
                for line in base:
                    out.append(line)
                    if line.startswith('The same note with real values:'):
                        out.append('A shorter rewrite of this template that already follows the rules (keep all of its '
                                   'content and wording, and make it longer): "%s"' % mid)
                up = '\n'.join(out).replace('Write one rewrite.', 'Write one rewrite of the shorter version, '
                                             'about %d words long.' % words) + fb
                rows.append(_retry_row(br, env, rec, rid, up, length, style, 300 + 10 * k + j, words, n_samples,
                                       tag, mid))
    files = br.write_chunks(stage / 'requests' / env, rows, prefix='tpl1-%s-' % tag) if rows else []
    summary = {'env': env, 'pools_with_gaps': len(need), 'rows': len(rows), 'samples': sum(r['n'] for r in rows),
               'files': files}
    log(json.dumps(summary))
    return summary


def _retry_row(br, env, rec, rid, up, length, style, rung, words, n, tag, chain_from):
    return {'id': rid, 'model': None,
            'messages': [{'role': 'system', 'content': br.SYSTEM_PROMPT}, {'role': 'user', 'content': up}],
            'max_tokens': int(max(160, 96 + 3 * words)), 'temperature': 0.9,
            'presence_penalty': br.PRESENCE_PENALTY, 'seed': br.stable_seed('%s/%s' % (env, rid)), 'n': n,
            'meta': {'env': env, 'template': rec['id'], 'field': rec['field'], 'skeleton': rec['skeleton'],
                     'length': length, 'ratio': cs.RATIOS[length], 'style': style, 'rung': rung,
                     'target_words': words, 'observed': rec['observed'], 'builder': cs.VERSION,
                     'set': 'tpl1-%s' % tag, 'retry': tag, 'chain_from': chain_from,
                     'requested': list(br.calibrated_length(words))}}


REV_SYSTEM = (
    "You read one sentence about a robot and write the short machine note that the sentence states, in a fixed note "
    "format. Copy every value (object names, numbers, colours, positions such as <12, 34>, directions) exactly as it "
    "appears in the sentence. Do not add, drop or change anything. If the sentence also states something that the "
    "note format cannot hold, write it after the note, separated by ' || extra: '. Reply with the note only, on one "
    "line (plus the extra part if needed).")


def revcheck_build(env, tdoc, tables_dir: Path, stage: Path, tag: str = 'rev1') -> dict:
    """Reverse check of every accepted rewrite in the pools (shared tables <env>-<len>.json): fill it with a typical
    value set, ask the model to write the original note back (format shown by 3 notes of the same template with other
    values), compare in revcheck_score.  Requests: stage/requests/capcheck/<tag>-<env>-NNN.jsonl (env dir capcheck)."""
    import build_requests as br
    trec = {t['id']: t for t in tdoc['templates']}
    kind_pool = collections.defaultdict(list)
    for t in tdoc['templates']:
        for v, _ in t['top_fills']:
            for (_, kind), val in zip(t['slots'], v):
                if val not in kind_pool[kind]:
                    kind_pool[kind].append(val)
    rows, n_c = [], 0
    for length in cs.LENGTHS:
        path = tables_dir / ('%s-%s.json' % (env, length))
        if not path.exists():
            continue
        tab = cs.load_json(path)
        for tid, t in sorted(tab['templates'].items()):
            rec = trec[tid]
            fills = [tuple(v) for v, _ in rec['top_fills']]
            if len(fills) < 4 and rec['slots']:
                per = [kind_pool.get(k) or ['X'] for _, k in rec['slots']]
                for j in range(8):
                    fills.append(tuple(v[(j + i + 1) % len(v)] for i, v in enumerate(per)))
            fills = list(dict.fromkeys(fills)) or [()]
            probe, examples = fills[0], (fills[1:4] if len(fills) > 1 else fills[:1])
            ex = '\n'.join('- %s' % cs.fill(rec['skeleton'], v) for v in examples)
            for variant, cands in sorted((t.get('variants') or {}).items()):
                for j, cand in enumerate(cands):
                    n_c += 1
                    sent = cs.fill(cand, probe)
                    h = hashlib.sha1(('%s|%s|%s|%s' % (env, tid, length, cand)).encode()).hexdigest()[:10]
                    rid = '%s.%s.%s.%s' % (tag, env, tid, h)
                    up = ('Note format (notes of this kind):\n%s\nSentence: "%s"\nWrite the note that this sentence '
                          'states.' % (ex, sent))
                    rows.append({'id': rid, 'model': None,
                                 'messages': [{'role': 'system', 'content': REV_SYSTEM}, {'role': 'user', 'content': up}],
                                 'max_tokens': 256, 'temperature': 0.0, 'presence_penalty': 0.0,
                                 'seed': br.stable_seed('capcheck/' + rid), 'n': 1,
                                 'meta': {'check': tag, 'env': env, 'template': tid, 'length': length,
                                          'variant': variant, 'candidate': cand, 'probe': list(probe),
                                          'expected': cs.fill(rec['skeleton'], probe)}})
    rows = list({r['id']: r for r in rows}.values())     # the same rewrite in several variants is checked once
    files = br.write_chunks(stage / 'requests' / 'capcheck', rows, prefix='%s-%s-' % (tag, env)) if rows else []
    out = {'env': env, 'candidates': n_c, 'rows': len(rows), 'files': files}
    log(json.dumps(out))
    return out


def _norm_note(t: str) -> str:
    t = str(t).strip()
    t = re.sub(r'^(?:[-*\u2022]\s+|note\s*:\s*)', '', t, flags=re.I)     # the examples' list bullet, a "note:" label
    return re.sub(r'\s+', ' ', t.strip().strip('"').strip()).rstrip(' .').lower()


def revcheck_score(run: Path, tag: str = 'rev1') -> dict:
    """Results of the reverse check -> {(env, template, length, candidate): verdict}; written to
    tables/revcheck-<tag>.json and used by assemble --revcheck to drop rewrites the model could not read back."""
    verdicts, stats = {}, collections.defaultdict(collections.Counter)
    for mdir in sorted(p for p in (run / 'outputs').glob('*') if p.is_dir()):
        for f in sorted((mdir / 'capcheck').glob('%s-*.jsonl' % tag)):
            for line in open(f):
                row = json.loads(line)
                m = row.get('meta') or {}
                if row.get('error') or not row.get('outputs'):
                    v = 'error'
                else:
                    raw = THINK.sub('', row['outputs'][0]).strip().split('\n')[0]
                    note, _, extra = raw.partition('|| extra:')
                    extra = extra.strip().strip('.').lower()
                    if _norm_note(note) != _norm_note(m['expected']):
                        v = 'mismatch'
                    elif extra and extra not in ('none', 'nothing', 'n/a'):
                        v = 'extra'
                    else:
                        v = 'ok'
                key = '%s|%s|%s|%s' % (m['env'], m['template'], m['length'], m['candidate'])
                verdicts[key] = {'verdict': v, 'output': row.get('outputs', [''])[0][:300], 'expected': m['expected']}
                stats['%s|%s' % (m['env'], m['length'])][v] += 1
    out = {'created_utc': now(), 'tag': tag, 'stats': {k: dict(v) for k, v in stats.items()}, 'verdicts': verdicts}
    cs.dump_json(out, run / 'tables' / ('revcheck-%s.json' % tag), indent=1)
    log(json.dumps(out['stats'], indent=1))
    return out


# ------------------------------------------------------------------------------------------------- selftest
SELFTEST = [  # (env, field, skeleton, rewrite, should_pass)
    ('robomme', 'progress', 'pressed the button', 'the robot has pressed the button', True),
    ('robomme', 'progress', 'pressed the button', 'the robot has pressed the button again', False),
    ('robomme', 'progress', 'lifted {n1} containers', 'so far the robot has lifted {n1} containers', True),
    ('robomme', 'progress', 'lifted {n1} containers', 'the robot lifted {n1} containers from the table', False),
    ('robomme', 'progress', 'lifted {n1} containers', 'the robot has lifted two containers', False),
    ('robomme', 'progress', 'lifted {n1} containers', 'the robot has put down {n1} containers', False),
    ('robomme', 'progress', 'lifted {n1} containers', 'the robot has not yet lifted {n1} containers', False),
    ('robomme', 'memory', 'the {color1} cube was hidden under the container now at {pos1}',
     'it is the case that the {color1} cube was hidden under the container that is now at {pos1}', True),
    ('robomme', 'memory', 'the {color1} cube was hidden under the container now at {pos1}',
     '{pos1} is where the container hiding the {color1} cube stands', False),
    ('robomme', 'memory', 'the {color1} cube was hidden under the container now at {pos1}',
     'the {color1} cube was hidden under the container on the left now at {pos1}', False),
    ('robomme', 'progress', 'moved it over the right-side target {n1} times',
     'so far the robot has moved it over the target on the right side {n1} times', True),
    ('robomme', 'progress', 'moved it over the right-side target {n1} times',
     'so far the robot has moved it over the target {n1} times', False),
    ('robomme', 'memory', 'pattern in the video: {move1}, {move2}',
     'in the video the pattern was {move1} and then {move2}', True),
    ('robomme', 'progress', 'none', 'nothing so far', True),
    ('robomme', 'progress', 'none', 'the robot has done nothing yet', True),
    ('robocasa', 'progress', 'picked {obj1}', 'the robot has picked up the {obj1}', True),
    ('robocasa', 'progress', 'picked {obj1}', 'the robot has picked up the {obj1} and put it down', False),
    ('robocasa', 'progress', 'put {obj1} {loc1}', 'the robot has put the {obj1} {loc1}', True),
    ('robocasa', 'progress', 'put {obj1} {loc1}', 'the robot has put the {obj1} in {loc1}', True),   # repaired
    ('robocasa', 'progress', 'put {obj1} {loc1}', 'the robot has put the {obj1} back {loc1}', False),
    ('robocasa', 'progress', 'turned on water', 'the robot has turned the water on', True),
    ('robocasa', 'progress', 'turned on water', 'the robot has turned the water off', False),
    ('robocasa', 'progress', 'slid {fixture1} {rack1} out', 'the robot has slid the {rack1} of the {fixture1} out',
     False),   # slot order changed
    ('robocasa', 'progress', 'slid {fixture1} {rack1} out', 'the {fixture1} {rack1} has been slid out by the robot',
     True),
    ('robocasa', 'memory', '{obj1} {loc1} (closed)', 'the {obj1} was last seen {loc1}, which is closed', True),
    ('robocasa', 'memory', '{obj1} {loc1} (closed)', 'the {obj1} was last seen {loc1}', False),
    ('robocasa', 'memory', '{obj1} {loc1}', 'the {obj1} is now {loc1}', False),
    ('libero', 'remaining', 'remaining - {goal1}', 'the goal {goal1} remains unsatisfied at this point', True),
    ('libero', 'remaining', 'remaining - {goal1}', 'the goal {goal1} has been achieved', False),
    ('libero', 'done', 'done - none', 'no goal is satisfied at this point', True),
    ('libero', 'scene', '{obj1} is {rel1} {obj2}', 'at this point {obj1} is {rel1} {obj2}', True),
    ('libero', 'scene', '{obj1} is {rel1} {obj2}', 'at this point the {obj1} is {rel1} the {obj2}', True),  # repaired
    ('libero', 'scene', '{obj1} is {rel1} {obj2}', 'at this point {obj2} is {rel1} {obj1}', False),
    ('libero', 'holding', 'nothing', 'the robot is holding nothing', True),
    ('libero', 'remaining', 'remaining - {goal1}', 'the goal {goal1} remains to be satisfied', True),
    ('libero', 'remaining', 'remaining - {goal1}', '{goal1} has not yet been achieved', True),
    ('libero', 'remaining', 'remaining - {goal1}', 'it is the case that {goal1} is still pending', False),
    ('libero', 'done', 'done - none', 'nothing so far', False),           # drops "done"
    ('libero', 'scene', '{obj1} is {rel1} {obj2}', 'it is the case that {obj1} is {rel1} {obj2}', True),
    ('libero', 'scene', '{obj1} is {rel1} {obj2}', 'in the front camera image {obj1} is {rel1} {obj2}', False),
    ('robomme', 'progress', 'picked up the cube {n1} times', 'the record shows the cube picked up {n1} times', True),
    ('robomme', 'progress', 'the cube has reached the target {n1} times',
     'the cube has reached the target {n1} times in total', False),
    ('robocasa', 'memory', '{obj1} {loc1} (closed)', 'the {obj1} {loc1} and the container is closed', False),
]


def selftest():
    fails = 0
    for env, field, sk, rw, want in SELFTEST:
        lex = cs.entity_lexicon(env, ['bread', 'basket', 'black bowl', 'plate', 'toaster oven', 'rack'])
        bad = cs.check_rewrite(env, field, sk, cs.repair_rewrite(env, sk, rw), lex)
        got = not bad
        flag = 'ok ' if got == want else 'BAD'
        fails += got != want
        print('%s %-9s %-58s -> %-70s %s' % (flag, field, sk[:58], rw[:70], bad))
    pc = cs.PaliCounter()
    u = cs.Unit('progress', 'lifted {n1} containers', ('2',))
    lex = cs.entity_lexicon('robomme')
    for style in cs.STYLES:
        plans = cs.rule_plans('rule.' + style, pc)
        print('rule %s: %d plans; capacity +%d tokens' % (style, len(plans), pc(cs.rule_text('x', style, plans[-1])) - 1))
        for k in (0, 1, 2, 5, len(plans) - 1):
            t = cs.rule_text(u.text, style, plans[k])
            print('  plan %d: %r  %d/%d tokens' % (k, t[:150], pc(t), pc(u.text)))
        for pl in plans:   # every frame of every plan must pass the checker
            rw = cs.rule_text(u.skeleton, style, pl)
            bad = cs.check_rewrite('robomme', 'progress', u.skeleton, rw, lex)
            if bad:
                fails += 1
                print('   RULE PLAN FAILS CHECK', pl, bad)
                break
    print('selftest: %d failures' % fails)
    return fails


# ------------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['assemble', 'rules', 'selftest', 'gap-retry', 'revcheck-build', 'revcheck-score'])
    ap.add_argument('--revcheck', default='', help='tables/revcheck-<tag>.json: drop rewrites whose reverse check failed')
    ap.add_argument('--env', choices=['libero', 'robomme', 'robocasa', 'all'], default='all')
    ap.add_argument('--run', type=Path, default=RUN)
    ap.add_argument('--templates', type=Path, help='templates dir (default <run>/templates)')
    ap.add_argument('--out', type=Path, help='tables dir (default <run>/tables)')
    ap.add_argument('--models', default='', help='comma list of output model dirs (default: all)')
    ap.add_argument('--extra-outputs', default='', help="comma list of extra result globs relative to --run, '{env}' "
                    "replaced, e.g. outputs/qwen3.8-27b/smoke-bench/real-{env}-*.jsonl")
    ap.add_argument('--accept', default='all', help="'all' or a comma list of tokenizers that must pass the length rule")
    ap.add_argument('--tokenizers', default=','.join(TOKENIZERS))
    ap.add_argument('--emit-retry', action='store_true')
    ap.add_argument('--stage', type=Path, help='staging dir for retry requests (place with build_requests.py --place)')
    ap.add_argument('--retry-tag', default='r1')
    ap.add_argument('--select-for', default='all', choices=['all', 'paligemma', 'eagle', 'hy'],
                    help='choose texts for all three tokenizers (default) or for one model family only')
    a = ap.parse_args()
    if a.mode == 'selftest':
        sys.exit(1 if selftest() else 0)
    tdir = a.templates or (a.run / 'templates')
    out = a.out or (a.run / 'tables')
    if a.mode == 'revcheck-build':
        if not a.stage or not a.stage.is_absolute():
            raise SystemExit('revcheck-build needs an absolute --stage')
        envs = ['libero', 'robomme', 'robocasa'] if a.env == 'all' else [a.env]
        for e in envs:
            revcheck_build(e, cs.load_json(tdir / ('%s.json' % e)), out, a.stage)
        return
    if a.mode == 'revcheck-score':
        revcheck_score(a.run)
        return
    if a.mode == 'gap-retry':
        if not a.stage or not a.stage.is_absolute():
            raise SystemExit('gap-retry needs an absolute --stage')
        envs = ['libero', 'robomme', 'robocasa'] if a.env == 'all' else [a.env]
        res = {e: gap_retry(e, cs.load_json(tdir / ('%s.json' % e)), out, a.stage, a.retry_tag) for e in envs}
        cs.dump_json({'created_utc': now(), 'retry': res}, a.stage / ('gap-retry-%s-%s.json' % (a.retry_tag, a.env)),
                     indent=1)
        return
    toks = [t for t in a.tokenizers.split(',') if t]
    counters = cs.load_counters(toks)
    accept = toks if a.accept == 'all' else [t for t in a.accept.split(',') if t]
    if a.select_for != 'all' and a.accept == 'all':
        accept = [a.select_for]
    fam_tag = '' if a.select_for == 'all' else '-' + a.select_for
    envs = ['libero', 'robomme', 'robocasa'] if a.env == 'all' else [a.env]
    report = {}
    for env in envs:
        tdoc = cs.load_json(tdir / ('%s.json' % env))
        if a.mode == 'rules':
            variants = ['rule.%s' % s for s in cs.STYLES]
            report[env] = run_tables(env, tdoc, {}, variants, counters, accept, True, out, '-rule' + fam_tag, {},
                                     tdir / ('%s.json' % env), a.select_for)
            continue
        models = [m for m in a.models.split(',') if m] or None
        cands, info = read_outputs(a.run, env, models, [g for g in a.extra_outputs.split(',') if g])
        if not cands:
            log('%s: no outputs yet under %s' % (env, a.run / 'outputs'))
            continue
        pools, prep = build_pools(env, tdoc, cands, counters['paligemma'])
        if a.revcheck:
            rc = cs.load_json(a.revcheck)['verdicts']
            dropped = 0
            for tid, by_len in pools.items():
                for length, by_var in by_len.items():
                    for variant, cl in by_var.items():
                        keep = [c for c in cl if (rc.get('%s|%s|%s|%s' % (env, tid, length, c)) or {}).get('verdict')
                                in (None, 'ok')]
                        dropped += len(cl) - len(keep)
                        by_var[variant] = keep
            log('%s: reverse check dropped %d accepted rewrites' % (env, dropped))
        variants = sorted({k.split('|')[2] for k in prep})
        n_c = sum(r['candidates'] for r in prep.values())
        n_ok = sum(r['accepted'] for r in prep.values())
        rej = collections.Counter()
        for r in prep.values():
            rej.update(r['rejected'])
        log('%s: %d output rows, %d samples (%d truncated); candidates %d, accepted %d (%.3f); rejections %s' % (
            env, info['rows'], info['samples'], info['truncated'], n_c, n_ok, n_ok / max(n_c, 1),
            dict(rej.most_common(10))))
        empty = [k for k, r in prep.items() if r['accepted'] == 0]
        cs.dump_json({'created_utc': now(), 'outputs': info, 'pools': prep, 'empty_pools': empty,
                      'candidate_acceptance': round(n_ok / max(n_c, 1), 4), 'rejections': dict(rej)},
                     out / ('%s-candidates%s.json' % (env, fam_tag)), indent=1)
        report[env] = run_tables(env, tdoc, pools, variants, counters, accept, False, out, fam_tag,
                                 {'outputs': info, 'candidate_acceptance': round(n_ok / max(n_c, 1), 4),
                                  'empty_pools': empty}, tdir / ('%s.json' % env), a.select_for)
        if a.emit_retry:
            if not a.stage or not a.stage.is_absolute():
                raise SystemExit('--emit-retry needs an absolute --stage')
            emit_retry(env, tdoc, prep, a.stage, a.retry_tag)
    cs.dump_json({'created_utc': now(), 'mode': a.mode, 'accept': accept, 'select_for': a.select_for,
                  'report': report}, out / ('summary-%s-%s%s.json' % (a.mode, a.env, fam_tag)), indent=1)


if __name__ == '__main__':
    main()
