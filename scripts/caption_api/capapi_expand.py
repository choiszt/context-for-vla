#!/usr/bin/env python3
"""Apply the lookup tables of the rewriting LLM to generator text (training sidecars and evaluation).

  expand_line(env, key, value, table, variant) -> rewritten line value, or None if a unit has no rewrite
  expand_prompt(env, prompt, table, variant, keys=None) -> the prompt with every (or the given) content line rewritten
      variant: 'L2' | 'L4' (first pass, framing), 'L2i' | 'L4i' (in-sentence pass) or 'P_train:<i>' / 'P_heldout:<i>'
               (the i-th paraphrase, i taken modulo the list)
  python capapi_expand.py verify --env robomme|robocasa|libero   # line-level check on sampled real lines

Lines and units (the generators' own joiners): status / layout / progress / memory: '; ' items; RoboMME 'next' (remaining
plan): ', then ' steps; every other line (subgoal, displacement, action, motion, robot) and the instruction: one unit.
Joiners scale with the length level ('; ' -> '; and ' -> '; and also, '; ', then ' -> ', and after that ' -> ', and after
that has happened, '); paraphrases keep the joiners. A unit is matched to its template by the template's slot regex
(templates with more literal text first); the rewrite is the table's candidate for the unit's fill (capapi_core).
The instruction line is rewritten only when keys includes 'instruction' (the C0 length cells); the combination rows keep
the original instruction.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capapi_core as C  # noqa: E402

LIST_KEYS = ('status', 'layout', 'progress', 'memory')
FIELD_OF_KEY = {'status': 'status', 'layout': 'layout', 'robot': 'robot', 'progress': 'progress', 'memory': 'memory',
                'subgoal': 'step', 'next': 'step', 'displacement': 'disp', 'action': 'disp', 'motion': 'motion',
                'goal': 'goal', 'instruction': 'instruction'}


def index_table(table: dict) -> dict:
    """field -> [(literal length, template entry)] sorted for matching."""
    if '_index' in table:
        return table['_index']
    idx = {}
    for tid, e in table['templates'].items():
        e = dict(e, id=tid)
        idx.setdefault(e['field'], []).append((len(C.PH.sub('', e['skeleton'])), e))
    for f in idx:
        idx[f].sort(key=lambda x: -x[0])
    table['_index'] = idx
    return idx


def match_unit(table: dict, field: str, text: str):
    for _, e in index_table(table).get(field, []):
        v = C.recover(e['skeleton'], text)
        if v is not None:
            return e, v
    return None, None


def rewrite_unit(table, field, text, variant):
    lowered = False
    e, v = match_unit(table, field, text)
    if e is None and text[:1].isupper():
        e, v = match_unit(table, field, text[0].lower() + text[1:])
        lowered = e is not None
    if e is None:
        return None
    if variant.startswith('P_'):
        name, _, i = variant.partition(':')
        cands = (e.get('variants') or {}).get(name) or []
        if not cands:
            return None
        out = C.fill(cands[int(i or 0) % len(cands)]['text'], v)
    else:
        out = C.unit_rewrite(e, variant, v)
    if out is not None and lowered and e['field'] == 'instruction':
        out = out[:1].upper() + out[1:]
    return out


def joiner(sep: str, variant: str) -> str:
    lvl = {'L2': 'L2', 'L4': 'L4', 'L2i': 'L2', 'L4i': 'L4'}.get(variant, 'L1')
    return C.JOINERS[sep][lvl]


def expand_line(env: str, key: str, value: str, table: dict, variant: str):
    field = FIELD_OF_KEY.get(key, key)
    if key in LIST_KEYS:
        sep = '; '
    elif key == 'next':
        sep = ', then '
    else:
        sep = None
    units = value.split(sep) if sep else [value]
    outs = []
    for u in units:
        r = rewrite_unit(table, field, u if key != 'next' else u, variant)
        if r is None:
            return None
        outs.append(r)
    return joiner(sep, variant).join(outs) if sep else outs[0]


def expand_prompt(env: str, prompt: str, table: dict, variant: str, keys=None):
    """'<instruction>\\nkey: value...' (the unified layout of all three environments). Lines whose key is not in keys
    (default: every content line) are kept. Returns None if a unit has no rewrite."""
    lines = prompt.split('\n')
    out = []
    for j, line in enumerate(lines):
        if j == 0:
            if keys and 'instruction' in keys:
                r = expand_line(env, 'instruction', line, table, variant)
                if r is None:
                    return None
                out.append(r)
            else:
                out.append(line)
            continue
        k, sep, v = line.partition(': ')
        if not sep or (keys and k not in keys):
            out.append(line)
            continue
        r = expand_line(env, k, v, table, variant)
        if r is None:
            return None
        out.append('%s: %s' % (k, r))
    return '\n'.join(out)


# ------------------------------------------------------------------------------------------------ verification
def verify(env: str, lines):
    """lines: [(key, value)] real generator lines -> line-level report for L2 / L4 / paraphrases."""
    table = json.load(open(C.OUT / 'tables' / ('%s.json' % env)))
    pc = C.pali()
    lex = C.build_lexicon([v for e in table['templates'].values() for f, _ in e['fills'] for v in f] + C.env_vocab(env))
    rep = {}
    for variant, ratio in (('L2', 2.0), ('L4', 4.0), ('L2i', 2.0), ('L4i', 4.0), ('P_train:0', 1.0),
                           ('P_heldout:0', 1.0)):
        n = ok_len = ok_dec = missing = 0
        worst = []
        for key, value in lines:
            r = expand_line(env, key, value, table, variant)
            n += 1
            if r is None:
                missing += 1
                continue
            o, m = pc(value), pc(r)
            tg = ratio * o
            within = abs(m - tg) <= C.tol(tg) + 1e-9
            ok_len += within
            fa = C.cs.decode_facts(env, C.strip_frames(value), lex)
            fb = C.cs.decode_facts(env, C.strip_frames(r), lex)
            same = all(fa[k] == fb[k] for k in ('coords', 'numbers', 'colors'))
            ok_dec += same
            if (not within or not same) and len(worst) < 5:
                worst.append({'key': key, 'orig': value, 'rewrite': r, 'ratio': round(m / max(o, 1), 2), 'facts': same})
        rep[variant] = {'lines': n, 'no_rewrite': missing, 'length_ok': ok_len, 'facts_ok': ok_dec, 'examples': worst}
    return rep


def sample_lines(env: str, n_max: int = 3000):
    """Real lines of the current generators (the same sources as the inventory)."""
    import gzip
    import glob
    import random
    random.seed(0)
    out = []
    ROOT = C.ROOT
    if env == 'robomme':
        sys.path.insert(0, str(ROOT / 'scripts/w8'))
        import w8_text as T
        import w8_motion as M
        files = sorted(glob.glob(str(ROOT / 'logs/w8-20261017/replay-devhost/*/*.w8.json.gz')))[::3]
        for f in files:
            d = json.load(gzip.open(f))
            sc, recs = d.get('scene'), d.get('records') or []
            if not sc or not recs:
                continue
            tr = M.Tracker(sc)
            for k, fr in enumerate(recs):
                tr.update(fr)
                mot = M.motion_text(sc, fr, tr)
                if k % 15:
                    continue
                for key, val in (('status', T.status(sc, fr, 'P0')), ('layout', T.layout(sc, fr, 'P1')),
                                 ('robot', T.robot(sc, fr, 'P0')), ('next', T.plan(sc, fr)),
                                 ('displacement', T.displacement(sc, fr, 'P2')), ('motion', mot),
                                 ('subgoal', (fr.get('sub') or '').strip())):
                    if val:
                        out.append((key, val))
            out.append(('instruction', d.get('instruction') or ''))
    elif env == 'robocasa':
        sys.path.insert(0, str(ROOT / 'scripts/w8/robocasa'))
        import w8rc_text as T
        p = json.load(open(ROOT / 'datasets/w1-robocasa-20260929/prompts-I+PM.json'))
        for s in random.sample(p, min(1500, len(p))):
            ls = s.split('\n')
            out.append(('instruction', ls[0]))
            for line in ls[1:]:
                k, _, v = line.partition(': ')
                out.append((k, v))
        files = sorted(glob.glob(str(ROOT / 'logs/w8-20261017/robocasa/replay/*/*.w8rc.json.gz')))[::4]
        for f in files:
            try:
                d = json.load(gzip.open(f))
            except Exception:  # noqa: BLE001
                continue
            sc, recs = d.get('scene'), d.get('records') or []
            for fr in recs[::25]:
                for key, val in (('status', T.status(sc, fr)), ('layout', T.layout(sc, fr, 'P1')),
                                 ('robot', T.robot(sc, fr, 'P0'))):
                    if val:
                        out.append((key, val))
    elif env == 'libero':
        sys.path.insert(0, str(ROOT / 'scripts'))
        import ladder_text as lt
        for ins, (_s, _a, _b, goals) in lt.TASKS.items():
            out.append(('instruction', ins))
            names = []
            for g in goals:
                if len(g) == 3:
                    a, b = lt.name(ins, g[1]), lt.name(ins, g[2])
                    names.append(a)
                    out.append(('layout', '%s is left of %s; %s is outside the front view' % (a, b, b)))
                    out.append(('progress', 'put %s %s %s; picked up %s' % (a, 'in' if g[0] == 'in' else 'on', b, a)))
                    out.append(('action', 'move to %s: 12 cm forward, 3 cm left' % b))
                    out.append(('robot', 'the gripper is closed, holding %s' % a))
                else:
                    e = lt.name(ins, g[1])
                    out.append(('status', '%s is %s' % (e, 'open' if g[0] in ('open', 'close') else 'on')))
                    out.append(('progress', '%s %s' % (lt.PAST[g[0]], e)))
            out.append(('motion', 'lower the gripper, then close the gripper'))
    random.shuffle(out)
    return out[:n_max]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['verify'])
    ap.add_argument('--env', required=True)
    a = ap.parse_args()
    lines = sample_lines(a.env)
    rep = verify(a.env, lines)
    (C.OUT / 'verify').mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(C.OUT / 'verify' / ('%s-lines.json' % a.env), 'w'), indent=1, ensure_ascii=False)
    for v, r in rep.items():
        print(a.env, v, {k: r[k] for k in ('lines', 'no_rewrite', 'length_ok', 'facts_ok')})


if __name__ == '__main__':
    main()
