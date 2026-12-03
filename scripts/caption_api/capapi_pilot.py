#!/usr/bin/env python3
"""Pilot of the rewriting LLM rewrites (2026-10-18; dev host): 22 hand-picked templates in the exact formats of the current
generators, L2 / L4 length rewrites (two reasoning efforts), same-length paraphrases (training set + held-out set),
an LLM reverse check of accepted rewrites, and the scoring.

  python capapi_pilot.py examples                    # check the few-shot example pairs (rules + PaliGemma ratios)
  python capapi_pilot.py build                       # -> OUT/pilot/templates.json, requests-len.jsonl, requests-para.jsonl
  python capapi_pilot.py build-heldout               # after the paraphrase responses: requests-para-heldout.jsonl
  python capapi_pilot.py build-rev                   # after scoring: reverse-check requests of accepted rewrites
  python capapi_pilot.py score                       # -> OUT/pilot/scores.json, summary.json (+ printed tables)
"""
import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capapi_core as C  # noqa: E402

P = C.OUT / 'pilot'
K = 6
TPW = 1.2
RETRY_TAG = ''
BATCH = 6
EFFORT = 'low'

# (env, content, field, skeleton, [(values, weight)], slot descriptions override)
PILOT = [
    ('robocasa', 'C5', 'progress', 'put {obj1} {loc1}',
     [(('baguette', 'in toaster oven'), 796218), (('colander', 'in sink'), 788864), (('mug', 'on tray'), 300000),
      (('kebab skewer', 'in toaster oven'), 200000), (('chicken drumstick', 'in bowl'), 100000)], {}),
    ('robocasa', 'C5', 'progress', '{obj1} touched {obj2} {dur1}',
     [(('kettle', 'tray', '0.5 s'), 374412), (('mug', 'tray', '0.5 s'), 237346), (('sponge', 'cutting board', '1.5 s'), 1),
      (('spatula', 'pot', '3+ s'), 1)], {}),
    ('robomme', 'C5', 'progress', 'put into the bin: {n1} {color1} cubes',
     [(('2', 'green'), 10458), (('2', 'red'), 10119), (('3', 'blue'), 9000)], {}),
    ('robocasa', 'C6', 'memory', '{obj1} {loc1} (closed)',
     [(('kebab skewer', 'in toaster oven'), 288756), (('baguette', 'in toaster oven'), 287660),
      (('bowl', 'in microwave'), 100000), (('apple', 'in fridge'), 50000)], {}),
    ('robomme', 'C6', 'memory', 'the {color1} cube was hidden under the container now at {pos1}',
     [(('green', '<113, 128>'), 1362), (('red', '<124, 89>'), 1208), (('blue', '<98, 160>'), 1000)], {}),
    ('robomme', 'C1', 'step', 'pick up the container that hides the {color1} cube',
     [(('green',), 30000), (('red',), 20000), (('blue',), 17000)], {}),
    ('robomme', 'C1', 'step', 'place the {color1} cube onto the target',
     [(('blue',), 5000), (('red',), 5000), (('green',), 4000)], {}),
    ('robomme', 'C1', 'step', 'press the button to stop', [((), 9183)], {}),
    ('robomme', 'C3', 'motion', 'lower the gripper, then close the gripper', [((), 1)], {}),
    ('robomme', 'C3', 'motion', 'lift', [((), 1)], {}),
    ('robomme', 'C4', 'disp', 'move {n1} cm {dir1}, {n2} cm {dir2} and {n3} cm {dir3}',
     [(('12', 'forward', '4', 'left', '3', 'down'), 3), (('5', 'back', '7', 'right', '10', 'up'), 2),
      (('20', 'forward', '2', 'right', '15', 'down'), 1)], {}),
    ('libero', 'C4', 'disp', 'move to {np1}: {n1} cm {dir1}, {n2} cm {dir2}',
     [(('the black bowl', '12', 'forward', '5', 'down'), 3), (('the plate', '3', 'left', '8', 'up'), 2),
      (('the moka pot', '15', 'back', '4', 'right'), 1)], {}),
    ('robocasa', 'C10', 'status', 'the {fixture1} door is open',
     [(('microwave',), 5), (('cabinet',), 4), (('fridge',), 3), (('toaster oven',), 2), (('dishwasher',), 1)], {}),
    ('robomme', 'C10', 'status', 'the button is not pressed', [((), 1)], {}),
    ('robocasa', 'C11', 'layout', 'the {obj1} is {loc1}, at the {cell1}',
     [(('apple', 'on the counter', 'top left'), 4), (('mug', 'in the sink', 'bottom right'), 3),
      (('kettle', 'on the stove', 'top right'), 2), (('bowl', 'in a cabinet', 'bottom left'), 1)], {}),
    ('libero', 'C11', 'layout', '{np1} is left of {np2}',
     [(('the black bowl', 'the plate'), 3), (('the alphabet soup', 'the basket'), 2), (('the moka pot', 'the stove'), 1)],
     {}),
    ('robomme', 'C12', 'robot', 'the gripper is closed, holding {np1}',
     [(('the red cube',), 4), (('a blue cube',), 3), (('the peg',), 2), (('the container',), 1)], {}),
    ('robocasa', 'C12', 'robot', 'the gripper is open', [((), 1)], {}),
    ('robomme', 'C0', 'instruction',
     'pick up the {color1} cube and place it on the target, repeating this action {num1} times, then press the '
     'button to stop', [(('red', 'two'), 13), (('blue', 'three'), 13), (('green', 'five'), 5)], {}),
    ('libero', 'C0', 'instruction', 'put both the alphabet soup and the tomato sauce in the basket', [((), 1)], {}),
    ('robocasa', 'C0', 'instruction',
     'Pick the {obj1} from the sink and place it in the bowl. Then pick the bowl and place it in the microwave. Then '
     'close the microwave door and press the start button.',
     [(('garlic',), 1), (('bell pepper',), 1), (('lemon wedge',), 1), (('lime',), 1)], {}),
    ('libero', 'C5', 'progress', 'put {np1} on {np2}',
     [(('the black bowl', 'the plate'), 3), (('the moka pot', 'the stove'), 2), (('the white mug', 'the left plate'), 1)],
     {}),
    ('libero', 'C2', 'goal', '{np1} in {np2}',
     [(('the alphabet soup', 'the basket'), 3), (('the black bowl', 'the bottom drawer'), 2),
      (('the yellow and white mug', 'the microwave'), 1)], {}),
]
PARA = [0, 4, 5, 8, 19]          # indices into PILOT for the paraphrase part

EX_CANDIDATES = {   # PaliGemma ratios 2.00 / 2.00 / 2.00 and 4.00 / 4.20 / 4.00 (checked by `examples`)
    2.0: [('the container is lifted', 'the container is in a lifted state now'),
          ('put it into the bin', 'the step here is to put it into the bin'),
          ('pressed the button', 'the robot has pressed the button')],
    4.0: [('the container is lifted', 'as things stand at this point, it is the case that the container is lifted'),
          ('put it into the bin',
           'the step that the robot has to perform at this point in the episode is to put it into the bin'),
          ('pressed the button', 'as recorded at this point, the robot has pressed the button')],
}


def templates():
    out = []
    for env, content, field, sk, fills, desc in PILOT:
        t = {'id': C.template_id(env, content, field, sk), 'env': env, 'content': content, 'field': field,
             'skeleton': sk, 'fills': [[list(v), w] for v, w in fills], 'slot_desc': desc}
        out.append(t)
    return out


def lexicons(ts):
    vals = collections.defaultdict(list)
    for t in ts:
        for v, _ in t['fills']:
            vals[t['env']] += list(v)
    return {env: C.build_lexicon(vals[env] + C.env_vocab(env)) for env in ('robomme', 'robocasa', 'libero')}


def cmd_examples():
    pc = C.pali()
    lex = C.build_lexicon(C.env_vocab('robomme'))
    for ratio, pairs in EX_CANDIDATES.items():
        for a, b in pairs:
            field = 'status' if 'container is' in a else ('step' if a.startswith('put') else 'progress')
            t = {'env': 'robomme', 'field': field, 'skeleton': a, 'fills': [[[], 1]]}
            print(ratio, '%.2f' % (pc(b) / pc(a)), pc(a), pc(b), C.check_lexical(t, b, lex), '|', b)


def cmd_build():
    ts = templates()
    C.EXAMPLES[2.0] = list(EX_CANDIDATES[2.0])
    C.EXAMPLES[4.0] = list(EX_CANDIDATES[4.0])
    rows = []
    for t in ts:
        for ratio, lname in ((2.0, 'L2'), (4.0, 'L4')):
            msgs, targets = C.length_messages(t, ratio, K, TPW)
            for effort in ('default', 'low'):
                rows.append({'id': 'pilot.%s.%s.%s' % (t['id'], lname, effort), 'messages': msgs,
                             'extra': ({} if effort == 'default' else {'reasoning_effort': effort}),
                             'meta': {'template': t['id'], 'kind': 'len', 'length': lname, 'ratio': ratio,
                                      'effort': effort, 'targets': targets, 'tpw': TPW}})
    para = []
    for i in PARA:
        t = ts[i]
        para.append({'id': 'pilot.%s.para.train' % t['id'], 'messages': C.para_messages(t, K),
                     'meta': {'template': t['id'], 'kind': 'para', 'set': 'train', 'ratio': 1.0}})
    P.mkdir(parents=True, exist_ok=True)
    json.dump({'version': C.VERSION, 'templates': ts, 'K': K, 'tpw': TPW, 'examples': {str(k): v for k, v in
                                                                                       C.EXAMPLES.items()}},
              open(P / 'templates.json', 'w'), indent=1)
    C.write_jsonl(P / 'requests-len.jsonl', rows)
    C.write_jsonl(P / 'requests-para.jsonl', para)
    print('templates %d, length requests %d, paraphrase requests %d' % (len(ts), len(rows), len(para)))
    for t in ts:
        print('%-28s %-5s %-11s %5.1f/%5.1f words  %s' % (t['id'], t['content'], t['field'], C.target_words(t, 2.0, TPW),
                                                         C.target_words(t, 4.0, TPW), t['skeleton'][:70]))


def accepted_para(ts, lex, resp_path):
    """template id -> accepted paraphrase rewrites (rules + decode + same length)."""
    out = collections.defaultdict(list)
    if not resp_path.exists():
        return out
    tid = {t['id']: t for t in ts}
    for r in C.read_jsonl(resp_path):
        if not r.get('ok'):
            continue
        t = tid[r['meta']['template']]
        for raw in C.parse_rewrites(r['content']):
            s = C.score_candidate(t, raw, 1.0, lex[t['env']])
            if s['accepted'] and s['rewrite'] != t['skeleton'] and s['rewrite'] not in out[t['id']]:
                out[t['id']].append(s['rewrite'])
    return out


def cmd_build_heldout():
    ts = templates()
    lex = lexicons(ts)
    acc = accepted_para(ts, lex, P / 'responses-para.jsonl')
    rows = []
    for i in PARA:
        t = ts[i]
        avoid = acc.get(t['id'], [])
        rows.append({'id': 'pilot.%s.para.heldout' % t['id'], 'messages': C.para_messages(t, 4, avoid=avoid),
                     'meta': {'template': t['id'], 'kind': 'para', 'set': 'heldout', 'ratio': 1.0,
                              'avoid': avoid}})
    C.write_jsonl(P / 'requests-para-heldout.jsonl', rows)
    print('held-out requests %d' % len(rows))


REV_SYSTEM = ('You turn long, wordy robot notes back into their short original form. For every numbered item you get '
              'the note type, the short format with slots, and the long note. Write the short note exactly in that '
              'format, with the slots replaced by the values the long note states. If the long note states anything '
              'that the short format cannot hold, or leaves out or changes something the format needs, write the '
              'short note anyway and add the problem after " || extra: ".')


def cmd_build_rev():
    sc = json.load(open(P / 'scores.json'))
    ts = {t['id']: t for t in templates()}
    items = []
    for key, rec in sc['len'].items():
        t = ts[rec['template']]
        for c in rec['candidates']:
            if c['accepted']:
                for j, (vals, _) in enumerate(t['fills'][:2]):
                    items.append({'template': t['id'], 'rewrite': c['rewrite'], 'fill': j, 'length': rec['length'],
                                  'text': C.fill(c['rewrite'], vals), 'expect': C.fill(t['skeleton'], vals)})
    for key, rec in sc.get('para', {}).items():
        t = ts[rec['template']]
        for c in rec['candidates']:
            if c['accepted']:
                vals = t['fills'][0][0]
                items.append({'template': t['id'], 'rewrite': c['rewrite'], 'fill': 0, 'length': 'para-' + rec['set'],
                              'text': C.fill(c['rewrite'], vals), 'expect': C.fill(t['skeleton'], vals)})
    rows = []
    B = 12
    for b in range(0, len(items), B):
        chunk = items[b:b + B]
        lines = []
        for j, it in enumerate(chunk):
            t = ts[it['template']]
            lines.append('%d. Note type: %s\n   Short format: "%s"\n   Long note: "%s"' % (
                j + 1, C.FIELD_NOTE[t['field']], t['skeleton'], it['text']))
        user = ('Items:\n' + '\n'.join(lines) + '\n\nReply with a JSON object {"rewrites": ["<short note 1>", ...]} '
                'holding exactly %d strings, one per item in order.' % len(chunk))
        rows.append({'id': 'pilot.rev.%03d' % (b // B), 'messages': [{'role': 'system', 'content': REV_SYSTEM},
                                                                     {'role': 'user', 'content': user}],
                     'meta': {'kind': 'rev', 'items': chunk}})
    C.write_jsonl(P / 'requests-rev.jsonl', rows)
    print('reverse-check items %d in %d requests' % (len(items), len(rows)))


def cmd_build_retry():
    """Pilot round 2: templates / lengths without an accepted rewrite in round 1 (rescored with the current checker),
    batched (C.batch_len_messages), with feedback from the round-1 rejections, tpw 1.0, reasoning effort low."""
    ts = templates()
    tid = {t['id']: t for t in ts}
    sc = json.load(open(P / 'scores.json'))
    C.EXAMPLES[2.0] = list(EX_CANDIDATES[2.0])
    C.EXAMPLES[4.0] = list(EX_CANDIDATES[4.0])
    by = collections.defaultdict(list)
    for v in sc['len'].values():
        by[(v['template'], v['length'])] += v['candidates']
    C.EXAMPLES[4.0][1] = ('put it into the bin', 'the step that the robot has to perform as part of the task is to put it '
                                                 'into the bin')
    todo = []
    for t in ts:
        need = [L for L in ('L2', 'L4') if not any(c['accepted'] for c in by[(t['id'], L)])]
        if need:
            prev = [dict(c, target_ratio=2.0 if L == 'L2' else 4.0) for L in need for c in by[(t['id'], L)]]
            todo.append((t, need, C.feedback_text(prev)))
    rows = []
    step = BATCH
    for b in range(0, len(todo), step):
        chunk = todo[b:b + step]
        items = [('T%d' % (j + 1), t, [2.0 if L == 'L2' else 4.0 for L in need], fb)
                 for j, (t, need, fb) in enumerate(chunk)]
        msgs, plan, keys, _schema = C.batch_len_messages(items, K, 1.0)
        rows.append({'id': 'pilot.retry%s.%02d' % (RETRY_TAG, b // step), 'messages': msgs,
                     'extra': {'reasoning_effort': EFFORT} if EFFORT else {},
                     'meta': {'kind': 'retry', 'items': [{'key': key, 'template': t['id'], 'lengths': need,
                                                          'targets': {L: plan[(key, 2.0 if L == 'L2' else 4.0)]
                                                                      for L in need}}
                                                         for key, (t, need, fb) in zip(keys, chunk)]}})
    C.write_jsonl(P / ('requests-retry%s.jsonl' % RETRY_TAG), rows)
    print('retry: %d template-lengths in %d requests' % (sum(len(x[1]) for x in todo), len(rows)))
    for t, need, fb in todo:
        print('  ', t['id'], need, fb[:150])


def _usage_stats(resps):
    lat = [r['latency_s'] for r in resps if r.get('ok') and r.get('latency_s')]
    pt = [r['usage']['prompt_tokens'] for r in resps if r.get('ok') and r.get('usage')]
    ct = [r['usage']['completion_tokens'] for r in resps if r.get('ok') and r.get('usage')]
    q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))] if xs else None  # noqa: E731
    return {'n': len(resps), 'ok': sum(1 for r in resps if r.get('ok')), 'failed': sum(1 for r in resps if not r.get('ok')),
            'retried': sum(1 for r in resps if (r.get('attempts') or 1) > 1),
            'latency_median': statistics.median(lat) if lat else None, 'latency_p90': q(lat, 0.9),
            'latency_max': max(lat) if lat else None,
            'prompt_tokens_mean': round(statistics.mean(pt), 1) if pt else None,
            'completion_tokens_mean': round(statistics.mean(ct), 1) if ct else None,
            'completion_tokens_median': statistics.median(ct) if ct else None,
            'prompt_tokens_sum': sum(pt), 'completion_tokens_sum': sum(ct)}


def cmd_score():
    ts = templates()
    tid = {t['id']: t for t in ts}
    lex = lexicons(ts)
    out = {'len': {}, 'para': {}, 'usage': {}}
    resp = C.read_jsonl(P / 'responses-len.jsonl') if (P / 'responses-len.jsonl').exists() else []
    for r in resp:
        m = r['meta']
        t = tid[m['template']]
        cands = [C.score_candidate(t, raw, m['ratio'], lex[t['env']]) for raw in C.parse_rewrites(r.get('content'))]
        for c, tg in zip(cands, m['targets']):
            c['target_words'] = tg
            c['words'] = C.word_count(c['rewrite'])
        out['len'][r['id']] = {'template': t['id'], 'length': m['length'], 'effort': m['effort'], 'ok': r.get('ok'),
                               'n_candidates': len(cands), 'candidates': cands, 'latency_s': r.get('latency_s'),
                               'usage': r.get('usage')}
    for name in ('responses-para.jsonl', 'responses-para-heldout.jsonl'):
        if not (P / name).exists():
            continue
        for r in C.read_jsonl(P / name):
            m = r['meta']
            t = tid[m['template']]
            cands = [C.score_candidate(t, raw, 1.0, lex[t['env']]) for raw in C.parse_rewrites(r.get('content'))]
            for c in cands:
                c['identical'] = c['rewrite'] == t['skeleton']
                c['dup_train'] = c['rewrite'] in (m.get('avoid') or [])
                if c['identical'] or c['dup_train']:
                    c['accepted'] = False
            out['para'][r['id']] = {'template': t['id'], 'set': m['set'], 'ok': r.get('ok'), 'candidates': cands,
                                    'latency_s': r.get('latency_s'), 'usage': r.get('usage')}
    # usage by request kind / effort
    groups = collections.defaultdict(list)
    for r in resp:
        groups['len-%s' % r['meta']['effort']].append(r)
    import glob as _glob
    for _f in sorted(_glob.glob(str(P / 'responses-retry*.jsonl'))):
        for r in C.read_jsonl(Path(_f)):
            if not r.get('ok'):
                continue
            d = C.parse_batch(r.get('content'))
            for it in r['meta']['items']:
                t = tid[it['template']]
                got = d.get(it['key']) or {}
                for L in it['lengths']:
                    ratio = 2.0 if L == 'L2' else 4.0
                    cands = [C.score_candidate(t, raw, ratio, lex[t['env']]) for raw in (got.get('x%g' % ratio) or [])
                             if isinstance(raw, str)]
                    for c, tg in zip(cands, it['targets'][L]):
                        c['target_words'] = tg
                        c['words'] = C.word_count(c['rewrite'])
                    out['len']['%s.%s.%s' % (r['id'], it['key'], L)] = {
                        'template': t['id'], 'length': L, 'effort': 'retry', 'ok': True, 'n_candidates': len(cands),
                        'candidates': cands, 'latency_s': r.get('latency_s'), 'usage': r.get('usage')}
    for name in ('responses-para.jsonl', 'responses-para-heldout.jsonl', 'responses-rev.jsonl', 'responses-app.jsonl',
                 'responses-retry.jsonl', 'responses-retry2.jsonl', 'responses-retry3.jsonl'):
        if (P / name).exists():
            groups[name.replace('responses-', '').replace('.jsonl', '')] = C.read_jsonl(P / name)
    out['usage'] = {k: _usage_stats(v) for k, v in groups.items()}
    # reverse check
    if (P / 'responses-rev.jsonl').exists():
        rev = []
        for r in C.read_jsonl(P / 'responses-rev.jsonl'):
            got = C.parse_rewrites(r.get('content'))
            for j, it in enumerate(r['meta']['items']):
                g = got[j] if j < len(got) else None
                norm = lambda s: ' '.join(str(s).lower().replace('"', '').rstrip('.').split())  # noqa: E731
                ok = g is not None and '|| extra' not in g and norm(g) == norm(it['expect'])
                rev.append(dict(it, got=g, ok=ok))
        out['rev'] = rev
    json.dump(out, open(P / 'scores.json', 'w'), indent=1, ensure_ascii=False)
    summarize(ts, out)


def summarize(ts, out):
    tid = {t['id']: t for t in ts}
    S = {}
    for effort in ('default', 'low', 'retry'):
        recs = [v for v in out['len'].values() if v['effort'] == effort]
        if not recs:
            continue
        cands = [c for v in recs for c in v['candidates']]
        n = len(cands)
        frac = lambda f: round(sum(1 for c in cands if f(c)) / n, 3) if n else None  # noqa: E731
        per_t = collections.defaultdict(dict)
        for v in recs:
            per_t[v['template']][v['length']] = any(c['accepted'] for c in v['candidates'])
        S[effort] = {
            'requests': len(recs), 'candidates': n,
            'pass_slots': frac(lambda c: c['slots_ok']),
            'pass_lexical': frac(lambda c: not c['lexical']),
            'pass_decode': frac(lambda c: not c['decode']),
            'pass_rules_all': frac(lambda c: not c['lexical'] and not c['decode']),
            'pass_length_top': frac(lambda c: c['len_ok_top']),
            'accepted': frac(lambda c: c['accepted']),
            'templates_L2_ok': sum(1 for v in per_t.values() if v.get('L2')),
            'templates_L4_ok': sum(1 for v in per_t.values() if v.get('L4')),
            'templates_both_ok': sum(1 for v in per_t.values() if v.get('L2') and v.get('L4')),
            'templates': len(per_t),
            'ratio_median_by_length': {L: statistics.median([c['ratio_top'] for v in recs if v['length'] == L
                                                             for c in v['candidates'] if c['ratio_top']] or [0])
                                       for L in ('L2', 'L4')},
            'reject_reasons': collections.Counter(
                (b.split(':')[0]) for c in cands for b in (c['lexical'] + c['decode'])).most_common(15),
        }
    para = out.get('para', {})
    for st in ('train', 'heldout'):
        recs = [v for v in para.values() if v['set'] == st]
        cands = [c for v in recs for c in v['candidates']]
        if cands:
            S['para_' + st] = {'requests': len(recs), 'candidates': len(cands),
                               'pass_rules_all': round(sum(1 for c in cands if not c['lexical'] and not c['decode'])
                                                       / len(cands), 3),
                               'pass_length': round(sum(1 for c in cands if c['len_ok_top']) / len(cands), 3),
                               'accepted': round(sum(1 for c in cands if c['accepted']) / len(cands), 3),
                               'accepted_per_template': {v['template']: sum(1 for c in v['candidates'] if c['accepted'])
                                                         for v in recs}}
    cov = collections.defaultdict(dict)
    for v in out['len'].values():
        cov[v['template']][v['length']] = cov[v['template']].get(v['length'], False) or any(
            c['accepted'] for c in v['candidates'])
    S['coverage_after_retries'] = {
        'templates': len(cov), 'L2': sum(1 for x in cov.values() if x.get('L2')),
        'L4': sum(1 for x in cov.values() if x.get('L4')),
        'both': sum(1 for x in cov.values() if x.get('L2') and x.get('L4')),
        'missing': {k: [L for L in ('L2', 'L4') if not x.get(L)] for k, x in cov.items()
                    if not (x.get('L2') and x.get('L4'))}}
    if out.get('rev'):
        S['rev'] = {'items': len(out['rev']), 'ok': sum(1 for x in out['rev'] if x['ok'])}
    S['usage'] = out['usage']
    json.dump(S, open(P / 'summary.json', 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(S, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['examples', 'build', 'build-heldout', 'build-rev', 'build-retry', 'score'])
    ap.add_argument('--tag', default='')
    ap.add_argument('--batch', type=int, default=6)
    ap.add_argument('--effort', default='low')
    a = ap.parse_args()
    global RETRY_TAG, BATCH, EFFORT
    RETRY_TAG, BATCH, EFFORT = a.tag, a.batch, (None if a.effort == 'default' else a.effort)
    {'examples': cmd_examples, 'build': cmd_build, 'build-heldout': cmd_build_heldout, 'build-rev': cmd_build_rev,
     'build-retry': cmd_build_retry, 'score': cmd_score}[a.cmd]()


if __name__ == '__main__':
    main()
