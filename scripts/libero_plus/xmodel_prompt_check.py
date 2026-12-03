#!/usr/bin/env python3
"""Prompt checks for the GR00T / Hy LIBERO-Plus/PRO evaluation (dev host, read-only; output under /tmp/lpx-work).

collect (system python3, ROOT/scripts on sys.path):
  * L3 / L5N prompts of all 1,177 cells are deterministic: render them with the runner's own code path
    (common.render_with_display_text; display text of a Plus language cell = the pi0.5 rows' display_text) and compare
    with the chunk-0 prompt pi0.5 recorded for that cell (every L3 / L5N model) -- must be byte-identical;
  * L5: the chunk-0 prompt depends only on the settled state (identical for every model of a cell); collect every L5 prompt
    pi0.5 sent on the 78 language-rewrite cells and on the 150 Plus/PRO episodes with the most PaliGemma tokens;
  * write prompts.json.
count (Hy runtime python): Hy tokens (prompt + assistant tag, the server's own count) and PaliGemma tokens of every
collected prompt; the Hy server refuses > max_text_tokens (128) and > 200 PaliGemma tokens (never truncates).
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import glob
import json
import os
import re
import sys

ROOT = ('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT)
GROUPS = (['libplus-pro-eval-04a'] + ['libplus-pro-eval-03' + x for x in 'bcde'] + ['libplus-plus-eval-04' + x for x in 'abcde']
          + ['libplus-pro-eval-r1a', 'libplus-plus-eval-r1a', 'libplus-plus-eval-r1b', 'libero-recovery-20261005'])


def first_prompt(trace):
    try:
        with open(trace) as f:
            for line in f:
                r = json.loads(line)
                if r.get('event') == 'policy_request' and r.get('chunk_index') == 0:
                    return r['prompt']
    except (OSError, ValueError):
        return None
    return None


def all_prompts(trace):
    out = []
    try:
        with open(trace) as f:
            for line in f:
                r = json.loads(line)
                if r.get('event') == 'policy_request':
                    out.append(r['prompt'])
    except (OSError, ValueError):
        pass
    return out


def collect(a):
    sys.path[:0] = [ROOT + '/scripts', ROOT + '/scripts/libero_plus']
    import ladder_text
    from common import render_with_display_text
    cells = {f: {c['pairing_key']: c for c in json.load(open('%s/scripts/libero_plus/cells/xmodel/%s_cells.json' % (ROOT, f)))}
             for f in ('pro', 'plus')}
    rows = []  # (fork, level, model, member_dir, row)
    for g in GROUPS:
        spec = json.load(open('%s/runs/%s/group.json' % (ROOT, g)))
        for m in spec.get('members') or spec.get('shards'):
            d = '%s/runs/%s' % (ROOT, m)
            if not os.path.isfile(d + '/run.json'):
                continue
            env = json.load(open(d + '/run.json')).get('env', {})
            if 'LIBPLUS_FORK' not in env:
                continue
            for f in glob.glob(d + '/eval-*/episodes.jsonl'):
                for line in open(f):
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if str(r.get('status', '')).startswith('completed_'):
                        rows.append((env['LIBPLUS_FORK'], env['LIBPLUS_TEXT_LEVEL'], env['LIBPLUS_MODEL_ID'],
                                     os.path.dirname(f), r))
    display = {}
    for fork, level, model, d, r in rows:
        display.setdefault((fork, r['pairing_key']), (r['instruction'], r['display_text']))
    checked, mismatch, deterministic = 0, [], {}
    for fork in ('pro', 'plus'):
        for pk in cells[fork]:
            instr, disp = display[(fork, pk)]
            for level in ('L3', 'L5N'):
                deterministic[(fork, pk, level)] = render_with_display_text(ladder_text, level, instr, disp, None)
    for fork, level, model, d, r in rows:
        if level not in ('L3', 'L5N'):
            continue
        got = first_prompt(os.path.join(d, r['trace']))
        checked += 1
        if got != deterministic[(fork, r['pairing_key'], level)]:
            mismatch.append([fork, r['pairing_key'], level, model, got])
    l5 = collections.defaultdict(set)
    lang_keys = {pk for pk, c in cells['plus'].items() if c['category'] == 'Language Instructions'}
    top = sorted((r for r in rows if r[1] in ('L4', 'L5')), key=lambda x: -x[4].get('max_prompt_tokens', 0))[:a.top]
    picked = [x for x in rows if x[1] == 'L5' and x[0] == 'plus' and x[4]['pairing_key'] in lang_keys] + \
             [x for x in top if x[1] == 'L5']
    for fork, level, model, d, r in picked:
        for p in all_prompts(os.path.join(d, r['trace'])):
            l5[(fork, r['pairing_key'])].add(p)
    out = {'deterministic_checked_episodes': checked, 'deterministic_mismatches': mismatch[:50],
           'deterministic_mismatch_count': len(mismatch),
           'deterministic': [{'fork': f, 'pairing_key': pk, 'level': lv, 'prompt': p} for (f, pk, lv), p in deterministic.items()],
           'l5': [{'fork': f, 'pairing_key': pk, 'prompt': p} for (f, pk), ps in l5.items() for p in sorted(ps)],
           'l5_episodes_read': len(picked), 'pi05_max_paligemma_tokens': max(r[4].get('max_prompt_tokens', 0) for r in rows),
           'blank_display_cells': sorted(pk for (f, pk), (i, dsp) in display.items() if f == 'plus' and dsp == ''),
           'language_display': {pk: display[('plus', pk)][1] for pk in sorted(lang_keys)}}
    json.dump(out, open(a.out, 'w'), indent=1)
    print(json.dumps({k: out[k] for k in ('deterministic_checked_episodes', 'deterministic_mismatch_count', 'l5_episodes_read',
                                          'pi05_max_paligemma_tokens')}), 'l5 prompts', len(out['l5']),
          'blank display cells', len(out['blank_display_cells']))


def count(a):
    from transformers import AutoTokenizer
    import sentencepiece
    data = json.load(open(a.prompts))
    tok = AutoTokenizer.from_pretrained(a.hy_checkpoint)
    side = json.load(open(os.path.join(a.hy_checkpoint, 'cvla_hyvla.json')))
    tag, limit = side['assistant_tag'], int(side['max_text_tokens'])
    sp = sentencepiece.SentencePieceProcessor(model_file=a.paligemma)

    def pali(text):
        cleaned = text.strip().replace('_', ' ').replace('\n', ' ')
        return len(sp.encode(cleaned, add_bos=True)) + len(sp.encode('\n'))
    res = collections.defaultdict(list)
    worst = []
    for e in data['deterministic'] + [dict(x, level='L5') for x in data['l5']]:
        h = len(tok(e['prompt'] + tag, add_special_tokens=False)['input_ids'])
        p = pali(e['prompt'])
        res[(e['fork'], e['level'])].append((h, p))
        worst.append((h, p, e['fork'], e['level'], e['pairing_key'], e['prompt']))
    worst.sort(reverse=True)
    summary = {'%s/%s' % k: {'prompts': len(v), 'max_hy_tokens': max(x[0] for x in v), 'max_paligemma_tokens': max(x[1] for x in v)}
               for k, v in sorted(res.items())}
    over = [w for w in worst if w[0] > limit or w[1] > 200]
    print(json.dumps({'hy_max_text_tokens': limit, 'by_fork_level': summary, 'over_budget': len(over),
                      'longest': [w[:5] + (w[5][:160],) for w in worst[:5]]}, indent=1, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('collect')
    c.add_argument('--out', required=True)
    c.add_argument('--top', type=int, default=150)
    n = sub.add_parser('count')
    n.add_argument('--prompts', required=True)
    n.add_argument('--hy-checkpoint', required=True)
    n.add_argument('--paligemma', default=ROOT + '/cache/big_vision/paligemma_tokenizer.model')
    a = p.parse_args()
    {'collect': collect, 'count': count}[a.cmd](a)


if __name__ == '__main__':
    main()
