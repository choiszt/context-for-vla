#!/usr/bin/env python3
"""Unit tests of scripts/s2/s2_padding.py (pure logic; any python3; a word/char counter stands in for the tokenizers).

  python3 scripts/s2/test_s2_padding.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s2_padding as sp2  # noqa: E402

IPM = ('watch the video carefully, then pick up the container hiding the green cube\nprogress: none\n'
       'memory: the blue cube was hidden under the container now at <63, 146>; the green cube was hidden under the '
       'container now at <113, 158>')
N = 'pick up the green cube\nprogress: none none none\nmemory: ' + ' '.join(['none'] * 20)
FAILED = []


def word_count(text):          # whitespace words + 2 (BOS, newline): additive at word boundaries like the tokenizers
    return len(text.replace('\n', ' ').split()) + 2


def char_count(text):          # a coarser counter: ceil(chars / 4) per word -> multi-token words
    return sum(-(-len(w) // 4) for w in text.replace('\n', ' ').split()) + 2


def t(name, ok, detail=''):
    print('%s %s %s' % ('PASS' if ok else 'FAIL', name, detail))
    if not ok:
        FAILED.append(name)


def main():
    names = sp2.setting_names()
    t('13 settings', len(names) == 13 and names[0] == 'zero-a0', names)
    t('parse', sp2.parse_setting('fact-a256') == {'setting': 'fact-a256', 'type': 'fact', 'amount': 256})
    for bad in ('fact-a100', 'pad-a32', 'none'):
        try:
            sp2.parse_setting(bad)
            t('reject ' + bad, False)
        except ValueError:
            t('reject ' + bad, True)
    t('budgets', [sp2.served_max_token_len(s) for s in ('none-a32', 'neu-a256', 'rep-a1024', 'zero-a0')] ==
      [160, 384, 1152, 1152])
    t('split_words keeps positions', sp2.split_words('at <63, 146>; the') == ['at', '<63, 146>;', 'the'])
    for counter, cname in ((word_count, 'word'), (char_count, 'char')):
        for setting in names:
            for prompt, cond in ((IPM, 'I+PM'), (N, 'N')):
                p = sp2.Padder(sp2.make_spec(setting, cond, 'pi05'), counter)
                served, info = p.apply(prompt, {'task': 'VideoUnmask', 'episode': 3})
                s = sp2.parse_setting(setting)
                ok = served.startswith(prompt) and '\n' not in served[len(prompt):] and \
                    counter(served) - counter(prompt) == info['pad_tokens'] and info['pad_tokens'] <= s['amount']
                if s['type'] in ('none', 'neu'):
                    ok = ok and info['pad_tokens'] == s['amount']
                if s['type'] == 'fact':   # whole facts + a word prefix; '; ' costs a token, so at most 1 short
                    ok = ok and s['amount'] - 1 <= info['pad_tokens'] <= s['amount']
                if s['type'] == 'rep':
                    ok = ok and info['pad_tokens'] >= s['amount'] - 10
                if s['type'] == 'zero':
                    ok = ok and served == prompt
                if s['type'] == 'fact' and info['pad_tokens']:
                    ok = ok and served[len(prompt):].startswith(' ; the ')
                if s['type'] == 'rep' and info['pad_tokens']:
                    ok = ok and served[len(prompt):].startswith(' progress: ')
                    ok = ok and all(x.count('<') == x.count('>') for x in served[len(prompt):].split(';')[:-1])
                t('%s %s %s' % (cname, setting, cond), ok, (info['pad_tokens'], served[len(prompt):len(prompt) + 60]))
    # determinism and per-episode constancy; same padding words across families up to the cut
    a = sp2.Padder(sp2.make_spec('neu-a256', 'I+PM', 'pi05'), word_count)
    b = sp2.Padder(sp2.make_spec('neu-a256', 'I+PM', 'groot'), word_count)
    pa, _ = a.apply(IPM, {'task': 'VideoUnmask', 'episode': 3})
    pb, _ = b.apply(IPM + 'x', {'task': 'VideoUnmask', 'episode': 3})
    t('neu same words for both families', pa[len(IPM):] == pb[len(IPM) + 1:])
    pc, _ = a.apply(IPM, {'task': 'VideoUnmask', 'episode': 4})
    t('neu differs across episodes', pc != pa)
    p2, _ = a.apply(IPM.replace('<63, 146>', '<64, 147>'), {'task': 'VideoUnmask', 'episode': 3})
    t('neu constant within an episode', p2.endswith(pa[len(IPM):]) and a.refits == 0)
    f = sp2.Padder(sp2.make_spec('fact-a1024', 'N', 'pi05'), word_count)
    pf, info = f.apply(N, {'task': 'PickXtimes', 'episode': 0})
    facts = pf[len(N) + 3:].split('; ')
    t('fact a1024 uses the pool before repeating', len(set(facts[:len(sp2.FACTS)])) == min(len(facts), len(sp2.FACTS)))
    # the fact padding stays the same within an episode whatever the memory text ends with
    g = sp2.Padder(sp2.make_spec('fact-a256', 'I+PM', 'pi05'), char_count)
    p1, i1 = g.apply(IPM, {'task': 'VideoUnmask', 'episode': 5})
    p2, i2 = g.apply(IPM.replace('<113, 158>', 'none'), {'task': 'VideoUnmask', 'episode': 5})
    t('fact constant within an episode', p1[len(IPM):] == p2[len(IPM.replace('<113, 158>', 'none')):] and g.refits == 0,
      (i1['pad_tokens'], i2['pad_tokens'], g.refits))
    # the server hook: infer requests padded, other commands untouched; log rows
    with tempfile.TemporaryDirectory() as d:
        os.environ['RUN_DIR'] = d
        seen = []

        class FakeAdapter:
            condition, env = 'I+PM', 'robomme'

            def infer(self, x):
                seen.append(x)
                return {'actions': None, 'context_audit': {'tokens': word_count(x.get('prompt', ''))}}
        ad = FakeAdapter()
        spec = sp2.make_spec('none-a32', 'I+PM', 'pi05')
        inst = sp2.Installed(ad, spec, sp2.Padder(spec, word_count), 'pi05')
        ad.infer({'_context_vla': {'command': 'reset', 'episode_key': 'k'}})
        out = ad.infer({'prompt': IPM, '_context_vla': {'command': 'infer', 'episode_key': 'k', 'task': 'VideoUnmask',
                                                       'episode': 0, 'chunk_index': 0}})
        ad.infer({'prompt': IPM, '_context_vla': {'command': 'infer', 'episode_key': 'k', 'task': 'VideoUnmask',
                                                 'episode': 0, 'chunk_index': 1}})
        rows = [json.loads(x) for x in Path(d, 's2-pad-served.jsonl').read_text().splitlines()]
        t('hook pads infer only', 'prompt' not in seen[0] and seen[1]['prompt'].endswith(' none') and
          out['context_audit']['s2_padding']['pad_tokens'] == 32 and
          out['context_audit']['s2_padding']['served_tokens'] == word_count(IPM) + 32 and
          out['context_audit']['s2_padding']['audit_tokens'] == word_count(IPM) + 32)
        t('hook logs one row per change with the padding once', len(rows) == 1 and rows[0]['padding'].split() ==
          ['none'] * 32, rows)
        del inst
        os.environ.pop('RUN_DIR')
    print(json.dumps({'failed': FAILED}))
    sys.exit(1 if FAILED else 0)


if __name__ == '__main__':
    main()
