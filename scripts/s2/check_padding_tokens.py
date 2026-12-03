#!/usr/bin/env python3
"""Tokenizer-level checks of the S2 padding probes on the real own-condition prompts (dev host, CPU, < 1 GB).

For one model family, every distinct prompt the own-condition final evaluations of the target runs served (RoboMME,
I+PM and N, seeds 0-2, the probe episodes) is padded with every setting by scripts/s2/s2_padding.Padder using the
family's own tokenizer, exactly as the server will:
  pi05   PaliGemma sentencepiece, w1_data.token_count (BOS + cleaned text + '\\n'), budget 120 + amount + 8
  groot  the GR00T processor's tokenizer (Eagle-Block2A-2B-v2 in the GR00T runtime, transformers of that runtime),
         GrootModel.text_tokens; plus the Eagle processor itself on chat-template text + 2 images (the collator path
         of Gr00tN1d6DataCollator): own and padded text both whole in the decoded input_ids (nothing cut), mask all
         ones, input_ids grow by the padding tokens +-1 (a text ending in '>' merges with the image placeholder's
         '<' into one token '><', so un-merging or merging at that junction moves the count by one)
Checks: exact amounts for none/neu/fact (rep: within a few tokens, below the amount), additivity (tokens of the served
text - tokens of the own text = logged pad_tokens), served <= budget (pi0.5), prompt layout (3 lines, the padding only
continues the memory line), neutral words / fact words disjoint from the RoboMME release prompt vocabulary
(test-only words checked: colours, numbers, directions, objects), padding constant within an episode for
none/neu/fact. Writes examples (2 per type and amount) for the record.
Usage (dev host, from $ROOT):
  /tmp/context-vla-hyvla-20261004/venv/bin/python scripts/s2/check_padding_tokens.py --family pi05 --out runs/s2-padding-probes/token-check-pi05.json
  /tmp/context-vla-groot-n16-20261003/venv/bin/python scripts/s2/check_padding_tokens.py --family groot --out runs/s2-padding-probes/token-check-groot.json
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
sys.path[:0] = [str(ROOT / 'scripts/s2')]
import s2_padding as sp2  # noqa: E402

PALIGEMMA = ROOT / 'cache/big_vision/paligemma_tokenizer.model'
EAGLE = Path('/tmp/context-vla-groot-n16-20261003/Isaac-GR00T/gr00t/model/modules/nvidia/Eagle-Block2A-2B-v2')
RUNS = {'pi05': ['w1-robomme-%s-s%d' % (c, s) for c in ('IPM', 'N') for s in (0, 1, 2)],
        'groot': ['g16r-robomme-%s-d100-s%d' % (c, s) for c in ('IPM', 'N') for s in (0, 1, 2)]}
STEP = {'pi05': 29999, 'groot': 20000}
RELEASE = ROOT / 'datasets/w1-robomme-20260929'
TASK_WORDS = {'red', 'green', 'blue', 'yellow', 'purple', 'white', 'gray', 'grey', 'black', 'orange', 'pink',
              'left', 'right', 'forward', 'backward', 'near', 'far', 'up', 'down', 'clockwise', 'counterclockwise',
              'side', 'end', 'first', 'second', 'third', 'same', 'cube', 'cubes', 'container', 'containers', 'bin',
              'button', 'target', 'targets', 'peg', 'box', 'stick', 'video', 'pattern', 'route', 'times', 'time',
              'once', 'twice', 'pick', 'picked', 'place', 'placed', 'put', 'press', 'pressed', 'push', 'hook',
              'lift', 'lifted', 'insert', 'inserted', 'grasp', 'grasping', 'stop', 'move', 'moves', 'swap',
              'highlighted', 'hidden', 'repeat', 'repeating', 'pair', 'both', 'each', 'all', 'only', 'one', 'two',
              'three', 'four', 'five'}


FUNCTION_WORDS = {'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'has', 'have', 'in', 'is', 'it', 'its',
                  'of', 'on', 'or', 'than', 'that', 'the', 'their', 'them', 'there', 'they', 'this', 'to', 'when', 'with',
                  'no', 'not', 'does', 'do', 'every', 'whole', 'its'}
SCENE_NOUNS = {'robot', 'gripper', 'table'}   # named by the instructions themselves; no decision variable


def counter(family):
    if family == 'pi05':
        import sentencepiece
        proc = sentencepiece.SentencePieceProcessor(model_proto=PALIGEMMA.read_bytes())

        def count(text):   # w1_data.token_count
            cleaned = text.strip().replace('_', ' ').replace('\n', ' ')
            return len(proc.encode(cleaned, add_bos=True)) + len(proc.encode('\n'))
        return count, None
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(EAGLE))
    return (lambda text: len(tok(text, add_special_tokens=False)['input_ids'])), tok


def own_prompts(run, step):
    """{(task, episode): [distinct prompts in chunk order]} of the run's own final unit, probe episodes 0-9."""
    unit = json.loads((ROOT / ('runs/w1-eval/units/%s_k%d_robomme_own.json' % (run, step))).read_text())
    out = {}
    for sh in unit['shards']:
        for task in sh['tasks']:
            for ep in sh['episodes']:
                if ep > 9:
                    continue
                p = ROOT / 'runs/w1-eval' / sh['name'] / 'out/episodes' / task / ('ep%03d.json' % ep)
                if not p.is_file():
                    continue
                rec = json.loads(p.read_text())
                ctx = rec.get('context') or {}
                if ctx.get('prompts_unique'):
                    out[(task, ep)] = list(ctx['prompts_unique'])
    return out


def release_vocab():
    words = collections.Counter()
    for cond in ('I+PM', 'N', 'I+P', 'I+M'):
        f = RELEASE / ('prompts-%s.json' % cond)
        if not f.is_file():
            f = RELEASE / ('prompts-%s.json' % cond.replace('+', ''))
        if f.is_file():
            for s in json.loads(f.read_text()):
                words.update(re.findall(r'[a-z]+', s.lower()))
    return words


def groot_processor_check(tok, served_pairs):
    """Eagle processor on chat-template text + 2 images (Gr00tN1d6DataCollator path): ids grow by the padding."""
    import numpy as np
    from PIL import Image
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(str(EAGLE), trust_remote_code=True)
    proc.tokenizer.padding_side = 'left'
    img = [Image.fromarray(np.random.default_rng(i).integers(0, 256, (224, 224, 3), dtype=np.uint8)) for i in range(2)]
    rows = []
    for own, served, pad_tokens, _setting in served_pairs:
        lens = []
        for text in (own, served):
            conv = [{'role': 'user', 'content': [{'type': 'text', 'text': text}] + [{'type': 'image', 'image': x} for x in img]}]
            chat = proc.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
            images, _ = proc.process_vision_info([conv])
            enc = proc(text=[chat], images=images, return_tensors='pt', padding=True)
            ids = enc['input_ids'][0].tolist()
            mask = enc['attention_mask'][0].tolist()
            decoded = proc.tokenizer.decode(ids)
            lens.append((len(ids), sum(mask), text in decoded))
        growth = lens[1][0] - lens[0][0]
        rows.append({'setting': _setting, 'own_ids': lens[0][0], 'served_ids': lens[1][0], 'pad_tokens': pad_tokens,
                     'growth': growth,
                     'grows_exactly': growth == pad_tokens, 'grows_pm1': abs(growth - pad_tokens) <= 1,
                     'own_ends_with_gt': own.endswith('>'), 'mask_all_ones': lens[1][1] == lens[1][0],
                     'own_text_whole': lens[0][2], 'served_text_whole': lens[1][2]})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--family', required=True, choices=sp2.FAMILIES)
    ap.add_argument('--out', required=True)
    ap.add_argument('--settings', default=','.join(sp2.setting_names()))
    ap.add_argument('--max-prompts-per-run', type=int, default=0, help='0 = all')
    a = ap.parse_args()
    t0 = time.time()
    count, tok = counter(a.family)
    vocab = release_vocab()
    report = {'family': a.family, 'version': sp2.VERSION, 'module_sha256': sp2.module_sha256(), 'checks': {},
              'settings': {}, 'examples': {}}
    neutral_hits = sorted(w for w in sp2.NEUTRAL if w in vocab or w in TASK_WORDS)
    fact_words = {w for f in sp2.FACTS for w in re.findall(r'[a-z]+', f)}
    fact_task_hits = sorted(fact_words & TASK_WORDS)
    content_in_release = sorted((fact_words & set(vocab)) - FUNCTION_WORDS - SCENE_NOUNS)
    report['checks']['neutral_words_not_in_release_prompts'] = {'ok': not neutral_hits, 'hits': neutral_hits}
    report['checks']['fact_words_avoid_task_words'] = {'ok': not fact_task_hits and not content_in_release,
                                                       'task_word_hits': fact_task_hits,
                                                       'content_words_in_release': content_in_release,
                                                       'fact_words_in_release': sorted(fact_words & set(vocab))}
    report['checks']['fact_pool'] = {'facts': len(sp2.FACTS),
                                     'tokens_one_pass': count('; '.join(sp2.FACTS)) - count('')}
    prompts = {}
    for run in RUNS[a.family]:
        cond = 'N' if '-N-' in run else 'I+PM'
        got = own_prompts(run, STEP[a.family])
        items = [(t, e, p) for (t, e), ps in sorted(got.items()) for p in ps]
        if a.max_prompts_per_run:
            items = items[:a.max_prompts_per_run]
        prompts[run] = (cond, items)
        report['checks'].setdefault('own_prompts', {})[run] = {'episodes': len(got), 'distinct_prompts': len(items),
                                                              'max_tokens': max((count(p) for _, _, p in items), default=None)}
    served_pairs = []
    for setting in a.settings.split(','):
        s = sp2.parse_setting(setting)
        stats = collections.Counter()
        dev = []
        per_episode_pads = collections.defaultdict(set)
        max_served = 0
        refits = 0
        t_set = time.time()
        for run, (cond, items) in prompts.items():
            padder = sp2.Padder(sp2.make_spec(setting, cond, a.family), count)
            refits -= padder.refits
            for task, ep, prompt in items:
                served, info = padder.apply(prompt, {'task': task, 'episode': ep})
                stats['prompts'] += 1
                lines = served.split('\n')
                if len(lines) != len(prompt.split('\n')) or lines[:-1] != prompt.split('\n')[:-1] or \
                        not served.startswith(prompt):
                    stats['layout_changed'] += 1
                n_served = count(served)
                max_served = max(max_served, n_served)
                if n_served - count(prompt) != info['pad_tokens']:
                    stats['not_additive'] += 1
                if s['type'] != 'zero':
                    dev.append(info['pad_tokens'] - s['amount'])
                    if info['pad_tokens'] != s['amount']:
                        stats['not_exact'] += 1
                    if info['pad_tokens'] > s['amount']:
                        stats['over_amount'] += 1
                per_episode_pads[(run, task, ep)].add(info['pad_sha16'])
                key = '%s|%s' % (setting, cond)
                ex = report['examples'].setdefault(key, [])
                if len(ex) < 2 and ((task, ep) not in [(x['task'], x['episode']) for x in ex]) and \
                        task in ('VideoUnmask', 'PickXtimes', 'VideoPlaceOrder', 'PatternLock'):
                    ex.append({'run': run, 'task': task, 'episode': ep, 'own': prompt, 'served': served,
                               'pad_tokens': info['pad_tokens'], 'own_tokens': info['own_tokens']})
                if a.family == 'groot' and s['type'] in ('none', 'fact', 'rep') and ep == 0 and \
                        sum(1 for x in served_pairs if x[3] == setting) < 3 and len(served_pairs) < 36:
                    served_pairs.append((prompt, served, info['pad_tokens'], setting))
            refits += padder.refits
        const = sum(1 for v in per_episode_pads.values() if len(v) == 1)
        row = {'prompts': stats['prompts'], 'layout_changed': stats['layout_changed'],
               'not_additive': stats['not_additive'], 'not_exact': stats['not_exact'],
               'over_amount': stats['over_amount'], 'max_served_tokens': max_served,
               'pad_minus_amount_min_max': [min(dev), max(dev)] if dev else None,
               'episodes_constant_padding': '%d/%d' % (const, len(per_episode_pads)), 'static_refits': refits,
               'seconds': round(time.time() - t_set, 1)}
        if a.family == 'pi05':
            row['budget'] = sp2.served_max_token_len(setting)
            row['within_budget'] = max_served <= row['budget']
        report['settings'][setting] = row
        print(setting, json.dumps(row), flush=True)
    if a.family == 'groot':
        report['checks']['eagle_processor'] = groot_processor_check(tok, served_pairs)
    bad = []
    for setting, row in report['settings'].items():
        typ = sp2.parse_setting(setting)['type']
        if row['layout_changed'] or row['not_additive'] or row['over_amount'] or not row.get('within_budget', True):
            bad.append(setting)
        if typ in ('none', 'neu') and row['not_exact']:
            bad.append(setting + ' (not exact)')
        if typ == 'fact' and row['pad_minus_amount_min_max'] and row['pad_minus_amount_min_max'][0] < -1:
            bad.append(setting + ' (more than 1 token short)')
        if typ == 'rep' and row['pad_minus_amount_min_max'] and row['pad_minus_amount_min_max'][0] < -10:
            bad.append(setting + ' (more than 10 tokens short)')   # a '<row, col>' position is never split
        if typ in ('none', 'neu', 'fact', 'zero') and row['episodes_constant_padding'].split('/')[0] != \
                row['episodes_constant_padding'].split('/')[1]:
            bad.append(setting + ' (padding varies within an episode)')
    for k in ('neutral_words_not_in_release_prompts', 'fact_words_avoid_task_words'):
        if not report['checks'][k]['ok']:
            bad.append(k)
    if a.family == 'groot' and not all(r['grows_pm1'] and r['mask_all_ones'] and r['own_text_whole'] and
                                       r['served_text_whole'] for r in report['checks']['eagle_processor']):
        bad.append('eagle_processor')
    report['problems'] = bad
    report['seconds'] = round(time.time() - t0, 1)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({'problems': bad, 'seconds': report['seconds'], 'out': str(out)}))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
