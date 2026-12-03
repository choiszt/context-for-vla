#!/usr/bin/env python3
"""P1-5 padding tables (Context-for-VLA, 2026-10-11; project notes).

For an L5N-trained model the training text of a task is constant (ladder_text.render('L5N')). P1-5 asks whether the
large drop when the suffix is removed (L5N model given L3 text) comes from the prompt length / position or from the
template tokens. Three test texts per task, each with the SAME token count as the task's L5N text under the evaluated
model's own prompt tokenization (so the action/readout tokens sit at the trained positions):
  PAD  instruction + '.' + n x ' .'                                       (no template; one filler token repeated)
  RND  instruction + '. ' + n neutral random words + '.'                 (no template; ladder-text-v3 PR word pool)
  UNK  '<instruction>. Scene: unknown x m. Progress: unknown. Holding: unknown.'   (L5N template, 'none' -> 'unknown')
Token counts (exactly the servers' own counts, checked against the counts the servers recorded for L5N / L3 prompts):
  hy   len(tokenizer(text + '<｜hy_Assistant｜>', add_special_tokens=False))          (hyvla_policy.HyModel.text_tokens)
  oft  len(tokenizer('In: What action should the robot take to <text>?\\nOut:', add_special_tokens=True)) + 1
                                                                                     (oft_model.prompt_ids, + '▁' 29871)
Run with the family runtime's python (transformers); prints JSON {family, tables, audit, validation}.
  /tmp/context-vla-hyvla-20261004/venv/bin/python scripts/p1/make_p1_padding_tables.py --family hy \\
      --tokenizer-dir runs/hy-libero-L5N-d100-s0/checkpoints/30000 --recorded runs/hylad-ev-L5N-d100-s0-k30000-i00 ...
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import glob
import itertools
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import ladder_text  # noqa: E402

# ladder-text-v3 neutral pool (scripts/make_filler_tables.py NEUTRAL): words unrelated to LIBERO objects/actions
NEUTRAL = ('quiet', 'sonnet', 'harbor', 'meadow', 'velvet', 'canyon', 'breeze', 'comet', 'glacier', 'lantern',
           'orchid', 'thunder', 'willow', 'anchor', 'bamboo', 'cactus', 'dolphin', 'ember', 'falcon', 'gondola',
           'jasmine', 'kayak', 'lagoon', 'opal', 'pebble', 'quartz', 'raven', 'sequoia', 'tundra', 'vortex',
           'wisteria', 'zenith', 'planet', 'forest', 'island', 'season', 'story', 'poem', 'piano', 'violin',
           'tiger', 'zebra', 'rocket', 'galaxy', 'tulip', 'maple', 'saddle', 'journey', 'melody', 'horizon')
HY_TAG = '<｜hy_Assistant｜>'                                  # hyvla_model.TAG
OFT_HUMAN = 'What action should the robot take to {}?'          # oft_model.HUMAN_TEMPLATE
OFT_EMPTY_TOKEN = 29871                                         # oft_model.EMPTY_TOKEN ('▁' after "Out:")


def pad_text(instruction, n):
    return instruction + '.' + ' .' * n


def rnd_text(instruction, words):
    return instruction + '. ' + ' '.join(words) + '.'


def unk_text(instruction, m):
    return '%s. Scene: %s. Progress: unknown. Holding: unknown.' % (instruction, ' '.join(['unknown'] * m))


def make_counter(family, tokenizer_dir):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    if family == 'hy':
        return lambda text: len(tok(text + HY_TAG, add_special_tokens=False)['input_ids'])
    if family == 'oft':
        def count(text):
            if '<image>' in text:
                raise ValueError('"<image>" in prompt')
            full = ('In: %s\nOut: ' % OFT_HUMAN.format(text)).rstrip(' ')
            return len(tok(full, add_special_tokens=True).input_ids) + 1
        return count
    raise ValueError(family)


def fit(make, count, target, limit=300):
    """(n, count): the n whose text has exactly `target` tokens if one exists, else the largest n below target."""
    best = None
    for n in range(0, limit):
        c = count(make(n))
        if c == target:
            return n, c
        if c > target:
            break
        best = (n, c)
    if best is None:
        raise ValueError('no fit for target %d' % target)
    return best


def recorded_counts(shards):
    """{instruction: {max_prompt_tokens values}} from finished episodes of LIBERO ladder shards (constant-text levels)."""
    out = {}
    for d in shards:
        for f in glob.glob(os.path.join(d, 'eval-*', 'episodes.jsonl')):
            for line in open(f):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if str(r.get('status', '')).startswith('completed') and r.get('max_prompt_tokens') is not None:
                    out.setdefault(r['instruction'], set()).add(int(r['max_prompt_tokens']))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--family', choices=['hy', 'oft'], required=True)
    p.add_argument('--tokenizer-dir', type=Path, required=True)
    p.add_argument('--recorded-l5n', nargs='*', default=[], help='finished L5N own shards (validation of the counter)')
    p.add_argument('--recorded-l3', nargs='*', default=[], help='finished noctx (L3 text) shards (validation)')
    a = p.parse_args()
    count = make_counter(a.family, a.tokenizer_dir)
    validation = {}
    for level, shards in (('L5N', a.recorded_l5n), ('L3', a.recorded_l3)):
        if not shards:
            continue
        rec = recorded_counts(shards)
        bad = {i: sorted(v) for i, v in rec.items() if v != {count(ladder_text.render(level, i))}}
        validation[level] = {'instructions': len(rec), 'mismatches': bad}
    tables, audit = {}, {}
    for index, instruction in enumerate(sorted(ladder_text.TASKS)):
        target = count(ladder_text.render('L5N', instruction))
        n_pad, c_pad = fit(lambda n: pad_text(instruction, n), count, target)
        pool = list(NEUTRAL)
        random.Random('p1-padding-v1:%d' % index).shuffle(pool)
        words = list(itertools.islice(itertools.cycle(pool), 250))
        n_rnd, c_rnd = fit(lambda n: rnd_text(instruction, words[:n]), count, target)
        chosen = words[:n_rnd]
        if c_rnd < target:  # the next word is multi-token: complete with the first pool word that lands exactly
            candidates = [w for w in pool if w not in chosen] + [w for w in pool if w in chosen]   # unused words first
            for w in candidates:
                c = count(rnd_text(instruction, chosen + [w]))
                if c == target:
                    chosen, c_rnd = chosen + [w], c
                    break
            else:   # or swap the last word for one that does
                for w in candidates:
                    c = count(rnd_text(instruction, chosen[:-1] + [w]))
                    if c == target:
                        chosen, c_rnd = chosen[:-1] + [w], c
                        break
        m_unk, c_unk = fit(lambda m: unk_text(instruction, m), count, target)
        tables[instruction] = {'pad': n_pad, 'rnd': ' '.join(chosen), 'unk': m_unk}
        audit[instruction] = {'L3': count(instruction), 'L5N': target, 'PAD': c_pad, 'RND': c_rnd, 'UNK': c_unk,
                              'L5N_scene_nones': ladder_text.L5N_SCENE_NONES[instruction]}
    short = {k: {f: v['L5N'] - v[f] for f in ('PAD', 'RND', 'UNK') if v[f] != v['L5N']} for k, v in audit.items()}
    print(json.dumps({'family': a.family, 'tokenizer_dir': str(a.tokenizer_dir), 'ladder_text_version': ladder_text.VERSION,
                      'tables': tables, 'audit': audit, 'not_exact': {k: v for k, v in short.items() if v},
                      'validation': validation}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
