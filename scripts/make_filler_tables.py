#!/usr/bin/env python3
"""Compute the per-task filler tables of ladder-text-v3 with the pinned PaliGemma tokenizer (CPU).

Filler levels extend the native instruction with information-free text, constant per task:
  PS  L5N template with 3 "none" words in Scene (short dose)
  PL  L5N template padded with "none" to 180 tokens (long dose; cap 200)
  PR  L5N template whose Scene holds neutral random words, token count equal to L5N
  PI  the instruction repeated word by word after itself, token count equal to L5N
Token counts follow OpenPI's PaligemmaTokenizer for pi05 with discrete_state_input=False:
BOS + cleaned text, plus the separately encoded "\n". Prints the tables as JSON for ladder_text.
"""
import argparse
import itertools
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ladder_text  # noqa: E402

# Words unrelated to LIBERO objects, places, colours, foods and actions.
NEUTRAL = ('quiet', 'sonnet', 'harbor', 'meadow', 'velvet', 'canyon', 'breeze', 'comet', 'glacier', 'lantern',
           'orchid', 'thunder', 'willow', 'anchor', 'bamboo', 'cactus', 'dolphin', 'ember', 'falcon', 'gondola',
           'jasmine', 'kayak', 'lagoon', 'opal', 'pebble', 'quartz', 'raven', 'sequoia', 'tundra', 'vortex',
           'wisteria', 'zenith', 'planet', 'forest', 'island', 'season', 'story', 'poem', 'piano', 'violin',
           'tiger', 'zebra', 'rocket', 'galaxy', 'tulip', 'maple', 'saddle', 'journey', 'melody', 'horizon')
PS_NONES = 3
PL_TARGET = 180


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tokenizer', type=Path, required=True)
    a = p.parse_args()
    import sentencepiece
    tok = sentencepiece.SentencePieceProcessor(model_file=str(a.tokenizer))

    def count(text):
        return len(tok.encode(text.strip().replace('_', ' ').replace('\n', ' '), add_bos=True)) + len(tok.encode('\n'))

    def template(instruction, scene):
        return '%s. Scene: %s. Progress: none. Holding: none.' % (instruction, scene)

    def fit(make, target, limit=400, slack=2):
        """Largest n whose text does not exceed the target token count; whole words may overshoot by more
        than one token, so up to `slack` tokens short of the target is accepted (actual counts are audited)."""
        best = None
        for n in range(1, limit):
            c = count(make(n))
            if c > target:
                break
            best = n
        if best is None or count(make(best)) < target - slack:
            raise ValueError('No fit within %d tokens of %d: %r' % (slack, target, make(best or 1)))
        return best

    tables = {'PL_SCENE_NONES': {}, 'PR_SCENE_WORDS': {}, 'PI_REPEAT_WORDS': {}}
    audit = {}
    for index, instruction in enumerate(sorted(ladder_text.TASKS)):
        target = count(ladder_text.render('L5N', instruction))
        tables['PL_SCENE_NONES'][instruction] = fit(lambda n: template(instruction, ' '.join(['none'] * n)), PL_TARGET)
        pool = list(NEUTRAL)
        random.Random('ladder-text-v3:%d' % index).shuffle(pool)
        words = list(itertools.islice(itertools.cycle(pool), 200))
        n = fit(lambda n: template(instruction, ' '.join(words[:n])), target)
        tables['PR_SCENE_WORDS'][instruction] = words[:n]
        cycle = (instruction + '.').split()
        n = fit(lambda n: instruction + '. ' + ' '.join(itertools.islice(itertools.cycle(cycle), n)), target)
        tables['PI_REPEAT_WORDS'][instruction] = n
        audit[instruction] = {
            'L3': count(instruction), 'L5N': target, 'PS': count(template(instruction, ' '.join(['none'] * PS_NONES))),
            'PL': count(template(instruction, ' '.join(['none'] * tables['PL_SCENE_NONES'][instruction]))),
            'PR': count(template(instruction, ' '.join(tables['PR_SCENE_WORDS'][instruction]))),
            'PI': count(instruction + '. ' + ' '.join(itertools.islice(itertools.cycle(cycle), tables['PI_REPEAT_WORDS'][instruction])))}
    print(json.dumps({'tables': tables, 'audit': audit}, indent=1))


if __name__ == '__main__':
    main()
