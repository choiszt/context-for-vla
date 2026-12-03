#!/usr/bin/env python3
"""Every kind of text the LIBERO past-observation generator PAST = C[0,6]_F[P2] can write, as a release-layout directory for the
token counters (Context-for-VLA, 2026-11-16; project notes; the pattern of objinfo_all_texts.py).
Python 3.8+, standard library + numpy.

The release texts are the ones of the 1,642 demos. Evaluation can write others: another set of changed objects, another state,
other pixels. This lists, for every task, every non-empty set of its tracked task objects (task order) with every value an
entry can have -- every state word of a device, and for the movable objects of the text one of five position variants used for
all of them: '<255, 255>', '<188, 239>', '<100, 100>', '<7, 7>' (three-, three-, three- and one-digit coordinates) and 'outside
the front view' -- plus the empty "Past: none." text of every task. Counting this table with scripts/w8/family_token_lengths.py
(and the NEO counter) bounds the length of the texts the runner can send: a digit-splitting tokenizer (PaliGemma, Llama, Qwen)
spends the most on three-digit coordinates; for a BPE tokenizer a coordinate costs at most its characters.
Output: <out>/prompts-PAST.json / .npy (row i = string i), episodes.json (one training 'episode' over all rows), manifest.json
(marked preview).
  past_all_texts.py --out logs/past-20261116/tokens/all-possible-texts
"""
import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))
import ladder_text_past as LP  # noqa: E402
import objinfo_tasks as OT  # noqa: E402

POSITIONS = ('at <255, 255>', 'at <188, 239>', 'at <100, 100>', 'at <7, 7>', LP.OUTSIDE)


def all_texts():
    out = []
    for ins in sorted(OT.TASK_REFS):
        refs = LP.tracked(ins)
        out.append(LP.render_phrases(ins, []))
        for n in range(1, len(refs) + 1):
            for subset in itertools.combinations(refs, n):
                for pos in POSITIONS:
                    opts = [[pos] if OT.REFS[r][1] == 'object' else list(OT.STATE_VALUES[OT.REFS[r][2][1]]) for r in subset]
                    for vals in itertools.product(*opts):
                        out.append(LP.render_phrases(ins, list(zip(subset, vals))))
    return list(dict.fromkeys(out))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    strings = all_texts()
    for s in strings:
        LP.decode('PAST', s)                      # every listed text is one the decoder accepts (canonical)
    (a.out / 'prompts-PAST.json').write_text(json.dumps(strings) + '\n')
    np.save(a.out / 'prompts-PAST.npy', np.arange(len(strings), dtype=np.int32))
    (a.out / 'episodes.json').write_text(json.dumps([{
        'episode_index': 0, 'instruction': 'all possible texts', 'task_id': 0, 'suite': 'libero_all', 'role': 'train',
        'subsets': ['d100'], 'frames': len(strings), 'start': 0, 'end': len(strings), 'h5': 'none'}]))
    (a.out / 'manifest.json').write_text(json.dumps({
        'release': a.out.name, 'status': 'preview: every kind of text the past-observation generator can write '
        '(scripts/w8/libero/past_all_texts.py), not a release', 'levels': ['PAST'], 'strings': len(strings),
        'positions': list(POSITIONS), 'text_version': LP.VERSION}, indent=1))
    print(json.dumps({'out': str(a.out), 'strings': len(strings)}))


if __name__ == '__main__':
    main()
