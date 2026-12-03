#!/usr/bin/env python3
"""Every text the LIBERO intrinsic-property generator C[0,9] (PROP, ladder_text_prop.py) can write, as a release-layout directory
for the token counters (Context-for-VLA, 2026-11-16; project notes; the pattern of
objinfo_all_texts.py). Python 3.8+, standard library + numpy.

The texts of the release (build_ladder_prop.py) are the ones that occur in the 1,642 demos. Evaluation can write others: a task
object observed later than in the demos, so for a while the field lists fewer objects. This lists ALL of them: for every task,
every non-empty set of its task objects (task order). Counting this table with scripts/w8/family_token_lengths.py bounds the
length of every text the runner can ever send, so a family whose cap holds this table can never truncate a PROP text. The
empty set (the instruction alone) is the existing C[0] text and is not listed.
Output: <out>/prompts-PROP.json / .npy (row i = string i), episodes.json (one training 'episode' over all rows), manifest.json
(marked preview).
  prop_all_texts.py --out logs/tb2-prop-20261116/tokens/all-possible-texts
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
import ladder_text_prop as LP  # noqa: E402
import objinfo_tasks as OT  # noqa: E402


def all_texts():
    out = []
    for ins in sorted(OT.TASK_REFS):
        refs = OT.TASK_REFS[ins]
        for n in range(1, len(refs) + 1):
            for subset in itertools.combinations(refs, n):
                out.append(LP.render('PROP', ins, list(subset)))
    return list(dict.fromkeys(out))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    strings = all_texts()
    for s in strings:
        LP.check_text('PROP', s)
    (a.out / 'prompts-PROP.json').write_text(json.dumps(strings) + '\n')
    np.save(a.out / 'prompts-PROP.npy', np.arange(len(strings), dtype=np.int32))
    (a.out / 'episodes.json').write_text(json.dumps([{
        'episode_index': 0, 'instruction': 'all possible texts', 'task_id': 0, 'suite': 'libero_all', 'role': 'train',
        'subsets': ['d100'], 'frames': len(strings), 'start': 0, 'end': len(strings), 'h5': 'none'}]))
    (a.out / 'manifest.json').write_text(json.dumps({
        'release': a.out.name, 'status': 'preview: every text the intrinsic-property generator can write '
        '(scripts/w8/libero/prop_all_texts.py), not a release', 'levels': ['PROP'], 'strings': {'PROP': len(strings)},
        'text_version': LP.VERSION, 'table_sha256': LP.table_sha256()}, indent=1))
    print(json.dumps({'out': str(a.out), 'strings': {'PROP': len(strings)}}))


if __name__ == '__main__':
    main()
