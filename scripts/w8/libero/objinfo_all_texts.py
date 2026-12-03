#!/usr/bin/env python3
"""Every text the LIBERO object-information, step and plan generators can write, as a release-layout directory for the token counters
(Context-for-VLA, 2026-10-27; the experiment record, the experiment record). Python 3.8+, standard library + numpy.

The texts of the release (build_ladder_objinfo.py) are the ones that occur in the 1,642 demos. Evaluation can write others: an
object seen at another moment, another orientation, a hidden object. This lists ALL of them: for every task, every non-empty
set of task objects observed so far (task order), and at L4 for every observed object every detail it can have (each of its
orientations / states, or none when it is hidden now). Counting this table with scripts/w8/family_token_lengths.py bounds the
length of every text the runner can ever send, so a level that fits here can never be truncated, whatever is observed.
Output: <out>/prompts-OB2|OB3|OB4.json / .npy (row i = string i), episodes.json (one training 'episode' over all rows, so the
counter's frame statistics are over the distinct strings), manifest.json (marked preview). The empty set (the instruction
alone) is the existing C[0] text and is not listed.
  objinfo_all_texts.py --out logs/appearance-20261027/tokens/all-possible-texts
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
import ladder_text as ltx  # noqa: E402
import ladder_text_objinfo as LT  # noqa: E402
import ladder_text_stepplan as SP  # noqa: E402
import objinfo_tasks as OT  # noqa: E402


def all_texts(level):
    out = []
    for ins in sorted(OT.TASK_REFS):
        refs = OT.TASK_REFS[ins]
        for n in range(1, len(refs) + 1):
            for subset in itertools.combinations(refs, n):
                opts = []
                for r in subset:
                    a, kind, src = OT.REFS[r]
                    opts.append([None] + (list(LT.allowed_details(level, r))))
                for details in itertools.product(*opts):
                    es = [(LT.phrase(level, OT.REFS[r][0]), d) for r, d in zip(subset, details)]
                    out.append(LT.render_entries(ins, es))
    return list(dict.fromkeys(out))


def all_step_texts():
    """ST1: every step phrase of every task (each goal with each verb it can have, and the settle step)."""
    out = []
    for ins in sorted(ltx.TASKS):
        for phrase_, step in SP.STEPS[ins].items():
            out.append(SP.render_facts('ST1', {'instruction': ins, 'step': step, 'remaining': ()}))
    return list(dict.fromkeys(out))


def all_plan_texts():
    """RP2: every non-empty set of goals still to do (goal order kept); the empty plan is the instruction alone (C[0])."""
    out = []
    for ins in sorted(ltx.TASKS):
        n = len(ltx.TASKS[ins][3])
        for k in range(1, n + 1):
            for sub in itertools.combinations(range(n), k):
                out.append(SP.render_facts('RP2', {'instruction': ins, 'step': None, 'remaining': sub}))
    return list(dict.fromkeys(out))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    counts = {}
    n_rows = 0
    for lv in LT.LEVELS + SP.LEVELS:
        if lv in SP.LEVELS:
            strings = all_step_texts() if lv == 'ST1' else all_plan_texts()
            for s in strings:
                SP.decode(lv, s)
        else:
            strings = all_texts(LT.LEVEL[lv])
            for s in strings:
                LT.check_text(lv, s)
        (a.out / ('prompts-%s.json' % lv)).write_text(json.dumps(strings) + '\n')
        np.save(a.out / ('prompts-%s.npy' % lv), np.arange(len(strings), dtype=np.int32))
        counts[lv] = len(strings)
        n_rows = max(n_rows, len(strings))
    # every level's table is indexed by the same rows: pad the shorter ones by repeating their last string
    for lv in LT.LEVELS + SP.LEVELS:
        strings = json.loads((a.out / ('prompts-%s.json' % lv)).read_text())
        idx = np.minimum(np.arange(n_rows), len(strings) - 1).astype(np.int32)
        np.save(a.out / ('prompts-%s.npy' % lv), idx)
    (a.out / 'episodes.json').write_text(json.dumps([{
        'episode_index': 0, 'instruction': 'all possible texts', 'task_id': 0, 'suite': 'libero_all', 'role': 'train',
        'subsets': ['d100'], 'frames': n_rows, 'start': 0, 'end': n_rows, 'h5': 'none'}]))
    (a.out / 'manifest.json').write_text(json.dumps({
        'release': a.out.name, 'status': 'preview: every text the object-information / step / plan generators can write '
        '(scripts/w8/libero/objinfo_all_texts.py), not a release', 'levels': list(LT.LEVELS + SP.LEVELS), 'strings': counts,
        'text_version': LT.VERSION, 'table_sha256': LT.table_sha256()}, indent=1))
    print(json.dumps({'out': str(a.out), 'strings': counts}))


if __name__ == '__main__':
    main()
