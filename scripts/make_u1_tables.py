#!/usr/bin/env python3
"""Filler tables and audits for ladder-text-v4 (CPU, dev host; read-only over the corpus and release).

Renders UPM and A1-A3 for every frame of a ladder release from the corpus annotations (context_json) and the
gripper position (state[:, :3]) of the same frame, then prints JSON with
  tables.UN_PROGRESS_NONES / tables.AN_ACTION_NONES  per-task "none" counts so that UN / AN have the token count of
      the task's longest UPM / A1-A3 prompt (whole words may undershoot by at most `slack` tokens; audited),
  audit.l5_rows          re-rendered L5 versus the release's prompts-L5 table, row by row (must be identical),
  audit.target_agreement action target versus the object the demonstration grasps next, on approach/grasp frames,
  audit.tokens           per level the token range over all frames.
Token counts follow OpenPI's PaligemmaTokenizer path for pi05 (BOS + cleaned text + separately encoded "\\n").
"""
import argparse
import collections
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ladder_text  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release', type=Path, required=True)
    p.add_argument('--corpus', type=Path, required=True)
    p.add_argument('--tokenizer', type=Path, required=True)
    p.add_argument('--slack', type=int, default=2)
    a = p.parse_args()
    started = time.monotonic()
    import sentencepiece
    tok = sentencepiece.SentencePieceProcessor(model_file=str(a.tokenizer))
    cache = {}

    def count(text):
        if text not in cache:
            cache[text] = len(tok.encode(text.strip().replace('_', ' ').replace('\n', ' '), add_bos=True)) + len(tok.encode('\n'))
        return cache[text]

    episodes = sorted(json.loads((a.release / 'episodes.json').read_text()), key=lambda e: e['start'])
    l5_strings = json.loads((a.release / 'prompts-L5.json').read_text())
    l5_index = np.load(a.release / 'prompts-L5.npy', mmap_mode='r')
    longest = collections.defaultdict(lambda: {'UPM': 0, 'A': 0})
    tokens = collections.defaultdict(list)
    mismatches, frames = 0, 0
    agree = collections.defaultdict(lambda: [0, 0])  # task -> [agree, approach/grasp frames with a later grasp]
    for n, e in enumerate(episodes):
        task = e['instruction']
        with h5py.File(a.corpus / e['h5'], 'r') as f:
            annotations = [json.loads(x) for x in f['context_json'][()]]
            state = f['state'][()]
        if len(annotations) != e['frames'] or len(state) != e['frames']:
            raise ValueError('Frame count mismatch: %s' % e['h5'])
        held_later = [None] * len(annotations)
        nxt = None
        for i in range(len(annotations) - 1, -1, -1):  # next object held at or after frame i
            if annotations[i]['held']:
                nxt = annotations[i]['held'][0]
            held_later[i] = nxt
        for i, ann in enumerate(annotations):
            row = e['start'] + i
            if ladder_text.render('L5', task, ann) != l5_strings[int(l5_index[row])]:
                mismatches += 1
            ann = dict(ann, eef_pos=[float(v) for v in state[i, :3]])
            upm = ladder_text.render('UPM', task, ann)
            longest[task]['UPM'] = max(longest[task]['UPM'], count(upm))
            tokens['UPM'].append(count(upm))
            for level in ('A1', 'A2', 'A3'):
                text = ladder_text.render(level, task, ann)
                c = count(text)
                longest[task]['A'] = max(longest[task]['A'], c)
                tokens[level].append(c)
            target = ladder_text.action_target(task, ann)
            goal_idx = ann.get('selected_goal')
            if target is not None and not ann['held'] and held_later[i] is not None:
                goal = ladder_text.TASKS[task][3][goal_idx]
                if len(goal) == 3:  # approach/grasp of a movable object
                    agree[task][1] += 1
                    agree[task][0] += int(target == held_later[i])
            frames += 1
        if n % 200 == 0:
            print(json.dumps({'phase': 'reading', 'episodes': n, 'frames': frames,
                              'elapsed_s': round(time.monotonic() - started, 1)}), file=sys.stderr, flush=True)

    def fit(make, target):
        best = None
        for k in range(1, 400):
            if count(make(k)) > target:
                break
            best = k
        if best is None or count(make(best)) < target - a.slack:
            raise ValueError('No fit within %d tokens of %d: %r' % (a.slack, target, make(best or 1)))
        return best

    un, an, audit_fill = {}, {}, {}
    for task in sorted(longest):
        un[task] = fit(lambda k: '%s\nprogress: %s\nmemory: none' % (task, ' '.join(['none'] * k)), longest[task]['UPM'])
        an[task] = fit(lambda k: '%s\naction: %s' % (task, ' '.join(['none'] * k)), longest[task]['A'])
        audit_fill[task] = {
            'UPM_max': longest[task]['UPM'],
            'UN': count('%s\nprogress: %s\nmemory: none' % (task, ' '.join(['none'] * un[task]))),
            'A_max': longest[task]['A'], 'AN': count('%s\naction: %s' % (task, ' '.join(['none'] * an[task])))}
    kdial = {lvl: max(count(ladder_text.render(lvl, t)) for t in ladder_text.TASKS) for lvl in ('K1', 'K2', 'K5', 'K10')}
    total = [sum(v[0] for v in agree.values()), sum(v[1] for v in agree.values())]
    print(json.dumps({
        'text_version': ladder_text.VERSION, 'frames': frames, 'episodes': len(episodes),
        'tables': {'UN_PROGRESS_NONES': un, 'AN_ACTION_NONES': an},
        'audit': {'l5_rows': {'frames': frames, 'mismatches': mismatches},
                  'fill': audit_fill, 'kdial_max_tokens': kdial,
                  'tokens': {k: {'min': int(min(v)), 'max': int(max(v)), 'mean': round(float(np.mean(v)), 1)} for k, v in tokens.items()},
                  'target_agreement': {'overall': [total[0], total[1], round(total[0] / max(1, total[1]), 4)],
                                       'by_task': {t: [v[0], v[1], round(v[0] / max(1, v[1]), 4)] for t, v in sorted(agree.items())}}},
        'elapsed_s': round(time.monotonic() - started, 1)}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
