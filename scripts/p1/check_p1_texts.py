#!/usr/bin/env python3
"""Offline check of the P1 LIBERO test texts on real annotations (Context-for-VLA, 2026-10-11; CPU, no model).

Reads the current-state annotations (context_json) of corpus episodes (datasets/libero_context_regenerated/20260920-v1,
the producer the runner calls online) and, per frame, renders L5, L5X and the three single-field variants with
scripts/p1/ladder_text_p1.py (whose render() itself raises unless the variant equals L5 outside its field and L5X inside
it). Reports per variant: frames, frames whose text differs from L5, PaliGemma token delta to L5 (pi0.5 count), and a
few examples per variant; for the padding conditions the PaliGemma count against the 200-token server budget.
Needs h5py + sentencepiece (the pi0.5 policy runtime):
  /tmp/context-vla-runtime-20260918/policy/bin/python scripts/p1/check_p1_texts.py --per-task 4 --out runs/p1-probes/textcheck.json
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'scripts/p1'))
import ladder_text  # noqa: E402
import ladder_text_p1 as P  # noqa: E402

CORPUS = ROOT / 'datasets/libero_context_regenerated/20260920-v1'
TOKENIZER = ROOT / 'cache/big_vision/paligemma_tokenizer.model'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--per-task', type=int, default=4, help='corpus episodes per task (first by index)')
    ap.add_argument('--examples', type=int, default=3)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    import h5py
    import sentencepiece
    sp = sentencepiece.SentencePieceProcessor(model_file=str(TOKENIZER))

    def pali(text):   # OpenPI PaligemmaTokenizer (pi05, no discrete state): BOS + cleaned text, + encoded "\n"
        return len(sp.encode(text.strip().replace('_', ' ').replace('\n', ' '), add_bos=True)) + len(sp.encode('\n'))

    picked = collections.defaultdict(list)
    for meta in sorted(CORPUS.glob('episodes/episode_*.json')):
        row = json.loads(meta.read_text())
        task = row.get('instruction')
        if task in ladder_text.TASKS and len(picked[task]) < a.per_task and (meta.with_suffix('.h5')).is_file():
            picked[task].append(meta.with_suffix('.h5'))
        if len(picked) == len(ladder_text.TASKS) and all(len(v) >= a.per_task for v in picked.values()):
            break
    stats = {c: {'frames': 0, 'differs_from_L5': 0, 'equals_L5X': 0, 'pali_delta_min': None, 'pali_delta_max': None,
                 'examples': []} for c in P.FIELD_CONDITIONS + ('L5X',)}
    per_task = collections.defaultdict(lambda: collections.Counter())
    seen_examples = collections.defaultdict(set)
    for task, paths in sorted(picked.items()):
        for path in paths:
            with h5py.File(path, 'r') as f:
                annotations = [json.loads(x) for x in f['context_json'][()]]
            for k, ann in enumerate(annotations):
                l5 = ladder_text.render('L5', task, ann)
                l5x = ladder_text.render_false_state(task, ann)
                for c in P.FIELD_CONDITIONS + ('L5X',):
                    text = l5x if c == 'L5X' else P.render(c, task, ann)
                    s = stats[c]
                    s['frames'] += 1
                    diff = text != l5
                    s['differs_from_L5'] += diff
                    s['equals_L5X'] += text == l5x
                    per_task[task][c + '_differs'] += diff
                    per_task[task]['frames_' + c] += 1
                    d = pali(text) - pali(l5)
                    s['pali_delta_min'] = d if s['pali_delta_min'] is None else min(s['pali_delta_min'], d)
                    s['pali_delta_max'] = d if s['pali_delta_max'] is None else max(s['pali_delta_max'], d)
                    key = (task, text)
                    if diff and len(s['examples']) < a.examples and task not in seen_examples[c] and k % 37 == 5:
                        seen_examples[c].add(task)
                        s['examples'].append({'task': task, 'episode': path.name, 'frame': k, 'L5': l5, c: text})
    for s in stats.values():
        s['differs_fraction'] = round(s['differs_from_L5'] / s['frames'], 4) if s['frames'] else None
    padding = {}
    for c in P.PADDING_CONDITIONS:
        counts = {t: pali(P.render(c, t)) for t in ladder_text.TASKS}
        padding[c] = {'pali_max': max(counts.values()), 'pali_min': min(counts.values()),
                      'over_200': [t for t, n in counts.items() if n > 200],
                      'examples': [P.render(c, t) for t in ('turn on the stove', 'put both moka pots on the stove',
                                                            'pick up the black bowl on the stove and place it on the plate')]}
    never = {c: sorted(t for t, cnt in per_task.items() if cnt['frames_' + c] and not cnt[c + '_differs'])
             for c in P.FIELD_CONDITIONS}
    out = {'version': P.VERSION, 'episodes': sum(len(v) for v in picked.values()), 'tasks': len(picked),
           'field_variants': stats, 'tasks_where_variant_never_differs': never, 'padding': padding,
           'per_task_differs': {t: dict(v) for t, v in sorted(per_task.items())}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps({c: {k: v for k, v in s.items() if k != 'examples'} for c, s in stats.items()}, indent=1))
    print(json.dumps({'never_differs': never, 'padding_pali': {c: (v['pali_min'], v['pali_max'], len(v['over_200']))
                                                               for c, v in padding.items()}}, indent=1))


if __name__ == '__main__':
    main()
