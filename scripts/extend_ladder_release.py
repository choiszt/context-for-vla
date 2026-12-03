#!/usr/bin/env python3
"""Extend the ladder release v1 into v2 without touching any v1 content (CPU, dev host).

Adds the nested subsets d050 and d010 (first 50% / 10% of each task's fixed training
order, same rounding rule as v1) with their training-only normalization, and the L5N
control level (ladder-text-v2). Frames, state, actions, L0-L5 prompts, files.json and
the d100/d025 normalization are copied byte for byte; the v1 split is recomputed and
must reproduce v1's subset membership exactly. The output directory is immutable.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ladder_text  # noqa: E402
from prepare_ladder_dataset import HORIZON, MAX_TOKENS, SPLIT_SEED, VALIDATION_PER_TASK, order_key, sha_file, stats  # noqa: E402

NEW_SUBSETS = {'d050': 0.5, 'd010': 0.1}
COPY = ['state.npy', 'actions.npy', 'files.json'] + ['prompts-%s.%s' % (l, x) for l in ('L0', 'L1', 'L2', 'L3', 'L4', 'L5')
                                                      for x in ('npy', 'json')]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--tokenizer', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('Immutable release exists; choose a new version: ' + str(a.output))
    started = time.monotonic()
    import sentencepiece
    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(a.tokenizer))

    def token_count(text):
        cleaned = text.strip().replace('_', ' ').replace('\n', ' ')
        return len(tokenizer.encode(cleaned, add_bos=True)) + len(tokenizer.encode('\n'))

    manifest = json.loads((a.source / 'manifest.json').read_text())
    if manifest['split_seed'] != SPLIT_SEED or manifest['validation_per_task'] != VALIDATION_PER_TASK:
        raise ValueError('Split parameters differ from the source release')
    episodes = json.loads((a.source / 'episodes.json').read_text())
    subsets = dict(manifest['subsets'], **NEW_SUBSETS)
    by_task = {}
    for e in episodes:
        by_task.setdefault(e['instruction'], []).append(e)
    membership = {}
    for task, rows in by_task.items():
        ids = sorted((e['episode_index'] for e in rows), key=order_key)
        if sorted(e['episode_index'] for e in rows if e['role'] == 'validation') != sorted(ids[:VALIDATION_PER_TASK]):
            raise ValueError('Validation split not reproduced for ' + task)
        train = ids[VALIDATION_PER_TASK:]
        for name, frac in subsets.items():
            membership.setdefault(name, set()).update(train[:max(1, int(round(len(train) * frac)))])
    for name in manifest['subsets']:
        v1 = {e['episode_index'] for e in episodes if name in e['subsets']}
        if v1 != membership[name]:
            raise ValueError('Recomputed %s differs from the source release' % name)
    if not membership['d010'] <= membership['d025'] <= membership['d050'] <= membership['d100']:
        raise ValueError('Subsets are not nested')

    a.output.mkdir(parents=True)
    for name in COPY:
        shutil.copyfile(a.source / name, a.output / name)
    for name in manifest['subsets']:
        shutil.copytree(a.source / ('norm-' + name), a.output / ('norm-' + name))
    order = ['d100', 'd050', 'd025', 'd010']
    for e in episodes:
        e['subsets'] = [n for n in order if e['episode_index'] in membership[n] and e['role'] == 'train']
    (a.output / 'episodes.json').write_text(json.dumps(episodes) + '\n')

    state = np.load(a.output / 'state.npy')
    action = np.load(a.output / 'actions.npy')
    ends = np.empty(len(state), dtype=np.int64)
    for e in episodes:
        ends[e['start']:e['end']] = e['end']
    for name in NEW_SUBSETS:
        rows = np.concatenate([np.arange(e['start'], e['end']) for e in episodes if e['role'] == 'train' and name in e['subsets']])
        windows = action[np.minimum(rows[:, None] + np.arange(HORIZON), (ends[rows] - 1)[:, None])]
        norm = {'state': stats(state[rows]), 'actions': stats(windows.reshape(-1, action.shape[1]))}
        (a.output / ('norm-' + name)).mkdir()
        (a.output / ('norm-' + name) / 'norm_stats.json').write_text(json.dumps({'norm_stats': norm}) + '\n')

    texts = []
    for e in episodes:
        texts += [ladder_text.render('L5N', e['instruction'])] * e['frames']
    strings = list(dict.fromkeys(texts))
    lookup = {s: i for i, s in enumerate(strings)}
    np.save(a.output / 'prompts-L5N.npy', np.asarray([lookup[s] for s in texts], dtype=np.int32))
    (a.output / 'prompts-L5N.json').write_text(json.dumps(strings) + '\n')
    lengths = np.asarray([token_count(s) for s in strings])
    per_frame = lengths[np.asarray([lookup[s] for s in texts])]
    if per_frame.max() > MAX_TOKENS:
        raise ValueError('L5N exceeds the token cap')

    counts = {name: {'episodes': sum(e['role'] == 'train' and name in e['subsets'] for e in episodes),
                     'frames': sum(e['frames'] for e in episodes if e['role'] == 'train' and name in e['subsets'])}
              for name in order}
    for name in manifest['subsets']:
        if counts[name] != manifest['subset_counts'][name]:
            raise ValueError('Subset counts changed for ' + name)
    here = Path(__file__).resolve().parent
    manifest.update({
        'release': a.output.name, 'status': 'extended_requires_review', 'text_version': ladder_text.VERSION,
        'levels': list(ladder_text.LEVELS), 'subsets': subsets, 'subset_counts': counts,
        'token_audit': dict(manifest['token_audit'], L5N={'unique_strings': len(strings), 'min_tokens': int(per_frame.min()),
                                                          'max_tokens': int(per_frame.max()), 'mean_tokens': float(per_frame.mean())}),
        'control_levels': {'L5N': 'L3 + information-free L5-template suffix padded to the task\'s longest L5; constant per task'},
        'extends': {'release': manifest['release'], 'manifest_sha256': sha_file(a.source / 'manifest.json'),
                    'unchanged': COPY + ['norm-%s' % n for n in ('d100', 'd025')]},
        'code': dict(manifest['code'], **{n: sha_file(here / n) for n in ('ladder_text.py', 'extend_ladder_release.py')}),
        'elapsed_s': time.monotonic() - started})
    (a.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'release': a.output.name, 'subset_counts': counts, 'L5N_tokens': manifest['token_audit']['L5N']}), flush=True)


if __name__ == '__main__':
    main()
