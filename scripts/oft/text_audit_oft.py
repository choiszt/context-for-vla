#!/usr/bin/env python3
"""Text audit for OpenVLA-OFT (Context-for-VLA 2026-10-06): every unique prompt string of every matrix condition (and
the LIBERO probe texts L3 / L5X) through the exact model input of oft_model.prompt_ids, with the base OpenVLA tokenizer.

Per (env, condition): unique strings, training rows of the subset that carry each text (empty L0 rows included -- the
PyTorch adapter keeps them; upstream RLDS skip_unlabeled would drop them), the decoded model text equals
"In: What action should the robot take to {release text}?\\nOut:" for every string (verbatim: case, punctuation,
newlines, underscores), no "<image>" (which the upstream prompt builder would delete), and the OpenVLA token counts
(BOS + prompt + '▁'); the full sequence = 1 + 256 x cameras patches + prompt + H x D action tokens + stop.
Writes datasets/oft-stats-20261006/text-audit.json. OFT runtime python on the dev host (CPU, no weights).
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
RELEASES = {'libero': ROOT / 'datasets/ladder-20260926-v3', 'robomme': ROOT / 'datasets/w1-robomme-20260929',
            'robocasa': ROOT / 'datasets/w1-robocasa-20260929'}
CONDS = {'libero': ['L0', 'L3', 'L5', 'L5N'], 'robomme': ['I', 'I+P', 'I+M', 'I+PM', 'N'],
         'robocasa': ['I', 'I+PM', 'N']}
SUBSET = {'libero': 'd100', 'robomme': 'd100', 'robocasa': 'd100'}
PATCHES = {'libero': 512, 'robomme': 512, 'robocasa': 768}
HD = {'libero': 70, 'robomme': 80, 'robocasa': 120}


def audit(env, base):
    import oft_model as om
    U = om.import_oft(env)
    tok = om.load_tokenizer(base)
    rel = RELEASES[env]
    episodes = json.loads((rel / 'episodes.json').read_text())
    train = np.zeros(max(e['end'] for e in episodes), bool)
    for e in episodes:
        if e['role'] == 'train' and SUBSET[env] in e['subsets']:
            train[e['start']:e['end']] = True
    out = {}
    for cond in CONDS[env]:
        sp, npy = rel / ('prompts-%s.json' % cond), rel / ('prompts-%s.npy' % cond)
        if not sp.is_file():
            slug = {'I+P': 'IP', 'I+M': 'IM', 'I+PM': 'IPM'}.get(cond, cond)
            sp, npy = rel / ('prompts-%s.json' % slug), rel / ('prompts-%s.npy' % slug)
        strings = json.loads(sp.read_text())
        index = np.load(npy, mmap_mode='r')
        used = np.bincount(np.asarray(index)[train], minlength=len(strings))
        t = time.time()
        lengths, bad, image_tag = [], [], 0
        enc = tok([om.prompt_string(U, s).rstrip(' ') for s in strings], add_special_tokens=True)['input_ids']
        for s, ids in zip(strings, enc):
            ids = ids + [om.EMPTY_TOKEN]
            lengths.append(len(ids))
            if '<image>' in s:
                image_tag += 1
            if tok.decode(ids[1:-1]) != om.prompt_string(U, s).rstrip(' '):
                bad.append(s[:120])
        lengths = np.asarray(lengths)
        trained = used > 0
        out[cond] = {'unique_strings': len(strings), 'strings_in_training_rows': int(trained.sum()),
                     'training_rows': int(used.sum()), 'empty_text_training_rows': int(sum(used[i] for i, s in enumerate(strings)
                                                                                         if s == '')),
                     'verbatim_failures': len(bad), 'verbatim_failure_examples': bad[:3], 'image_tag_strings': image_tag,
                     'prompt_tokens_max': int(lengths.max()), 'prompt_tokens_max_trained': int(lengths[trained].max())
                     if trained.any() else None, 'prompt_tokens_mean_rows': float((lengths * used).sum() / max(1, used.sum())),
                     'sequence_max': int(1 + PATCHES[env] + lengths.max() - 1 + HD[env] + 1),
                     'seconds': round(time.time() - t, 1)}
        print(json.dumps({env: {cond: {k: out[cond][k] for k in ('unique_strings', 'training_rows', 'empty_text_training_rows',
                                                                  'verbatim_failures', 'prompt_tokens_max', 'sequence_max')}}}),
              flush=True)
    return out


def main():
    env = sys.argv[1]
    base = Path(sys.argv[2] if len(sys.argv) > 2 else ROOT / 'weights/openvla-7b')
    sys.path[:0] = [str(HERE)]
    res = audit(env, base)
    path = ROOT / 'datasets/oft-stats-20261006/text-audit.json'
    allres = json.loads(path.read_text()) if path.is_file() else {}
    allres[env] = {'at_unix': time.time(), 'subset': SUBSET[env], 'conditions': res,
                   'template': 'In: What action should the robot take to {text}?\\nOut: + U+2581 (29871)',
                   'tokenizer': str(base)}
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(allres, indent=1) + '\n')
    os.replace(tmp, path)
    ok = all(c['verbatim_failures'] == 0 and c['image_tag_strings'] == 0 for c in res.values())
    print('TEXT_AUDIT %s %s' % (env, 'PASS' if ok else 'FAIL'), flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
