#!/usr/bin/env python3
"""CPU loader audit of the ladder-u1 levels on release ladder-20260926-v4 (dev host, training runtime python).

For each level: train_ladder.precheck (release/level/subset consistency, format rules, every staged episode file present
in the corpus); the same LadderDataset rows as the existing L3 level for seed 0 (identical sample stream, only the prompt
differs); the prompt of sampled rows equals the release table entry; every unique string of the level tokenizes within
OpenPI's PaligemmaTokenizer max_len 200 without truncation.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release', type=Path, required=True)
    p.add_argument('--corpus', type=Path, required=True)
    p.add_argument('--subset', default='d100')
    p.add_argument('--levels', nargs='+', default=['UPM', 'UN', 'K10', 'K5', 'K2', 'K1', 'A1', 'A2', 'A3', 'AN'])
    a = p.parse_args()
    import numpy as np
    import train_ladder
    from ladder_dataset import LadderDataset
    from openpi.models.tokenizer import PaligemmaTokenizer
    tok = PaligemmaTokenizer(max_len=200)
    report = {}
    ref = LadderDataset(a.release, a.corpus, 'L3', a.subset, 0, 64)
    ref_rows = [ref.identity(i) for i in range(64)]
    for level in a.levels:
        checked = train_ladder.precheck(a.release, level, a.subset, a.corpus, check_files=True)
        ds = LadderDataset(a.release, a.corpus, level, a.subset, 0, 64)
        rows = [ds.identity(i) for i in range(64)]
        if rows != ref_rows:
            raise ValueError('%s sample stream differs from L3' % level)
        strings = json.loads((a.release / ('prompts-%s.json' % level)).read_text())
        index = np.load(a.release / ('prompts-%s.npy' % level), mmap_mode='r')
        samples = []
        for i in (0, 31, 63):
            s = ds[i]
            if s['prompt'] != strings[int(index[rows[i]])]:
                raise ValueError('%s prompt mismatch at sample %d' % (level, i))
            if s['image'].shape != (256, 256, 3) or s['actions'].shape[0] != 10:
                raise ValueError('%s unexpected sample shapes' % level)
            samples.append(s['prompt'][:160])
        longest = 0
        for text in strings:
            tokens, mask = tok.tokenize(text)
            n = int(np.asarray(mask).sum())
            longest = max(longest, n)
            if n >= 200:
                raise ValueError('%s may be truncated (%d tokens): %r' % (level, n, text[:120]))
        report[level] = {'precheck': {k: checked[k] for k in ('train_episodes', 'train_frames', 'token_audit')},
                         'unique_strings': len(strings), 'max_tokens_openpi': longest, 'samples': samples}
        print(json.dumps({level: report[level]}, ensure_ascii=False), flush=True)
    print(json.dumps({'status': 'pass', 'levels': list(report)}), flush=True)


if __name__ == '__main__':
    main()
