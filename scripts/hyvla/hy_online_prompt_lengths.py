#!/usr/bin/env python3
"""Hy tokenizer lengths of the prompts the RoboMME runner actually sent (Context-for-VLA 2026-10-06;
project notes). Reads the per-episode records of completed eval shards (out/episodes/<task>/
epNNN.json: context.prompts_unique) of the given shard-name patterns -- e.g. the pi0.5 w2t and GR00T g16 units of the
W2-text conditions, the pi0.5 w4n units of the nocoord conditions -- and counts every unique online prompt + the Hy
assistant tag with the Hy tokenizer, as hyvla_model.tokenize does. The Hy server refuses a prompt above max_text_tokens
(128 for RoboMME), so this bounds what the hyt evaluations will meet online (the training tables are checked by
hy_text_lengths.py). Read-only.
Usage (Hy runtime): hy_online_prompt_lengths.py --glob 'w1ev-robomme-w2t-*' --glob 'w1ev-robomme-g16-d100-D*' ... --out FILE
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import json
from pathlib import Path

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
TAG = '<｜hy_Assistant｜>'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--glob', action='append', required=True, help='shard dir pattern under runs/w1-eval')
    ap.add_argument('--limit', type=int, default=128)
    ap.add_argument('--max-episodes', type=int, default=0, help='0 = all')
    ap.add_argument('--per-task', type=int, default=0,
                    help='at most this many episodes per (condition, task), spread over the shards (0 = no limit)')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / 'weights/Hy-Embodied-0.5-VLA-UMI'), trust_remote_code=False)
    prompts = collections.defaultdict(set)
    episodes = collections.Counter()
    per_task = collections.Counter()
    shards = collections.Counter()
    for pattern in a.glob:
        for shard in sorted((ROOT / 'runs/w1-eval').glob(pattern)):
            spec = shard / 'shard.json'
            try:
                cond = json.loads(spec.read_text())['probe_env']['W1E_RUNNER_CONDITION']
            except (OSError, ValueError, KeyError):
                continue
            if a.max_episodes and episodes[cond] >= a.max_episodes:
                continue
            shards[cond] += 1
            for ep in sorted((shard / 'out/episodes').glob('*/ep*.json')):
                if a.max_episodes and episodes[cond] >= a.max_episodes:
                    break
                if a.per_task and per_task[(cond, ep.parent.name)] >= a.per_task:
                    continue
                per_task[(cond, ep.parent.name)] += 1
                try:
                    ctx = json.loads(ep.read_text()).get('context') or {}
                except (OSError, ValueError):
                    continue
                episodes[cond] += 1
                prompts[cond].update(ctx.get('prompts_unique') or [])
    out = {'limit': a.limit, 'globs': a.glob, 'conditions': {}}
    for cond, ps in sorted(prompts.items()):
        ps = sorted(ps)
        enc = tok([p + TAG for p in ps], add_special_tokens=False, padding=False, truncation=False)['input_ids'] if ps else []
        lens = [len(x) for x in enc]
        verbatim = sum(tok.decode(x) == p + TAG for x, p in zip(enc, ps))
        out['conditions'][cond] = {'shards': shards[cond], 'episodes': episodes[cond], 'unique_prompts': len(ps),
                                   'max_hy_tokens': max(lens) if lens else None, 'over_limit': sum(n > a.limit for n in lens),
                                   'verbatim': verbatim, 'longest': ps[lens.index(max(lens))][:300] if lens else None}
        print(cond, json.dumps({k: v for k, v in out['conditions'][cond].items() if k != 'longest'}), flush=True)
    out['ok'] = all(c['over_limit'] == 0 and c['verbatim'] == c['unique_prompts'] for c in out['conditions'].values())
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')
    print('HY_ONLINE_PROMPT_LENGTHS %s' % ('PASS' if out['ok'] else 'FAIL'), flush=True)


if __name__ == '__main__':
    main()
