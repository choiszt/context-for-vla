#!/usr/bin/env python3
"""Check the prompts of finished P1 LIBERO shards against their recorded state (Context-for-VLA, 2026-10-11; read-only).

For every policy_request event in runs/<shard>/eval-*/traces/*.jsonl of a P1 condition: the prompt sent must equal
ladder_text_p1.render(condition, instruction, recorded annotation) (field variants: the annotation the runner recorded
for that chunk; padding variants: the task's table text), and the server's echoed prompt must match (context_audit).
Also counts, per condition, chunks whose prompt differs from L5 / L5X of the same annotation, episodes, successes,
errors, and the token counts the server reported (tokens_before_truncation).
  python3 scripts/p1/check_p1_traces.py --shards p1lad-ev-g16-L5-d100-s0-k20000-smoke-i00[,..] [--out runs/p1-probes/tracecheck.json]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import glob
import json
import sys
from pathlib import Path

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'scripts/p1'))
import ladder_text  # noqa: E402
import ladder_text_p1 as P  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--shards', required=True)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    report = {}
    for name in [x for x in a.shards.split(',') if x]:
        sdir = ROOT / 'runs' / name
        per = collections.defaultdict(lambda: collections.Counter())
        problems = []
        for f in glob.glob(str(sdir / 'eval-*' / 'traces' / '*.jsonl')):
            last_prompt = {}
            for line in open(f):
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                ev = e.get('event')
                if ev == 'policy_request':
                    cond, prompt, ann = e.get('condition'), e.get('prompt'), e.get('annotation')
                    if cond not in P.CONDITIONS:
                        continue
                    c = per[cond]
                    c['chunks'] += 1
                    # every LIBERO instruction is period-free: the prompt starts with '<instruction>.'
                    instruction = next((t for t in ladder_text.TASKS if prompt.startswith(t + '.')), None)
                    if instruction is None:
                        problems.append('%s: prompt does not start with a task instruction: %r' % (Path(f).name, prompt[:80]))
                        continue
                    want = P.render(cond, instruction, ann if cond in P.NEEDS_ANNOTATION else None)
                    if prompt != want:
                        problems.append('%s chunk %s: prompt != render (%r vs %r)' % (Path(f).name, e.get('chunk_index'),
                                                                                     prompt[:120], want[:120]))
                    if cond in P.FIELD_CONDITIONS:
                        c['differs_from_L5'] += prompt != ladder_text.render('L5', instruction, ann)
                        c['equals_L5X'] += prompt == ladder_text.render_false_state(instruction, ann)
                    last_prompt[e.get('chunk_index')] = prompt
                elif ev == 'policy_response':
                    au = e.get('context_audit') or {}
                    p = last_prompt.get(e.get('chunk_index'))
                    if p is not None:
                        if au.get('prompt') != p:
                            problems.append('%s chunk %s: server echo differs' % (Path(f).name, e.get('chunk_index')))
                        cond = next((k for k in P.CONDITIONS if Path(f).name.split('-attempt')[0].endswith('-' + k)), None)
                        if cond and au.get('tokens_before_truncation') is not None:
                            per[cond]['tokens_max'] = max(per[cond]['tokens_max'], int(au['tokens_before_truncation']))
        eps = collections.defaultdict(lambda: collections.Counter())
        for f in glob.glob(str(sdir / 'eval-*' / 'episodes.jsonl')):
            for line in open(f):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                c = eps[r.get('condition')]
                c['rows'] += 1
                c[r.get('status', '?')] += 1
                c['success'] += bool(r.get('success')) and str(r.get('status', '')).startswith('completed')
        report[name] = {'chunks': {k: dict(v) for k, v in per.items()}, 'episodes': {k: dict(v) for k, v in eps.items()},
                        'problems': problems[:30], 'n_problems': len(problems),
                        'eval_summary': json.loads((sdir / 'eval-summary.json').read_text())
                        if (sdir / 'eval-summary.json').is_file() else None}
        print(json.dumps({name: {k: v for k, v in report[name].items() if k != 'eval_summary'}}, indent=1))
    if a.out:
        a.out.write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
