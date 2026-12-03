#!/usr/bin/env python3
"""Will the GR00T / Hy servers accept every prompt the probe runners can send? (Context-for-VLA, 2026-10-06; dev host)

Both family servers audit a W1 prompt exactly like the pi0.5 server (w1_policy.expected_fields + w1_data.split_prompt:
the condition's field lines in order, no extra line, non-empty instruction) and refuse a prompt above the protocol's
PaliGemma budget (RoboMME 120, RoboCasa 152) when they can count it. Hy additionally refuses a prompt whose Hy tokens
(prompt + assistant tag, as hyvla_model.tokenize) exceed max_text_tokens (RoboMME 128, RoboCasa 192). The probe runners
render every changed chunk with the condition's own template and veto (serve the truth) above the PaliGemma budget,
so the open question is the Hy-only limit. This check bounds it:
  A  template: probe-shaped prompts of every task (served fields from the release, N under miss = the I+PM template
     with both values 'none') pass the family servers' own audit_template code (GrootAdapter / HyAdapter methods,
     called unbound on a minimal object -- the code paths the servers run)
  B  per task, the largest Hy token count a probe prompt can reach: the instruction plus the longest progress line
     and the longest memory line of the release's I+PM table for that task (lines combined independently, i.e. an
     upper bound over stale / prev / shuf / prem / wref / cf, whose values all come from the same generator), and
     the largest (Hy - PaliGemma) difference over all release prompts: a prompt the runner lets through (PaliGemma
     <= budget) stays within the Hy limit when budget + that difference <= max_text_tokens
  C  served prompts of the completed pi0.5 probe episodes (adapter-generated prem / wref / cf text included), read
     from a sample of w4pev-* shards: Hy and PaliGemma counts
Usage (dev host, Hy runtime; tokenizer only, < 2 GB):
  /tmp/context-vla-hyvla-20261004/venv/bin/python scripts/w1/probes/check_xmodel_prompt_budget.py --out FILE
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import glob
import json
import random
import sys
import types
from pathlib import Path

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
TAG = '<｜hy_Assistant｜>'
HY_TOKENIZER = ROOT / 'weights/Hy-Embodied-0.5-VLA-UMI'
LIMITS = {'robomme': {'pali': 120, 'hy': 128}, 'robocasa': {'pali': 152, 'hy': 192}}
RELEASES = {'robomme': ROOT / 'datasets/w1-robomme-20260929', 'robocasa': ROOT / 'datasets/w1-robocasa-20260929'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--bundle-groot', default='w1-eval-bundle-g16-v2-probes')
    ap.add_argument('--bundle-hy', default='w1-eval-bundle-hy-v1-probes')
    ap.add_argument('--served-sample', type=int, default=60, help='w4pev shards per env sampled for part C')
    a = ap.parse_args()
    code = ROOT / 'runs' / a.bundle_hy / 'code'
    sys.path[:0] = [str(code)]   # sentencepiece / transformers from the Hy runtime itself
    import numpy as np
    import sentencepiece as spm
    from transformers import AutoTokenizer
    import w1_data as wd
    import w1_policy as wp
    import hyvla_policy as hp
    gcode = ROOT / 'runs' / a.bundle_groot / 'code'
    gsrc = (gcode / 'groot_policy.py').read_text()
    hy = AutoTokenizer.from_pretrained(str(HY_TOKENIZER))
    sp = spm.SentencePieceProcessor(model_file=str(ROOT / 'cache/big_vision/paligemma_tokenizer.model'))

    def hy_n(text):
        return len(hy(text + TAG, add_special_tokens=False)['input_ids'])

    def pali_n(text):
        return wd.token_count(sp, text)
    out = {'tokenizer': str(HY_TOKENIZER), 'limits': LIMITS, 'A': {}, 'B': {}, 'C': {}}
    problems = []

    # ---- A: the servers' audit_template on probe-shaped prompts
    def audit(cls_audit, env, cond, prompt):
        obj = types.SimpleNamespace(wp=wp, env=env, condition=wd.canonical_condition(cond))
        return cls_audit(obj, prompt)
    g_ns = {}
    # GrootAdapter.audit_template, compiled from the bundle's groot_policy.py source without importing torch/gr00t
    start = gsrc.index('    def audit_template(self, prompt):')
    end = gsrc.index('    def budget_audit(self, prompt):')
    exec('def audit_template(self, prompt):\n' + '\n'.join(l[4:] for l in gsrc[start:end].splitlines()[1:]), g_ns)
    audits = {'groot': g_ns['audit_template'], 'hy': hp.HyAdapter.audit_template}
    for env in ('robomme', 'robocasa'):
        rel = RELEASES[env]
        strings = json.loads((rel / 'prompts-I+PM.json').read_text())
        rng = random.Random(7)
        sample = rng.sample(strings, min(400, len(strings)))
        counts = collections.Counter()
        for s in sample:
            parsed = wd.split_prompt(s)
            instr, p, m = parsed['instruction'], parsed['progress'], parsed['memory']
            variants = {'I+PM': '%s\nprogress: %s\nmemory: %s' % (instr, p, m),
                        'I+P': '%s\nprogress: %s' % (instr, p), 'I+M': '%s\nmemory: %s' % (instr, m),
                        'N': '%s\nprogress: none\nmemory: none' % instr}   # N under miss: the I+PM template, none/none
            for cond, prompt in variants.items():
                for fam, fn in audits.items():
                    bad = audit(fn, env, cond, prompt)
                    counts['%s/%s/%s' % (fam, cond, 'ok' if not bad else 'refused')] += 1
                    if bad and len(problems) < 10:
                        problems.append({'part': 'A', 'family': fam, 'env': env, 'cond': cond, 'prompt': prompt[:200],
                                         'problems': bad})
            # a wrong template must be refused (the audit is not vacuous)
            for fam, fn in audits.items():
                if not audit(fn, env, 'I+P', variants['I+PM']):
                    problems.append({'part': 'A', 'family': fam, 'env': env, 'why': 'I+PM prompt accepted for I+P'})
        out['A'][env] = dict(sorted(counts.items()))

    # ---- B: per-task upper bound of a probe prompt, and the (Hy - PaliGemma) difference
    for env in ('robomme', 'robocasa'):
        rel = RELEASES[env]
        episodes = json.loads((rel / 'episodes.json').read_text())
        index = np.load(rel / 'prompts-I+PM.npy')
        strings = json.loads((rel / 'prompts-I+PM.json').read_text())
        task_of = np.empty(len(index), dtype=object)
        for e in episodes:
            task_of[e['start']:e['end']] = e['task']
        per_task_strings = collections.defaultdict(set)
        for i, t in zip(index, task_of):
            per_task_strings[t].add(int(i))
        diff_max, worst = -99, None
        rows = {}
        for task, idxs in sorted(per_task_strings.items()):
            instr, prog, mem = {}, {}, {}
            for i in idxs:
                s = strings[i]
                parsed = wd.split_prompt(s)
                instr[parsed['instruction']] = None
                prog[parsed['progress']] = None
                mem[parsed['memory']] = None
                h, pl = hy_n(s), pali_n(s)
                if h - pl > diff_max:
                    diff_max, worst = h - pl, {'task': task, 'hy': h, 'pali': pl, 'prompt': s[:300]}
            # longest lines, measured as single-line additions to the instruction
            base = max(instr, key=lambda x: hy_n(x))
            longest_p = max(prog, key=lambda x: hy_n(base + '\nprogress: ' + x))
            longest_m = max(mem, key=lambda x: hy_n(base + '\nmemory: ' + x))
            bound_text = '%s\nprogress: %s\nmemory: %s' % (base, longest_p, longest_m)
            rows[task] = {'strings': len(idxs), 'bound_hy': hy_n(bound_text), 'bound_pali': pali_n(bound_text),
                          'release_max_hy': max(hy_n(strings[i]) for i in idxs),
                          'release_max_pali': max(pali_n(strings[i]) for i in idxs)}
        out['B'][env] = {'per_task': rows, 'max_hy_minus_pali': diff_max, 'worst_difference': worst,
                         'bound_hy_max': max(r['bound_hy'] for r in rows.values()),
                         'hy_limit': LIMITS[env]['hy'], 'pali_budget': LIMITS[env]['pali'],
                         'veto_implies_hy_ok': LIMITS[env]['pali'] + diff_max <= LIMITS[env]['hy']}
        if not out['B'][env]['veto_implies_hy_ok'] and out['B'][env]['bound_hy_max'] > LIMITS[env]['hy']:
            problems.append({'part': 'B', 'env': env, 'why': 'a probe prompt may pass the runner veto and exceed '
                             'the Hy limit', 'detail': {k: out['B'][env][k] for k in ('max_hy_minus_pali',
                                                                                     'bound_hy_max')}})

    # ---- C: served prompts of completed pi0.5 probe episodes (adapter text included)
    for env, short in (('robomme', 'mme'), ('robocasa', 'rc')):
        shards = sorted(glob.glob(str(ROOT / 'runs/w1-eval' / ('w4pev-*-%s-*' % short))))
        shards = [s for s in shards if any(k in s for k in ('-prem-', '-wref-', '-cf-', '-shuf-', '-prev-', '-stale-'))]
        rng = random.Random(11)
        pick = rng.sample(shards, min(a.served_sample, len(shards)))
        seen, maxima = set(), collections.defaultdict(lambda: [0, 0, ''])
        files = 0
        for sdir in pick:
            for p in glob.glob(sdir + '/out/episodes/*/ep*.json'):
                try:
                    rec = json.loads(Path(p).read_text())
                except (OSError, ValueError):
                    continue
                files += 1
                served = rec['context']['prompts_unique'] if env == 'robomme' else rec['prompts']['strings']
                setting = (rec.get('probe') or {}).get('setting', '?').split('-')[0]
                for s in served:
                    if s in seen:
                        continue
                    seen.add(s)
                    h, pl = hy_n(s), pali_n(s)
                    m = maxima[setting]
                    if h > m[0]:
                        m[0], m[2] = h, s[:300]
                    m[1] = max(m[1], pl)
        out['C'][env] = {'shards_sampled': len(pick), 'episodes': files, 'unique_prompts': len(seen),
                         'max_by_setting': {k: {'hy': v[0], 'pali': v[1], 'longest': v[2]} for k, v in sorted(maxima.items())}}
        top = max([v[0] for v in maxima.values()] or [0])
        if top > LIMITS[env]['hy']:
            problems.append({'part': 'C', 'env': env, 'why': 'served pi0.5 probe prompt above the Hy limit', 'hy': top})
    out['problems'] = problems
    a.out.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({'A': out['A'], 'B': {e: {k: v[k] for k in ('max_hy_minus_pali', 'bound_hy_max', 'hy_limit',
                                                                  'veto_implies_hy_ok')} for e, v in out['B'].items()},
                      'C': {e: {k: v[k] for k in ('episodes', 'unique_prompts')} | {
                          'max_hy': max([x['hy'] for x in v['max_by_setting'].values()] or [0])}
                            for e, v in out['C'].items()},
                      'problems': len(problems)}, indent=1))
    sys.exit(1 if problems else 0)


if __name__ == '__main__':
    main()
