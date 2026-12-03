#!/usr/bin/env python3
"""Index of the October LIBERO-Plus / PRO episodes, the reference of the serving-split checks (Context-for-VLA,
2026-11-13; read-only on runs/, writes one JSON).

For every (benchmark, pairing_key) of the frozen cells: the settled-start digests seen in October (pairing_state_sha256
of every completed episode of the pi0.5 groups of report 5.10 and the libplus-xm-* GR00T / Hy groups), the instruction
and display text, one October settle-state file, and per model of interest (default: the link-check checkpoints
lad0926-L3/L5-d100-s0) the October outcome and chunk-0 prompt (the latest completed attempt, as the summaries count).
  pp_october_index.py --out runs/libplus-split-prep/october-index.json [--models MODEL_ID ...]
Dev host or a heavy dev host, /usr/bin/python3; ~30k episode rows, the traces only of the models of interest.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import concurrent.futures
import glob
import json
import os

ROOT = ('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT)
PI05_GROUPS = (['libplus-pro-eval-04a'] + ['libplus-pro-eval-03' + x for x in 'bcde'] +
               ['libplus-plus-eval-04' + x for x in 'abcde'] +
               ['libplus-pro-eval-r1a', 'libplus-plus-eval-r1a', 'libplus-plus-eval-r1b', 'libero-recovery-20261005'])
MODELS = ('lad0926-L3-d100-s0-k29999', 'lad0926-L5-d100-s0-k29999')


def first_prompt(trace):
    try:
        with open(trace) as f:
            for line in f:
                r = json.loads(line)
                if r.get('event') == 'policy_request' and r.get('chunk_index') == 0:
                    return r['prompt']
    except (OSError, ValueError):
        return None
    return None


def members():
    out = []
    groups = list(PI05_GROUPS) + sorted(os.path.basename(g) for g in glob.glob(ROOT + '/runs/libplus-xm-*')
                                        if 'smoke' not in os.path.basename(g))
    for g in groups:
        try:
            spec = json.load(open('%s/runs/%s/group.json' % (ROOT, g)))
        except (OSError, ValueError):
            continue
        for m in spec.get('members') or spec.get('shards') or []:
            m = m if isinstance(m, str) else m.get('name')
            d = '%s/runs/%s' % (ROOT, m)
            try:
                env = json.load(open(d + '/run.json')).get('env', {})
            except (OSError, ValueError):
                continue
            if env.get('LIBPLUS_FORK') and env.get('LIBPLUS_PURPOSE', 'formal') != 'smoke':
                out.append((g, d, env))
    return out


def read_member(item):
    g, d, env = item
    rows = []
    for f in glob.glob(d + '/eval-*/episodes.jsonl'):
        try:
            lines = open(f).read().splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if str(r.get('status', '')).startswith('completed_'):
                rows.append((os.path.dirname(f), r))
    return g, d, env, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--models', nargs='*', default=list(MODELS))
    a = ap.parse_args()
    cells = {f: {c['pairing_key']: c for c in json.load(open('%s/scripts/libplus_split/cells/%s_cells.json' % (ROOT, f)))}
             for f in ('pro', 'plus')}
    index = {}
    for f, cs in cells.items():
        for k in cs:
            index['%s|%s' % (f, k)] = {'digests': collections.Counter(), 'instruction': None, 'display_text': None,
                                       'settle': None, 'models': {}}
    with concurrent.futures.ThreadPoolExecutor(32) as pool:
        results = list(pool.map(read_member, members()))
    want = set(a.models)
    picked = []
    for g, d, env, rows in results:
        fork, model = env['LIBPLUS_FORK'], env['LIBPLUS_MODEL_ID']
        for edir, r in rows:
            key = '%s|%s' % (fork, r['pairing_key'])
            if key not in index:
                continue
            e = index[key]
            e['digests'][r.get('pairing_state_sha256')] += 1
            e['instruction'] = e['instruction'] or r.get('instruction')
            if e['display_text'] is None:
                e['display_text'] = r.get('display_text')
            if e['settle'] is None and r.get('settle_states'):
                e['settle'] = os.path.join(edir, r['settle_states'])
            if model in want:
                old = e['models'].get(model)
                if old is None or r.get('finished_at', '') > old['finished_at']:
                    e['models'][model] = {'success': bool(r['success']), 'finished_at': r.get('finished_at', ''),
                                          'trace': os.path.join(edir, r['trace']), 'group': g,
                                          'pairing_state_sha256': r.get('pairing_state_sha256'),
                                          'settle': os.path.join(edir, r['settle_states']) if r.get('settle_states') else None,
                                          'level': env.get('LIBPLUS_TEXT_LEVEL')}
    for e in index.values():
        for m in e['models'].values():
            picked.append(m)
    with concurrent.futures.ThreadPoolExecutor(32) as pool:
        prompts = list(pool.map(lambda m: first_prompt(m['trace']), picked))
    for m, p in zip(picked, prompts):
        m['prompt0'] = p
    out = {'cells': {k: dict(v, digests=dict(v['digests'])) for k, v in index.items()},
           'members_read': len(results), 'episodes_read': sum(len(r[3]) for r in results), 'models': sorted(want)}
    multi = [k for k, v in out['cells'].items() if len(v['digests']) > 1]
    missing = [k for k, v in out['cells'].items() if not v['digests']]
    out['cells_with_two_digests'] = multi
    out['cells_without_october_episode'] = missing
    out['model_coverage'] = {m: sum(1 for v in out['cells'].values() if m in v['models']) for m in want}
    tmp = a.out + '.tmp'
    json.dump(out, open(tmp, 'w'))
    os.replace(tmp, a.out)
    print(json.dumps({k: out[k] for k in ('members_read', 'episodes_read', 'model_coverage')},
                     sort_keys=True), 'two digests', len(multi), 'no episode', len(missing))


if __name__ == '__main__':
    main()
