#!/usr/bin/env python3
"""Read-only aggregation of ladder wave-1 evaluation results (development host).

Diagnostic (frozen pi05_libero, OSMesa round `lad0926-diag4-*`): success per
suite x condition and, for every condition, the paired difference to L3 over
(task, init) pairs completed under both (exact discordant counts, sign-flip
permutation p-value). Round-1 shards that completed on NVIDIA EGL are compared
episode by episode with round 4 as a renderer check (never pooled).
Checkpoint evaluations (`lad0926-ev-*`): success per run/step/suite and held-out
loss, then mean and sample SD over seeds per (level, subset, step). Only episodes
the runner marked complete (status completed_*, artifact_complete) are counted.
"""
import argparse
import json
from pathlib import Path
import random
from submit_pilot import ROOT

SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')
CONDITIONS = ('L0', 'L1', 'L2', 'L3', 'L4', 'L5', 'SWAP')


def episodes(run):
    """Latest complete row per episode key across all eval groups of one run."""
    latest = {}
    for path in sorted(run.glob('eval*/episodes.jsonl')):
        for line in path.read_bytes().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get('status') in ('completed_success', 'completed_failure') and row.get('artifact_complete'):
                latest[row['episode_key']] = row
    return latest


def rate(rows):
    n = len(rows)
    k = sum(bool(r['success']) for r in rows)
    return {'n': n, 'successes': k, 'rate': k / n if n else None}


def paired(a, b, draws=20000, seed=0):
    """Paired success difference b - a over shared (task, init) keys, with sign-flip p-value."""
    keys = sorted(set(a) & set(b))
    diffs = [int(b[k]) - int(a[k]) for k in keys]
    if not diffs:
        return {'pairs': 0}
    observed = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    nonzero = [d for d in diffs if d]
    extreme = 0
    for _ in range(draws):
        if abs(sum(d if rng.random() < 0.5 else -d for d in nonzero)) / len(diffs) >= abs(observed) - 1e-12:
            extreme += 1
    return {'pairs': len(diffs), 'mean_difference': observed, 'only_second_succeeds': diffs.count(1),
            'only_first_succeeds': diffs.count(-1), 'sign_flip_p': (extreme + 1) / (draws + 1)}


def diagnostic(prefix, supplement_prefix=None):
    """Rows of one diagnostic round; a supplement run replaces every row of the tasks it covers."""
    rows = {}
    runs = sorted((ROOT / 'runs').glob(prefix + '-s*'))
    for run in runs:
        rows.update(episodes(run))
    if supplement_prefix:
        extra = {}
        for run in sorted((ROOT / 'runs').glob(supplement_prefix + '-s*')):
            runs.append(run)
            extra.update(episodes(run))
        replaced = {(r['suite'], r['suite_task_id']) for r in extra.values()}
        rows = {k: r for k, r in rows.items() if (r['suite'], r['suite_task_id']) not in replaced}
        rows.update(extra)
    table = {}
    for suite in SUITES + ('all',):
        for condition in CONDITIONS:
            chosen = [r for r in rows.values() if r['condition'] == condition and suite in ('all', r['suite'])]
            table.setdefault(suite, {})[condition] = rate(chosen)
    by_condition = {}
    for r in rows.values():
        by_condition.setdefault(r['condition'], {})[(r['task_id'], r['init_id'])] = bool(r['success'])
    versus_l3 = {c: paired(by_condition.get('L3', {}), by_condition.get(c, {})) for c in CONDITIONS if c != 'L3'}
    return {'runs': [r.name for r in runs], 'episodes': len(rows), 'success': table, 'paired_vs_L3': versus_l3}


def renderer_comparison(egl_prefix, osmesa_prefix):
    """Same frozen model, seeds and episodes rendered by NVIDIA EGL (round 1) vs OSMesa (round 4)."""
    a, b = {}, {}
    for run in sorted((ROOT / 'runs').glob(egl_prefix + '-s*')):
        a.update(episodes(run))
        b.update(episodes(ROOT / 'runs' / run.name.replace(egl_prefix, osmesa_prefix)))
    shared = sorted(set(a) & set(b))
    by_condition = {}
    for k in shared:
        cell = by_condition.setdefault(a[k]['condition'], {'n': 0, 'egl_successes': 0, 'osmesa_successes': 0, 'same_outcome': 0})
        cell['n'] += 1
        cell['egl_successes'] += int(a[k]['success'])
        cell['osmesa_successes'] += int(b[k]['success'])
        cell['same_outcome'] += int(a[k]['success'] == b[k]['success'])
    return {'shared_episodes': len(shared), 'by_condition': by_condition}


def checkpoint_pairs(per_run_rows):
    """Paired success difference of each level to L3 at the same subset/step, over (seed, task, init).

    Levels share the training-data order per (subset, seed) and the evaluation initial state and
    policy noise per (task, init), so episodes are paired across levels within one seed index.
    """
    outcome = {}
    for (level, subset, step, seed), rows in per_run_rows.items():
        for r in rows:
            outcome.setdefault((subset, step, level), {})[(seed, r['task_id'], r['init_id'])] = bool(r['success'])
    result = []
    for (subset, step, level), values in sorted(outcome.items()):
        base = outcome.get((subset, step, 'L3'))
        if level == 'L3' or not base:
            continue
        result.append({'subset': subset, 'step': step, 'level': level, 'versus': 'L3', **paired(base, values)})
    # Information vs length: L5 against the information-free L5N control of the same length and data order.
    for (subset, step, level), values in sorted(outcome.items()):
        if level == 'L5' and (subset, step, 'L5N') in outcome:
            result.append({'subset': subset, 'step': step, 'level': 'L5', 'versus': 'L5N',
                           **paired(outcome[(subset, step, 'L5N')], values)})
    return result


def checkpoints():
    per_run = []
    per_run_rows = {}
    for run in sorted(list((ROOT / 'runs').glob('lad0926-ev-*')) + list((ROOT / 'runs').glob('lad0926-ev2-*'))
                      + list((ROOT / 'runs').glob('lad0926-ev3-*'))):
        shard_path = run / 'shard.json'
        # Only finished shards: an evaluation in progress has run its runner groups' first tasks only,
        # which are not a random sample of the 40 tasks (runners walk their task lists in order).
        if not shard_path.exists() or not (run / 'eval-summary.json').exists():
            continue
        shard = json.loads(shard_path.read_text())
        rows = list(episodes(run).values())
        per_run_rows.setdefault((shard['level'], shard['subset'], shard['step'], shard['seed']), []).extend(rows)
        entry = {'run': run.name, 'training_run': shard['training_run'], 'level': shard['level'],
                 'subset': shard['subset'], 'seed': shard['seed'], 'step': shard['step'], 'inits': shard['inits'],
                 'success': rate(rows), 'by_suite': {s: rate([r for r in rows if r['suite'] == s]) for s in SUITES}}
        loss = run / 'val-loss.json'
        if loss.exists():
            value = json.loads(loss.read_text())
            entry['val_loss'] = {'mean': value['mean_loss'], 'sem': value['sem'], 'frames': value['frames_evaluated']}
        per_run.append(entry)
    # The final step is split into two jobs (initial-state blocks); merge them per training run.
    merged = {}
    for e in per_run:
        key = (e['level'], e['subset'], e['step'], e['seed'])
        rows = per_run_rows[key]
        merged[key] = dict(e, success=rate(rows), by_suite={s: rate([r for r in rows if r['suite'] == s]) for s in SUITES},
                           val_loss=e.get('val_loss') or merged.get(key, {}).get('val_loss'))
    per_run = list(merged.values())
    groups = {}
    for e in per_run:
        groups.setdefault((e['level'], e['subset'], e['step']), []).append(e)
    summary = []
    for (level, subset, step), items in sorted(groups.items()):
        rates = [e['success']['rate'] for e in items if e['success']['rate'] is not None]
        losses = [e['val_loss']['mean'] for e in items if e.get('val_loss')]

        def mean_sd(values):
            if not values:
                return None, None
            m = sum(values) / len(values)
            sd = (sum((v - m) ** 2 for v in values) / (len(values) - 1)) ** 0.5 if len(values) > 1 else None
            return m, sd
        success_mean, success_sd = mean_sd(rates)
        loss_mean, loss_sd = mean_sd(losses)
        suite_means = {}
        for suite in SUITES:
            values = [e['by_suite'][suite]['rate'] for e in items if e['by_suite'][suite]['rate'] is not None]
            suite_means[suite] = sum(values) / len(values) if values else None
        summary.append({'level': level, 'subset': subset, 'step': step, 'seeds': sorted(e['seed'] for e in items),
                        'episodes': [e['success']['n'] for e in items], 'success_mean': success_mean,
                        'success_sd': success_sd, 'by_suite_mean': suite_means,
                        'val_loss_mean': loss_mean, 'val_loss_sd': loss_sd})
    return {'per_run': per_run, 'by_level': summary, 'paired_vs_L3': checkpoint_pairs(per_run_rows)}


def ablation(step=10000):
    """Context ablation A: L5 checkpoints evaluated with L3 text (noctx) or frozen L5 text (L5S), paired with
    the same checkpoint's normal L5 evaluation and the same seed's L3-trained model."""
    def rows_of(pattern):
        out = {}
        for run in sorted((ROOT / 'runs').glob(pattern)):
            for r in episodes(run).values():
                out[(r['task_id'], r['init_id'])] = r
        return out
    result = []
    for subset in ('d025', 'd100'):
        per_seed = []
        pooled = {k: {} for k in ('L5', 'noctx', 'frozen', 'L3model')}
        for seed in (0, 1, 2):
            base = rows_of('lad0926-ev-L5-%s-s%d-k%05d-i*' % (subset, seed, step))
            arms = {'L5': base, 'noctx': rows_of('lad0926-ctl-L5-%s-s%d-k%05d-noctx-i*' % (subset, seed, step)),
                    'frozen': rows_of('lad0926-ctl-L5-%s-s%d-k%05d-frozen-i*' % (subset, seed, step)),
                    'L3model': rows_of('lad0926-ev-L3-%s-s%d-k%05d-i*' % (subset, seed, step))}
            shared = set.intersection(*(set(v) for v in arms.values()))
            rates = {k: sum(v[x]['success'] for x in shared) / len(shared) if shared else None for k, v in arms.items()}
            per_seed.append({'seed': seed, 'pairs': len(shared), **rates})
            for k, v in arms.items():
                for x in shared:
                    pooled[k][(seed,) + x] = bool(v[x]['success'])
        suites = {}
        for k, v in pooled.items():
            for (seed, task, init), ok in v.items():
                suite = SUITES[task // 10]
                suites.setdefault(suite, {}).setdefault(k, []).append(ok)
        result.append({'subset': subset, 'step': step, 'per_seed': per_seed,
                       'overall': {k: (sum(v.values()) / len(v) if v else None) for k, v in pooled.items()},
                       'paired': {'noctx_vs_L5': paired(pooled['L5'], pooled['noctx']),
                                  'frozen_vs_L5': paired(pooled['L5'], pooled['frozen']),
                                  'noctx_vs_L3model': paired(pooled['L3model'], pooled['noctx']),
                                  'frozen_vs_L3model': paired(pooled['L3model'], pooled['frozen'])},
                       'by_suite': {sname: {k: sum(v) / len(v) for k, v in arms.items()} for sname, arms in sorted(suites.items())}})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, default=ROOT / 'runs/lad0926-results')
    a = p.parse_args()
    a.output_dir.mkdir(exist_ok=True)
    result = {'ablation_A': ablation(), 'diagnostic': diagnostic('lad0926-diag4', 'lad0926-diag4b'), 'diagnostic_egl_round1': diagnostic('lad0926-diag'),
              'renderer_egl_vs_osmesa': renderer_comparison('lad0926-diag', 'lad0926-diag4'), 'checkpoints': checkpoints()}
    (a.output_dir / 'summary.json').write_text(json.dumps(result, indent=1) + '\n')
    diag = result['diagnostic']
    print('Diagnostic episodes:', diag['episodes'])
    for suite, cells in diag['success'].items():
        print('%-15s' % suite + ' '.join('%s %s' % (c, '-' if v['rate'] is None else '%.2f(%d)' % (v['rate'], v['n']))
                                        for c, v in cells.items()))
    for c, v in diag['paired_vs_L3'].items():
        print('vs L3', c, json.dumps(v))
    print('renderer check', json.dumps(result['renderer_egl_vs_osmesa']))
    for row in result['ablation_A']:
        print('ablation', json.dumps(row))
    for row in result['checkpoints']['by_level']:
        print('ckpt %s %s %5d success %.3f±%s val %.5f | %s' % (
            row['level'], row['subset'], row['step'], row['success_mean'],
            '-' if row['success_sd'] is None else '%.3f' % row['success_sd'], row['val_loss_mean'] or float('nan'),
            ' '.join('%s %.2f' % (k.replace('libero_', ''), v) for k, v in row['by_suite_mean'].items() if v is not None)))
    for row in result['checkpoints']['paired_vs_L3']:
        print('ckpt pair', json.dumps(row))


if __name__ == '__main__':
    main()
