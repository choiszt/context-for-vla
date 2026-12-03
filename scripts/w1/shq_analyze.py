#!/usr/bin/env python3
"""Shadow-query analysis (2026-10-11, stage-1 closure P1-1a; dev host, numpy, read-only).

Reads the shadow-query units (scripts/w1/eval_shadow_query.py: runs/w1-eval/units/*_robocasa_shq-*.json, shards
runs/w1-eval/shqev-*) and, per unit (executed model X, logged shadow model Y), every query of every finished episode:
  E, S       executed / shadow chunk (10 x 12, raw action units, policy order: eef position 0-2, rotation 3-5, ...)
  mag        mean over the 5 executed steps of the 3-D position norm (as the closure doc's action-log table)
  flip       share of x/y/z whose 5-step mean changes sign between consecutive queries (direction reversal)
  overlap    mean |chunk_t[5:10] - chunk_{t+1}[0:5]| on position (consecutive chunks disagree on the shared steps)
  disagree   mean |E[0:5] - S[0:5]| on position, and the cosine of their 5-step mean directions
  still      the robot hardly moves: eef displacement over the 5 executed steps (step_state) in the bottom quartile of
             the task's displacements in the 25 %-model-driven unit of the same pair (the decisive model's own loop)
Summaries (task-balanced: mean per task, then over tasks; bootstrap over episodes, 10,000 resamples):
  ratio_same_states = mag(100 %) / mag(25 %) on the same states, separately on 100 %-driven and 25 %-driven states
  ratio_still       the same ratio on the 100 %-driven still states (full model pauses)
  normal_25_on_full_still = mag(25 % shadow on 100 %-driven still states) / mag(25 % executed in its own loop)
  flips and overlap of both models on the same state sequence
Closure doc 2.1 decision conditions (A: single-frame ambiguity, C: closed-loop drift into unfamiliar states):
  A predicted:  ratio_same_states < 0.8 on both state sets, also ratio_still < 0.8; 25 % flips less on the same states
  A negated:    ratio_same_states > 0.8 (plus Hy K=1 RoboCasa full >= 25 %)
  C predicted:  normal_25_on_full_still clearly < 1 (the 25 % model also hesitates where the full model pauses)
  C negated:    normal_25_on_full_still ~ 1 (25 % acts normally there) and the open-loop 2x2 shows no extra
                training-frame advantage of the 25 % model
Sanity: first-query chunks against the b5log units (same scene seed and noise seed on the 10 deterministic tasks):
the executed chunk should equal the executed model's b5log chunk and the shadow chunk the shadow model's b5log chunk
(up to GPU numerics); success per episode against b5log (pairs only where both runs saw the same scene).

Usage (dev host): python3 scripts/w1/shq_analyze.py [--json runs/shq-analysis/shq-summary.json] [--smoke]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
EVAL = ROOT / 'runs/w1-eval'
NONDET = {'RinseSinkBasin', 'WashLettuce', 'ScrubCuttingBoard', 'SteamInMicrowave', 'StirVegetables', 'PanTransfer'}


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def subset_of(run_id):
    return (load(ROOT / 'runs' / run_id / 'run.json') or {}).get('subset', 'd100')


def unit_episodes(unit, eval_dir):
    """[(task, ep, episode json, npz)] of finished episodes; EGL results of tasks moved to OSMesa are skipped."""
    moved = set(unit.get('osmesa_tasks', []))
    out = []
    for s in unit['shards']:
        osm = s.get('render') == 'osmesa'
        for t in s['tasks']:
            if t in moved and not osm:
                continue
            for e in s['episodes']:
                base = Path(eval_dir) / s['name'] / 'out'
                row = load(base / 'episodes' / t / ('ep%04d.json' % e))
                if not row or row.get('status') not in ('success', 'failure'):
                    continue
                f = base / 'timing' / t / ('ep%04d.npz' % e)
                if f.is_file():
                    out.append((t, e, row, f))
    return out


def episode_metrics(npz):
    z = np.load(npz)
    if 'shadow_chunks' not in z.files or 'chunks' not in z.files or len(z['chunks']) < 2:
        return None
    E, S = z['chunks'].astype(np.float64), z['shadow_chunks'].astype(np.float64)
    n = min(len(E), len(S))
    E, S = E[:n], S[:n]
    magE = np.linalg.norm(E[:, :5, 0:3], axis=-1).mean(1)
    magS = np.linalg.norm(S[:, :5, 0:3], axis=-1).mean(1)
    mE, mS = E[:, :5, 0:3].mean(1), S[:, :5, 0:3].mean(1)
    flipE = (np.sign(mE[1:]) * np.sign(mE[:-1]) < 0).mean(1)
    flipS = (np.sign(mS[1:]) * np.sign(mS[:-1]) < 0).mean(1)
    ovE = np.linalg.norm(E[:-1, 5:10, 0:3] - E[1:, 0:5, 0:3], axis=-1).mean(1)
    ovS = np.linalg.norm(S[:-1, 5:10, 0:3] - S[1:, 0:5, 0:3], axis=-1).mean(1)
    dis = np.linalg.norm(E[:, :5, 0:3] - S[:, :5, 0:3], axis=-1).mean(1)
    cos = (mE * mS).sum(1) / np.maximum(np.linalg.norm(mE, axis=1) * np.linalg.norm(mS, axis=1), 1e-12)
    disp = np.full(n, np.nan)
    if 'step_state' in z.files and 'call_step' in z.files:
        st, cs = z['step_state'].astype(np.float64), z['call_step'].astype(int)[:n]
        pos = np.concatenate([np.full((1, 3), np.nan), st[:, 0:3]])  # index t+1 = state after step t
        for i, t in enumerate(cs):
            a, b = t, min(t + 5, len(st))  # state before the first executed step .. after the fifth
            if a == 0:
                continue
            if b > a:
                disp[i] = np.linalg.norm(pos[b] - pos[a])
    return {'magE': magE, 'magS': magS, 'flipE': flipE, 'flipS': flipS, 'ovE': ovE, 'ovS': ovS, 'dis': dis,
            'cos': cos, 'disp': disp, 'n': n, 'chunk0E': E[0], 'chunk0S': S[0]}


def task_balanced(per_task):
    vals = [np.mean(v) for v in per_task.values() if len(v)]
    return float(np.mean(vals)) if vals else None


def boot_ratio(num, den, boot, rng):
    """num/den are lists of per-episode (task, value) pairs aligned by episode; task-balanced ratio of means."""
    eps = list(range(len(num)))
    if not eps:
        return None

    def ratio(idx):
        tn, td = collections.defaultdict(list), collections.defaultdict(list)
        for i in idx:
            (t, x), (_, y) = num[i], den[i]
            if np.isfinite(x) and np.isfinite(y):
                tn[t].append(x)
                td[t].append(y)
        a, b = task_balanced(tn), task_balanced(td)
        return a / b if a is not None and b else np.nan
    point = ratio(eps)
    reps = np.array([ratio(rng.integers(0, len(eps), len(eps))) for _ in range(boot)])
    reps = reps[np.isfinite(reps)]
    return {'ratio': round(float(point), 4),
            'ci95': [round(float(x), 4) for x in np.percentile(reps, [2.5, 97.5])] if len(reps) else None,
            'episodes': len(eps)}


def b5log_chunk0(run_id):
    """{(task, ep): first chunk} of the run's b5log probe unit (same scenes / noise seeds as the shadow units)."""
    unit = load(EVAL / 'units' / ('%s_k29999_robocasa_b5log.json' % run_id))
    out = {}
    if not unit:
        return out, {}
    succ = {}
    for t, e, row, f in unit_episodes(unit, EVAL):
        z = np.load(f)
        if 'chunks' in z.files and len(z['chunks']):
            out[(t, e)] = (z['chunks'][0].astype(np.float64), (row.get('scene') or {}).get('ep_meta'))
        succ[(t, e)] = (bool(row.get('success')), (row.get('scene') or {}).get('ep_meta'))
    return out, succ


def analyze_unit(path, boot, rng):
    unit = load(path)
    info = unit.get('shadow_query') or {}
    x_run, y_run = info.get('executed_run'), info.get('shadow_run')
    rows = unit_episodes(unit, EVAL)
    per = []
    for t, e, row, f in rows:
        m = episode_metrics(f)
        if m:
            per.append((t, e, row, m))
    if not per:
        return {'unit': unit['unit'], 'episodes': 0}
    x_full = subset_of(x_run) == 'd100'
    res = {'unit': unit['unit'], 'executed': x_run, 'shadow': y_run, 'executed_is_full': x_full, 'episodes': len(per),
           'queries': int(sum(m['n'] for *_, m in per)),
           'success_rate': round(float(np.mean([r.get('success', False) for _, _, r, _ in per])), 4)}
    keys = [('magE', 'mag_executed'), ('magS', 'mag_shadow'), ('flipE', 'flip_executed'), ('flipS', 'flip_shadow'),
            ('ovE', 'overlap_executed'), ('ovS', 'overlap_shadow'), ('dis', 'disagree_pos'), ('cos', 'cos_dir')]
    for k, name in keys:
        pt = collections.defaultdict(list)
        for t, e, r, m in per:
            v = m[k][np.isfinite(m[k])]
            if len(v):
                pt[t].append(float(v.mean()))
        res[name] = round(task_balanced(pt), 5) if pt else None
    # full / 25 % magnitude on the same states (episode means)
    full_k, quarter_k = ('magE', 'magS') if x_full else ('magS', 'magE')
    num = [(t, float(np.nanmean(m[full_k]))) for t, e, r, m in per]
    den = [(t, float(np.nanmean(m[quarter_k]))) for t, e, r, m in per]
    res['ratio_full_over_25_same_states'] = boot_ratio(num, den, boot, rng)
    res['per_task'] = {}
    for t in sorted({t for t, *_ in per}):
        sel = [m for tt, e, r, m in per if tt == t]
        res['per_task'][t] = {'episodes': len(sel),
                              'mag_full': round(float(np.mean([np.nanmean(m[full_k]) for m in sel])), 5),
                              'mag_25': round(float(np.mean([np.nanmean(m[quarter_k]) for m in sel])), 5),
                              'flip_full': round(float(np.mean([np.nanmean(m['flipE' if x_full else 'flipS']) for m in sel])), 4),
                              'flip_25': round(float(np.mean([np.nanmean(m['flipS' if x_full else 'flipE']) for m in sel])), 4),
                              'success': round(float(np.mean([r.get('success', False) for tt, e, r, m in per if tt == t])), 4)}
    res['_per'] = per
    return res


def still_analysis(full_unit, quarter_unit, boot, rng):
    """On 100 %-driven states where the robot hardly moves (bottom quartile per task of the 25 %-driven displacements):
    what does the 25 % shadow do, compared with its own closed loop?"""
    if not full_unit.get('_per') or not quarter_unit.get('_per'):
        return None
    thr = {}
    for t in {t for t, *_ in quarter_unit['_per']}:
        d = np.concatenate([m['disp'][np.isfinite(m['disp'])] for tt, e, r, m in quarter_unit['_per'] if tt == t] or [[]])
        if len(d) >= 20:
            thr[t] = float(np.percentile(d, 25))
    own25 = collections.defaultdict(list)
    for t, e, r, m in quarter_unit['_per']:
        own25[t].append(float(np.nanmean(m['magE'])))
    num, den, still_full, share = [], [], [], []
    for t, e, r, m in full_unit['_per']:
        if t not in thr or t not in own25:
            continue
        mask = np.isfinite(m['disp']) & (m['disp'] <= thr[t])
        share.append(float(mask.mean()) if len(mask) else np.nan)
        if mask.sum() < 3:
            continue
        num.append((t, float(m['magS'][mask].mean())))           # 25 % shadow on full-model still states
        den.append((t, float(np.mean(own25[t]))))                 # 25 % executed in its own loop (task mean)
        still_full.append((t, float(m['magE'][mask].mean())))     # full model on its still states
    return {'threshold_quantile': 0.25, 'tasks': len(thr), 'episodes': len(num),
            'still_share_full_driven': round(float(np.nanmean(share)), 4) if share else None,
            'normal_25_on_full_still': boot_ratio(num, den, boot, rng),
            'ratio_full_over_25_on_full_still': boot_ratio(still_full, num, boot, rng)}


def sanity(res):
    """First-query chunks vs the b5log units: executed chunk vs the executed model's b5log, shadow chunk vs the shadow
    model's b5log (deterministic-scene tasks, same scene fingerprint)."""
    out = {}
    if not res.get('_per'):
        return out
    bx, sx = b5log_chunk0(res['executed'])
    by, _ = b5log_chunk0(res['shadow'])
    dx, dy, same, paired = [], [], 0, []
    for t, e, r, m in res['_per']:
        if t in NONDET:
            continue
        scene = (r.get('scene') or {}).get('ep_meta')
        if (t, e) in bx and bx[(t, e)][1] == scene:
            dx.append(float(np.abs(m['chunk0E'] - bx[(t, e)][0]).max()))
            same += 1
        if (t, e) in by and by[(t, e)][1] == scene:
            dy.append(float(np.abs(m['chunk0S'] - by[(t, e)][0]).max()))
        if (t, e) in sx and sx[(t, e)][1] == scene:
            paired.append((bool(r.get('success')), sx[(t, e)][0]))
    if dx:
        out['executed_chunk0_vs_b5log_maxabs'] = {'median': round(float(np.median(dx)), 5), 'max': round(float(np.max(dx)), 5),
                                                  'n': len(dx)}
    if dy:
        out['shadow_chunk0_vs_shadow_b5log_maxabs'] = {'median': round(float(np.median(dy)), 5),
                                                       'max': round(float(np.max(dy)), 5), 'n': len(dy)}
    if paired:
        out['success_vs_b5log_det_tasks'] = {'shadow_run': round(float(np.mean([p[0] for p in paired])), 4),
                                             'b5log': round(float(np.mean([p[1] for p in paired])), 4),
                                             'pairs': len(paired),
                                             'discordant': int(sum(p[0] != p[1] for p in paired))}
    return out


def main():
    global EVAL
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--json', default=str(ROOT / 'runs/shq-analysis/shq-summary.json'))
    ap.add_argument('--smoke', action='store_true', help='the smoke unit only (kind shqsmoke-*)')
    ap.add_argument('--eval-dir', default=str(EVAL))
    ap.add_argument('--units', nargs='*', help='unit json files (default: every shq / shqsmoke unit)')
    ap.add_argument('--boot', type=int, default=2000)
    a = ap.parse_args()
    EVAL = Path(a.eval_dir)
    pattern = '*_robocasa_shqsmoke-*.json' if a.smoke else '*_robocasa_shq-*.json'
    paths = a.units or sorted(glob.glob(str(EVAL / 'units' / pattern)))
    rng = np.random.default_rng(20261011)
    res = {}
    for p in paths:
        r = analyze_unit(p, a.boot, rng)
        r['sanity'] = sanity(r)
        res[r['unit']] = r
    pairs = {}
    for u, r in res.items():   # match the two directions of a pair
        if r.get('executed_is_full'):
            back = [v for v in res.values() if v.get('executed') == r['shadow'] and v.get('shadow') == r['executed']]
            if back:
                pairs['%s <-> %s' % (r['executed'], r['shadow'])] = still_analysis(r, back[0], a.boot, rng)
    for r in res.values():
        r.pop('_per', None)
    out = {'units': res, 'still_states': pairs}
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=1, default=str) + '\n')
    for u, r in res.items():
        print(u, json.dumps({k: r.get(k) for k in ('episodes', 'queries', 'success_rate', 'mag_executed', 'mag_shadow',
                                                   'flip_executed', 'flip_shadow', 'overlap_executed', 'overlap_shadow',
                                                   'disagree_pos', 'cos_dir', 'ratio_full_over_25_same_states', 'sanity')}))
    for k, v in pairs.items():
        print('STILL', k, json.dumps(v))


if __name__ == '__main__':
    main()
