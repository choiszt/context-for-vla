#!/usr/bin/env python3
"""Figures for the ladder wave-1 report (development host; read-only over runs/).

Training curves come from each run's metrics.jsonl (the source mirrored to W&B
choiszt/vla); evaluation numbers come from ladder_results (complete episodes only).
English labels: the host has no CJK font. Writes PNGs into --output-dir.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from submit_pilot import ROOT
import ladder_results as R

COLORS = {'L0': '#9e9e9e', 'L1': '#a6761d', 'L2': '#e6ab02', 'L3': '#1f78b4', 'L4': '#33a02c', 'L5': '#e31a1c',
          'SWAP': '#6a3d9a'}
SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')
SUITE_LABEL = {'libero_spatial': 'Spatial', 'libero_object': 'Object', 'libero_goal': 'Goal', 'libero_10': 'LIBERO-10'}
LEVELS = ('L0', 'L1', 'L2', 'L3', 'L4', 'L5')
DATA_LABEL = {'d100': '100% data', 'd025': '25% data'}
plt.rcParams.update({'figure.dpi': 150, 'savefig.dpi': 150, 'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.3,
                     'axes.spines.top': False, 'axes.spines.right': False})


def training_curves():
    curves = {}
    for run in sorted((ROOT / 'runs').glob('lad0926-L*-d*-s*')):
        level, subset, seed = run.name.split('-')[1:4]
        steps, losses = [], []
        for line in (run / 'metrics.jsonl').read_bytes().splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if 'loss' in record and record.get('step') is not None:
                steps.append(record['step'])
                losses.append(record['loss'])
        curves.setdefault((subset, level), []).append((np.asarray(steps), np.asarray(losses)))
    return curves


def aligned(runs, smooth=25):
    """Mean/min/max over seeds on the common logged steps, each run smoothed by a 25-point (500-step) mean."""
    common = sorted(set.intersection(*(set(s.tolist()) for s, _ in runs)))
    grid = np.asarray(common)
    stack = []
    for steps, losses in runs:
        order = {s: i for i, s in enumerate(steps.tolist())}
        values = losses[[order[s] for s in common]]
        kernel = np.ones(smooth) / smooth
        padded = np.concatenate([np.full(smooth - 1, values[0]), values])
        stack.append(np.convolve(padded, kernel, mode='valid'))
    stack = np.vstack(stack)
    return grid, stack.mean(0), stack.min(0), stack.max(0)


def fig_training_loss(out):
    curves = training_curves()
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True, gridspec_kw={'height_ratios': [2, 1.2]})
    base = {subset: aligned(curves[(subset, 'L3')]) for subset in ('d100', 'd025')}
    for column, (subset, levels) in enumerate((('d100', LEVELS), ('d025', ('L3', 'L4', 'L5')))):
        top, bottom = axes[0, column], axes[1, column]
        for level in levels:
            grid, mean, low, high = aligned(curves[(subset, level)])
            top.plot(grid, mean, color=COLORS[level], lw=1.4, label=level)
            top.fill_between(grid, low, high, color=COLORS[level], alpha=0.15, lw=0)
            bgrid, bmean = base[subset][0], base[subset][1]
            n = min(len(grid), len(bgrid))
            keep = grid[:n] >= 1000  # skip the smoothing warm-up
            bottom.plot(grid[:n][keep], 100 * (mean[:n][keep] / bmean[:n][keep] - 1), color=COLORS[level], lw=1.2)
        if subset == 'd025':
            grid, mean, _, _ = aligned(curves[('d100', 'L3')])
            top.plot(grid, mean, color=COLORS['L3'], lw=1.0, ls='--', label='L3, 100% data')
        top.set_yscale('log')
        top.set_title('Training loss, %s (mean of 3 seeds; band = seed min-max)' % DATA_LABEL[subset])
        top.set_ylabel('flow-matching loss (500-step mean)')
        top.legend(ncol=3, fontsize=8)
        bottom.axhline(0, color='k', lw=0.8)
        bottom.set_ylabel('vs L3 (%)')
        bottom.set_xlabel('training step')
        bottom.set_ylim(-2, 8)
        bottom.set_title('Relative training loss vs L3 (positive = higher loss than L3)', fontsize=9)
        for ax in (top, bottom):
            for step in (5000, 10000):
                ax.axvline(step, color='k', lw=0.6, ls=':')
    fig.suptitle('Ladder wave 1: training loss (27 runs, pi05_base -> 30k steps, batch 256)', y=0.995)
    fig.tight_layout()
    fig.savefig(out / 'fig2_training_loss.png')
    plt.close(fig)


def fig_frozen_diagnostic(out, diag):
    conditions = ('L0', 'L1', 'L2', 'L3', 'L4', 'L5', 'SWAP')
    fig, ax = plt.subplots(figsize=(12, 4.6))
    width = 0.19
    x = np.arange(len(conditions))
    suite_colors = ['#80b1d3', '#b3de69', '#fdb462', '#bc80bd']
    for i, suite in enumerate(SUITES):
        rates = [diag['success'][suite][c]['rate'] for c in conditions]
        ax.bar(x + (i - 1.5) * width, rates, width, color=suite_colors[i], label=SUITE_LABEL[suite])
    overall = [diag['success']['all'][c]['rate'] for c in conditions]
    ax.plot(x, overall, 'k_', markersize=38, mew=2.5, label='All (800 per condition)')
    for xi, value in zip(x, overall):
        ax.text(xi, value + 0.03, '%.2f' % value, ha='center', fontsize=9, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['L0\nempty', 'L1\nverbs', 'L2\n+objects', 'L3\nnative', 'L4\n+scene', 'L5\n+progress',
                        'SWAP\nother task'])
    ax.set_ylim(0, 1.28)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel('success rate')
    ax.set_title('Frozen official pi05_libero, text condition at inference only '
                 '(40 tasks x 20 inits x 7 conditions = 5,600 episodes, OSMesa)')
    ax.legend(ncol=5, fontsize=8, loc='upper center', markerscale=0.35)
    fig.tight_layout()
    fig.savefig(out / 'fig1_frozen_diagnostic.png')
    plt.close(fig)


def fig_success_and_heldout(out, ckpt, frozen_l3):
    rows = {(r['level'], r['subset'], r['step']): r for r in ckpt['by_level']}
    steps = sorted({r['step'] for r in ckpt['by_level']})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for column, (subset, levels) in enumerate((('d100', LEVELS), ('d025', ('L3', 'L4', 'L5')))):
        top, bottom = axes[0, column], axes[1, column]
        for k, level in enumerate(levels):
            have = [s for s in steps if (level, subset, s) in rows]
            offset = (k - len(levels) / 2) * 60
            xs = [s + offset for s in have]
            top.errorbar(xs, [rows[(level, subset, s)]['success_mean'] for s in have],
                         yerr=[rows[(level, subset, s)]['success_sd'] or 0 for s in have], color=COLORS[level],
                         marker='o', capsize=3, lw=1.6, label=level)
            bottom.errorbar(xs, [rows[(level, subset, s)]['val_loss_mean'] for s in have],
                            yerr=[rows[(level, subset, s)]['val_loss_sd'] or 0 for s in have], color=COLORS[level],
                            marker='s', capsize=3, lw=1.4, label=level)
        if subset == 'd025':
            have = [s for s in steps if ('L3', 'd100', s) in rows]
            top.plot(have, [rows[('L3', 'd100', s)]['success_mean'] for s in have], color=COLORS['L3'], ls='--', lw=1,
                     label='L3, 100% data')
        top.axhline(frozen_l3, color='k', ls=':', lw=1, label='official pi05_libero frozen, L3 (%.2f)' % frozen_l3)
        top.set_title('Closed-loop success, %s (3 seeds, 400 episodes each)' % DATA_LABEL[subset])
        top.set_ylabel('success rate')
        top.set_ylim(0.6 if subset == 'd100' else 0.85, 1.0)
        top.legend(fontsize=8, ncol=2)
        bottom.set_title('Held-out flow-matching loss, %s (200 validation episodes)' % DATA_LABEL[subset])
        bottom.set_ylabel('validation loss')
        for ax in (top, bottom):
            ax.set_xticks(steps)
            ax.set_xlabel('training step')
    fig.tight_layout()
    fig.savefig(out / 'fig3_success_and_heldout_vs_step.png')
    plt.close(fig)


def per_seed_success(ckpt):
    table = {}
    for entry in ckpt['per_run']:
        table[(entry['level'], entry['subset'], entry['step'], entry['seed'])] = entry['success']['rate']
    return table


def fig_core_finding(out, ckpt):
    seeds = per_seed_success(ckpt)
    pairs = {(p['subset'], p['step'], p['level']): p for p in ckpt['paired_vs_L3']}
    steps = sorted({p['step'] for p in ckpt['paired_vs_L3']})
    groups = [(subset, step) for subset in ('d100', 'd025') for step in steps]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    width = 0.34
    for j, level in enumerate(('L4', 'L5')):
        for i, (subset, step) in enumerate(groups):
            p = pairs.get((subset, step, level))
            if not p:
                continue
            n, b, c, d = p['pairs'], p['only_second_succeeds'], p['only_first_succeeds'], p['mean_difference']
            se = math.sqrt(max((b + c) / n - d * d, 0) / n)
            x = i + (j - 0.5) * width
            ax.bar(x, 100 * d, width, color=COLORS[level], alpha=0.85, label=level if i == 0 else None)
            ax.errorbar(x, 100 * d, yerr=196 * se, color='k', capsize=4, lw=1.2)
            dots = [100 * (seeds[(level, subset, step, s)] - seeds[('L3', subset, step, s)]) for s in (0, 1, 2)
                    if (level, subset, step, s) in seeds and ('L3', subset, step, s) in seeds]
            ax.plot([x] * len(dots), dots, 'o', mfc='white', mec='k', ms=4.5, label='per-seed difference' if i == 0 and j == 0 else None)
            label = 'p=%.3f' % p['sign_flip_p'] if p['sign_flip_p'] >= 0.001 else 'p<0.001'
            ax.text(x, 100 * d + (196 * se + 0.4) * (1 if d >= 0 else -1), label, ha='center',
                    va='bottom' if d >= 0 else 'top', fontsize=8)
    ax.axhline(0, color='k', lw=0.8)
    ax.set_ylim(-3.5, 7.5)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(['%s\nstep %dk' % (DATA_LABEL[s], st // 1000) for s, st in groups])
    ax.set_ylabel('paired success difference vs L3 (points)')
    ax.set_title('Extra context vs native instruction: L4 (+scene) and L5 (+scene, progress) minus L3\n'
                 'bars: mean over 1,200 paired (seed, task, init) episodes, 95% CI; dots: seed means')
    ax.legend(fontsize=8, loc='upper left')
    fig.tight_layout()
    fig.savefig(out / 'fig4_core_finding_paired_vs_L3.png')
    plt.close(fig)


def fig_suite_heatmap(out, ckpt, diag, step):
    rows = {(r['level'], r['subset'], r['step']): r for r in ckpt['by_level']}
    labels, matrix = [], []
    for subset, levels in (('d100', LEVELS), ('d025', ('L3', 'L4', 'L5'))):
        for level in levels:
            r = rows.get((level, subset, step))
            if r:
                labels.append('%s  %s' % (level, DATA_LABEL[subset]))
                matrix.append([r['by_suite_mean'][s] for s in SUITES] + [r['success_mean']])
    for level in ('L0', 'L3', 'L5'):
        labels.append('%s  frozen official' % level)
        matrix.append([diag['success'][s][level]['rate'] for s in SUITES] + [diag['success']['all'][level]['rate']])
    matrix = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(labels) + 1.4))
    image = ax.imshow(matrix, cmap='RdYlGn', vmin=0, vmax=1, aspect='auto')
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, '%.2f' % matrix[i, j], ha='center', va='center', fontsize=9,
                    color='white' if matrix[i, j] < 0.35 else 'black')
    ax.set_xticks(range(5))
    ax.set_xticklabels([SUITE_LABEL[s] for s in SUITES] + ['All'])
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.grid(False)
    ax.axhline(len(LEVELS) - 0.5, color='k', lw=1.5)
    ax.axhline(len(LEVELS) + 2.5, color='k', lw=1.5)
    ax.set_title('Success by suite: trained at each level (step %dk, seed mean) vs frozen official' % (step // 1000))
    fig.colorbar(image, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(out / ('fig5_suite_heatmap_step%dk.png' % (step // 1000)))
    plt.close(fig)


def fig_l0_per_task(out, step):
    rates = {}
    for run in sorted((ROOT / 'runs').glob('lad0926-ev-L0-d100-s*-k%05d-i*' % step)):
        for r in R.episodes(run).values():
            rates.setdefault((r['suite'], r['suite_task_id']), []).append(bool(r['success']))
    shared = {('libero_spatial', 7), ('libero_spatial', 9), ('libero_10', 0), ('libero_10', 1)}
    shared |= {('libero_goal', t) for t in range(10)}
    fig, ax = plt.subplots(figsize=(13, 3.8))
    x = 0
    ticks, names = [], []
    for suite in SUITES:
        for t in range(10):
            values = rates.get((suite, t), [])
            value = sum(values) / len(values) if values else float('nan')
            ax.bar(x, value, color='#e31a1c' if (suite, t) in shared else '#9e9e9e', width=0.8)
            ticks.append(x)
            names.append(str(t))
            x += 1
        ax.text(x - 5.5, 1.06, SUITE_LABEL[suite], ha='center', fontsize=10, fontweight='bold')
        x += 1
    ax.set_xticks(ticks)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel('success rate')
    ax.set_title('Trained without text (L0, 100%% data, step %dk): red = task shares its scene/layout with another '
                 'task (Goal: all 10; Spatial 7/9; LIBERO-10 0/1)' % (step // 1000), fontsize=10)
    fig.tight_layout()
    fig.savefig(out / ('fig6_l0_per_task_step%dk.png' % (step // 1000)))
    plt.close(fig)


def fig_frozen_vs_trained(out, ckpt, diag, step):
    rows = {(r['level'], r['subset'], r['step']): r for r in ckpt['by_level']}
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(LEVELS))
    frozen = [diag['success']['all'][l]['rate'] for l in LEVELS]
    trained = [rows[(l, 'd100', step)]['success_mean'] for l in LEVELS]
    ax.bar(x - 0.2, frozen, 0.4, color='#d9d9d9', edgecolor='#737373', label='official pi05_libero, frozen (text changed at inference)')
    ax.bar(x + 0.2, trained, 0.4, color=[COLORS[l] for l in LEVELS], edgecolor='k')
    ax.bar([], [], color='white', edgecolor='k', label='trained with that level (100%% data, step %dk; colored)' % (step // 1000))
    for xi, (a, b) in enumerate(zip(frozen, trained)):
        ax.text(xi - 0.2, a + 0.01, '%.2f' % a, ha='center', fontsize=8)
        ax.text(xi + 0.2, b + 0.01, '%.2f' % b, ha='center', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(LEVELS)
    ax.set_ylim(0.4, 1.12)
    ax.set_ylabel('success rate (all 40 tasks)')
    ax.set_title('Same text level at test time: frozen model vs model trained with that level')
    ax.legend(fontsize=8, loc='upper left', ncol=2)
    fig.tight_layout()
    fig.savefig(out / ('fig7_frozen_vs_trained_step%dk.png' % (step // 1000)))
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, default=ROOT / 'runs/lad0926-results/figures')
    p.add_argument('--step', type=int, default=10000, help='Checkpoint step for the per-suite and per-task figures')
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    diag = R.diagnostic('lad0926-diag4', 'lad0926-diag4b')
    ckpt = R.checkpoints()
    fig_frozen_diagnostic(a.output_dir, diag)
    fig_training_loss(a.output_dir)
    fig_success_and_heldout(a.output_dir, ckpt, diag['success']['all']['L3']['rate'])
    fig_core_finding(a.output_dir, ckpt)
    fig_suite_heatmap(a.output_dir, ckpt, diag, a.step)
    fig_l0_per_task(a.output_dir, a.step)
    fig_frozen_vs_trained(a.output_dir, ckpt, diag, a.step)
    print(json.dumps(sorted(p.name for p in a.output_dir.glob('*.png'))))


if __name__ == '__main__':
    main()
