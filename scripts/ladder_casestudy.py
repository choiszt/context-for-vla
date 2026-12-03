#!/usr/bin/env python3
"""Case-study filmstrips from evaluation videos (dev host, sim runtime Python; read-only over runs/).

Each evaluation episode stores the policy's front-camera frames (one per control step, 224x224)
and a trace with the exact prompt of every policy call. `contact` writes a thumbnail grid of one
episode for choosing key moments; `film` writes paired rows (same task, initial state and noise)
at chosen control steps, labelled with outcome and the prompt the policy saw at that step.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
from pathlib import Path
import textwrap

import imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))


def locate(run, key):
    """Return (row, group directory) of the latest complete attempt of an episode key."""
    found = None
    for path in sorted((ROOT / 'runs' / run).glob('eval*/episodes.jsonl')):
        for line in path.read_bytes().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get('episode_key') == key and row.get('artifact_complete'):
                found = (row, path.parent)
    if found is None:
        raise KeyError('%s: no complete episode %s' % (run, key))
    return found


def frames(row, base):
    reader = imageio.get_reader(str(base / row['video']))
    try:
        return [frame for frame in reader]
    finally:
        reader.close()


def prompts(row, base):
    """Prompt in force at each control step, from the trace's policy_request events."""
    requests = []
    for line in (base / row['trace']).read_bytes().splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get('event') == 'policy_request':
            requests.append((event['step'], event.get('prompt', '')))
    requests.sort()

    def at(step):
        current = ''
        for start, text in requests:
            if start <= step:
                current = text
        return current
    return at


def contact(a):
    row, base = locate(a.run, a.key)
    video = frames(row, base)
    steps = list(range(0, len(video), a.every)) + [len(video) - 1]
    columns = 8
    rows = (len(steps) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 1.6, rows * 1.75))
    for ax in axes.ravel():
        ax.axis('off')
    for ax, step in zip(axes.ravel(), steps):
        ax.imshow(video[step])
        ax.set_title(str(step), fontsize=7)
    fig.suptitle('%s | %s | %s, %d steps' % (a.run, a.key, 'success' if row['success'] else 'failure', row['control_steps']),
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(a.output, dpi=110)


def film(a):
    spec = json.loads(Path(a.spec).read_text())
    steps = spec['steps']
    n_rows, n_cols = len(spec['rows']), len(steps)
    fig = plt.figure(figsize=(1.9 * n_cols + 0.3, spec.get('row_height', 2.55) * n_rows + spec.get('extra_height', 0.9)))
    grid = fig.add_gridspec(n_rows, n_cols, hspace=spec.get('hspace', 0.62), wspace=0.05, top=spec.get('top', 0.86),
                            bottom=spec.get('bottom', 0.04), left=0.02, right=0.99)
    fig.suptitle(spec['title'], fontsize=11, y=0.985)
    if spec.get('subtitle'):
        fig.text(0.5, 0.935, spec['subtitle'], ha='center', fontsize=8.5, style='italic')
    for r, item in enumerate(spec['rows']):
        row, base = locate(item['run'], item['key'])
        video = frames(row, base)
        prompt_at = prompts(row, base)
        color = '#2ca02c' if row['success'] else '#d62728'
        outcome = 'SUCCESS in %d steps' % row['control_steps'] if row['success'] else 'FAILURE (%d-step limit)' % row['control_steps']
        for c, step in enumerate(steps):
            ax = fig.add_subplot(grid[r, c])
            ended = step > len(video) - 1
            shown = min(step, len(video) - 1)
            ax.imshow(video[shown], alpha=0.35 if ended else 1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            tag = 'ended at step %d' % shown if ended else 'step %d' % shown
            ax.text(0.03, 0.97, tag, transform=ax.transAxes, ha='left', va='top', fontsize=7, color='white',
                    bbox=dict(facecolor='black', alpha=0.6, pad=1.5, lw=0))
            for spine in ax.spines.values():
                spine.set_edgecolor(color)
                spine.set_linewidth(1.6)
            if item.get('show_prompt_per_frame') and not ended:
                text = prompt_at(shown)
                if item.get('prompt_after'):
                    text = item['prompt_after'] + ' ' + text.split(item['prompt_after'], 1)[-1].strip()
                ax.text(0.5, -0.04, '\n'.join(textwrap.wrap(text, 34)[:6]), transform=ax.transAxes, ha='center', va='top',
                        fontsize=5.8, family='monospace')
            if c == 0:
                ax.annotate('%s  |  %s' % (item['label'], outcome), xy=(0, 1), xycoords='axes fraction', xytext=(0, 15),
                            textcoords='offset points', ha='left', va='bottom', fontsize=9, fontweight='bold', color=color,
                            annotation_clip=False)
                if not item.get('show_prompt_per_frame'):
                    text = prompt_at(0)
                    ax.annotate('prompt: %s' % ('"%s"' % text if text else '(empty)'), xy=(0, 1), xycoords='axes fraction',
                                xytext=(0, 3), textcoords='offset points', ha='left', va='bottom', fontsize=7.5,
                                family='monospace', annotation_clip=False)
                else:
                    ax.annotate('prompt: native instruction + Scene: ... + %s (shown under each frame)' % item.get('prompt_after', ''),
                                xy=(0, 1), xycoords='axes fraction', xytext=(0, 3), textcoords='offset points', ha='left',
                                va='bottom', fontsize=7.5, family='monospace', annotation_clip=False)
    fig.savefig(a.output, dpi=130)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    c = sub.add_parser('contact')
    c.add_argument('--run', required=True)
    c.add_argument('--key', required=True)
    c.add_argument('--every', type=int, default=20)
    c.add_argument('--output', required=True)
    f = sub.add_parser('film')
    f.add_argument('--spec', required=True, help='JSON: title, subtitle, steps, rows[{run, key, label, show_prompt_per_frame}]')
    f.add_argument('--output', required=True)
    a = p.parse_args()
    contact(a) if a.mode == 'contact' else film(a)


if __name__ == '__main__':
    main()
