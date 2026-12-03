#!/usr/bin/env python3
"""Build the LIBERO-Plus slice of a --perturbations file for run_perturbation_eval.py.

Reads the fork's own libero/libero/benchmark/task_classification.json (one entry per task in
each suite's several-thousand-task perturbed pool: {id (1-based), name, category, difficulty_level
1-5 or null}) and picks, for each of the 7 perturbation dimensions, a small deterministic sample
of task rows at the intensity levels the project notes selects for that dimension
(mild-only for Camera Viewpoints / Robot Initial States, whose aggregate success in the fork's own
README leaderboard is already near floor; low/mid/high for the other five). Sampling is "first N
by id" within each (suite, category, level) cell for reproducibility; rerun with a larger
--rows-per-cell for more statistical power, or edit LEVELS_BY_CATEGORY for different levels.

Output: a JSON list of cells (mode "benchmark") ready to concatenate with
build_libero_pro_cells.py's output and pass to run_perturbation_eval.py --perturbations.
"""
import argparse
import json
import pathlib
import re

SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')
MAX_STEPS_BY_SUITE = {'libero_spatial': 220, 'libero_object': 280, 'libero_goal': 300, 'libero_10': 520}
# Rationale (the project notes): the fork's own leaderboard reports pi0's
# aggregate (levels 1-5 pooled) success per dimension as Camera 13.8%, Robot 6.0%, Language 58.8%,
# Light 85.0%, Background 81.4%, Noise 79.0%, Layout 68.9% -- Camera/Robot are already close to
# floor pooled over all five levels, so only the two mildest levels are evaluated; the rest span
# low/mid/high.
LEVELS_BY_CATEGORY = {
    'Camera Viewpoints': (1, 2),
    'Robot Initial States': (1, 2),
    'Language Instructions': (1, 3, 5),
    'Light Conditions': (1, 3, 5),
    'Background Textures': (1, 3, 5),
    'Sensor Noise': (1, 3, 5),
    'Objects Layout': (1, 3, 5),
}


def slug(text):
    return re.sub(r'[^a-z0-9]+', '', text.lower())


def build(classification, rows_per_cell):
    cells = []
    for suite in SUITES:
        tasks = classification[suite]
        by_cat_level = {}
        for t in tasks:
            by_cat_level.setdefault((t['category'], t['difficulty_level']), []).append(t)
        for category, levels in LEVELS_BY_CATEGORY.items():
            for level in levels:
                rows = sorted(by_cat_level.get((category, level), []), key=lambda t: t['id'])[:rows_per_cell]
                if not rows:
                    print('WARNING: no %s tasks at level %s in %s' % (category, level, suite))
                for k, t in enumerate(rows):
                    cells.append({
                        'pairing_key': 'plus-%s-%s-lvl%d-row%d-id%d' % (suite, slug(category), level, k, t['id']),
                        'mode': 'benchmark', 'suite': suite, 'task_id': t['id'] - 1, 'init_index': 0,
                        'max_steps': MAX_STEPS_BY_SUITE[suite], 'family': 'libero_plus',
                        'base_suite': suite, 'category': category, 'difficulty_level': level,
                        'task_name': t['name'], 'vocab_check': 'fail'})
    return cells


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--classification', required=True, type=pathlib.Path,
                   help='.../LIBERO-plus/libero/libero/benchmark/task_classification.json')
    p.add_argument('--rows-per-cell', type=int, default=3)
    p.add_argument('--output', required=True, type=pathlib.Path)
    args = p.parse_args()
    classification = json.loads(args.classification.read_text())
    cells = build(classification, args.rows_per_cell)
    args.output.write_text(json.dumps(cells, indent=1))
    by_dim = {}
    for c in cells:
        by_dim[c['category']] = by_dim.get(c['category'], 0) + 1
    print('cells:', len(cells), 'by dimension:', by_dim)


if __name__ == '__main__':
    main()
