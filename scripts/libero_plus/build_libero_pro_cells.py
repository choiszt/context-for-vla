#!/usr/bin/env python3
"""Build the LIBERO-PRO slice of a --perturbations file for run_perturbation_eval.py.

Two families, both "mode": "direct" (LIBERO-PRO does not register these as benchmark suites the
way it does `_swap`/`_temp`, or -- for `_env` -- ships no data for them at all; see
the project notes):

  * position: initial-position displacement, libero_object only (the only suite the fork's git
    checkout ships pre-generated `_temp_x*`/`_temp_y*` bddl+init files for; the upstream
    HuggingFace dataset does not cover the other three either -- checked 2026-09-29), at
    --magnitudes (default the paper's own reproduction guide's x0.1/x0.3/x0.5).
  * environment: all four suites' `_env` bddl+init files this integration generates itself
    (generate_pro_env_perturbation.py) -- run that first for every suite/task you want a cell
    for; this builder only emits a cell for a (suite, task) pair that already has both a bddl and
    a .pruned_init file on disk, and warns about anything requested but missing.

Output: a JSON list of cells, meant to be concatenated with build_libero_plus_cells.py's output.
"""
import argparse
import json
import pathlib

SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')
MAX_STEPS_BY_SUITE = {'libero_spatial': 220, 'libero_object': 280, 'libero_goal': 300, 'libero_10': 520}
DEFAULT_MAGNITUDES = ('x0.1', 'x0.3', 'x0.5')


def _num_states(init_path):
    import torch
    return len(torch.load(str(init_path)))


def position_cells(repo_root, magnitudes, max_inits):
    """One cell per (magnitude, task, init_index in range(min(available, max_inits)))."""
    cells = []
    bddl_root = repo_root / 'libero' / 'libero' / 'bddl_files'
    init_root = repo_root / 'libero' / 'libero' / 'init_files'
    for mag in magnitudes:
        suite_dir = 'libero_object_temp_' + mag
        bddl_dir, init_dir = bddl_root / suite_dir, init_root / suite_dir
        if not bddl_dir.is_dir():
            print('WARNING: missing %s' % bddl_dir)
            continue
        for bddl_path in sorted(bddl_dir.glob('*.bddl')):
            init_path = init_dir / (bddl_path.stem + '.pruned_init')
            if not init_path.is_file():
                print('WARNING: no init states for %s' % bddl_path)
                continue
            available = _num_states(init_path)
            used = min(available, max_inits) if max_inits else available
            print('position %s %s: %d available, using %d' % (mag, bddl_path.stem, available, used))
            for idx in range(used):
                cells.append({
                    'pairing_key': 'pro-position-object-%s-%s-i%02d' % (mag, bddl_path.stem, idx),
                    'mode': 'direct', 'bddl_path': str(bddl_path), 'init_path': str(init_path),
                    'init_index': idx, 'max_steps': MAX_STEPS_BY_SUITE['libero_object'],
                    'family': 'libero_pro_position', 'base_suite': 'libero_object', 'magnitude': mag,
                    'task_name': bddl_path.stem, 'vocab_check': 'fail'})
    return cells


def environment_cells(repo_root, suites, max_inits):
    """One cell per (suite, task, init_index in range(min(available, max_inits)))."""
    cells = []
    bddl_root = repo_root / 'libero' / 'libero' / 'bddl_files'
    init_root = repo_root / 'libero' / 'libero' / 'init_files'
    for suite in suites:
        suite_dir = suite + '_env'
        bddl_dir, init_dir = bddl_root / suite_dir, init_root / suite_dir
        if not bddl_dir.is_dir():
            print('WARNING: missing %s (run generate_pro_env_perturbation.py first)' % bddl_dir)
            continue
        for bddl_path in sorted(bddl_dir.glob('*.bddl')):
            init_path = init_dir / (bddl_path.stem + '.pruned_init')
            if not init_path.is_file():
                print('WARNING: no init states for %s' % bddl_path)
                continue
            available = _num_states(init_path)
            used = min(available, max_inits) if max_inits else available
            print('environment %s %s: %d available, using %d' % (suite, bddl_path.stem, available, used))
            for idx in range(used):
                cells.append({
                    'pairing_key': 'pro-environment-%s-%s-i%02d' % (suite, bddl_path.stem, idx),
                    'mode': 'direct', 'bddl_path': str(bddl_path), 'init_path': str(init_path),
                    'init_index': idx, 'max_steps': MAX_STEPS_BY_SUITE[suite],
                    'family': 'libero_pro_environment', 'base_suite': suite, 'task_name': bddl_path.stem,
                    # Legitimately renames a goal region embedding the source table's name (e.g.
                    # main_table_stove_front_region -> living_room_...); see the project notes.
                    'vocab_check': 'warn'})
    return cells


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--repo-root', required=True, type=pathlib.Path)
    p.add_argument('--magnitudes', nargs='+', default=list(DEFAULT_MAGNITUDES))
    p.add_argument('--environment-suites', nargs='+', default=list(SUITES), choices=SUITES)
    p.add_argument('--position-max-inits', type=int, default=0, help='0 = use every available init state')
    p.add_argument('--environment-max-inits', type=int, default=0, help='0 = use every available init state')
    p.add_argument('--output', required=True, type=pathlib.Path)
    args = p.parse_args()
    repo_root = args.repo_root.resolve()
    cells = position_cells(repo_root, args.magnitudes, args.position_max_inits)
    cells += environment_cells(repo_root, args.environment_suites, args.environment_max_inits)
    args.output.write_text(json.dumps(cells, indent=1))
    by_family = {}
    for c in cells:
        by_family[c['family']] = by_family.get(c['family'], 0) + 1
    print('cells:', len(cells), 'by family:', by_family)


if __name__ == '__main__':
    main()
