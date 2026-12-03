#!/usr/bin/env python3
"""Regenerate training_object_vocab.json: the goal-referenced object/site names across the 40
original LIBERO tasks (the ladder training corpus), via the exact same semantic extraction
(common.goal_entity_names, i.e. domain.parsed_problem['goal_state']) the smoke test and eval
harness use to flag a perturbation that renamed a goal entity. Read-only against the project's
existing vendored upstream LIBERO and its already-built sim venv -- nothing is installed or
modified there.

Run with the project's existing sim venv, e.g.:
    LIBERO_CONFIG_PATH=/tmp/.../libero-config-vanilla-readonly \\
    PYTHONPATH="$ROOT/third_party/openpi/third_party/libero:$ROOT/scripts:$ROOT/scripts/libero_plus" \\
    MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \\
    /tmp/context-vla-runtime-20260918/sim/bin/python scripts/libero_plus/extract_training_vocab.py \\
        --repo-root $ROOT/third_party/openpi/third_party/libero --config-dir /tmp/.../libero-config-vanilla-readonly
"""
import argparse
import json
import pathlib

SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--repo-root', required=True, type=pathlib.Path)
    p.add_argument('--config-dir', required=True, type=pathlib.Path)
    p.add_argument('--output', type=pathlib.Path, default=pathlib.Path(__file__).with_name('training_object_vocab.json'))
    args = p.parse_args()

    import os
    os.environ.setdefault('MUJOCO_GL', 'osmesa')
    os.environ.setdefault('PYOPENGL_PLATFORM', 'osmesa')
    from common import ensure_libero_config, goal_entity_names
    ensure_libero_config(args.repo_root, args.config_dir)
    os.environ['LIBERO_CONFIG_PATH'] = str(args.config_dir)

    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    bd = benchmark.get_benchmark_dict()
    vocab = set()
    for suite in SUITES:
        b = bd[suite](task_order_index=0)
        for i in range(b.get_num_tasks()):
            task = b.get_task(i)
            import os as _os
            from libero.libero import get_libero_path
            bddl_path = _os.path.join(get_libero_path('bddl_files'), task.problem_folder, task.bddl_file)
            env = OffScreenRenderEnv(bddl_file_name=bddl_path, camera_heights=64, camera_widths=64)
            try:
                env.reset()
                names = goal_entity_names(env.env)
            finally:
                env.close()
            vocab.update(names)
            print(suite, i, task.name, '->', names)
    args.output.write_text(json.dumps(sorted(vocab), indent=1) + '\n')
    print('TOTAL VOCAB SIZE', len(vocab), '->', args.output)


if __name__ == '__main__':
    main()
