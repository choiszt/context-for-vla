#!/usr/bin/env python3
"""Populate LIBERO-PRO's environment/background perturbation (the `_env` suites).

LIBERO-PRO's own `libero_suite_task_map.py` already registers `libero_{suite}_env` benchmark
classes for all four base suites (confirmed by `benchmark.get_benchmark_dict()`), but the git
checkout ships no bddl/init files for them (unlike `_swap`, whose data lives only on the
project's HuggingFace dataset, or `_temp_x*/_temp_y*`, which the git checkout does ship for
libero_object) -- and the upstream HuggingFace dataset (zhouxueyang/LIBERO-Pro) has zero "env"
entries either, checked 2026-09-29. Environment perturbation must be generated locally with the
repo's own code: `perturbation.EnvironmentReplacePerturbator` rewrites each task's `(:fixtures
...)`/problem-name tokens to move its goal-relevant fixture onto a different named surface (the
class hard-codes the destination to "living_room_table" -- the README's separate claim that
"replacing the environment with 'main_table' works" describes a different, uncommitted change;
this script uses the shipped code as-is and the smoke test's job is to catch a bad scene, not to
silently work around it), and the repo's own `notebooks/generate_init_states.py` then sim-samples
valid initial states for the rewritten bddl the same way the original benchmark's own
`.pruned_init` files were made (repeated OffScreenRenderEnv construction; no GPU needed).

This writes only into the isolated /tmp fork checkout this integration built
(prepare_libero_plus_envs.sh) -- never into $ROOT, never into scripts/phase0/, and it only adds
files under the already-registered-but-empty `libero_{suite}_env` directories, so it does not
touch any file the fork's own `libero_{suite}` (unperturbed) suite reads.

Usage:
    python generate_pro_env_perturbation.py --repo-root .../repos/LIBERO-PRO \\
        --config-dir .../libero-config-pro --suites libero_object --task-indices 0,1 \\
        --num-inits 3 --output-dir .../gen-log
"""
import argparse
import json
import pathlib
import subprocess
import sys

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def perturb_bddl(repo_root, suite, task_indices, out_log):
    from common import ensure_libero_config  # noqa: F401 (caller already called it; kept for direct use)
    sys.path.insert(0, str(repo_root))
    from perturbation import BDDLParser, EnvironmentReplacePerturbator
    from libero.libero import get_libero_path

    src_dir = pathlib.Path(get_libero_path("bddl_files")) / suite
    dst_dir = pathlib.Path(get_libero_path("bddl_files")) / (suite + "_env")
    dst_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = str(repo_root / "libero_ood" / "ood_environment.yaml")
    bddl_files = sorted(src_dir.glob("*.bddl"))
    if task_indices is not None:
        bddl_files = [bddl_files[i] for i in task_indices]
    written = []
    for bddl_file in bddl_files:
        content = bddl_file.read_text()
        parser = BDDLParser(content)
        perturbator = EnvironmentReplacePerturbator(parser, cfg_path)
        new_content = perturbator.perturb(task_suite_name=suite, task_name=bddl_file.stem)
        changed = new_content != content
        out_path = dst_dir / bddl_file.name
        out_path.write_text(new_content)
        written.append({"task": bddl_file.stem, "changed": changed, "path": str(out_path)})
    out_log.write_text(json.dumps(written, indent=1))
    return dst_dir, written


def generate_init_states(repo_root, suite, num_inits, camera_size):
    bddl_dir = repo_root / "libero" / "libero" / "bddl_files" / (suite + "_env")
    init_dir = repo_root / "libero" / "libero" / "init_files" / (suite + "_env")
    init_dir.mkdir(parents=True, exist_ok=True)
    script = repo_root / "notebooks" / "generate_init_states.py"
    cmd = [sys.executable, str(script), "--bddl_base_dir", str(bddl_dir), "--output_dir", str(init_dir),
           "--num_inits", str(num_inits), "--height", str(camera_size), "--width", str(camera_size)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return {"cmd": cmd, "returncode": result.returncode, "stdout_tail": result.stdout[-4000:],
            "stderr_tail": result.stderr[-4000:]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo-root", required=True, type=pathlib.Path)
    p.add_argument("--config-dir", required=True, type=pathlib.Path)
    p.add_argument("--suites", nargs="+", default=list(SUITES), choices=SUITES)
    p.add_argument("--task-indices", default="", help="comma-separated 0-based indices; empty = all 10")
    p.add_argument("--num-inits", type=int, default=3)
    p.add_argument("--camera-size", type=int, default=128)
    p.add_argument("--output-dir", required=True, type=pathlib.Path)
    args = p.parse_args()
    args.repo_root = args.repo_root.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    import os
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from common import ensure_libero_config
    ensure_libero_config(args.repo_root, args.config_dir)
    os.environ["LIBERO_CONFIG_PATH"] = str(args.config_dir)
    sys.path.insert(0, str(args.repo_root))
    # generate_init_states.py runs as a subprocess (sys.executable): it only inherits os.environ,
    # not this process's in-memory sys.path, so PYTHONPATH must carry the fork's repo root too.
    os.environ["PYTHONPATH"] = str(args.repo_root) + os.pathsep + os.environ.get("PYTHONPATH", "")

    task_indices = [int(x) for x in args.task_indices.split(",") if x != ""] or None
    report = {}
    for suite in args.suites:
        bddl_log = args.output_dir / (suite + "-bddl.json")
        dst_dir, written = perturb_bddl(args.repo_root, suite, task_indices, bddl_log)
        init_result = generate_init_states(args.repo_root, suite, args.num_inits, args.camera_size)
        report[suite] = {"bddl_written": len(written), "bddl_dir": str(dst_dir), "init_result": init_result}
        print("[%s] wrote %d bddl files, generate_init_states rc=%s" %
              (suite, len(written), init_result["returncode"]), flush=True)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=1))
    failed = [s for s, r in report.items() if r["init_result"]["returncode"] != 0]
    if failed:
        print("FAILED suites:", failed)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
