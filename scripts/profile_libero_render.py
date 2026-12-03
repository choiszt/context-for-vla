#!/usr/bin/env python3
"""Bounded LIBERO graphics-path preflight, not a policy-quality evaluation.

Production requires NVIDIA EGL and at least 600 measured control steps. The
worker must wrap this command in a finite external timeout. Default: task 0,
initial state 0, 600 continuous measured steps followed by a fresh environment
with 20 measured steps. Each environment gets 10 settle steps first.
The optional software mode exists only for a small CPU development check and
can never emit NVIDIA_EGL_PREFLIGHT_PASS.
"""
import argparse
import collections
import datetime
import faulthandler
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import threading
import time
import traceback


CAMERAS = ("agentview", "robot0_eye_in_hand")


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(str(temporary), str(path))


def gl_identity(allow_software):
    # Called only on the environment-owning main thread, immediately after a
    # normal observation render. Never creates a new context or renders again.
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("GL identity must be queried on the main thread")
    from renderer_identity import read_renderer_identity
    result = read_renderer_identity()
    if not all(result.get(name) for name in ("GL_VENDOR", "GL_RENDERER", "GL_VERSION")):
        raise RuntimeError("No current, usable OpenGL context: " + repr(result))
    software_terms = ("llvmpipe", "softpipe", "swrast", "software", "mesa")
    text = (result["GL_VENDOR"] + " " + result["GL_RENDERER"]).lower()
    result["verified_nvidia"] = ("nvidia" in result["GL_VENDOR"].lower()
                                  and "nvidia" in result["GL_RENDERER"].lower()
                                  and not any(term in text for term in software_terms))
    if not allow_software and not result["verified_nvidia"]:
        raise RuntimeError("NVIDIA hardware rendering required; refusing fallback: " + repr(result))
    return result


class TimingProbe:
    """Inclusive, nested timers. Rows must not be summed as disjoint costs."""
    def __init__(self):
        self.totals = collections.defaultdict(float)
        self.calls = collections.Counter()
        self.camera_calls = collections.Counter()
        self.restore = []

    def wrap(self, obj, name, label):
        original = getattr(obj, name)
        own = name in vars(obj)
        previous = vars(obj).get(name)

        def measured(*args, **kwargs):
            started = time.perf_counter()
            try:
                if label == "sim.render":
                    camera = kwargs.get("camera_name", kwargs.get("camera_id", "positional"))
                    self.camera_calls[str(camera)] += 1
                return original(*args, **kwargs)
            finally:
                self.totals[label] += time.perf_counter() - started
                self.calls[label] += 1

        setattr(obj, name, measured)
        self.restore.append((obj, name, own, previous))

    def install(self, env):
        import mujoco
        from robosuite.utils import binding_utils
        for name in ("step", "forward", "render"):
            self.wrap(binding_utils.MjSim, name, "sim." + name)
        for name in ("render", "read_pixels"):
            self.wrap(binding_utils.MjRenderContext, name, "context." + name)
        for name in ("mjv_updateScene", "mjr_render", "mjr_readPixels"):
            self.wrap(mujoco, name, "mujoco." + name)
        for name in ("_pre_action", "_post_action", "_update_observables", "_get_observations"):
            self.wrap(env.env, name, "env." + name)

    def close(self):
        for obj, name, own, previous in reversed(self.restore):
            if own:
                setattr(obj, name, previous)
            else:
                delattr(obj, name)
        self.restore = []

    def summary(self, steps):
        return {name: {"calls": self.calls[name], "total_ms": seconds * 1000,
                       "ms_per_control_step": seconds * 1000 / steps if steps else None}
                for name, seconds in self.totals.items()}


class Heartbeat:
    def __init__(self):
        self.started = time.monotonic()
        self.lock = threading.Lock()
        self.state = {"phase": "imports", "lifecycle": None, "completed_steps": 0}
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def update(self, **values):
        with self.lock:
            self.state.update(values)

    def run(self):
        while not self.stop.wait(30):
            with self.lock:
                row = dict(self.state)
            row.update(event="render_preflight_heartbeat", at=utc_now(),
                       elapsed_seconds=time.monotonic() - self.started)
            print(json.dumps(row, sort_keys=True), flush=True)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)


def observation_sample(env, observation, lifecycle, step):
    import numpy as np
    row = {"at": utc_now(), "lifecycle": lifecycle, "step": step, "images": {}}
    for camera in CAMERAS:
        image = np.asarray(observation[camera + "_image"])
        if image.shape != (256, 256, 3) or image.dtype != np.uint8:
            raise RuntimeError("Unexpected camera observation: " + repr((camera, image.shape, str(image.dtype))))
        row["images"][camera] = {"shape": list(image.shape), "dtype": str(image.dtype),
                                "sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                                "min": int(image.min()), "max": int(image.max()),
                                "mean": float(image.mean())}
    for name in ("qpos", "qvel"):
        values = np.asarray(getattr(env.env.sim.data, name))
        if not np.all(np.isfinite(values)):
            raise RuntimeError("Non-finite simulator " + name)
        row[name] = values.tolist()
    return row


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openpi-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=600, help="Continuous measured steps in the first environment")
    parser.add_argument("--recreate-steps", type=int, default=20, help="Measured steps after close and recreation")
    parser.add_argument("--settle-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--allow-software", action="store_true",
                        help="Development-only; disables production pass and NVIDIA requirement")
    args = parser.parse_args()
    if args.steps < 1 or args.recreate_steps < 1 or args.settle_steps < 0:
        parser.error("Invalid lifecycle/step counts")
    if max(args.steps, args.recreate_steps) + args.settle_steps >= 1000:
        parser.error("Keep each lifecycle below the unchanged LIBERO environment horizon")
    if not args.allow_software:
        if args.steps < 600 or args.settle_steps != 10:
            parser.error("Production requires at least 600 continuous measured steps and 10 settle steps per lifecycle")
        if os.environ.get("MUJOCO_GL") != "egl" or os.environ.get("PYOPENGL_PLATFORM") != "egl":
            parser.error("Production requires MUJOCO_GL=egl and PYOPENGL_PLATFORM=egl")
    return args


def run(args, result, output, heartbeat):
    root = args.openpi_root.resolve(strict=True)
    libero = root / "third_party/libero/libero/libero"
    config = output / "libero-config"
    config.mkdir()
    write_json(config / "config.yaml", {
        "benchmark_root": str(libero), "bddl_files": str(libero / "bddl_files"),
        "init_states": str(libero / "init_files"), "datasets": str(libero.parent / "datasets"),
        "assets": str(libero / "assets")})
    os.environ["LIBERO_CONFIG_PATH"] = str(config)
    sys.path[:0] = [str(root / "third_party/libero"), str(root / "packages/openpi-client/src")]
    from libero.libero import benchmark
    spec = importlib.util.spec_from_file_location("profile_official_libero_main", root / "examples/libero/main.py")
    official = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = official
    spec.loader.exec_module(official)
    suite = benchmark.get_benchmark_dict()["libero_10"]()
    task = suite.get_task(0)
    initial_state = suite.get_task_init_states(0)[0]
    result.update(task_id=0, initial_state_id=0, task_name=task.name)
    total_steps = 0
    for lifecycle, measured_steps in enumerate((args.steps, args.recreate_steps)):
        heartbeat.update(phase="create_environment", lifecycle=lifecycle)
        row = {"lifecycle": lifecycle, "started_at": utc_now(), "status": "running", "completed_steps": 0}
        result["lifecycles"].append(row)
        write_json(output / "result.json", result)
        env = None
        probe = TimingProbe()
        latencies = []
        lifecycle_started = time.perf_counter()
        try:
            env, instruction = official._get_libero_env(task, 256, args.seed)
            env.reset()
            observation = env.set_init_state(initial_state)
            maps_path = Path("/proc/self/maps")
            if maps_path.exists():
                row["loaded_graphics_libraries"] = sorted({
                    line.split()[-1] for line in maps_path.read_text().splitlines()
                    if "/" in line.split()[-1] and any(part in Path(line.split()[-1]).name
                        for part in ("libEGL", "libGL", "libOpenGL", "libnvidia", "libOSMesa"))})
            row["diagnostic_phase"] = "query_renderer_identity"
            write_json(output / "result.json", result)
            row["renderer_before_settle"] = gl_identity(args.allow_software)
            row["diagnostic_phase"] = "settle"
            heartbeat.update(phase="settle")
            for _ in range(args.settle_steps):
                observation, _, done, _ = env.step(official.LIBERO_DUMMY_ACTION)
                if done:
                    raise RuntimeError("Dummy-action environment terminated during settling")
            row["renderer_before_measurement"] = gl_identity(args.allow_software)
            base = env.env
            row.update(instruction=instruction, camera_names=list(base.camera_names),
                       camera_heights=list(base.camera_heights), camera_widths=list(base.camera_widths),
                       control_freq=base.control_freq, control_timestep=base.control_timestep,
                       model_timestep=base.model_timestep,
                       physics_substeps_per_control_step=int(base.control_timestep / base.model_timestep))
            if tuple(base.camera_names) != CAMERAS or list(base.camera_heights) != [256, 256] or list(base.camera_widths) != [256, 256]:
                raise RuntimeError("Expected exactly the official two 256x256 cameras")
            probe.install(env)
            heartbeat.update(phase="measured_steps")
            with (output / ("lifecycle-%02d-samples.jsonl" % lifecycle)).open("x") as samples:
                for step in range(measured_steps):
                    started = time.perf_counter()
                    observation, _, done, _ = env.step(official.LIBERO_DUMMY_ACTION)
                    latencies.append(time.perf_counter() - started)
                    total_steps += 1
                    row["completed_steps"] = step + 1
                    result["completed_measured_steps"] = total_steps
                    heartbeat.update(completed_steps=total_steps, lifecycle_step=step + 1)
                    if (step + 1) % 5 == 0 or step + 1 == measured_steps:
                        sample = observation_sample(env, observation, lifecycle, step + 1)
                        samples.write(json.dumps(sample, sort_keys=True, allow_nan=False) + "\n")
                        samples.flush()
                        os.fsync(samples.fileno())
                        row["renderer_latest"] = gl_identity(args.allow_software)
                        row["nested_timings"] = probe.summary(len(latencies))
                        row["camera_render_calls"] = dict(probe.camera_calls)
                        result["updated_at"] = utc_now()
                        write_json(output / "result.json", result)
                    if done:
                        raise RuntimeError("Dummy-action environment unexpectedly terminated")
            expected_calls = {camera: measured_steps for camera in CAMERAS}
            if dict(probe.camera_calls) != expected_calls:
                raise RuntimeError("Camera render count mismatch: " + repr(dict(probe.camera_calls)))
            row["status"] = "passed"
        finally:
            row["nested_timings"] = probe.summary(len(latencies))
            row["camera_render_calls"] = dict(probe.camera_calls)
            if latencies:
                row.update(env_step_mean_ms=statistics.mean(latencies) * 1000,
                           env_step_median_ms=statistics.median(latencies) * 1000,
                           env_step_max_ms=max(latencies) * 1000,
                           env_step_total_ms=sum(latencies) * 1000)
            probe.close()
            heartbeat.update(phase="close_environment")
            if env is not None:
                env.close()
            row.update(finished_at=utc_now(), lifecycle_wall_seconds=time.perf_counter() - lifecycle_started)
            write_json(output / "result.json", result)
        print(json.dumps({"event": "render_preflight_lifecycle_complete", "lifecycle": lifecycle,
                          "steps": len(latencies), "mean_ms": row["env_step_mean_ms"]}), flush=True)
    result["status"] = "software_development_test_passed" if args.allow_software else "nvidia_egl_preflight_passed"


def main():
    args = arguments()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "result.json").exists() or (output / "libero-config").exists():
        raise RuntimeError("Use a new output directory; existing preflight evidence will not be overwritten")
    result = {"started_at": utc_now(), "status": "running", "lifecycles": [],
              "completed_measured_steps": 0, "planned_measured_steps": args.steps + args.recreate_steps,
              "planned_steps_per_lifecycle": [args.steps, args.recreate_steps],
              "settle_steps_per_lifecycle": args.settle_steps, "seed": args.seed,
              "allow_software": args.allow_software, "action_type": "official LIBERO dummy action",
              "scope": "Graphics stability/performance probe only; no policy inference or policy-quality claim",
              "timing_semantics": "Inclusive nested timers; do not sum rows. readPixels includes synchronization/waiting. Observation hashing, persistence, and GL identity checks are outside env.step timing.",
              "environment": {key: os.environ.get(key) for key in (
                  "MUJOCO_GL", "PYOPENGL_PLATFORM", "MUJOCO_EGL_DEVICE_ID", "OMP_NUM_THREADS",
                  "OPENBLAS_NUM_THREADS", "LP_NUM_THREADS", "__EGL_VENDOR_LIBRARY_FILENAMES",
                  "__GL_SHADER_DISK_CACHE", "__GL_SHADER_DISK_CACHE_PATH")}}
    write_json(output / "result.json", result)
    heartbeat = Heartbeat()
    heartbeat.thread.start()
    faulthandler.enable(all_threads=True)
    faulthandler.dump_traceback_later(60, repeat=True, exit=False)
    exit_code = 0
    try:
        run(args, result, output, heartbeat)
    except BaseException as error:
        result.update(status="failed", error_type=type(error).__name__, error=str(error))
        if result["lifecycles"] and result["lifecycles"][-1]["status"] == "running":
            result["lifecycles"][-1]["status"] = "failed"
        (output / "exception.txt").write_text(traceback.format_exc())
        traceback.print_exc()
        exit_code = 1
    finally:
        result["finished_at"] = utc_now()
        result["exit_code"] = exit_code
        write_json(output / "result.json", result)
        faulthandler.cancel_dump_traceback_later()
        heartbeat.close()
    if exit_code == 0:
        print("SOFTWARE_DEVELOPMENT_TEST_PASS" if args.allow_software else "NVIDIA_EGL_PREFLIGHT_PASS", flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
