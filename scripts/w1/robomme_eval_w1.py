#!/usr/bin/env python3
"""RoboMME closed-loop evaluation runner (Context-for-VLA).

Runs in the RoboMME runtime (/tmp/context-vla-runtime-20260929/robomme, Python 3.11) and talks to a policy
server over the openpi websocket protocol (msgpack-numpy from
the pin's openpi-client, see --openpi-client-src). Vulkan (VK_ICD_FILENAMES etc.) must be set before start,
e.g. by robomme_vulkan_env.sh.

Official MME-VLA protocol (robomme_policy_learning@ecf086c examples/robomme/eval.py + env_runner.py):
  * split "test", 50 episodes per task, env seed/difficulty from env_metadata; a fresh env per episode
    (BenchmarkEnvBuilder(..., action_space="joint_angle", max_steps=1300).make_env_for_episode, one reset;
    resetting an instance twice is not reproducible in RoboMME);
  * prompt = info["task_goal"][0]; state = 7 joints + first finger width (float32 [8]); images = last
    front/wrist frames (uint8 256x256x3); symbolic variants send the latest info["<type>_online"] oracle text
    as both simple_subgoal and grounded_subgoal;
  * one request whenever the plan is empty; the first 16 of the 20 returned actions are executed
    (absolute joints + gripper +-1); after each env.step: count += 1; count > max_steps -> "timeout";
    terminated/truncated -> info["status"] (success / fail / timeout); env exception -> "error".
Per-episode server "reset" gives the MME-VLA noise stream (rng = key(seed), one split per chunk).

Text conditions: --condition {I,I+M,I+P,I+PM,N} builds the
prompt at the start of every action chunk with scripts/w1/robomme_context.py (the same generator as the training
release; it is updated after reset and after every env.step) and records each chunk's prompt, progress and memory
(--context-every-step also records the fields of every frame, for the release consistency audit). N needs the
PaliGemma tokenizer (--tokenizer, sentencepiece via --pylib) and the per-task null template of the training release
(--null-spec <release>/manifest.json). Noise pairing: --noise-seed-mode fixed
(MME-VLA: every episode resets the server rng to --seed) or episode (seed from sha256(seed, task, episode)); both are
independent of the condition, so conditions see identical noise per (episode, chunk).
Additional text conditions: --condition also accepts
{D0,D25,D50,D100} (fixed-length information dose; needs --null-spec pointing at a manifest with a dose_template),
{C,C+PM} (imperative online subgoal, read live from info["simple_subgoal_online"]; C+PM is length-guarded and
records context.chunk_guard) and I+PM-KV (key-value serialization of I+PM). --context-every-step additionally
records context.step_subgoal (parallel to step_fields, never changing its shape) for the online/offline
agreement audit. The original 5 conditions' behaviour is unchanged.
Runner-side performance knobs (for multi-runner GPU contention, off by default): --torch-threads, --cpu-affinity,
--cuda-blocking-sync (primary CUDA context without spin-waiting), --render-readback host (Vulkan-to-host picture
download instead of CUDA interop + torch.cuda.synchronize), --obs-mode (e.g. rgb+segmentation; drops the unused
depth readback). Every episode records process CPU seconds and cgroup CPU-throttling deltas.

Outputs under --out: episodes/<task>/ep<NNN>.json (atomic; resumable, "error" episodes are re-run),
episodes/<task>/ep<NNN>.npz (actions, states, per-step timings), videos/<task>_ep<NNN>_<outcome>.mp4
(--video first|all|none), runner-<id>.json. Aggregate with --summarize <out>.
"""
from __future__ import annotations

import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import hashlib
import json
import os
import pathlib
import socket
import sys
import time
import traceback

PROTOCOL = "robomme-eval-v1"
CONTROL_KEY = "_context_vla"
TASKS = ["BinFill", "StopCube", "PickXtimes", "SwingXtimes", "ButtonUnmask", "VideoUnmask", "VideoUnmaskSwap",
         "ButtonUnmaskSwap", "PickHighlight", "VideoRepick", "VideoPlaceButton", "VideoPlaceOrder", "MoveCube",
         "InsertPeg", "PatternLock", "RouteStick"]  # their TASK_NAME_LIST order
TASK_WITH_VIDEO_DEMO = {"VideoUnmask", "VideoUnmaskSwap", "VideoPlaceButton", "VideoPlaceOrder", "VideoRepick",
                        "MoveCube", "InsertPeg", "PatternLock", "RouteStick"}
DONE = {"success", "fail", "timeout"}
STALL_S = 1.0


def parse_episodes(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return sorted(set(out))


def atomic_json(path: pathlib.Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-%d" % os.getpid())
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n")
    os.replace(tmp, path)


def stats_ms(xs) -> dict:
    import numpy as np
    if len(xs) == 0:
        return {"n": 0}
    a = np.asarray(xs, dtype=np.float64) * 1000.0
    return {"n": int(a.size), "mean_ms": round(float(a.mean()), 3), "median_ms": round(float(np.median(a)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3), "max_ms": round(float(a.max()), 3),
            "total_s": round(float(a.sum()) / 1000.0, 3), "over_1s": int((a > 1000.0 * STALL_S).sum())}


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class ServerGone(RuntimeError):
    pass


class PolicyClient:
    """openpi websocket protocol with bounded waits, instance-ID and protocol checks."""

    def __init__(self, args, msgpack_numpy):
        self.args, self.mp = args, msgpack_numpy
        self.ws = None
        self.metadata = None

    def _port(self) -> int:
        if self.args.port:
            return self.args.port
        deadline = time.time() + self.args.connect_timeout
        while time.time() < deadline:
            if self.args.server_pid and not pid_alive(self.args.server_pid):
                raise ServerGone("policy server pid %d exited before publishing a port" % self.args.server_pid)
            try:
                return int(json.loads(pathlib.Path(self.args.port_file).read_text())["port"])
            except (FileNotFoundError, ValueError, KeyError):
                time.sleep(2)
        raise ServerGone("no port file after %ss: %s" % (self.args.connect_timeout, self.args.port_file))

    def connect(self):
        from websockets.sync.client import connect
        port = self._port()
        deadline = time.time() + self.args.connect_timeout
        last = None
        while time.time() < deadline:
            if self.args.server_pid and not pid_alive(self.args.server_pid):
                raise ServerGone("policy server pid %d exited" % self.args.server_pid)
            try:
                self.ws = connect("ws://%s:%d" % (self.args.host, port), compression=None, max_size=None,
                                  open_timeout=30)
                break
            except Exception as e:  # server not ready yet
                last = e
                time.sleep(2)
        else:
            raise ServerGone("could not connect to %s:%d: %r" % (self.args.host, port, last))
        self.metadata = self.mp.unpackb(self.ws.recv(timeout=120))
        cv = self.metadata.get("context_vla", {})
        if cv.get("protocol") != PROTOCOL:
            raise ServerGone("server protocol %r != %r" % (cv.get("protocol"), PROTOCOL))
        if self.args.expect_instance and cv.get("instance_id") != self.args.expect_instance:
            raise ServerGone("server instance %r != expected %r (port collision?)" % (cv.get("instance_id"),
                                                                                      self.args.expect_instance))

    def call(self, obs: dict) -> dict:
        if self.ws is None:
            self.connect()
        try:
            self.ws.send(self.mp.packb(obs))
            resp = self.ws.recv(timeout=self.args.request_timeout)
        except Exception as e:
            self.close()
            if self.args.server_pid and not pid_alive(self.args.server_pid):
                raise ServerGone("policy server died: %r" % e) from e
            raise
        if isinstance(resp, str):
            self.close()
            raise RuntimeError("server exception:\n" + resp[-4000:])
        out = self.mp.unpackb(resp)
        if isinstance(out, dict) and "error" in out:
            raise RuntimeError("server refused request: %s %s" % (out["error"], out.get("context_audit")))
        return out

    def close(self):
        try:
            if self.ws is not None:
                self.ws.close()
        finally:
            self.ws = None


def install_render_backend(backend: str, obs_mode: str | None = None):
    """BenchmarkEnvBuilder does not expose ManiSkill's render_backend; inject it (SAPIEN_RENDER_DEVICE is ignored)."""
    import gymnasium as gym
    orig = gym.make

    def _make(*a, **k):
        k.setdefault("render_backend", backend)
        if obs_mode:
            k["obs_mode"] = obs_mode
        return orig(*a, **k)

    gym.make = _make


def cuda_primary_ctx_blocking_sync() -> str:
    """Make the primary CUDA context block (not spin) in synchronize calls. Must run before any CUDA context exists."""
    import ctypes
    lib = ctypes.CDLL("libcuda.so.1")
    rc = lib.cuInit(0)
    dev = ctypes.c_int()
    rc = rc or lib.cuDeviceGet(ctypes.byref(dev), 0)
    fn = getattr(lib, "cuDevicePrimaryCtxSetFlags_v2", None) or getattr(lib, "cuDevicePrimaryCtxSetFlags")
    rc = rc or fn(dev, 0x04)  # CU_CTX_SCHED_BLOCKING_SYNC
    return "ok" if rc == 0 else "cuda error %d" % rc


def use_host_readback() -> str:
    """Render on the GPU (Vulkan) but download pictures to host memory instead of CUDA interop tensors."""
    import mani_skill.envs.sapien_env as se
    import torch
    orig = se.parse_sim_and_render_backend

    def parse(sim_backend, render_backend):
        info = orig(sim_backend, render_backend)
        if info.render_backend == "sapien_cuda":
            info.render_backend = "sapien_cuda_host_readback"  # only render_camera.get_picture checks this string
        return info

    se.parse_sim_and_render_backend = parse
    torch.cuda.synchronize = lambda *a, **k: None  # nothing CUDA-side remains to wait for in this process
    return "patched"


def cgroup_cpu() -> dict:
    """CPU usage/throttling counters of this container (cgroup v2 or v1) and this process."""
    import resource
    out = {"proc_cpu_s": sum(resource.getrusage(resource.RUSAGE_SELF)[:2])}
    for path in ("/sys/fs/cgroup/cpu.stat", "/sys/fs/cgroup/cpu,cpuacct/cpu.stat", "/sys/fs/cgroup/cpu/cpu.stat"):
        try:
            for line in open(path):
                k, v = line.split()
                if k in ("nr_periods", "nr_throttled", "throttled_usec", "throttled_time", "usage_usec"):
                    out[k] = int(v)
            out["cgroup_file"] = path
            break
        except (OSError, ValueError):
            continue
    return out


def cpu_delta(a: dict, b: dict) -> dict:
    return {k: round(b[k] - a[k], 3) if isinstance(b.get(k), float) else b[k] - a[k]
            for k in b if k in a and isinstance(b[k], (int, float))}


def episode_seed(args, task: str, ep: int) -> int:
    if args.noise_seed_mode == "fixed":
        return int(args.seed)
    return int(hashlib.sha256(("%d:%s:%d" % (args.seed, task, ep)).encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


def load_context(args):
    """Import scripts/w1/robomme_context.py (and a PaliGemma counter + per-task null/dose template for N /
    D0-D100). The additional conditions: D0/D25/D50/D100/C/C+PM/I+PM-KV go through
    ctxmod.ALL_CONDITIONS instead of the original CONDITIONS; the original 5 conditions' branch is unchanged."""
    if not args.condition:
        return None, None, None, None
    for d in [args.context_dir, str(pathlib.Path(__file__).resolve().parent),
              ("$CVLA_ROOT/scripts/w1").replace("$CVLA_ROOT", CVLA_ROOT)]:
        if d and (pathlib.Path(d) / "robomme_context.py").exists():
            sys.path.insert(0, d)
            break
    import robomme_context as ctxmod
    all_conditions = getattr(ctxmod, "ALL_CONDITIONS", ctxmod.CONDITIONS)
    if args.condition not in all_conditions:
        raise SystemExit("unknown --condition %s" % args.condition)
    dose_conditions = getattr(ctxmod, "DOSE_CONDITIONS", ())
    counter, null_specs, dose_specs = None, None, None
    needs_tokenizer = args.condition == "N" or args.condition in dose_conditions or args.condition == "C+PM"
    if needs_tokenizer:
        if args.pylib:
            sys.path.insert(0, args.pylib)
        counter = ctxmod.PaligemmaCounter(args.tokenizer)
    if args.condition == "N" or args.condition in dose_conditions:
        if not args.null_spec:
            raise SystemExit("--condition %s needs --null-spec (release manifest.json with null_template%s)"
                             % (args.condition, "/dose_template" if args.condition in dose_conditions else ""))
        spec = json.loads(pathlib.Path(args.null_spec).read_text())
        null_specs = spec.get("null_template", spec)
        if args.condition in dose_conditions:
            dose_specs = spec.get("dose_template")
            if not dose_specs:
                raise SystemExit("--null-spec file has no dose_template (needed for --condition %s)" % args.condition)
    return ctxmod, counter, null_specs, dose_specs


class RenderTimer:
    """Times every sensor render (update_render + capture + readback) of one env."""

    def __init__(self, unwrapped):
        self.calls, self.seconds = 0, 0.0
        orig = unwrapped._get_obs_sensor_data

        def timed(*a, **k):
            t = time.perf_counter()
            try:
                return orig(*a, **k)
            finally:
                self.seconds += time.perf_counter() - t
                self.calls += 1

        unwrapped._get_obs_sensor_data = timed

    def take(self):
        out = (self.calls, self.seconds)
        self.calls, self.seconds = 0, 0.0
        return out


class Video:
    def __init__(self, path: pathlib.Path, fps: int = 30):
        import imageio
        path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = path.with_name(path.stem + ".partial.mp4")
        self.path = path
        self.writer = imageio.get_writer(str(self.tmp), fps=fps, codec="libx264", macro_block_size=1,
                                         ffmpeg_log_level="error")
        self.frames = 0

    def add(self, front, wrist, demo=False):
        import cv2
        import numpy as np
        frame = np.hstack([np.asarray(front), np.asarray(wrist)]).astype(np.uint8)
        if demo:
            frame = frame.copy()
            cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), (255, 0, 0), 10)
        self.writer.append_data(frame)
        self.frames += 1

    def close(self, final_name: str | None = None):
        self.writer.close()
        target = self.path.with_name(final_name) if final_name else self.path
        os.replace(self.tmp, target)
        return target


def pack_state(joint_state, gripper_state):
    import numpy as np
    return np.concatenate([np.asarray(joint_state, dtype=np.float32).reshape(-1)[:7],
                           np.asarray(gripper_state, dtype=np.float32).reshape(-1)[:1]]).astype(np.float32)


def run_episode(builder, task, ep, args, client, out_dir: pathlib.Path, record_video: bool,
                ctxmod=None, counter=None, null_specs=None, dose_specs=None) -> dict:
    import numpy as np
    noise_seed = episode_seed(args, task, ep)
    rec: dict = {"task": task, "episode": ep, "dataset": args.dataset, "seed_model": args.seed,
                 "noise_seed": noise_seed, "noise_seed_mode": args.noise_seed_mode, "condition": args.condition,
                 "variant_subgoal": args.subgoal, "max_steps": args.max_steps, "exec_horizon": args.exec_horizon,
                 "host": socket.gethostname(), "pid": os.getpid(), "started_unix": time.time(),
                 "outcome": "error"}
    cpu0 = cgroup_cpu()
    ctx = None
    chunk_prompts, chunk_fields, step_fields, chunk_guard, step_subgoal = [], [], [], [], []
    env = video = None
    t_episode = time.perf_counter()
    actions, states, step_s, render_s, render_calls = [], [], [], [], []
    chunk_rpc_s, chunk_server_ms, chunk_start, chunk_subgoal, audits = [], [], [], [], []
    try:
        seed, difficulty = builder.resolve_episode(ep)
        rec.update(env_seed=seed, difficulty=difficulty)
        t = time.perf_counter()
        env = builder.make_env_for_episode(ep)
        rec["make_s"] = round(time.perf_counter() - t, 3)
        u = env.unwrapped
        be = u.backend
        rec["render"] = {"backend": be.render_backend, "device": str(be.render_device)}
        if args.render == "gpu" and (be.render_device is None or not be.render_device.is_cuda()):
            raise RuntimeError("gpu rendering requested but ManiSkill uses %s (software fallback refused)"
                               % be.render_device)
        timer = RenderTimer(u)
        t = time.perf_counter()
        obs, info = env.reset()
        rec["reset_s"] = round(time.perf_counter() - t, 3)
        c, s = timer.take()
        n_reset = len(obs["front_rgb_list"])
        rec["reset_frames"] = n_reset
        rec["reset_render"] = {"calls": c, "seconds": round(s, 3)}
        goals = info.get("task_goal")
        prompt = goals[0] if isinstance(goals, (list, tuple)) else str(goals)
        rec["task_goal"] = prompt
        if record_video:
            video = Video(out_dir / "videos" / ("%s_ep%03d.mp4" % (task, ep)), fps=args.video_fps)
            demo_task = task in TASK_WITH_VIDEO_DEMO
            for i in range(n_reset):
                video.add(obs["front_rgb_list"][i], obs["wrist_rgb_list"][i], demo=demo_task and i < n_reset - 1)
        img, wrist = obs["front_rgb_list"][-1], obs["wrist_rgb_list"][-1]
        rec["reset_frame_sha256"] = {k: hashlib.sha256(np.ascontiguousarray(np.asarray(v)).tobytes()).hexdigest()[:16]
                                     for k, v in (("front", img), ("wrist", wrist))}
        state = pack_state(obs["joint_state_list"][-1], obs["gripper_state_list"][-1])
        states.append(state)
        last_info = info
        if ctxmod is not None:
            ctx = ctxmod.EpisodeContext(task, env)
            ctx.update()
            if args.context_every_step:
                step_fields.append(ctx.fields())
                # additional conditions only: parallel array, never changes step_fields' existing (progress, memory) shape,
                # so any existing consumer of step_fields is unaffected.
                step_subgoal.append(ctxmod.current_subgoal(last_info) if hasattr(ctxmod, "current_subgoal") else None)
        key = "%s/%s/ep%03d/seed%d/%s" % (args.run_tag, task, ep, noise_seed, args.condition or "native")
        client.call({CONTROL_KEY: {"protocol": PROTOCOL, "command": "reset", "episode_key": key, "seed": noise_seed}})
        plan = collections.deque()
        count, chunk, outcome, status = 0, 0, None, None
        while True:
            if not plan:
                chunk_prompt = prompt
                if ctx is not None:
                    progress, memory = ctx.fields()
                    # additional conditions: C/C+PM need the benchmark's own online
                    # subgoal (current_subgoal reads last_info, exactly like the pre-existing --subgoal
                    # mechanism below, but bakes it into the single `prompt` text instead of a side channel);
                    # C+PM is always length-guarded (subgoal_pm_prompt_guarded), the other conditions unchanged.
                    if args.condition == "C+PM":
                        w2_subgoal = ctxmod.current_subgoal(last_info)
                        chunk_prompt, guard_fired, dropped = ctxmod.subgoal_pm_prompt_guarded(
                            prompt, w2_subgoal, progress, memory, task, counter)
                        chunk_guard.append({"fired": guard_fired, "dropped": dropped})
                    else:
                        w2_subgoal = ctxmod.current_subgoal(last_info) if args.condition == "C" else None
                        chunk_prompt = ctxmod.render_prompt(args.condition, prompt, progress, memory, counter,
                                                            (null_specs or {}).get(task), task=task,
                                                            episode_id="%s-ep%03d" % (task, ep), subgoal=w2_subgoal,
                                                            dose_spec=(dose_specs or {}).get(task))
                    chunk_prompts.append(chunk_prompt)
                    chunk_fields.append((progress, memory))
                element = {"observation/image": np.asarray(img), "observation/wrist_image": np.asarray(wrist),
                           "observation/state": state, "prompt": chunk_prompt}
                subgoal = None
                if args.subgoal:
                    subgoal = last_info.get(args.subgoal + "_online")
                    element["simple_subgoal"] = subgoal
                    element["grounded_subgoal"] = subgoal
                element[CONTROL_KEY] = {"protocol": PROTOCOL, "command": "infer", "episode_key": key,
                                        "chunk_index": chunk, "step": count, "task": task, "episode": ep}
                t = time.perf_counter()
                resp = client.call(element)
                chunk_rpc_s.append(time.perf_counter() - t)
                acts = np.asarray(resp["actions"], dtype=np.float64)
                if acts.ndim != 2 or acts.shape[0] < args.exec_horizon or acts.shape[1] < 8 or not np.all(np.isfinite(acts)):
                    raise RuntimeError("bad action chunk shape/values %s" % (acts.shape,))
                chunk_server_ms.append(float((resp.get("server_timing") or {}).get("infer_ms", float("nan"))))
                chunk_start.append(count)
                chunk_subgoal.append(subgoal)
                if chunk == 0 or len(audits) < 2:
                    audits.append(resp.get("context_audit"))
                plan.extend(acts[: args.exec_horizon, :8])
                chunk += 1
            action = plan.popleft()
            t = time.perf_counter()
            obs, _, terminated, truncated, info = env.step(action)
            step_s.append(time.perf_counter() - t)
            c, s = timer.take()
            render_calls.append(c)
            render_s.append(s)
            actions.append(np.asarray(action, dtype=np.float32))
            count += 1
            status = (info or {}).get("status")
            if obs is None or status == "error":
                rec["error"] = (info or {}).get("error_message", "env returned no observation")
                outcome = "error"
                break
            if count > args.max_steps:  # their eval.py order: checked before the stop flag
                outcome = "timeout"
                break
            img, wrist = obs["front_rgb_list"][-1], obs["wrist_rgb_list"][-1]
            state = pack_state(obs["joint_state_list"][-1], obs["gripper_state_list"][-1])
            states.append(state)
            last_info = info
            if ctx is not None:
                ctx.update()
                if args.context_every_step:
                    step_fields.append(ctx.fields())
                    step_subgoal.append(ctxmod.current_subgoal(last_info) if hasattr(ctxmod, "current_subgoal") else None)
            if video is not None:
                video.add(img, wrist)
            if bool(np.asarray(terminated).any()) or bool(np.asarray(truncated).any()):
                outcome = status
                break
        rec["outcome"] = outcome if outcome in DONE or outcome == "error" else "unknown:%s" % outcome
        rec["success"] = outcome == "success"
        rec["last_status"] = status
        rec["steps"] = count
        rec["chunks"] = chunk
        try:
            client.call({CONTROL_KEY: {"protocol": PROTOCOL, "command": "end", "episode_key": key}})
        except Exception:
            pass
    except ServerGone:
        raise
    except Exception as e:
        rec["outcome"] = "error"
        rec["error"] = "%s: %s" % (type(e).__name__, e)
        rec["traceback"] = traceback.format_exc()[-6000:]
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
    rec["timing"] = {"env_step": stats_ms(step_s), "render_in_step": stats_ms(render_s),
                     "nonrender_step": stats_ms([a - b for a, b in zip(step_s, render_s)]),
                     "rpc_per_chunk": stats_ms(chunk_rpc_s),
                     "server_infer_ms_mean": (round(float(np.nanmean(chunk_server_ms)), 3) if chunk_server_ms else None),
                     "renders_per_step": (round(float(np.mean(render_calls)), 3) if render_calls else None),
                     "wall_s": round(time.perf_counter() - t_episode, 3)}
    rec["context_audit"] = audits
    rec["cpu"] = cpu_delta(cpu0, cgroup_cpu())
    if ctxmod is not None:
        uniq = list(dict.fromkeys(chunk_prompts))
        rec["context"] = {"version": ctxmod.VERSION, "module_sha256": ctxmod.module_sha256(),
                          "condition": args.condition, "chunk_step": chunk_start[:len(chunk_prompts)],
                          "prompts_unique": uniq, "chunk_prompt_index": [uniq.index(x) for x in chunk_prompts],
                          "chunk_fields": chunk_fields, "warnings": (ctx.warnings if ctx else [])[:20],
                          "step_fields": step_fields if args.context_every_step else None,
                          "step_subgoal": step_subgoal if args.context_every_step else None,  # additional conditions only
                          "tokenizer_sha256": getattr(counter, "sha256", None),
                          # additional conditions only: C+PM's length-guard record, one
                          # entry per chunk ({"fired": bool, "dropped": {"memory": n, "progress": n}}).
                          "chunk_guard": chunk_guard if args.condition == "C+PM" else None}
    rec["finished_unix"] = time.time()
    if video is not None:
        try:
            rec["video"] = str(video.close("%s_ep%03d_%s.mp4" % (task, ep, rec["outcome"].replace(":", "-"))))
            rec["video_frames"] = video.frames
        except Exception as e:
            rec["video_error"] = repr(e)
    if args.save_trace and actions:
        npz = out_dir / "episodes" / task / ("ep%03d.npz" % ep)
        npz.parent.mkdir(parents=True, exist_ok=True)
        tmp = npz.with_name(npz.stem + ".partial.npz")
        np.savez_compressed(tmp, actions=np.stack(actions), states=np.stack(states),
                            step_ms=np.asarray(step_s) * 1000, render_ms=np.asarray(render_s) * 1000,
                            render_calls=np.asarray(render_calls), chunk_start=np.asarray(chunk_start),
                            chunk_rpc_ms=np.asarray(chunk_rpc_s) * 1000, chunk_server_ms=np.asarray(chunk_server_ms),
                            chunk_subgoal=np.asarray([str(x) for x in chunk_subgoal]),
                            chunk_prompt=np.asarray([str(x) for x in chunk_prompts]))
        os.replace(tmp, npz)
        rec["trace"] = str(npz)
    return rec


def summarize(out: pathlib.Path) -> dict:
    import numpy as np
    recs = [json.loads(p.read_text()) for p in sorted(out.glob("episodes/*/ep*.json"))]
    per_task = collections.OrderedDict()
    for t in TASKS:
        rs = [r for r in recs if r["task"] == t]
        if not rs:
            continue
        done = [r for r in rs if r.get("outcome") in DONE]
        per_task[t] = {"episodes": len(rs), "completed": len(done), "success": sum(r.get("success", False) for r in done),
                       "success_rate": (sum(r.get("success", False) for r in done) / len(done)) if done else None,
                       "outcomes": dict(collections.Counter(r.get("outcome") for r in rs)),
                       "mean_steps": round(float(np.mean([r.get("steps", 0) for r in done])), 1) if done else None,
                       "mean_wall_s": round(float(np.mean([r["timing"]["wall_s"] for r in done])), 1) if done else None,
                       "mean_reset_s": round(float(np.mean([r.get("reset_s", 0) for r in done])), 1) if done else None}
    rates = [v["success_rate"] for v in per_task.values() if v["success_rate"] is not None]

    def pooled(key):
        vals = [r["timing"][key]["mean_ms"] for r in recs if r.get("timing", {}).get(key, {}).get("n")]
        return round(float(np.mean(vals)), 2) if vals else None

    summary = {"out": str(out), "episodes": len(recs),
               "completed": sum(1 for r in recs if r.get("outcome") in DONE),
               "errors": [{"task": r["task"], "episode": r["episode"], "error": r.get("error")} for r in recs
                          if r.get("outcome") not in DONE],
               "mean_task_success_rate": (sum(rates) / len(rates)) if rates else None,
               "tasks_with_results": len(rates), "per_task": per_task,
               "timing_mean_of_episode_means_ms": {k: pooled(k) for k in ("env_step", "render_in_step", "nonrender_step",
                                                                           "rpc_per_chunk")},
               "at_unix": time.time()}
    atomic_json(out / "summary.json", summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--summarize", action="store_true", help="only aggregate --out and exit")
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--episodes", default="0-49")
    ap.add_argument("--dataset", default="test", choices=["train", "val", "test"])
    ap.add_argument("--shard", default="0/1", help="i/n: this runner takes work items i, i+n, ...")
    ap.add_argument("--max-steps", type=int, default=1300)
    ap.add_argument("--exec-horizon", type=int, default=16)
    ap.add_argument("--subgoal", choices=["simple_subgoal", "grounded_subgoal"], default=None,
                    help="send the oracle online subgoal (symbolic checkpoints)")
    ap.add_argument("--seed", type=int, default=42, help="model noise seed (their 7/0/42)")
    ap.add_argument("--run-tag", default="eval")
    ap.add_argument("--render", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--video", choices=["first", "all", "none"], default="first")
    ap.add_argument("--video-fps", type=int, default=30)
    ap.add_argument("--no-trace", dest="save_trace", action="store_false")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--port-file")
    ap.add_argument("--server-pid", type=int, default=0)
    ap.add_argument("--expect-instance", default="")
    ap.add_argument("--connect-timeout", type=float, default=1200)
    ap.add_argument("--request-timeout", type=float, default=300)
    ap.add_argument("--wall-budget-minutes", type=float, default=0, help="do not start episodes after this")
    ap.add_argument("--no-rerun-errors", dest="rerun_errors", action="store_false",
                    help="keep existing error records instead of re-running them")
    ap.add_argument("--condition", choices=["I", "I+M", "I+P", "I+PM", "N",
                                            "D0", "D25", "D50", "D100", "C", "C+PM", "I+PM-KV"], default=None,
                    help="Wave-1/2 text condition built per chunk by robomme_context.py (default: native "
                         "instruction). D0/D25/D50/D100/N need --null-spec; C/C+PM read the benchmark's own "
                         "online subgoal")
    ap.add_argument("--context-dir", default=None, help="directory holding robomme_context.py")
    ap.add_argument("--tokenizer", default=os.environ.get("PALIGEMMA_TOKENIZER",
                    ("$CVLA_ROOT/cache/big_vision/paligemma_tokenizer.model").replace("$CVLA_ROOT", CVLA_ROOT)))
    ap.add_argument("--pylib", default=os.environ.get("W1_PYLIB"), help="extra sys.path entry with sentencepiece (N)")
    ap.add_argument("--null-spec", default=None, help="release manifest.json (null_template) for --condition N")
    ap.add_argument("--context-every-step", action="store_true", help="also record progress/memory of every frame")
    ap.add_argument("--noise-seed-mode", choices=["fixed", "episode"], default="fixed")
    ap.add_argument("--torch-threads", type=int, default=0, help=">0: torch intra/inter-op threads")
    ap.add_argument("--cpu-affinity", default="", help="e.g. 3 or 2-3: pin this runner to these CPUs")
    ap.add_argument("--cuda-blocking-sync", action="store_true")
    ap.add_argument("--render-readback", choices=["cuda", "host"], default="cuda")
    ap.add_argument("--obs-mode", default=None, help="override ManiSkill obs_mode (default rgb+depth+segmentation)")
    ap.add_argument("--openpi-client-src", default=os.environ.get(
        "OPENPI_CLIENT_SRC", ("$CVLA_ROOT/third_party/openpi/packages/openpi-client/src").replace("$CVLA_ROOT", CVLA_ROOT)))
    args = ap.parse_args()
    if args.summarize:
        print(json.dumps(summarize(args.out), indent=1)[:4000])
        return 0
    if not args.port and not args.port_file:
        ap.error("--port or --port-file required")
    sys.path.insert(0, args.openpi_client_src)
    from openpi_client import msgpack_numpy
    knobs = {}
    if args.cpu_affinity:
        lo, _, hi = args.cpu_affinity.partition("-")
        os.sched_setaffinity(0, set(range(int(lo), int(hi or lo) + 1)))
        knobs["cpu_affinity"] = sorted(os.sched_getaffinity(0))
    if args.cuda_blocking_sync:
        knobs["cuda_blocking_sync"] = cuda_primary_ctx_blocking_sync()
    if args.torch_threads > 0:
        import torch
        torch.set_num_threads(args.torch_threads)
        torch.set_num_interop_threads(args.torch_threads)
        knobs["torch_threads"] = args.torch_threads
    if args.render_readback == "host":
        knobs["render_readback"] = use_host_readback()
    ctxmod, counter, null_specs, dose_specs = load_context(args)
    install_render_backend("gpu" if args.render == "gpu" else "cpu", args.obs_mode)
    import sapien
    from robomme.env_record_wrapper import BenchmarkEnvBuilder
    tasks = TASKS if args.tasks == "all" else [t.strip() for t in args.tasks.split(",") if t.strip()]
    unknown = [t for t in tasks if t not in TASKS]
    if unknown:
        ap.error("unknown tasks %s" % unknown)
    episodes = parse_episodes(args.episodes)
    if not episodes:
        ap.error("--episodes selects no episode")
    work = [(t, e) for t in tasks for e in episodes]
    i, n = (int(x) for x in args.shard.split("/"))
    mine = work[i::n]
    first_ep = {t: min(episodes) for t in tasks}
    args.out.mkdir(parents=True, exist_ok=True)
    runner = {"shard": args.shard, "host": socket.gethostname(), "pid": os.getpid(), "started_unix": time.time(),
              "argv": sys.argv, "work_items": len(mine), "knobs": knobs,
              "context_module": getattr(ctxmod, "__file__", None), "runner_sha256": hashlib.sha256(
                  pathlib.Path(__file__).read_bytes()).hexdigest(), "done": 0, "skipped_existing": 0, "errors": 0}
    try:
        runner["render_device_summary"] = sapien.render.get_device_summary()
    except Exception as e:
        runner["render_device_summary"] = repr(e)
    rpath = args.out / ("runner-%s.json" % args.shard.replace("/", "of"))
    client = PolicyClient(args, msgpack_numpy)
    builders = {}
    code = 0
    t0 = time.time()
    try:
        for task, ep in mine:
            path = args.out / "episodes" / task / ("ep%03d.json" % ep)
            if path.exists():
                prev = json.loads(path.read_text())
                if prev.get("outcome") in DONE or not args.rerun_errors:
                    runner["skipped_existing"] += 1
                    continue
            if args.wall_budget_minutes and (time.time() - t0) / 60 > args.wall_budget_minutes:
                runner["stopped_on_budget"] = True
                break
            if task not in builders:
                builders[task] = BenchmarkEnvBuilder(env_id=task, dataset=args.dataset, action_space="joint_angle",
                                                     gui_render=False, max_steps=args.max_steps)
            record_video = args.video == "all" or (args.video == "first" and ep == first_ep[task])
            rec = run_episode(builders[task], task, ep, args, client, args.out, record_video, ctxmod, counter,
                              null_specs, dose_specs)
            if client.metadata:
                rec["server"] = {k: client.metadata.get("context_vla", {}).get(k) for k in
                                 ("variant", "instance_id", "checkpoint", "params_metadata_sha256", "adapter_sha256",
                                  "protocol", "mock")}
            atomic_json(path, rec)
            runner["done"] += 1
            runner["errors"] += rec["outcome"] not in DONE
            print("[%s] %s ep%03d %s steps=%s chunks=%s wall=%.1fs step=%.1fms rpc=%.1fms" % (
                time.strftime("%H:%M:%S"), task, ep, rec["outcome"], rec.get("steps"), rec.get("chunks"),
                rec["timing"]["wall_s"], rec["timing"]["env_step"].get("mean_ms", float("nan")),
                rec["timing"]["rpc_per_chunk"].get("mean_ms", float("nan"))), flush=True)
            runner["updated_unix"] = time.time()
            atomic_json(rpath, runner)
    except ServerGone as e:
        runner["server_gone"] = str(e)
        print("SERVER GONE:", e, flush=True)
        code = 5
    finally:
        client.close()
        runner["finished_unix"] = time.time()
        runner["exit_code"] = code
        atomic_json(rpath, runner)
    return code


if __name__ == "__main__":
    sys.exit(main())
