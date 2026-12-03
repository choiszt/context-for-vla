#!/usr/bin/env python3
"""RoboCasa365 closed-loop evaluation runner (Context-for-VLA). Runs in the simulator environment.

This is the RoboCasa365 runner with text conditions: the baseline runner plus --condition.  Without --condition it behaves exactly as the
phase-0 runner.  It imports robocasa_obs from its own directory or ../phase0, and robocasa_context from --context-dir
(default: its own directory).

Protocol = robocasa-benchmark/openpi@5a6beda examples/robocasa/main.py, with its `args.task_soup`
AttributeError fixed and these additions:
  * three cameras resized with openpi_client resize_with_pad to 224, 16-d state in main.py order, prompt =
    obs["annotation.human.task_description"], 50-step chunks of which the first 5 are executed;
  * horizon = robocasa.utils.dataset_registry_utils.get_task_horizon (robocasa 1.0.1 registry, which already
    includes the v1.0.1 1.5x increase; the fork removed its own 1.5x multiplier in b175bb9);
  * success = info["success"] after every env.step, episode stops at the first success (as main.py);
  * scenes: main.py makes ONE env per task with gym.make(seed=7) and calls env.reset() without a seed for
    each of 50 episodes, so episode k's scene depends on k-1 earlier resets in the same process (and on
    anything that consumed env.rng during rollouts). Default --seed-mode per_episode instead calls
    env.reset(seed=episode_seed(base, task, split, k)); robocasa re-seeds env.rng before sampling the scene,
    so any runner reproduces episode k alone (verified: same-env, fresh-env and cross-process resets give
    identical images/state). --seed-mode official reproduces main.py exactly (one runner owns the task and
    fast-forwards resets for already finished episodes).
  * one env per task per runner, reused across that runner's episodes (as main.py);
    --fresh-env-every-episode rebuilds it (every episode then pays gym.make);
  * resumable: one JSON per episode, written atomically; complete episodes are skipped, errors retried up to
    --max-attempts; runners share work through exclusive claim files (--claims-dir) or static sharding;
  * explicit per-chunk policy noise from noise_seed(base, task, split, episode, chunk) (--noise seeded,
    default) so results do not depend on how runners interleave on one server; --noise server = policy rng;
  * per-step timing (npz), optional MP4 of the first episode per task (main.py's replay frames: left agent
    view every 2nd step, fps 20), scene fingerprint per episode.
  * --condition {I,I+M,I+P,I+PM,N}: the prompt comes from scripts/w1/robocasa_context.py, the same
    generator that made the training text; it observes every env step (side-effect free for the physics) and the
    prompt is rendered at every chunk start; the strings are recorded per chunk.  Scenes and policy noise do not
    depend on the condition, so conditions are paired.  Without --condition the prompt is main.py's instruction.
    Length guard (robocasa_context.GUARD_VERSION): a prompt longer than the server's max_token_len (W1 identity; or
    --max-token-len) is shortened deterministically by dropping whole memory facts (oldest first), then progress
    items (oldest first); per chunk the runner records whether it fired and how many items were dropped, per
    episode `length_guard`, and <out>/length-guard-summary.json aggregates the guard-fired rate per task.
  * --condition additionally accepts the second set {D0,D25,D50,D100,C,C+PM,I+PM-KV}
    (scripts/w1/robocasa_context.py's CONTEXT.CONDITIONS_W2): the runner
    builds a CONTEXT.W2Extension next to the ordinary EpisodeContext and updates it after the same observe() calls;
    D0..D100 reuse the N condition's --n-table for their per-task target length, C/C+PM's subtask line comes from
    CONTEXT.SubtaskTracker (a new online estimator; there is no offline/online code-path sharing for this one
    condition family the way there is for progress/memory -- see the module docstring).  The first-set conditions render
    exactly as before; this is a new, separate code path (CONTEXT.W2Extension.prompt_guarded), not a change to
    EpisodeContext.prompt_guarded.
Exit codes: 0 all assigned episodes complete, 2 episode errors/timeouts, 3 policy server failure,
4 setup failure, 5 stopped by --deadline-unix with work left.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import contextlib
import datetime
import faulthandler
import json
import os
import pathlib
import signal
import socket
import subprocess
import sys
import time
import traceback
import urllib.request

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
for _extra in (_HERE, _HERE.parent / "phase0"):
    if (_extra / "robocasa_obs.py").is_file() and str(_extra) not in sys.path:
        sys.path.append(str(_extra))
import robocasa_obs as ro  # noqa: E402

EXIT_OK, EXIT_EPISODE_ERRORS, EXIT_SERVER, EXIT_SETUP, EXIT_INCOMPLETE = 0, 2, 3, 4, 5
COMPLETE = ("success", "failure")
HORIZON_SOURCE = ("robocasa.utils.dataset_registry_utils.get_task_horizon; robocasa 1.0.1 registry "
                  "(v1.0.1 horizons, already 1.5x the v1.0 values)")


CONTEXT = None      # scripts/w1/robocasa_context module when --condition is given
TOKENIZER = None    # robocasa_context.PromptTokenizer (PaliGemma, W1 text format)
N_TARGET = {}       # task -> N-condition token length (release n_target_tokens.json)
PROMPT_BUDGET = None  # token budget of the length guard: --max-token-len, else the W1 server's max_token_len
_NAS_ROOT = pathlib.Path(("$CVLA_ROOT").replace("$CVLA_ROOT", CVLA_ROOT))


def setup_context(args):
    global CONTEXT, TOKENIZER, N_TARGET
    if not args.condition:
        return None
    here = pathlib.Path(__file__).resolve().parent
    if not args.pylib:   # sentencepiece is expected in <local root>/pylib next to code/
        args.pylib = [c for c in (here.parent / "pylib", _NAS_ROOT / "envs/w1-sim-pylib-20260929/pylib")
                      if c.is_dir()][:1]
    if args.tokenizer is None:   # the length guard needs it for every condition
        args.tokenizer = next((c for c in (here.parent / "cache/big_vision/paligemma_tokenizer.model",
                                           _NAS_ROOT / "cache/big_vision/paligemma_tokenizer.model") if c.is_file()),
                              None)
    for extra in (args.context_dir, *(args.pylib or [])):
        if extra and str(extra) not in sys.path:
            sys.path.insert(0, str(extra))
    import robocasa_context
    CONTEXT = robocasa_context
    if not args.tokenizer:
        raise SetupFailure("--condition needs the PaliGemma tokenizer (--tokenizer) for the length guard")
    TOKENIZER = robocasa_context.PromptTokenizer(str(args.tokenizer))
    dose_conditions = getattr(robocasa_context, "DOSE_CONDITIONS", ())   # D0..D100 (second condition set; new code path)
    if args.condition == "N" or args.condition in dose_conditions:
        if not (args.n_table and TOKENIZER):
            raise SetupFailure("--condition %s needs --n-table and --tokenizer" % args.condition)
        table = json.loads(args.n_table.read_text())      # release manifest.json or {"tokens": {task: n}}
        N_TARGET = table.get("n_target_tokens") or table.get("tokens") or {}
        if not N_TARGET:
            raise SetupFailure("--n-table has no n_target_tokens / tokens: %s" % args.n_table)
    return {"condition": args.condition, "context_version": robocasa_context.VERSION,
            "guard_version": getattr(robocasa_context, "GUARD_VERSION", None),
            "w2_context_version": getattr(robocasa_context, "W2_VERSION", None),
            "current_subtask_version": getattr(robocasa_context, "CURRENT_SUBTASK_VERSION", None),
            "context_file": robocasa_context.__file__, "tokenizer": str(args.tokenizer) if args.tokenizer else None,
            "pylib": [str(x) for x in args.pylib or []], "n_table": str(args.n_table) if args.n_table else None}


def setup_budget(args, ident, tasks):
    """Token budget of the length guard, fixed per run: --max-token-len, else the W1 server's reported max_token_len
    (RoboCasa / joint 152), else --token-cap; never above --token-cap.  N prompts must fit it unchanged."""
    global PROMPT_BUDGET
    if not args.condition:
        return None
    server = ident.get("max_token_len") if ident.get("w1") else None
    budget = args.max_token_len or server or args.token_cap
    PROMPT_BUDGET = min(int(budget), int(args.token_cap))
    dose_conditions = getattr(CONTEXT, "DOSE_CONDITIONS", ()) if CONTEXT else ()
    if args.condition == "N" or args.condition in dose_conditions:
        over = {t: n for t, n in N_TARGET.items() if (not tasks or t in tasks) and n > PROMPT_BUDGET}
        if over:
            raise SetupFailure("%s targets above the token budget %d: %s" % (args.condition, PROMPT_BUDGET, over))
    return {"max_tokens": PROMPT_BUDGET, "source": "--max-token-len" if args.max_token_len else
            ("server max_token_len" if server else "--token-cap")}


class OpTimeout(Exception):
    pass


class ServerFailure(Exception):
    pass


class SetupFailure(Exception):
    pass


@contextlib.contextmanager
def deadline(seconds, what):
    if not seconds:
        yield
        return

    def handler(signum, frame):  # noqa: ARG001
        raise OpTimeout("%s exceeded %.0f s" % (what, seconds))

    previous = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("%s.tmp%d" % (path.name, os.getpid()))
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n")
    os.replace(tmp, path)


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def parse_episodes(spec):
    out = set()
    for part in str(spec).replace(" ", ",").split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    if not out or min(out) < 0:
        raise SetupFailure("bad episode spec %r" % spec)
    return sorted(out)


def resolve_tasks(spec):
    from robocasa.utils.dataset_registry import ATOMIC_TASK_DATASETS, COMPOSITE_TASK_DATASETS, TASK_SET_REGISTRY
    tasks = []
    for token in str(spec).replace(",", " ").split():
        if token in TASK_SET_REGISTRY:
            tasks.extend(TASK_SET_REGISTRY[token])
        elif token in ATOMIC_TASK_DATASETS or token in COMPOSITE_TASK_DATASETS:
            tasks.append(token)
        else:
            raise SetupFailure("unknown task or task set %r" % token)
    return list(dict.fromkeys(tasks))


def stats_ms(values_s):
    if not values_s:
        return None
    a = 1000.0 * np.asarray(values_s, dtype=np.float64)
    return {"n": int(a.size), "mean": round(float(a.mean()), 2), "p50": round(float(np.median(a)), 2),
            "p95": round(float(np.percentile(a, 95)), 2), "max": round(float(a.max()), 2),
            "sum_s": round(float(a.sum()) / 1000.0, 2)}


def renderer_identity(env):
    """GL identity of the env's offscreen context (EGL via eglGetProcAddress, as scripts/renderer_identity.py)."""
    import ctypes
    keys = ("MUJOCO_GL", "PYOPENGL_PLATFORM", "MUJOCO_EGL_DEVICE_ID", "__EGL_VENDOR_LIBRARY_FILENAMES",
            "LP_NUM_THREADS", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES")
    out = {k: os.environ.get(k) for k in keys}
    backend = (os.environ.get("MUJOCO_GL") or "").lower()
    try:
        inner = env.unwrapped.env
        context = getattr(inner.sim, "_render_context_offscreen", None)
        if context is not None and hasattr(context, "gl_ctx"):
            context.gl_ctx.make_current()
        if backend == "egl":
            import importlib
            egl = importlib.import_module("OpenGL.platform").PLATFORM.EGL

            def bind(name, restype, *argtypes):
                return ctypes.CFUNCTYPE(restype, *argtypes)((name, egl))
            display = bind("eglGetCurrentDisplay", ctypes.c_void_p)()
            query = bind("eglQueryString", ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)
            out["EGL_VENDOR"] = (query(display, 0x3053) or b"").decode(errors="replace")
            address = bind("eglGetProcAddress", ctypes.c_void_p, ctypes.c_char_p)(b"glGetString")
            gl_get_string = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_uint)(address)
            for name, enum in (("GL_VENDOR", 0x1F00), ("GL_RENDERER", 0x1F01), ("GL_VERSION", 0x1F02)):
                out[name] = (gl_get_string(enum) or b"").decode(errors="replace")
        else:
            from OpenGL import GL
            for _ in range(64):  # MuJoCo may leave a GL error pending; PyOpenGL would blame glGetString
                if GL.glGetError() == GL.GL_NO_ERROR:
                    break
            for name, enum in (("GL_VENDOR", GL.GL_VENDOR), ("GL_RENDERER", GL.GL_RENDERER),
                               ("GL_VERSION", GL.GL_VERSION)):
                value = GL.glGetString(enum)
                out[name] = value.decode(errors="replace") if isinstance(value, bytes) else str(value)
    except Exception as exc:  # noqa: BLE001
        out["error"] = repr(exc)
    return out


def versions():
    import gymnasium
    import mujoco
    import robocasa
    import robosuite
    root = pathlib.Path(robocasa.__file__).resolve().parents[1]
    try:
        commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True,
                                         stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"robocasa": getattr(robocasa, "__version__", None), "robocasa_commit": commit, "robocasa_path": str(root),
            "robosuite": robosuite.__version__, "mujoco": mujoco.__version__, "numpy": np.__version__,
            "gymnasium": gymnasium.__version__, "python": sys.version.split()[0]}


class Connection:
    def __init__(self, args):
        self.args = args
        self.client = None
        self.metadata = None
        self.port = None

    def _wait_port(self):
        a = self.args
        expiry = time.monotonic() + a.connect_timeout
        while not a.port_file.is_file():
            if a.server_pid and not os.path.exists("/proc/%d" % a.server_pid):
                raise ServerFailure("policy server process exited before publishing its port")
            if time.monotonic() > expiry:
                raise ServerFailure("policy server did not publish %s" % a.port_file)
            time.sleep(2)
        published = json.loads(a.port_file.read_text())
        if a.expect_instance and published.get("instance_id") != a.expect_instance:
            raise ServerFailure("port file belongs to another server instance")
        return int(published["port"])

    def connect(self):
        a = self.args
        self.port = a.port or self._wait_port()
        url = "http://%s:%d/healthz" % (a.host, self.port)
        expiry = time.monotonic() + a.connect_timeout
        while True:
            try:
                with urllib.request.urlopen(url, timeout=5) as response:
                    if response.status == 200:
                        break
            except Exception:  # noqa: BLE001
                pass
            if a.server_pid and not os.path.exists("/proc/%d" % a.server_pid):
                raise ServerFailure("policy server process %d is gone" % a.server_pid)
            if time.monotonic() > expiry:
                raise ServerFailure("health endpoint not ready: " + url)
            time.sleep(2)
        from openpi_client import websocket_client_policy
        with deadline(a.request_timeout, "websocket connect"):
            self.client = websocket_client_policy.WebsocketClientPolicy(a.host, self.port)
        self.metadata = self.client.get_server_metadata()
        ident = self.metadata.get("context_vla", {})
        problems = []
        if ident.get("protocol") != ro.PROTOCOL:
            problems.append("protocol")
        w1 = bool(ident.get("w1"))  # W1 server: 10-step chunks, 256 tokens, no state
        # GR00T 16-step variant: a W1-framed server may serve more rows than pi0.5's 10;
        # the runner executes the first --replan-steps rows of every chunk,
        # so any served horizon >= replan_steps works. pi0.5 W1 servers (10 rows, replan 5) pass exactly as before.
        horizon = ident.get("action_horizon")
        horizon_ok = (isinstance(horizon, int) and horizon >= max(1, int(a.replan_steps))) if w1 \
            else horizon == ro.ACTION_HORIZON
        if not horizon_ok or ident.get("output_action_dim") != ro.ACTION_DIM:
            problems.append("action shape")
        if a.expect_instance and ident.get("instance_id") != a.expect_instance:
            problems.append("instance id")
        kind = "mock" if ident.get("mock") else "stub" if ident.get("stub_model") else "model"
        if kind != a.expect_server:
            problems.append("server kind %s != expected %s" % (kind, a.expect_server))
        if w1 and (not ident.get("max_token_len") or ident.get("discrete_state_input") is not False
                   or ident.get("use_quantile_norm") is not False or ident.get("weights_frozen") is not True
                   or (a.condition and ident.get("eval_condition") != a.condition)):
            problems.append("w1 model config")
        if not w1 and kind == "model" and (ident.get("max_token_len") != 200 or ident.get("discrete_state_input") is not True
                                or ident.get("use_quantile_norm") is not False or ident.get("weights_frozen") is not True):
            problems.append("model config")
        if problems:
            raise ServerFailure("unexpected policy server identity (%s): %s" % (", ".join(problems),
                                                                               json.dumps(ident, sort_keys=True)))
        return self

    def infer(self, element):
        with deadline(self.args.request_timeout, "policy request"):
            reply = self.client.infer(element)
        if isinstance(reply, dict) and reply.get("error"):
            raise ServerFailure("server refused request: %s %s" % (reply["error"], reply.get("context_audit")))
        return reply


class EnvHolder:
    def __init__(self, args):
        self.args = args
        self.task = None
        self.env = None

    def get(self, task, make_seed, split):
        if self.env is not None and self.task != task:
            self.close()
        if self.env is not None:
            return self.env, None
        import gymnasium as gym
        started = time.perf_counter()
        with deadline(self.args.make_timeout, "gym.make"):
            self.env = gym.make("robocasa/%s" % task, split=split, seed=make_seed)
        self.task = task
        return self.env, time.perf_counter() - started

    def close(self):
        if self.env is not None:
            try:
                self.env.close()
            except Exception:  # noqa: BLE001
                pass
        self.env = None
        self.task = None


def scene_fingerprint(env, obs):
    inner = env.unwrapped.env
    fp = {gym_key.split(".")[-1]: ro.sha(obs[gym_key])[:16] for _, gym_key in ro.CAMERAS}
    fp["policy_state"] = ro.sha(ro.policy_state(obs))[:16]
    fp["sim_state"] = ro.sha(inner.sim.get_state().flatten())[:16]
    try:
        meta = inner.get_ep_meta()
        fp["ep_meta"] = ro.sha(json.dumps(meta, sort_keys=True, default=str).encode())[:16]
        fp["layout_id"] = meta.get("layout_id")
        fp["style_id"] = meta.get("style_id") if not isinstance(meta.get("style_id"), dict) else "custom"
    except Exception as exc:  # noqa: BLE001
        fp["ep_meta_error"] = repr(exc)
    return {k: (v.item() if isinstance(v, np.generic) else v) for k, v in fp.items()}


def restore_dataset_episode(env, dataset_dir, episode):
    """Load a demo's MJCF, ep_meta and first state (robocasa playback_dataset.reset_to) for mock replays."""
    import robocasa.utils.lerobot_utils as LU
    from robocasa.scripts.dataset_scripts.playback_dataset import reset_to
    inner = env.unwrapped.env
    states = LU.get_episode_states(dataset_dir, episode)
    reset_to(inner, {"model": LU.get_episode_model_xml(dataset_dir, episode),
                     "ep_meta": json.dumps(LU.get_episode_meta(dataset_dir, episode)), "states": states[0]})
    return env.unwrapped.get_observation(inner._get_observations(force_update=True))


def write_video(path, frames):
    import imageio
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp%d.mp4" % os.getpid())
    imageio.mimwrite(str(tmp), [np.asarray(f) for f in frames], fps=20)
    os.replace(tmp, path)


def run_episode(conn, env, item, args, horizon, record_video):
    """One episode of main.py's loop. Returns (row, timing arrays)."""
    from robocasa.utils.env_utils import convert_action
    task, episode = item["task"], item["episode"]
    genv = env.unwrapped
    started = time.perf_counter()
    with deadline(args.reset_timeout, "env.reset"):
        if item.get("dataset_episode") is not None:
            obs = restore_dataset_episode(env, args.dataset_dir, item["dataset_episode"])
        elif args.seed_mode == "per_episode":
            obs, _ = env.reset(seed=item["episode_seed"])
        else:
            obs, _ = env.reset()
    reset_s = time.perf_counter() - started
    row = {"instruction": str(obs[ro.PROMPT_KEY]), "scene": scene_fingerprint(env, obs), "reset_s": round(reset_s, 2)}
    key = "%s|%s|%s" % (task, args.split, item["name"])
    control = {"protocol": ro.PROTOCOL, "command": "reset", "episode_key": key}
    if item.get("dataset_episode") is not None:
        control["dataset_episode"] = int(item["dataset_episode"])
    ack = conn.infer({ro.CONTROL_KEY: control})
    if not ack.get("context_audit", {}).get("reset"):
        raise ServerFailure("server did not acknowledge the episode reset")
    step = genv.step if item.get("dataset_episode") is not None else env.step  # reset_to bypasses the gym wrappers
    ctx = None
    ext = None   # second-set conditions only (CONTEXT.W2Extension); None keeps the first-set path untouched
    if args.condition:
        ctx = CONTEXT.EpisodeContext(genv.env, row["instruction"])
        row0 = ctx.observe(genv.env)
        if args.condition in getattr(CONTEXT, "CONDITIONS_W2", ()):
            ext = CONTEXT.W2Extension(key, row["instruction"], ctx.spec.lang)
            ext.update(ctx, row0, False)
    prompt_table, prompt_pos, prompt_index, field_rows, prompt_tokens, guard_rows = [], {}, [], [], [], []
    step_s, prep_s, rtt_s, server_ms, model_ms, call_step, tokens, frames = [], [], [], [], [], [], [], []
    plan = collections.deque()
    success, t = False, 0
    rollout_started = time.perf_counter()
    while t < horizon:
        if time.perf_counter() - started > args.episode_timeout:
            raise OpTimeout("episode exceeded %.0f s" % args.episode_timeout)
        if not plan:
            t0 = time.perf_counter()
            prompt = None
            if ctx is not None:
                if ext is not None:
                    prompt, guard = ext.prompt_guarded(args.condition, PROMPT_BUDGET, TOKENIZER, N_TARGET.get(task))
                else:
                    prompt, guard = ctx.prompt_guarded(args.condition, PROMPT_BUDGET, TOKENIZER, N_TARGET.get(task))
                if prompt not in prompt_pos:
                    prompt_pos[prompt] = len(prompt_table)
                    prompt_table.append(prompt)
                    prompt_tokens.append(guard["tokens"])
                    if guard["tokens"] > min(args.token_cap, PROMPT_BUDGET or args.token_cap):
                        raise ServerFailure("prompt has %d tokens > budget %s" % (guard["tokens"], PROMPT_BUDGET))
                prompt_index.append(prompt_pos[prompt])
                field_rows.append(ctx.fields())
                guard_rows.append([int(guard["fired"]), guard["dropped_memory"], guard["dropped_progress"],
                                   guard["tokens_before"], guard["tokens"]])
            element = ro.build_element(obs, prompt=prompt, resize=args.resize)
            prep_s.append(time.perf_counter() - t0)
            chunk_index = len(rtt_s)
            ctrl = {"protocol": ro.PROTOCOL, "command": "infer", "episode_key": key, "chunk_index": chunk_index,
                    "replan_steps": args.replan_steps}
            if args.noise == "seeded":
                ctrl["noise_seed"] = ro.noise_seed(args.base_seed, task, args.split, item["name"], chunk_index)
            element[ro.CONTROL_KEY] = ctrl
            t0 = time.perf_counter()
            reply = conn.infer(element)
            rtt_s.append(time.perf_counter() - t0)
            chunk = np.asarray(reply["actions"], dtype=np.float64)
            if chunk.ndim != 2 or chunk.shape[1] != ro.ACTION_DIM or chunk.shape[0] < args.replan_steps \
                    or not np.all(np.isfinite(chunk)):
                raise ServerFailure("bad action chunk %s" % (chunk.shape,))
            plan.extend(chunk[: args.replan_steps])
            call_step.append(t)
            server_ms.append(float(reply.get("server_timing", {}).get("infer_ms", np.nan)))
            model_ms.append(float(reply.get("policy_timing", {}).get("infer_ms", np.nan)))
            tokens.append(int(reply.get("context_audit", {}).get("tokens_before_truncation", -1)))
        action = plan.popleft()
        t0 = time.perf_counter()
        with deadline(args.step_timeout, "env.step"):
            obs, _, _, _, info = step(convert_action(action))
        step_s.append(time.perf_counter() - t0)
        success = bool(info["success"])
        if ctx is not None:
            row_t = ctx.observe(genv.env)
            if ext is not None:
                ext.update(ctx, row_t, success)
        if record_video and (t % 2 == 0 or t == horizon - 1 or success):
            frames.append(np.ascontiguousarray(genv.render()).copy())
        if success:
            break
        t += 1
    rollout_s = time.perf_counter() - rollout_started
    row.update({
        "status": "success" if success else "failure", "success": success,
        "steps": t + 1 if success else t, "success_step": t if success else None, "policy_calls": len(rtt_s),
        "rollout_s": round(rollout_s, 2),
        "timing": {"reset_s": round(reset_s, 2), "rollout_s": round(rollout_s, 2),
                   "env_step_ms": stats_ms(step_s), "policy_rtt_ms": stats_ms(rtt_s), "prep_ms": stats_ms(prep_s),
                   "server_infer_ms": stats_ms([m / 1000.0 for m in server_ms if np.isfinite(m)]),
                   "model_infer_ms": stats_ms([m / 1000.0 for m in model_ms if np.isfinite(m)])},
        "prompt_tokens_max": max(tokens) if tokens else None})
    if ctx is not None:
        row.update({"condition": args.condition, "context_version": CONTEXT.VERSION,
                    "n_target_tokens": N_TARGET.get(task) if args.condition == "N" else None,
                    "prompts": {"strings": prompt_table, "tokens": prompt_tokens, "index_per_chunk": prompt_index},
                    "fields_per_chunk": field_rows, "context_events": ctx.events,
                    "length_guard": {"version": CONTEXT.GUARD_VERSION, "max_tokens": PROMPT_BUDGET,
                                     "chunks": len(guard_rows), "fired_chunks": sum(g[0] for g in guard_rows),
                                     "dropped_memory_items": sum(g[1] for g in guard_rows),
                                     "dropped_progress_items": sum(g[2] for g in guard_rows),
                                     "max_tokens_before": max((g[3] for g in guard_rows), default=None),
                                     "per_chunk_fields": ["fired", "dropped_memory", "dropped_progress",
                                                          "tokens_before", "tokens"],
                                     "per_chunk": guard_rows}})
    timing = {"env_step_s": np.asarray(step_s, np.float32), "prep_s": np.asarray(prep_s, np.float32),
              "policy_rtt_s": np.asarray(rtt_s, np.float32), "server_infer_ms": np.asarray(server_ms, np.float32),
              "model_infer_ms": np.asarray(model_ms, np.float32), "call_step": np.asarray(call_step, np.int32),
              "prompt_tokens": np.asarray(tokens, np.int32)}
    return row, timing, frames


class Claims:
    def __init__(self, directory, runner_id, num_runners):
        self.dir, self.runner_id, self.num_runners = directory, runner_id, num_runners
        if directory:
            directory.mkdir(parents=True, exist_ok=True)

    def take(self, name, index):
        if self.dir is None:
            return index % self.num_runners == int(self.runner_id)
        try:
            fd = os.open(self.dir / name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        os.write(fd, ("%s pid=%d host=%s %s\n" % (self.runner_id, os.getpid(), socket.gethostname(), utc_now())).encode())
        os.close(fd)
        return True


def build_items(args, tasks, episodes):
    from robocasa.utils.dataset_registry_utils import get_task_horizon
    items = []
    if args.dataset_dir:
        import robocasa.utils.lerobot_utils as LU
        task = LU.get_env_metadata(args.dataset_dir)["env_name"]
        for k in episodes:
            items.append({"task": task, "episode": k, "name": "ds%04d" % k, "dataset_episode": k,
                          "episode_seed": None, "horizon": get_task_horizon(task)})
        return items
    for task in tasks:
        for k in episodes:
            seed = ro.episode_seed(args.base_seed, task, args.split, k) if args.seed_mode == "per_episode" else None
            items.append({"task": task, "episode": k, "name": "ep%04d" % k, "episode_seed": seed,
                          "horizon": get_task_horizon(task)})
    return items


class Runner:
    def __init__(self, args, record, runner_path):
        self.a, self.record, self.runner_path = args, record, runner_path
        self.counts = collections.Counter()
        self.env_holder = EnvHolder(args)
        self.conn = None
        self.est = {"step_s": args.est_step_s, "reset_s": 60.0}
        self.first_episode = {}
        self.renderer_checked = False

    def result_path(self, it):
        return self.a.out / "episodes" / it["task"] / (it["name"] + ".json")

    def needs_run(self, it):
        prev = read_json(self.result_path(it))
        if prev and prev.get("status") in COMPLETE:
            self.counts["skipped_complete"] += 1
            return False
        if prev and int(prev.get("attempt", 1)) >= self.a.max_attempts:
            self.counts["skipped_max_attempts"] += 1
            return False
        return True

    def env_for(self, task, make_seed, fresh):
        if fresh:
            self.env_holder.close()
        split = "target" if self.a.dataset_dir else self.a.split
        try:
            env, make_s = self.env_holder.get(task, make_seed, split)
        except OpTimeout:
            raise
        except Exception as exc:  # noqa: BLE001
            raise SetupFailure("gym.make robocasa/%s failed: %r" % (task, exc)) from exc
        if make_s is not None:
            self.record.setdefault("make_s", {})[task] = round(make_s, 2)
        if not self.renderer_checked:
            self.record["renderer"] = renderer_identity(env)
            self.renderer_checked = True
            atomic_json(self.runner_path, self.record)
            wanted = self.a.require_renderer
            if wanted and wanted not in str(self.record["renderer"].get("GL_RENDERER", "")):
                raise SetupFailure("renderer %r lacks %r" % (self.record["renderer"].get("GL_RENDERER"), wanted))
        return env, make_s

    def run_and_record(self, env, it, make_seed, make_s):
        a = self.a
        path = self.result_path(it)
        prev = read_json(path)
        row = {"task": it["task"], "episode": it["episode"], "name": it["name"],
               "split": "target (demo scene)" if a.dataset_dir else a.split,
               "seed_mode": "dataset" if a.dataset_dir else a.seed_mode, "base_seed": a.base_seed,
               "episode_seed": it["episode_seed"], "make_seed": make_seed, "noise": a.noise,
               "dataset_dir": str(a.dataset_dir) if a.dataset_dir else None, "dataset_episode": it.get("dataset_episode"),
               "horizon": it["horizon"], "horizon_override": a.max_steps or None, "horizon_source": HORIZON_SOURCE,
               "replan_steps": a.replan_steps, "resize": a.resize,
               "attempt": int(prev.get("attempt", 0)) + 1 if prev else 1, "runner_id": a.runner_id,
               "host": socket.gethostname(), "render_backend": os.environ.get("MUJOCO_GL"),
               "renderer": (self.record.get("renderer") or {}).get("GL_RENDERER"),
               "server_instance": (self.conn.metadata.get("context_vla") or {}).get("instance_id"),
               "make_s": round(make_s, 2) if make_s is not None else None, "started_at": utc_now()}
        record_video = a.video == "all" or (a.video == "first" and it["episode"] == self.first_episode[it["task"]])
        timing, frames, ok = None, [], True
        started = time.perf_counter()
        try:
            result, timing, frames = run_episode(self.conn, env, it, a, a.max_steps or it["horizon"], record_video)
            row.update(result)
            self.est["step_s"] = max(self.est["step_s"] * 0.5, row["rollout_s"] / max(1, row["steps"]))
            self.est["reset_s"] = row["reset_s"]
        except Exception as exc:  # noqa: BLE001  (episode-level failure; recorded, retried on resume)
            ok = False
            row.update(status="timeout" if isinstance(exc, OpTimeout) else "error", success=False,
                       error=repr(exc), traceback=traceback.format_exc()[-4000:])
            self.env_holder.close()  # never reuse an env that raised mid-episode
        self.counts[row["status"]] += 1
        row["episode_wall_s"] = round(time.perf_counter() - started, 2)
        row["finished_at"] = utc_now()
        if timing is not None:
            tpath = a.out / "timing" / it["task"] / (it["name"] + ".npz")
            tpath.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(tpath, **timing)
            row["timing_file"] = str(tpath.relative_to(a.out))
        if frames:
            vpath = a.out / "videos" / it["task"] / ("%s_%s.mp4" % (it["name"], row["status"]))
            try:
                write_video(vpath, frames)
                row["video"] = str(vpath.relative_to(a.out))
            except Exception as exc:  # noqa: BLE001
                row["video_error"] = repr(exc)
        atomic_json(path, row)
        print("EPISODE " + json.dumps({k: row.get(k) for k in ("task", "name", "status", "steps", "horizon",
                                                               "episode_wall_s", "error")}), flush=True)
        if not ok and ("ServerFailure" in row["error"] or "ConnectionClosed" in row["error"]
                       or "ConnectionRefused" in row["error"] or "Error in inference server" in row["error"]):
            try:
                self.conn = Connection(a).connect()
            except Exception as again:  # noqa: BLE001
                raise ServerFailure("policy server unreachable after an episode error: %r" % again) from again
        return ok

    def run(self, items):
        a = self.a
        for it in items:
            self.first_episode.setdefault(it["task"], it["episode"])
        if a.dataset_dir:
            units = [("ds", [it]) for it in items]
        elif a.seed_mode == "official":
            grouped = collections.OrderedDict()
            for it in items:
                grouped.setdefault(it["task"], []).append(it)
            units = [("task", rows) for rows in grouped.values()]
        else:
            units = [("ep", [it]) for it in items]
        for index, (kind, rows) in enumerate(units):
            task = rows[0]["task"]
            pending = [it for it in rows if self.needs_run(it)]
            if not pending:
                continue
            horizon = a.max_steps or rows[0]["horizon"]
            if a.deadline_unix:
                last = max(it["episode"] for it in rows) if kind == "task" else 0
                estimate = len(pending) * horizon * self.est["step_s"] + (len(pending) + last) * self.est["reset_s"]
                if time.time() + estimate > a.deadline_unix:
                    self.counts["skipped_deadline"] += len(pending)
                    continue
            claim = "%s__%s" % (task, "ALL" if kind == "task" else rows[0]["name"])
            if not self.claims.take(claim, index):
                continue
            if kind == "ep":
                it = rows[0]
                env, make_s = self.env_for(task, it["episode_seed"], a.fresh_env_every_episode)
                self.run_and_record(env, it, it["episode_seed"], make_s)
            elif kind == "ds":
                env, make_s = self.env_for(task, 0, True)
                self.run_and_record(env, rows[0], 0, make_s)
                self.env_holder.close()
            else:  # official main.py sequence: gym.make(seed=base) then k+1 unseeded resets for episode k
                env, make_s = self.env_for(task, a.base_seed, True)
                wanted = {it["name"]: it for it in pending}
                for k in range(max(it["episode"] for it in rows) + 1):
                    it = wanted.get("ep%04d" % k)
                    if it is None:
                        with deadline(a.reset_timeout, "env.reset (official fast-forward)"):
                            obs, _ = env.reset()
                        prev = read_json(self.a.out / "episodes" / task / ("ep%04d.json" % k))
                        if prev and prev.get("scene") and prev["scene"] != scene_fingerprint(env, obs):
                            self.counts["official_fastforward_mismatch"] += 1
                        continue
                    if not self.run_and_record(env, it, a.base_seed, make_s):
                        break  # the official sequence is broken; the next invocation re-makes and fast-forwards
                    make_s = None
                self.env_holder.close()


def guard_summary(rows):
    """Length-guard statistics per (condition, task) over complete episodes (success / failure)."""
    out = {}
    for r in rows:
        g = r.get("length_guard")
        if not g or r.get("status") not in COMPLETE:
            continue
        key = "%s|%s" % (r.get("condition"), r.get("task"))
        s = out.setdefault(key, {"condition": r.get("condition"), "task": r.get("task"), "episodes": 0,
                                 "episodes_guard_fired": 0, "chunks": 0, "fired_chunks": 0,
                                 "dropped_memory_items": 0, "dropped_progress_items": 0, "max_tokens_before": 0,
                                 "max_tokens": g.get("max_tokens")})
        s["episodes"] += 1
        s["episodes_guard_fired"] += int(g["fired_chunks"] > 0)
        for k in ("chunks", "fired_chunks", "dropped_memory_items", "dropped_progress_items"):
            s[k] += int(g[k])
        s["max_tokens_before"] = max(s["max_tokens_before"], g.get("max_tokens_before") or 0)
    for s in out.values():
        s["episode_fired_rate"] = round(s["episodes_guard_fired"] / s["episodes"], 4) if s["episodes"] else None
        s["chunk_fired_rate"] = round(s["fired_chunks"] / s["chunks"], 6) if s["chunks"] else None
    return out


def write_guard_summary(out):
    """<out>/length-guard-summary.json from every episode JSON under <out>/episodes (any runner); rewritten by each
    runner as it finishes, so the last one covers the whole unit."""
    rows = [read_json(p) for p in sorted((out / "episodes").glob("*/*.json"))]
    per = guard_summary([r for r in rows if r])
    total = {k: sum(v[k] for v in per.values()) for k in ("episodes", "episodes_guard_fired", "chunks", "fired_chunks")}
    summary = {"at": utc_now(), "per_condition_task": per, "total": total}
    atomic_json(out / "length-guard-summary.json", summary)
    return total


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", default="", help="task names and/or registry task sets (e.g. composite_seen)")
    p.add_argument("--episodes", default="0-49", help="episode indices, e.g. 0-9 or 0,3,7-9")
    p.add_argument("--split", choices=["pretrain", "target"], default="pretrain",
                   help="kitchen split; the multi-task benchmark/leaderboard evaluates pretrain kitchens")
    p.add_argument("--seed-mode", choices=["per_episode", "official"], default="per_episode")
    p.add_argument("--base-seed", type=int, default=7, help="main.py Args.seed")
    p.add_argument("--noise", choices=["seeded", "server"], default="seeded")
    p.add_argument("--replan-steps", type=int, default=ro.REPLAN_STEPS)
    p.add_argument("--resize", type=int, default=ro.RESIZE)
    p.add_argument("--max-steps", type=int, default=0, help="override the registry horizon (smoke tests only)")
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--runner-id", type=int, default=0)
    p.add_argument("--num-runners", type=int, default=1, help="static sharding when --claims-dir is not given")
    p.add_argument("--claims-dir", type=pathlib.Path, default=None)
    p.add_argument("--max-attempts", type=int, default=2)
    p.add_argument("--fresh-env-every-episode", action="store_true")
    p.add_argument("--video", choices=["first", "all", "none"], default="first")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--port-file", type=pathlib.Path, default=None)
    p.add_argument("--server-pid", type=int, default=0)
    p.add_argument("--expect-instance", default="")
    p.add_argument("--expect-server", choices=["model", "stub", "mock"], default="model")
    p.add_argument("--require-renderer", default="", help="substring required in GL_RENDERER, e.g. NVIDIA or llvmpipe")
    p.add_argument("--connect-timeout", type=float, default=1800)
    p.add_argument("--request-timeout", type=float, default=300)
    p.add_argument("--make-timeout", type=float, default=1200)
    p.add_argument("--reset-timeout", type=float, default=1200)
    p.add_argument("--step-timeout", type=float, default=120)
    p.add_argument("--episode-timeout", type=float, default=4 * 3600)
    p.add_argument("--deadline-unix", type=float, default=0, help="do not start work that may end later")
    p.add_argument("--est-step-s", type=float, default=0.5, help="initial per-step estimate for --deadline-unix")
    p.add_argument("--condition",
                   choices=["I", "I+M", "I+P", "I+PM", "N", "D0", "D25", "D50", "D100", "C", "C+PM", "I+PM-KV"],
                   default=None,
                   help="wave-1 text condition, or a wave-2 addition (D0/D25/D50/D100/C/C+PM/I+PM-KV), from scripts/w1/robocasa_context.py "
                        "(default: main.py instruction)")
    p.add_argument("--context-dir", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent,
                   help="directory with robocasa_context.py (default: next to this runner)")
    p.add_argument("--pylib", type=pathlib.Path, nargs="*", default=None, help="extra sys.path (sentencepiece)")
    p.add_argument("--tokenizer", type=pathlib.Path, default=None, help="paligemma_tokenizer.model")
    p.add_argument("--n-table", type=pathlib.Path, default=None,
                   help="condition N: the training release manifest.json (n_target_tokens) or {\"tokens\": {task: n}}")
    p.add_argument("--token-cap", type=int, default=256)
    p.add_argument("--max-token-len", type=int, default=0,
                   help="length-guard budget (default: the W1 server's reported max_token_len, else --token-cap)")
    p.add_argument("--dataset-dir", type=pathlib.Path, default=None,
                   help="mock-replay verification: start episodes from these LeRobot demos (reset_to) instead of seeds")
    a = p.parse_args()
    if a.port_file is None and not a.port:
        p.error("--port or --port-file is required")
    if a.claims_dir is None and not 0 <= a.runner_id < a.num_runners:
        p.error("static sharding needs 0 <= --runner-id < --num-runners (or use --claims-dir)")
    faulthandler.enable()
    faulthandler.register(signal.SIGUSR1)
    runner_path = a.out / "runners" / ("runner-%s.json" % a.runner_id)
    record = {"runner_id": a.runner_id, "pid": os.getpid(), "host": socket.gethostname(), "started_at": utc_now(),
              "args": {k: str(v) for k, v in vars(a).items()}, "state": "starting"}
    atomic_json(runner_path, record)
    runner = Runner(a, record, runner_path)
    code = EXIT_OK
    try:
        t0 = time.perf_counter()
        import gymnasium  # noqa: F401
        import robocasa  # noqa: F401  registers robocasa/* gym ids
        record["import_s"] = round(time.perf_counter() - t0, 2)
        record["versions"] = versions()
        if not a.context_dir.is_dir():
            a.context_dir = pathlib.Path(__file__).resolve().parent
        record["context"] = setup_context(a)
        episodes = parse_episodes(a.episodes)
        tasks = [] if a.dataset_dir else resolve_tasks(a.tasks)
        if not a.dataset_dir and not tasks:
            raise SetupFailure("no tasks given")
        items = build_items(a, tasks, episodes)
        record.update(tasks=tasks, episodes=episodes, n_items=len(items), horizon_source=HORIZON_SOURCE)
        runner.conn = Connection(a).connect()
        record["server"] = runner.conn.metadata.get("context_vla")
        if record.get("context"):
            record["context"]["length_guard"] = setup_budget(a, record["server"] or {}, tasks)
        record["state"] = "running"
        atomic_json(runner_path, record)
        runner.claims = Claims(a.claims_dir, a.runner_id, a.num_runners)
        runner.run(items)
        if runner.counts["error"] or runner.counts["timeout"]:
            code = EXIT_EPISODE_ERRORS
        elif runner.counts["skipped_deadline"]:
            code = EXIT_INCOMPLETE
    except ServerFailure as exc:
        record["fatal"] = repr(exc)
        code = EXIT_SERVER
    except SetupFailure as exc:
        record["fatal"] = repr(exc)
        code = EXIT_SETUP
    except Exception as exc:  # noqa: BLE001
        record["fatal"] = repr(exc)
        record["traceback"] = traceback.format_exc()[-4000:]
        code = EXIT_SETUP
    finally:
        runner.env_holder.close()
        if a.condition:
            try:
                record["length_guard_summary"] = write_guard_summary(a.out)
            except Exception as exc:  # noqa: BLE001  (bookkeeping only)
                record["length_guard_summary_error"] = repr(exc)
        record.update(state="finished", finished_at=utc_now(), exit_code=code, counts=dict(runner.counts))
        atomic_json(runner_path, record)
        print("RUNNER_DONE " + json.dumps({"runner": a.runner_id, "exit_code": code, "counts": dict(runner.counts),
                                           "fatal": record.get("fatal")}), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
