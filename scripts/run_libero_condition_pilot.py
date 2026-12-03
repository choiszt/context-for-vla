#!/usr/bin/env python3
"""Frozen pi05_libero condition pilot; run in the official Python 3.8 client env.

Example (server runs separately in the OpenPI environment):
  python scripts/run_libero_condition_pilot.py --openpi-root third_party/openpi \
      --output-dir results/smoke --smoke
  python scripts/run_libero_condition_pilot.py --openpi-root third_party/openpi \
      --output-dir results/full --smoke-results results/smoke

The schedule is fixed before outcomes: LIBERO-10 tasks 0..4, initial states
0..19, four conditions = 400 rollouts. Smoke uses initial state 0 only (20).
Errors are retryable records, never successful or completed failures. Resume
skips only terminal records with video and trace artifacts still present.
Exit codes: 0 complete/pass, 2 runtime/artifact error, 3 smoke success gate,
4 prompt truncation, 5 paired-state mismatch, 6 configuration/gate error.
7 optional environment-step performance gate (technical error, retryable).
"""
import argparse
import collections
import contextlib
import datetime
import faulthandler
import hashlib
import importlib.util
import io
import json
import logging
import math
import os
import pathlib
import random
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import zipfile

from libero_conditions import (CONDITIONS, PROTOCOL_VERSION, TASK_OBJECT_PAIRS,
                               completed_keys, current_oracle_facts, episode_key,
                               make_condition, plan, read_jsonl, stable_seed)

CONTROL_KEY = "_context_vla"
MAX_SETTLE_ARCHIVE_BYTES = 32 * 1024 * 1024
MAX_SETTLE_ARCHIVE_ARRAYS = 512


class PilotError(RuntimeError):
    def __init__(self, message, exit_code=2):
        super().__init__(message)
        self.exit_code = exit_code


class PerformanceGateError(PilotError):
    def __init__(self, phase, step, elapsed_seconds, limit_seconds):
        self.details = {"reason": "performance_gate_failed", "phase": phase,
                        "step": step, "elapsed_seconds": elapsed_seconds,
                        "max_env_step_seconds": limit_seconds,
                        "checked_after_step_returned": True}
        super().__init__("performance_gate_failed: %s step %d took %.6fs, limit %.6fs"
                         % (phase, step, elapsed_seconds, limit_seconds), 7)


def check_step_performance(started, limit, phase, step):
    if started is not None:
        elapsed = time.perf_counter() - started
        if elapsed > limit:
            raise PerformanceGateError(phase, step, elapsed, limit)


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_revision(path, required=True):
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL, universal_newlines=True).strip()
    except (OSError, subprocess.CalledProcessError):
        if required:
            raise
        return None


def atomic_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(data, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(str(temporary), str(path))


def append_jsonl(path, row):
    started = time.perf_counter()
    encoded = json.dumps(row, sort_keys=True, allow_nan=False) + "\n"
    serialized = time.perf_counter()
    with path.open("a") as handle:
        handle.write(encoded)
        handle.flush()
        flushed = time.perf_counter()
        os.fsync(handle.fileno())
        synced = time.perf_counter()
    return {"trace_serialize_ms": (serialized - started) * 1000,
            "trace_write_flush_ms": (flushed - serialized) * 1000,
            "trace_fsync_ms": (synced - flushed) * 1000}


class EpisodeDiagnostics:
    """Observe the existing loop; never call the model or simulator in a thread."""
    def __init__(self, key, args):
        self.key = key
        self.started = time.perf_counter()
        self.interval = getattr(args, "progress_seconds", 30.0)
        self.stall_seconds = getattr(args, "stall_dump_seconds", 60.0)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.step = -1
        self.last_completed_step = -1
        self.chunk_index = None
        self.phase = "starting"
        self.phase_started = self.started
        self.totals = {}
        self.chunk = {}
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)
        self.thread.start()

    def _heartbeat(self):
        while not self.stop.wait(self.interval):
            with self.lock:
                now = time.perf_counter()
                record = {"event": "rollout_progress", "episode_key": self.key,
                          "step": self.step, "chunk_index": self.chunk_index,
                          "last_completed_step": self.last_completed_step,
                          "phase": self.phase, "phase_seconds": now - self.phase_started,
                          "episode_seconds": now - self.started,
                          "totals_ms": dict(self.totals)}
            logging.info("ROLLOUT_PROGRESS %s", json.dumps(record, sort_keys=True))

    def _add(self, values):
        with self.lock:
            for name, value in values.items():
                self.totals[name] = self.totals.get(name, 0.0) + value
                self.chunk[name] = self.chunk.get(name, 0.0) + value

    @contextlib.contextmanager
    def measure(self, phase):
        started = time.perf_counter()
        with self.lock:
            self.phase, self.phase_started = phase, started
        # A C-level watchdog can print stacks even when native work holds the
        # GIL. It diagnoses stalls; exit=False never changes rollout control.
        faulthandler.dump_traceback_later(self.stall_seconds, repeat=True, exit=False)
        try:
            yield
        finally:
            faulthandler.cancel_dump_traceback_later()
            self._add({phase + "_ms": (time.perf_counter() - started) * 1000})
            with self.lock:
                self.phase, self.phase_started = "between_operations", time.perf_counter()

    def append(self, path, row):
        with self.measure("trace_append"):
            parts = append_jsonl(path, row)
        self._add(parts)

    def begin_chunk(self, index):
        with self.lock:
            self.chunk_index = index
            self.chunk = {}

    def finish_chunk(self):
        with self.lock:
            if self.chunk_index is None:
                return None
            record = {"chunk_index": self.chunk_index, "through_step": self.step,
                      "timings_ms": dict(self.chunk)}
        # No additional trace write/fsync: the next request or episode_end
        # carries this completed chunk's counters as an additive field.
        logging.info("CHUNK_TIMING %s", json.dumps(record, sort_keys=True))
        return record

    def close(self):
        faulthandler.cancel_dump_traceback_later()
        self.stop.set()
        self.thread.join(timeout=2)


def actions_for_trace(array):
    """Keep actual numeric actions; spell non-finite values for strict JSON."""
    def convert(value):
        if isinstance(value, list):
            return [convert(item) for item in value]
        if isinstance(value, float) and not math.isfinite(value):
            return repr(value)
        return value
    return None if array is None else convert(array.tolist())


def renderer_diagnostics():
    """Query the context left current by env rendering; never create a context."""
    result = {"at": utc_now(), "MUJOCO_GL": os.environ.get("MUJOCO_GL"),
              "PYOPENGL_PLATFORM": os.environ.get("PYOPENGL_PLATFORM"),
              "MUJOCO_EGL_DEVICE_ID": os.environ.get("MUJOCO_EGL_DEVICE_ID"),
              "EGL_VENDOR_LIBRARY_FILENAMES": os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES")}
    try:
        from renderer_identity import read_renderer_identity
        result.update(read_renderer_identity())
        result["status"] = "available" if all(result[key] for key in
            ("GL_VENDOR", "GL_RENDERER", "GL_VERSION")) else "no_current_context"
    except Exception as error:
        # Optional diagnostic imports must not add a simulator dependency to
        # CPU mocks, nor change a valid rollout into an error.
        result.update(status="unavailable", error=type(error).__name__ + ": " + str(error))
    return result


def repair_last_append(path):
    """Preserve a killed final append separately before appending new records."""
    if not path.exists():
        return
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return
    boundary = data.rfind(b"\n") + 1
    tail = data[boundary:]
    try:
        json.loads(tail)
    except (ValueError, UnicodeDecodeError):
        recovery = path.with_name(path.name + ".partial-" + str(time.time_ns()))
        recovery.write_bytes(tail)
        with path.open("r+b") as handle:
            handle.truncate(boundary)
            handle.flush()
            os.fsync(handle.fileno())
    else:
        with path.open("ab") as handle:
            handle.write(b"\n")


def next_attempt(output_dir, key, rows):
    """Include orphan artifacts from a killed rollout; never overwrite them.

    The runner's output-directory flock serializes this allocation. A trace
    may contain only a partial line and need not have reached episodes.jsonl.
    Its occupied filename alone is sufficient to reserve the attempt number.
    """
    highest = max((row.get("attempt", 0) for row in rows if row["episode_key"] == key), default=0)
    pattern = re.compile(re.escape(key) + r"-attempt(\d+)(?:\.(?:jsonl|mp4|png)|-renderer\.json|-settle\.npz)$")
    for subdir in ("traces", "videos", "diagnostics"):
        for path in (output_dir / subdir).glob(key + "-attempt*"):
            match = pattern.fullmatch(path.name)
            if match:
                highest = max(highest, int(match.group(1)))
    return highest + 1


@contextlib.contextmanager
def deadline(seconds):
    def timeout_handler(signum, frame):
        raise TimeoutError("Operation exceeded %.0f seconds" % seconds)
    previous = signal.signal(signal.SIGALRM, timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def load_official(root):
    source = root / "examples/libero/main.py"
    if not source.is_file():
        raise PilotError("Missing official LIBERO main.py: " + str(source), 6)
    sys.path.insert(0, str(root / "packages/openpi-client/src"))
    spec = importlib.util.spec_from_file_location("official_openpi_libero_eval", str(source))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def connect_client(official, args):
    expiry = time.monotonic() + args.connect_timeout
    url = "http://%s:%d/healthz" % (args.host, args.port)
    while True:
        try:
            with urllib.request.urlopen(url, timeout=3) as response:
                if response.status == 200:
                    break
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        if time.monotonic() > expiry:
            raise PilotError("Policy health endpoint did not become ready: " + url)
        time.sleep(2)
    with deadline(args.request_timeout):
        client = official._websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    metadata = client.get_server_metadata()
    audit = metadata.get("context_vla", {})
    if (audit.get("protocol") != PROTOCOL_VERSION or audit.get("config") != "pi05_libero"
            or audit.get("weights_frozen") is not True or audit.get("discrete_state_input") is not False):
        raise PilotError("Require serve_condition_policy.py with frozen pi05_libero", 6)
    if audit.get("action_horizon") != 10 or audit.get("max_token_len") != 200:
        raise PilotError("Unexpected official pi05_libero horizon/token configuration", 6)
    return client, metadata


def validate_smoke(smoke_dir, spec):
    if smoke_dir is None:
        raise PilotError("Full run requires --smoke-results from a passed 20-episode smoke", 6)
    try:
        summary = json.loads((smoke_dir / "summary.json").read_text())
        manifest = json.loads((smoke_dir / "manifest.json").read_text())["specification"]
    except (OSError, ValueError) as error:
        raise PilotError("Cannot read smoke gate: " + str(error), 6)
    if not summary.get("smoke_passed") or summary.get("planned_episodes") != 20:
        raise PilotError("Smoke gate has not passed all 20 planned episodes", 6)
    for key in ("script_hashes", "openpi_commit", "libero_commit", "server_metadata", "render_backend",
                "environment_initialization",
                "experiment_seed", "task_records", "official_protocol"):
        if manifest.get(key) != spec.get(key):
            raise PilotError("Smoke/full specification mismatch: " + key, 6)
    rows = read_jsonl(smoke_dir / "episodes.jsonl")
    if len(completed_keys(rows, smoke_dir)) != 20:
        raise PilotError("Smoke artifacts are incomplete or missing", 6)
    load_paired_states(rows, smoke_dir)


def projected_debug_image(image, oracle, path):
    from PIL import Image, ImageDraw
    picture = Image.fromarray(image.copy())
    draw = ImageDraw.Draw(picture)
    width, height = picture.size
    for name, point in oracle["points"].items():
        x, y = point["policy_uv"][0] * (width - 1), point["policy_uv"][1] * (height - 1)
        if 0 <= x < width and 0 <= y < height:
            draw.line((x - 4, y, x + 4, y), fill=(255, 0, 0), width=2)
            draw.line((x, y - 4, x, y + 4), fill=(255, 0, 0), width=2)
            draw.text((max(0, min(x + 3, width - 80)), max(0, y - 10)), name, fill=(255, 0, 0))
    picture.save(str(path))


def validate_pairing_evidence(row, output_dir):
    """Reconcile a committed digest with its bounded, non-pickle NPZ evidence."""
    import numpy as np

    key = row.get("episode_key", "unknown")
    try:
        name = row.get("settle_states")
        if not isinstance(name, str) or not name:
            raise ValueError("missing settle_states path")
        path = (output_dir / name).resolve()
        path.relative_to(output_dir.resolve())
        recorded_sha = row.get("settle_states_sha256")
        if not isinstance(recorded_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", recorded_sha):
            raise ValueError("missing or malformed settle_states_sha256")
        if not path.is_file() or not 0 < path.stat().st_size <= MAX_SETTLE_ARCHIVE_BYTES:
            raise ValueError("NPZ is missing, empty, or exceeds the size limit")
        with path.open("rb") as handle:
            raw = handle.read(MAX_SETTLE_ARCHIVE_BYTES + 1)
        if not raw or len(raw) > MAX_SETTLE_ARCHIVE_BYTES:
            raise ValueError("NPZ is empty or exceeds the size limit")
        if hashlib.sha256(raw).hexdigest() != recorded_sha:
            raise ValueError("NPZ file SHA256 does not match the journal")
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            members = archive.infolist()
            if not 0 < len(members) <= MAX_SETTLE_ARCHIVE_ARRAYS:
                raise ValueError("NPZ array count exceeds the limit")
            if (len({member.filename for member in members}) != len(members)
                    or any(not member.filename.endswith(".npy") for member in members)):
                raise ValueError("NPZ has duplicate or non-array members")
            if sum(member.file_size for member in members) > MAX_SETTLE_ARCHIVE_BYTES:
                raise ValueError("NPZ expanded size exceeds the limit")
            for member in members:
                with archive.open(member) as stream:
                    version = np.lib.format.read_magic(stream)
                    if version not in ((1, 0), (2, 0)):
                        raise ValueError("Unsupported diagnostic NPY version")
                    header_start = stream.tell()
                    length_bytes = 2 if version == (1, 0) else 4
                    if int.from_bytes(stream.read(length_bytes), "little") > 65536:
                        raise ValueError("NPY header exceeds the size limit")
                    stream.seek(header_start)
                    reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                              else np.lib.format.read_array_header_2_0)
                    shape, _, dtype = reader(stream)
                    if dtype.hasobject:
                        raise ValueError("Object arrays are forbidden in diagnostic NPZ")
                    array_bytes = math.prod(shape) * dtype.itemsize
                    if array_bytes > MAX_SETTLE_ARCHIVE_BYTES or stream.tell() + array_bytes != member.file_size:
                        raise ValueError("NPY shape and payload size disagree or exceed the limit")
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            states = {name: archive[name] for name in archive.files}
        required = {"after_step_09", "after_step_09__policy_state",
                    "after_step_09__image_sha256", "after_step_09__wrist_image_sha256"}
        if not required.issubset(states):
            raise ValueError("NPZ lacks settled state or initial policy observations")
        digest = reset_state_digest(states, "after_step_09")
        if digest != row.get("pairing_state_sha256"):
            raise ValueError("NPZ pairing digest does not match the journal")
        return digest
    except Exception as error:
        raise PilotError("Invalid committed pairing evidence for %s: %s" % (key, error), 5) from error


def load_paired_states(rows, output_dir):
    """Only committed, artifact-backed episodes establish a pairing anchor.

    Rejected attempts remain in the append-only journal for diagnosis. Their
    mismatching state must not prevent a later attempt from matching the
    already committed baseline. Conflicting committed episodes still fail.
    """
    paired_states = {}
    for row in rows:
        if (row.get("status") not in ("completed_success", "completed_failure")
                or row.get("artifact_complete") is not True):
            continue
        # Missing evidence is fatal even if another artifact also disappeared.
        # Never silently discard an already committed scientific outcome.
        digest = validate_pairing_evidence(row, output_dir)
        if not completed_keys([row], output_dir):
            continue
        pair = "%d:%d" % (row["task_id"], row["init_id"])
        if pair in paired_states and paired_states[pair] != digest:
            raise PilotError("Stored paired states differ: " + pair, 5)
        paired_states[pair] = digest
    return paired_states


def save_settle_states(np, path, states):
    """Preserve exact float bits before checking, including rejected attempts."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, **states)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(str(temporary), str(path))


def capture_reset_state(np, env, label):
    """Read diagnostics only: never forward, render, step, or alter RNG state.

    LIBERO's flattened state omits model fixtures, solver warmstart and the
    controller reference. Keep these too so a first-step divergence is
    diagnosable. Missing fields are tolerated for CPU interface mocks.
    """
    result = {label: np.asarray(env.get_sim_state()).copy()}
    sim = getattr(env, "sim", None)
    for owner_name, fields in (
            ("data", ("qacc_warmstart", "ctrl", "qfrc_applied", "xfrc_applied")),
            ("model", ("body_pos", "body_quat"))):
        owner = getattr(sim, owner_name, None)
        for field in fields:
            value = getattr(owner, field, None)
            if value is not None:
                result[label + "__" + owner_name + "__" + field] = np.asarray(value).copy()
    domain = getattr(env, "env", None)
    samplers = getattr(domain, "object_property_initializers", None)
    if samplers is not None:
        result[label + "__property_initializer_count"] = np.asarray(len(samplers), dtype=np.int64)
    for index, robot in enumerate(getattr(domain, "robots", ())):
        controller = getattr(robot, "controller", None)
        for field in ("initial_joint", "goal_pos", "goal_ori", "new_update"):
            value = getattr(controller, field, None)
            if value is not None:
                result[label + "__controller_%d__" % index + field] = np.asarray(value).copy()
    rng = np.random.get_state()
    encoded = json.dumps([rng[0], rng[1].tolist(), int(rng[2]), int(rng[3]), float(rng[4])]).encode()
    result[label + "__numpy_rng_sha256"] = np.frombuffer(hashlib.sha256(encoded).digest(), dtype=np.uint8)
    return result


def reset_state_digest(states, label):
    """Hash typed arrays, including fixtures/controller omitted by LIBERO."""
    digest = hashlib.sha256()
    for name in sorted(states):
        if name != label and not name.startswith(label + "__"):
            continue
        value = states[name]
        if value.dtype.hasobject:
            raise PilotError("Non-numeric initialization diagnostic: " + name, 6)
        header = json.dumps([name, value.dtype.str, list(value.shape)], separators=(",", ":")).encode()
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        raw = value.tobytes()
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


def create_episode_env(official, task, args, task_id, init_id):
    # Pinned LIBERO accumulates object-property samplers across hard resets.
    # A fresh domain prevents history-dependent fixture randomization. Seed
    # before construction too: the constructor already initializes a scene.
    seed = stable_seed("environment", args.seed, task_id, init_id)
    official.np.random.seed(seed)
    random.seed(seed)
    with deadline(args.request_timeout):
        return official._get_libero_env(task, official.LIBERO_ENV_RESOLUTION, seed)


def prepare_policy_observation(official, obs):
    np = official.np
    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    img = official.image_tools.convert_to_uint8(official.image_tools.resize_with_pad(img, 224, 224))
    wrist = official.image_tools.convert_to_uint8(official.image_tools.resize_with_pad(wrist, 224, 224))
    state = np.concatenate((obs["robot0_eef_pos"], official._quat2axisangle(obs["robot0_eef_quat"]),
                            obs["robot0_gripper_qpos"]))
    return img, wrist, state


def run_episode(official, client, env, instruction, task_id, init_id, condition,
                initial_state, args, attempt, paired_states):
    np = official.np
    max_env_step_seconds = getattr(args, "max_env_step_seconds", 0.0)
    key = episode_key(task_id, init_id, condition)
    stem = "%s-attempt%03d" % (key, attempt)
    trace_path = args.output_dir / "traces" / (stem + ".jsonl")
    video_path = args.output_dir / "videos" / (stem + ".mp4")
    pair_key = "%d:%d" % (task_id, init_id)
    env_seed = stable_seed("environment", args.seed, task_id, init_id)
    started = time.perf_counter()
    row = {"episode_key": key, "task_id": task_id, "init_id": init_id,
           "condition": condition, "attempt": attempt, "started_at": utc_now(),
           "instruction": instruction, "experiment_seed": args.seed, "env_seed": env_seed,
           "initial_state_sha256": hashlib.sha256(np.asarray(initial_state).tobytes()).hexdigest(),
           "trace": str(trace_path.relative_to(args.output_dir)),
           "video": str(video_path.relative_to(args.output_dir)),
           "status": "error", "success": False, "artifact_complete": False,
           "runtime_diagnostics": {"max_env_step_seconds": max_env_step_seconds},
           "control_steps": 0, "policy_calls": 0, "producer_ms": 0.0, "policy_wall_ms": 0.0}
    writer = None
    frame_count = 0
    error_code = 0
    diagnostics = EpisodeDiagnostics(key, args)
    previous_chunk_timing = None
    try:
        # Repeat reset and post-settle state exactly for each condition in a pair.
        np.random.seed(env_seed)
        random.seed(env_seed)
        env.seed(env_seed)
        with deadline(args.request_timeout):
            with diagnostics.measure("env_reset"):
                env.reset()
            settle_states = capture_reset_state(np, env, "post_reset")
            with diagnostics.measure("set_init_state"):
                obs = env.set_init_state(initial_state)
        settle_states.update(capture_reset_state(np, env, "restored"))
        with diagnostics.measure("renderer_query"):
            graphics = renderer_diagnostics()
            graphics_path = args.output_dir / "diagnostics" / (stem + "-renderer.json")
            atomic_json(graphics_path, graphics)
            row["renderer_diagnostic"] = str(graphics_path.relative_to(args.output_dir))
            logging.info("RENDERER_DIAGNOSTIC %s", json.dumps(graphics, sort_keys=True))
        control = {"protocol": PROTOCOL_VERSION, "episode_key": key, "command": "reset"}
        client.reset()  # Official client no-op; the audited remote reset below is required.
        with deadline(args.request_timeout):
            with diagnostics.measure("policy_reset"):
                reset_reply = client.infer({CONTROL_KEY: control})
        if reset_reply.get("context_audit", {}).get("reset") is not True:
            raise PilotError("Server did not acknowledge episode reset", 6)
        diagnostics.append(trace_path, {"event": "reset", "reply": reset_reply})
        # Official protocol: wait ten dummy actions after restoring saved init.
        for settle_step in range(10):
            step_started = time.perf_counter() if max_env_step_seconds > 0 else None
            with diagnostics.measure("settle_step"):
                obs, _, _, _ = env.step(official.LIBERO_DUMMY_ACTION)
            settle_states.update(capture_reset_state(np, env, "after_step_%02d" % settle_step))
            check_step_performance(step_started, max_env_step_seconds, "settle_step", settle_step)
        flat_state = settle_states["after_step_09"]
        digest = hashlib.sha256(flat_state.tobytes()).hexdigest()
        row["settled_state_sha256"] = digest
        with diagnostics.measure("image_prep"):
            initial_observation = prepare_policy_observation(official, obs)
        img, wrist_img, policy_state = initial_observation
        for name, value in (("image", img), ("wrist_image", wrist_img)):
            image_hash = hashlib.sha256(value.tobytes())
            row["initial_" + name + "_sha256"] = image_hash.hexdigest()
            settle_states["after_step_09__" + name + "_sha256"] = np.frombuffer(image_hash.digest(), dtype=np.uint8)
        settle_states["after_step_09__policy_state"] = policy_state.copy()
        pairing_digest = reset_state_digest(settle_states, "after_step_09")
        row["pairing_state_sha256"] = pairing_digest
        previous = paired_states.get(pair_key)
        state_path = args.output_dir / "diagnostics" / (stem + "-settle.npz")
        with diagnostics.measure("settle_state_write"):
            save_settle_states(np, state_path, settle_states)
        row["settle_states"] = str(state_path.relative_to(args.output_dir))
        row["settle_states_sha256"] = sha_file(state_path)
        diagnostics.append(trace_path, {"event": "settled_state", "sha256": digest,
            "pair_key": pair_key, "pairing_sha256": pairing_digest, "anchor_sha256": previous,
            "matches_anchor": previous is None or previous == pairing_digest,
            "states": row["settle_states"], "states_sha256": row["settle_states_sha256"]})
        if previous is not None and previous != pairing_digest:
            raise PilotError("Initial state differs across paired conditions: " + pair_key, 5)
        paired_states[pair_key] = pairing_digest
        action_plan = collections.deque()
        done = False
        # Official LIBERO-10 horizon: 520 control actions, in addition to wait=10.
        with diagnostics.measure("video_open"):
            writer = official.imageio.get_writer(str(video_path), fps=10)
        for step in range(520):
            if not action_plan:
                previous_chunk_timing = diagnostics.finish_chunk()
                diagnostics.begin_chunk(row["policy_calls"])
            diagnostics.step = step
            with diagnostics.measure("image_prep"):
                img, wrist_img, policy_state = (initial_observation if step == 0
                                                else prepare_policy_observation(official, obs))
            with diagnostics.measure("video_append"):
                writer.append_data(img)
            frame_count += 1
            if not action_plan:
                with diagnostics.measure("condition_producer"):
                    oracle = current_oracle_facts(env, task_id, obs["agentview_image"].shape)
                    packet = make_condition(instruction, oracle, condition)
                if condition != "baseline" and packet["prompt"] == instruction:
                    raise PilotError("Condition unexpectedly equals baseline", 6)
                if step == 0:
                    debug_path = args.output_dir / "diagnostics" / (stem + ".png")
                    with diagnostics.measure("projection_image_write"):
                        projected_debug_image(img, oracle, debug_path)
                    row["projection_diagnostic"] = str(debug_path.relative_to(args.output_dir))
                element = {
                    "observation/image": img,
                    "observation/wrist_image": wrist_img,
                    "observation/state": policy_state,
                    "prompt": packet["prompt"],
                }
                chunk = row["policy_calls"]
                request_control = {"protocol": PROTOCOL_VERSION, "episode_key": key, "command": "infer",
                                   "experiment_seed": args.seed, "task_id": task_id,
                                   "init_id": init_id, "chunk_index": chunk}
                event = {"event": "policy_request", "step": step, "chunk_index": chunk,
                         "condition": packet, "oracle": oracle,
                         "previous_chunk_timing": previous_chunk_timing,
                         "state": element["observation/state"].tolist(),
                         "image_sha256": hashlib.sha256(img.tobytes()).hexdigest(),
                         "wrist_image_sha256": hashlib.sha256(wrist_img.tobytes()).hexdigest()}
                diagnostics.append(trace_path, event)
                element[CONTROL_KEY] = request_control
                infer_started = time.perf_counter()
                with deadline(args.request_timeout):
                    with diagnostics.measure("policy"):
                        result = client.infer(element)
                wall_ms = (time.perf_counter() - infer_started) * 1000
                audit = result.get("context_audit", {})
                action_chunk = np.asarray(result["actions"]) if "actions" in result else None
                diagnostics.append(trace_path, {"event": "policy_response", "step": step,
                    "chunk_index": chunk, "context_audit": audit, "wall_ms": wall_ms,
                    "actions": actions_for_trace(action_chunk),
                    "action_shape": None if action_chunk is None else list(action_chunk.shape),
                    "action_dtype": None if action_chunk is None else str(action_chunk.dtype),
                    "error": result.get("error"), "policy_timing": result.get("policy_timing"),
                    "server_timing": result.get("server_timing")})
                if audit.get("truncated") or result.get("error") == "prompt_truncated":
                    raise PilotError("Prompt truncated; stop before continuing any experiment", 4)
                if result.get("error"):
                    raise PilotError("Policy adapter error: " + str(result["error"]))
                if (audit.get("protocol") != PROTOCOL_VERSION or audit.get("episode_key") != key
                        or audit.get("chunk_index") != chunk or audit.get("prompt") != packet["prompt"]):
                    raise PilotError("Missing/mismatched policy input attestation", 6)
                expected_seed = stable_seed(args.seed, task_id, init_id, chunk)
                if audit.get("noise_seed") != expected_seed:
                    raise PilotError("Noise pairing failed", 5)
                if action_chunk is None:
                    raise PilotError("Policy response has no actions")
                if action_chunk.shape != (10, 7) or not np.isfinite(action_chunk).all():
                    raise PilotError("Invalid action chunk: %s" % (action_chunk.shape,))
                # Same official default execution: keep five actions from horizon ten.
                action_plan.extend(action_chunk[:5])
                row["policy_calls"] += 1
                row["producer_ms"] += oracle["producer_ms"]
                row["policy_wall_ms"] += wall_ms
                row["max_prompt_tokens"] = max(row.get("max_prompt_tokens", 0), audit["tokens_before_truncation"])
            action = action_plan.popleft()
            step_started = time.perf_counter() if max_env_step_seconds > 0 else None
            with diagnostics.measure("env_step"):
                obs, reward, done, info = env.step(action.tolist())
            diagnostics.last_completed_step = step
            row["control_steps"] += 1
            check_step_performance(step_started, max_env_step_seconds, "env_step", step)
            # Reward/done only determine evaluation outcome, never condition content.
            if done:
                break
        row["success"] = bool(done)
        row["status"] = "completed_success" if done else "completed_failure"
    except Exception as error:
        row["status"] = "error"
        row["success"] = False
        row["error"] = {"type": type(error).__name__, "message": str(error),
                        "traceback": traceback.format_exc()}
        if isinstance(error, PerformanceGateError):
            row["error"].update(error.details)
        error_code = getattr(error, "exit_code", 2)
    finally:
        if writer is not None:
            try:
                with diagnostics.measure("video_close"):
                    writer.close()
            except Exception as error:
                row.update(status="error", success=False, error={"type": type(error).__name__, "message": str(error)})
                error_code = 2
        row["frames"] = frame_count
        row["finished_at"] = utc_now()
        row["wall_seconds"] = time.perf_counter() - started
        if row["status"] != "error":
            if not video_path.is_file() or video_path.stat().st_size == 0 or frame_count == 0:
                row.update(status="error", success=False, error={"type": "ArtifactError", "message": "Missing video"})
                error_code = 2
            else:
                row["artifact_complete"] = True
        row["last_chunk_timing"] = diagnostics.finish_chunk()
        row["diagnostic_totals_ms"] = dict(diagnostics.totals)
        try:
            diagnostics.append(trace_path, {"event": "episode_end", "status": row["status"],
                "success": row["success"], "last_chunk_timing": row["last_chunk_timing"],
                "diagnostic_totals_ms": row["diagnostic_totals_ms"],
                "error": row.get("error")})
            diagnostics.append(args.output_dir / "episodes.jsonl", row)
        finally:
            diagnostics.close()
    return row, error_code


def summarize(args, scheduled, rows, exit_code):
    complete = completed_keys(rows, args.output_dir)
    latest = {row["episode_key"]: row for row in rows if row["episode_key"] in complete
              and row["status"] in ("completed_success", "completed_failure")}
    selected = {episode_key(*item) for item in scheduled}
    complete &= selected
    by_condition = {}
    for condition in CONDITIONS:
        values = [latest[key] for key in complete if latest[key]["condition"] == condition]
        by_condition[condition] = {"completed": len(values), "successes": sum(row["success"] for row in values)}
    all_done = len(complete) == len(scheduled)
    smoke_passed = (args.smoke and not args.baseline_only and all_done and exit_code == 0
                    and by_condition["baseline"]["successes"] >= 1)
    summary = {"updated_at": utc_now(), "planned_episodes": len(scheduled), "completed_episodes": len(complete),
               "complete": all_done, "by_condition": by_condition,
               "error_attempts": sum(row["status"] == "error" for row in rows),
               "smoke_passed": bool(smoke_passed), "exit_code": exit_code}
    if args.smoke and not args.baseline_only and all_done and exit_code == 0 and not smoke_passed:
        summary["exit_code"] = 3
        summary["gate_reason"] = "Baseline had zero successes in five fixed smoke episodes"
    atomic_json(args.output_dir / "summary.json", summary)
    return summary


def run(args):
    official = load_official(args.openpi_root)
    np = official.np
    scheduled = plan(args.smoke, args.baseline_only)
    suite = official.benchmark.get_benchmark_dict()["libero_10"](task_order_index=0)
    tasks = {i: suite.get_task(i) for i in range(5)}
    states = {i: suite.get_task_init_states(i) for i in range(5)}
    for task_id, values in states.items():
        if len(values) < (1 if args.smoke else 20):
            raise PilotError("Too few initial states for task %d" % task_id, 6)
    client, metadata = connect_client(official, args)
    root = pathlib.Path(__file__).resolve().parent
    task_records = [{"task_id": i, "name": tasks[i].name, "instruction": tasks[i].language,
                     "bddl_file": tasks[i].bddl_file, "pairs": TASK_OBJECT_PAIRS[i],
                     "initial_states_sha256": hashlib.sha256(np.asarray(states[i][:20]).tobytes()).hexdigest()}
                    for i in range(5)]
    spec = {"protocol": PROTOCOL_VERSION, "suite": "libero_10", "task_order_index": 0,
            "render_backend": os.environ.get("MUJOCO_GL"),
            "experiment_seed": args.seed, "smoke": args.smoke, "baseline_only": args.baseline_only,
            "schedule": scheduled, "task_records": task_records, "server_metadata": metadata,
            "openpi_commit": git_revision(args.openpi_root),
            "libero_commit": git_revision(args.openpi_root / "third_party/libero"),
            "project_commit": git_revision(root.parent, required=False),
            "script_hashes": {p.name: sha_file(p) for p in (root / "libero_conditions.py",
                root / "run_libero_condition_pilot.py", root / "serve_condition_policy.py",
                root / "renderer_identity.py")},
            "official_main_sha256": sha_file(args.openpi_root / "examples/libero/main.py"),
            "environment_initialization": {
                "version": "fresh-domain-seeded-before-construction-v2",
                "lifetime": "one independently constructed environment per episode",
                "construction_and_reset_seed": "stable_seed(environment, experiment_seed, task_id, init_id)",
                "pairing": "exact typed arrays: settled flat state, solver/control state, fixture transforms, controller references, sampler count, numpy RNG, processed front/wrist images and native policy state",
                "reason": "pinned LIBERO accumulates object_property_initializers across hard resets"},
            "official_protocol": {"resize": 224, "render_resolution": official.LIBERO_ENV_RESOLUTION,
                "wait_steps": 10, "horizon_control_steps": 520, "action_chunk": 10,
                "execute_per_chunk": 5, "flip": "both image axes", "video_fps": 10},
            "condition_source": "current-state oracle; fixed body identities; no future/goal/reward access",
            "producer_cost_control": "oracle producer executes for every condition, including baseline",
            "redundant_length_control": "approximate word count; exact tokenizer lengths logged"}
    # Canonical JSON avoids tuple/list differences when comparing resumed manifests.
    spec = json.loads(json.dumps(spec, sort_keys=True))
    if metadata["context_vla"]["openpi_commit"] != spec["openpi_commit"]:
        raise PilotError("Client/server OpenPI versions differ", 6)
    manifest_path = args.output_dir / "manifest.json"
    runtime = {"max_env_step_seconds": getattr(args, "max_env_step_seconds", 0.0),
               "PILOT_POLICY_COMMAND_BUFFER": os.environ.get("PILOT_POLICY_COMMAND_BUFFER"),
               "XLA_FLAGS": os.environ.get("XLA_FLAGS")}
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing["specification"] != spec:
            raise PilotError("Existing output manifest differs; use a new output directory", 6)
    else:
        atomic_json(manifest_path, {"created_at": utc_now(), "specification": spec,
                                  "python": sys.version, "command": sys.argv, "runtime": runtime})
    # Runtime gates may differ between smoke and full without changing the
    # scientific specification. Preserve the original manifest on resume and
    # record the effective diagnostics for every invocation separately.
    append_jsonl(args.output_dir / "runtime-history.jsonl", {"started_at": utc_now(), **runtime})
    if not args.smoke and not args.baseline_only:
        validate_smoke(args.smoke_results, spec)
    episodes = args.output_dir / "episodes.jsonl"
    repair_last_append(episodes)
    rows = read_jsonl(episodes)
    complete = completed_keys(rows, args.output_dir)
    paired_states = load_paired_states(rows, args.output_dir)
    exit_code = 0
    env = None
    try:
        for task_id, init_id, condition in scheduled:
            key = episode_key(task_id, init_id, condition)
            if key in complete:
                continue
            env, instruction = create_episode_env(official, tasks[task_id], args, task_id, init_id)
            attempt = next_attempt(args.output_dir, key, rows)
            logging.info("Starting %s attempt %d", key, attempt)
            row, exit_code = run_episode(official, client, env, instruction, task_id, init_id, condition,
                                        states[task_id][init_id], args, attempt, paired_states)
            rows.append(row)
            env.close()
            env = None
            summarize(args, scheduled, rows, exit_code)
            logging.info("%s: %s, %d steps", key, row["status"], row["control_steps"])
            if exit_code:
                break
    finally:
        if env is not None:
            env.close()
    summary = summarize(args, scheduled, rows, exit_code)
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary["exit_code"]


def main():
    faulthandler.enable(all_threads=True)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--openpi-root", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--baseline-only", action="store_true", help="Native-input precheck; does not satisfy full-run gate")
    parser.add_argument("--smoke-results", type=pathlib.Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--connect-timeout", type=float, default=1800)
    parser.add_argument("--request-timeout", type=float, default=300)
    parser.add_argument("--progress-seconds", type=float, default=30,
                        help="Diagnostic heartbeat interval; never advances the simulator")
    parser.add_argument("--stall-dump-seconds", type=float, default=60,
                        help="Print Python thread stacks if an operation stalls; do not terminate it")
    parser.add_argument("--max-env-step-seconds", type=float, default=0,
                        help="Optional technical performance gate after each env.step returns; 0 disables")
    parser.add_argument("--dry-run", action="store_true", help="Print fixed schedule without importing simulator/GPU dependencies")
    args = parser.parse_args()
    if args.progress_seconds <= 0 or args.stall_dump_seconds <= 0:
        parser.error("Diagnostic intervals must be positive")
    if not math.isfinite(args.max_env_step_seconds) or args.max_env_step_seconds < 0:
        parser.error("--max-env-step-seconds must be finite and nonnegative")
    if args.dry_run:
        print(json.dumps({"episodes": len(plan(args.smoke, args.baseline_only)),
                          "schedule": plan(args.smoke, args.baseline_only)}, indent=2))
        return 0
    args.openpi_root = args.openpi_root.resolve()
    args.output_dir = args.output_dir.resolve()
    if args.smoke_results:
        args.smoke_results = args.smoke_results.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("traces", "videos", "diagnostics"):
        (args.output_dir / name).mkdir(exist_ok=True)
    import fcntl
    with (args.output_dir / ".runner.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PilotError("Another runner owns this output directory", 6)
        try:
            return run(args)
        except Exception as error:
            code = getattr(error, "exit_code", 2)
            atomic_json(args.output_dir / "run_error.json", {"at": utc_now(), "exit_code": code,
                "type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()})
            logging.exception("Pilot stopped")
            return code


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
