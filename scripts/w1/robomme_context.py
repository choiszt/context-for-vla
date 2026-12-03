#!/usr/bin/env python3
"""Context generator for RoboMME: `progress` and `memory` fields (Context-for-VLA).

One code path for the training release (demo replay, in a
release builder that is not in this repository) and closed-loop evaluation (robomme_eval.py --condition):

    ctx = EpisodeContext(task_id, env)        # right after env.reset()
    ctx.update()                              # after reset and after EVERY env.step (events are tracked per step)
    progress, memory = ctx.fields()           # at a frame / at the start of an action chunk
    prompt = render_prompt(cond, instruction, progress, memory, counter)   # cond in CONDITIONS

Rules implemented here (per task details in TASK_NOTES):
  * causal: only the current simulator state, events observed by update() so far, and the in-episode video
    demonstration, which RoboMME plays inside reset() before the policy acts. Never the future plan, the
    recorded demonstrations' subtask labels/boundaries, or step numbers.
  * progress = completed subtasks as counts / past-tense facts ("none" if nothing yet). Completion comes from the
    environment's own online checker (task_list[:timestep], the state that advances `simple_subgoal_online`), or
    from physical event counters (BinFill bin counters, StopCube arrivals). The current or next subtask is never
    written (the official subgoal text often *is* the answer).
  * memory = facts that were shown earlier and are not visible now ("none" otherwise): which container hides which
    colour (after the containers covered the cubes), which cubes were highlighted (after the highlight ended),
    what the video demonstration did (all video tasks). Objects are referred to by their current position in the
    256x256 front image as <row, col> (pinhole projection of the actor pose; the official grounded subgoals use
    the same <y, x> convention from segmentation centroids).
  * format: "<instruction>\nprogress: <p>\nmemory: <m>" (I+PM); I+P / I+M keep only their line; N is the I+PM
    template with both field values replaced by "none" fillers. N carries no information: it is constant within
    an episode and as long as the task's longest I+PM prompt (|diff| <= 1 token; the per-task target and the
    progress/memory filler split come from the release manifest "null_template", see null_spec_for_task), which
is the contract checked by the release checks. Tokens are counted with the pi0.5 PaliGemma tokenizer
    path (prompt.strip().replace("_"," ").replace("\\n"," "), BOS, + "\\n").
"""
from __future__ import annotations

import hashlib
import random
import re
from typing import Callable, Optional

VERSION = "w1-robomme-context-v1"
CONDITIONS = ("I", "I+M", "I+P", "I+PM", "N")
NONE = "none"

# ---------------------------------------------------------------------------------------- text extension
# Additional conditions (dose, imperative subgoal, key-value serialization).
# These conditions are ADDITIVE: nothing
# above this block changes, CONDITIONS/VERSION/render_prompt's original 5 branches keep their exact prior
# behaviour, and every new condition is opt-in through a new render_prompt() branch or a new function below.
W2_VERSION = "w2-robomme-text-v1"
DOSE_LEVELS = (0, 25, 50, 100)
DOSE_CONDITIONS = tuple("D%d" % d for d in DOSE_LEVELS)          # D0, D25, D50, D100
SUBGOAL_CONDITIONS = ("C", "C+PM")
KV_CONDITION = "I+PM-KV"
NEW_CONDITIONS = DOSE_CONDITIONS + SUBGOAL_CONDITIONS + (KV_CONDITION,)
ALL_CONDITIONS = CONDITIONS + NEW_CONDITIONS
MISSING = "withheld"  # dose marker for a fact that DID happen but is withheld at this dose (distinct from NONE,
                       # which means nothing has happened yet -- see dose_render_field's docstring)
TASKS = ["BinFill", "StopCube", "PickXtimes", "SwingXtimes", "ButtonUnmask", "VideoUnmask", "VideoUnmaskSwap",
         "ButtonUnmaskSwap", "PickHighlight", "VideoRepick", "VideoPlaceButton", "VideoPlaceOrder", "MoveCube",
         "InsertPeg", "PatternLock", "RouteStick"]
SKIP_NAMES = {"static", "no record", "remain static"}

TASK_NOTES = {
    "BinFill": ("progress: cubes counted by the env when dropped into the bin (red/blue/green_cubes_in_bin); "
                "binned cubes are teleported away", "none"),
    "StopCube": ("progress: arrivals of the moving cube on the target, counted per step from cube/target poses "
                 "(entry < 3 cube half-sizes, exit > 4)", "none"),
    "PickXtimes": ("progress: completed pick / place-on-target subtasks", "none"),
    "SwingXtimes": ("progress: completed pick, right-/left-target visits, put-down", "none"),
    "ButtonUnmask": ("progress: button pressed, containers lifted / put down",
                     "memory: colour -> container, after the containers were seen away and then covered the cubes"),
    "VideoUnmask": ("progress: containers lifted / put down", "memory: colour -> container, shown in the video"),
    "VideoUnmaskSwap": ("progress: containers lifted / put down",
                        "memory: colour -> container after the swaps shown in the video (tracked containers)"),
    "ButtonUnmaskSwap": ("progress: buttons pressed, containers lifted / put down",
                         "memory: colour -> container after covering; containers tracked through live swaps"),
    "PickHighlight": ("progress: button pressed, highlighted cubes picked, cubes put down",
                      "memory: highlighted cubes (colour, position), after the highlight was shown and removed"),
    "VideoRepick": ("progress: picks / put-downs of the cube", "memory: the cube picked in the video (tracked)"),
    "VideoPlaceButton": ("progress: cube picked up",
                         "memory: video placements (target positions, tracked through swaps) and the button press"),
    "VideoPlaceOrder": ("progress: cube picked up", "memory: ordered video placements and the button press"),
    "MoveCube": ("progress: peg / cube picked up", "memory: how the video moved the cube"),
    "InsertPeg": ("progress: peg picked up", "memory: which peg, which end, which side (video)"),
    "PatternLock": ("progress: completed moves", "memory: pattern traced in the video"),
    "RouteStick": ("progress: completed moves", "memory: path (side, circling direction) in the video"),
}

_PAST = [("pick up", "picked up"), ("put down", "put down"), ("hook", "hooked"), ("place", "placed"),
         ("push", "pushed"), ("insert", "inserted"), ("grasp", "grasped"), ("move", "moved"), ("drop", "dropped"),
         ("put", "put"), ("press", "pressed"), ("close", "closed"), ("open", "opened"), ("lift", "lifted")]


def past_tense(name: str) -> str:
    s = name.strip()
    low = s[:1].lower() + s[1:]
    for verb, past in _PAST:
        if low.lower().startswith(verb + " ") or low.lower() == verb:
            return past + low[len(verb):]
    return low


def plural(n: int, word: str, suffix: str = "s") -> str:
    return "%d %s%s" % (n, word, "" if n == 1 else suffix)


def times(n: int) -> str:
    return "1 time" if n == 1 else "%d times" % n


def _np(x):
    import numpy as np
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(x)


class FrontCamera:
    """Pinhole projection into the 256x256 front ("base_camera") image: <row, col>."""

    def __init__(self, unwrapped):
        sensors = getattr(unwrapped, "_sensors", None) or getattr(unwrapped.scene, "sensors", {})
        cam = sensors["base_camera"]
        params = cam.get_params()
        self.K = _np(params["intrinsic_cv"]).reshape(-1, 3, 3)[0].astype("float64")
        self.E = _np(params["extrinsic_cv"]).reshape(-1, 3, 4)[0].astype("float64")
        cfg = getattr(cam, "config", None)
        self.w = int(getattr(cfg, "width", 256) or 256)
        self.h = int(getattr(cfg, "height", 256) or 256)

    def pixel(self, xyz) -> tuple[int, int]:
        import numpy as np
        p = np.asarray(xyz, dtype="float64").reshape(3)
        c = self.E[:, :3] @ p + self.E[:, 3]
        uvw = self.K @ c
        z = uvw[2] if abs(uvw[2]) > 1e-9 else 1e-9
        col = int(round(float(uvw[0] / z)))
        row = int(round(float(uvw[1] / z)))
        return min(max(row, 0), self.h - 1), min(max(col, 0), self.w - 1)


def actor_xyz(actor):
    return _np(actor.pose.p).reshape(-1)[:3]


def colour_of(actor) -> Optional[str]:
    name = getattr(actor, "name", "") or ""
    for c in ("red", "green", "blue", "yellow", "purple", "orange", "white", "black"):
        if c in name:
            return c
    return None


class EpisodeContext:
    """Causal progress/memory tracker for one RoboMME episode (single env, num_envs=1)."""

    def __init__(self, task: str, env):
        if task not in TASKS:
            raise ValueError("unknown RoboMME task %r" % task)
        self.task = task
        self.u = env.unwrapped
        self.cam = FrontCamera(self.u)
        self.steps_seen = 0
        self.warnings: list[str] = []
        # per-step event state
        self.stop_visits = 0
        self._stop_inside = False
        self.bins_seen_away = False
        self.bins_covered = False
        self.highlight_seen_on = False
        self.highlight_done = False
        self._highlight_order = None
        self._task_list = list(getattr(self.u, "task_list", []) or [])

    # ------------------------------------------------------------------ per-step observation (causal events)
    def update(self) -> None:
        u = self.u
        self.steps_seen += 1
        try:
            if self.task == "StopCube":
                import numpy as np
                d = float(np.linalg.norm(actor_xyz(u.cube)[:2] - actor_xyz(u.target)[:2]))
                half = float(getattr(u, "cube_half_size", 0.02))
                if not self._stop_inside and d <= 3.0 * half:
                    self._stop_inside = True
                    self.stop_visits += 1
                elif self._stop_inside and d > 4.0 * half:
                    self._stop_inside = False
            elif self.task in ("ButtonUnmask", "ButtonUnmaskSwap"):
                import numpy as np
                pos = [actor_xyz(b) for _, b in self._unmask_pairs()]
                away = any(float(np.abs(p[:2]).max()) > 5.0 for p in pos)
                down = all(float(np.abs(p[:2]).max()) < 2.0 for p in pos)
                if away:
                    self.bins_seen_away = True
                elif down and self.bins_seen_away:
                    self.bins_covered = True
            elif self.task == "PickHighlight":
                cache = getattr(u, "_highlight_cache", {}) or {}
                states = [bool((cache.get(id(c)) or {}).get("is_highlighted", False)) for c in self._highlight_cubes()]
                if states and any(states):
                    self.highlight_seen_on = True
                elif states and self.highlight_seen_on and not any(states):
                    if not self.highlight_done:
                        self.highlight_done = True
                        cubes = self._highlight_cubes()
                        self._highlight_order = sorted(range(len(cubes)),
                                                       key=lambda i: self.cam.pixel(actor_xyz(cubes[i]))[::-1])
        except Exception as e:  # never break an episode because of the text channel
            self.warnings.append("update:%s:%s" % (type(e).__name__, e))

    # ------------------------------------------------------------------ helpers
    def _completed(self, demo: bool) -> list[dict]:
        k = int(getattr(self.u, "timestep", 0) or 0)
        out = []
        for t in self._task_list[:k]:
            if bool(t.get("demonstration", False)) != demo:
                continue
            if str(t.get("name", "")).strip().lower() in SKIP_NAMES:
                continue
            out.append(t)
        return out

    def _count(self, pattern: str, demo: bool = False) -> int:
        rx = re.compile(pattern, re.I)
        return sum(1 for t in self._completed(demo) if rx.search(str(t.get("name", ""))))

    def _at(self, actor) -> str:
        r, c = self.cam.pixel(actor_xyz(actor))
        return "<%d, %d>" % (r, c)

    def _unmask_pairs(self) -> list[tuple[str, object]]:
        u = self.u
        names = list(getattr(u, "color_names", []) or [])
        if hasattr(u, "selected_bins") and getattr(u, "selected_bins"):
            bins = list(u.selected_bins)
        else:
            bins = [getattr(u, "bin_%d" % i) for i in range(min(3, len(names))) if hasattr(u, "bin_%d" % i)]
        return list(zip(names, bins))

    def _highlight_cubes(self) -> list:
        u = self.u
        cubes = list(getattr(u, "target_cubes", []) or [])
        n = len(cubes)
        try:
            n = min(u.configs[u.difficulty]["pickup"], n)
        except Exception:
            pass
        return cubes[:n]

    # ------------------------------------------------------------------ fields
    def fields(self) -> tuple[str, str]:
        try:
            p = getattr(self, "_progress_" + self.task)()
        except Exception as e:
            self.warnings.append("progress:%s:%s" % (type(e).__name__, e))
            p = []
        try:
            m = getattr(self, "_memory_" + self.task)()
        except Exception as e:
            self.warnings.append("memory:%s:%s" % (type(e).__name__, e))
            m = NONE
        return ("; ".join(p) if p else NONE), (m or NONE)

    # progress -------------------------------------------------------------------------------------------------
    def _progress_BinFill(self):
        u = self.u
        counts = [(c, int(getattr(u, "%s_cubes_in_bin" % c, 0) or 0)) for c in ("red", "blue", "green")]
        parts = [plural(n, c + " cube") for c, n in counts if n > 0]
        return ["put into the bin: " + ", ".join(parts)] if parts else []

    def _progress_StopCube(self):
        return ["the cube has reached the target " + times(self.stop_visits)] if self.stop_visits else []

    def _progress_PickXtimes(self):
        out = []
        picks = self._count(r"^pick up the \w+ cube for the")
        places = self._count(r"^place the \w+ cube onto the target")
        if picks:
            out.append("picked up the cube " + times(picks))
        if places:
            out.append("placed it on the target " + times(places))
        return out

    def _progress_SwingXtimes(self):
        out = []
        if self._count(r"^pick up the \w+ cube$"):
            out.append("picked up the cube")
        r = self._count(r"right-side target")
        l_ = self._count(r"left-side target")
        if r:
            out.append("moved it over the right-side target " + times(r))
        if l_:
            out.append("moved it over the left-side target " + times(l_))
        if self._count(r"^put the \w+ cube on the table"):
            out.append("put it on the table")
        return out

    def _unmask_progress(self, buttons: int):
        out = []
        pressed = self._count(r"^press the (first |second )?button")
        if pressed:
            out.append("pressed the button" if buttons == 1 else "pressed " + plural(pressed, "button"))
        lifted = self._count(r"^pick up the container")
        if lifted:
            out.append("lifted " + plural(lifted, "container"))
        down = self._count(r"^put down the container")
        if down:
            out.append("put down " + plural(down, "container"))
        return out

    def _progress_ButtonUnmask(self):
        return self._unmask_progress(1)

    def _progress_ButtonUnmaskSwap(self):
        return self._unmask_progress(2)

    def _progress_VideoUnmask(self):
        return self._unmask_progress(0)

    def _progress_VideoUnmaskSwap(self):
        return self._unmask_progress(0)

    def _progress_PickHighlight(self):
        out = []
        if self._count(r"^press the button"):
            out.append("pressed the button")
        n = self._count(r"highlighted cube")
        if n:
            out.append("picked up " + plural(n, "highlighted cube"))
        d = self._count(r"^place the cube onto the table")
        if d:
            out.append("put down " + plural(d, "cube"))
        return out

    def _progress_VideoRepick(self):
        out = []
        n = self._count(r"^pick up the correct cube")
        if n:
            out.append("picked up the cube " + times(n))
        d = self._count(r"^put it down")
        if d:
            out.append("put it down " + times(d))
        return out

    def _progress_VideoPlaceButton(self):
        return ["picked up the cube"] if self._count(r"^pick up the cube") else []

    _progress_VideoPlaceOrder = _progress_VideoPlaceButton

    def _progress_MoveCube(self):
        out = []
        for t in self._completed(False):
            m = re.match(r"^pick up the (peg|cube)", str(t.get("name", "")), re.I)
            if m:
                out.append("picked up the " + m.group(1).lower())
        return out

    def _progress_InsertPeg(self):
        return ["picked up the peg"] if self._count(r"^pick up the peg") else []

    def _progress_PatternLock(self):
        n = self._count(r"^move ")
        return ["completed " + plural(n, "move")] if n else []

    def _progress_RouteStick(self):
        n = self._count(r"^move to the nearest")
        return ["completed " + plural(n, "move")] if n else []

    # memory ---------------------------------------------------------------------------------------------------
    def _memory_BinFill(self):
        return NONE

    _memory_StopCube = _memory_PickXtimes = _memory_SwingXtimes = _memory_BinFill

    def _unmask_memory(self, shown: bool):
        if not shown:
            return NONE
        pairs = sorted(self._unmask_pairs(), key=lambda cb: cb[0])
        return "; ".join("the %s cube was hidden under the container now at %s" % (c, self._at(b)) for c, b in pairs) or NONE

    def _memory_VideoUnmask(self):
        return self._unmask_memory(True)  # the reveal and the covering happen in the video, inside reset()

    _memory_VideoUnmaskSwap = _memory_VideoUnmask

    def _memory_ButtonUnmask(self):
        return self._unmask_memory(self.bins_covered)

    _memory_ButtonUnmaskSwap = _memory_ButtonUnmask

    def _memory_PickHighlight(self):
        if not self.highlight_done:
            return NONE
        cubes = self._highlight_cubes()
        order = self._highlight_order or list(range(len(cubes)))
        items = ["%s cube at %s" % (colour_of(cubes[i]) or "a", self._at(cubes[i])) for i in order if i < len(cubes)]
        return ("highlighted cubes: " + ", ".join(items)) if items else NONE

    def _memory_VideoRepick(self):
        cube = getattr(self.u, "target_cube_1", None)
        if cube is None:
            for t in self._completed(True):
                if re.match(r"^pick up the cube", str(t.get("name", "")), re.I) and t.get("segment") is not None:
                    cube = t["segment"]
                    break
        if cube is None:
            return NONE
        col = colour_of(cube)
        return "the %scube picked up in the video is now at %s" % ((col + " ") if col else "", self._at(cube))

    def _memory_VideoPlaceButton(self):
        events = []
        for t in self._completed(True):
            name = str(t.get("name", ""))
            seg = t.get("segment")
            if re.match(r"^drop the cube onto target", name, re.I) and seg is not None and not isinstance(seg, list):
                events.append("placed the cube on the target now at %s" % self._at(seg))
            elif re.match(r"^press the button", name, re.I):
                events.append("pressed the button")
        return ("in the video: " + ", then ".join(events)) if events else NONE

    _memory_VideoPlaceOrder = _memory_VideoPlaceButton

    def _memory_MoveCube(self):
        steps = [past_tense(str(t.get("name", ""))) for t in self._completed(True)]
        return ("in the video: " + ", then ".join(steps)) if steps else NONE

    def _memory_InsertPeg(self):
        steps = []
        peg = getattr(self.u, "peg", None)
        for t in self._completed(True):
            name = str(t.get("name", ""))
            m = re.match(r"^pick up the peg by grasping the (\w+) end", name, re.I)
            if m and peg is not None:
                steps.append("picked up the peg now at %s by grasping the %s end" % (self._at(peg), m.group(1).lower()))
            else:
                steps.append(past_tense(name))
        return ("in the video: " + ", then ".join(steps)) if steps else NONE

    def _memory_PatternLock(self):
        moves = [re.sub(r"^move ", "", str(t.get("name", "")), flags=re.I) for t in self._completed(True)
                 if re.match(r"^move ", str(t.get("name", "")), re.I)]
        return ("pattern in the video: " + ", ".join(moves)) if moves else NONE

    def _memory_RouteStick(self):
        out = []
        for t in self._completed(True):
            m = re.match(r"^move to the nearest (\w+) target by circling around the stick (\w+)", str(t.get("name", "")), re.I)
            if m:
                out.append("%s target %s" % (m.group(1).lower(), m.group(2).lower()))
        return ("path in the video: " + ", ".join(out)) if out else NONE


# ---------------------------------------------------------------------------------------------- prompts / tokens
class PaligemmaCounter:
    """Token count of a prompt under OpenPI's pi0.5 PaligemmaTokenizer path with discrete_state_input=False."""

    def __init__(self, model_path: str):
        import sentencepiece
        with open(model_path, "rb") as f:
            blob = f.read()
        self.sha256 = hashlib.sha256(blob).hexdigest()
        self.sp = sentencepiece.SentencePieceProcessor(model_proto=blob)

    def __call__(self, text: str) -> int:
        cleaned = text.strip().replace("_", " ").replace("\n", " ")
        return len(self.sp.encode(cleaned, add_bos=True)) + len(self.sp.encode("\n"))


def pm_prompt(instruction: str, progress: str, memory: str) -> str:
    return "%s\nprogress: %s\nmemory: %s" % (instruction, progress, memory)


def null_spec_for_task(rows, counter: Callable[[str], int]) -> dict:
    """rows: iterable of (instruction, progress, memory) of one task. Returns {target_tokens, progress_fill}:
    the longest I+PM prompt of the task and the number of 'none' words for the progress line (its longest value)."""
    target, fill = 0, 1
    base_cache: dict = {}
    for instr, p, m in rows:
        target = max(target, counter(pm_prompt(instr, p, m)))
        if instr not in base_cache:
            base_cache[instr] = counter(pm_prompt(instr, NONE, NONE))
        fill = max(fill, 1 + counter(pm_prompt(instr, p, NONE)) - base_cache[instr])
    return {"target_tokens": int(target), "progress_fill": int(fill)}


def null_prompt(instruction: str, spec: dict, counter: Callable[[str], int]) -> str:
    """I+PM template with 'none' fillers: progress_fill words for progress, memory filled up to target_tokens."""
    target, a = int(spec["target_tokens"]), max(1, int(spec["progress_fill"]))
    b = max(1, target - counter(pm_prompt(instruction, " ".join([NONE] * a), NONE)) + 1)
    best = None
    for _ in range(64):
        s = pm_prompt(instruction, " ".join([NONE] * a), " ".join([NONE] * b))
        d = counter(s) - target
        if best is None or abs(d) < abs(best[0]):
            best = (d, s)
        if d == 0 or b - d < 1:
            break
        b -= d
    return best[1]


def render_prompt(condition: str, instruction: str, progress: str, memory: str,
                  counter: Optional[Callable[[str], int]] = None, null_spec: Optional[dict] = None, *,
                  task: Optional[str] = None, episode_id: Optional[str] = None,
                  subgoal: Optional[str] = None, dose_spec: Optional[dict] = None) -> str:
    """dose_spec (only for D0/D25/D50/D100): THIS task's {"universe": {"progress": K, "memory": L},
    "target_tokens": T} -- already narrowed to `task`, like null_spec is for N (see dose_spec_for_task() /
    the release manifest's dose_template[task]). subgoal (only for C/C+PM): current_subgoal(info)."""
    if condition == "I":
        return instruction
    if condition == "I+M":
        return "%s\nmemory: %s" % (instruction, memory)
    if condition == "I+P":
        return "%s\nprogress: %s" % (instruction, progress)
    if condition == "I+PM":
        return pm_prompt(instruction, progress, memory)
    if condition == "N":
        if counter is None or null_spec is None:
            raise ValueError("condition N needs a PaliGemma token counter and the task's null_template spec")
        return null_prompt(instruction, null_spec, counter)
    if condition in DOSE_CONDITIONS:
        if None in (task, episode_id, counter, dose_spec):
            raise ValueError("condition %s needs task, episode_id, counter and dose_spec "
                             "(dose_spec_for_task / the release manifest's dose_template)" % condition)
        pct = int(condition[1:])
        return dose_prompt(pct, instruction, progress, memory, task, episode_id, dose_spec, counter)
    if condition == "C":
        if subgoal is None:
            raise ValueError("condition C needs subgoal=current_subgoal(info)")
        return subgoal_prompt(instruction, subgoal)
    if condition == "C+PM":
        if subgoal is None or task is None or counter is None:
            raise ValueError("condition C+PM needs subgoal=current_subgoal(info), task and counter "
                             "(its worst-case template can exceed RUNTIME_MAX_TOKEN_LEN, so it is always "
                             "length-guarded; see subgoal_pm_prompt_guarded)")
        text, _guard_fired, _dropped = subgoal_pm_prompt_guarded(instruction, subgoal, progress, memory, task, counter)
        return text
    if condition == KV_CONDITION:
        return kv_prompt(instruction, progress, memory)
    raise ValueError("unknown condition %r (use one of %s)" % (condition, ", ".join(ALL_CONDITIONS)))


def module_sha256() -> str:
    with open(__file__, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# =============================================================================== new conditions/functions
# All functions below are pure text transforms of (instruction, progress, memory) -- the exact same strings
# EpisodeContext.fields() already returns for I/I+M/I+P/I+PM/N -- plus, for C/C+PM only, the benchmark's own
# online subgoal text. None of them read simulator state directly, so they work identically whether progress/
# memory/subgoal came from a live env (the eval runner) or from a release's stored per-frame arrays (the release
# builder): "the same code path offline and online" means this module, not the replay mechanics around it.

# --- (a) information dose at fixed length -----------------------------------------------------------------
#
# "Field/item" unit: progress and memory are each a
# semicolon- or "list-word"-joined sequence of independently-caused FACTS (e.g. progress "picked up the cube 3
# times; placed it on the target 2 times" = 2 items; memory "highlighted cubes: blue cube at <12, 34>, red cube
# at <88, 9>" = 2 items). split_items()/join_items() below recover exactly the list EpisodeContext's own
# _progress_<task>()/_memory_<task>() build before formatting, using each task's known prefix + separator (never
# a bare "," split: several tasks' items themselves contain "<row, col>", which is why PickHighlight uses a regex
# anchored on that pattern instead of a naive comma split). This is verified byte-exact (join_items(split_items(x))
# == x) against every one of the 462,892 progress/memory strings of the published training release
# (the check itself lives in a separate checks script).
#
# Item UNIVERSE (how "25%" is made meaningful per task): a task's progress (resp. memory) universe size K is the
# largest number of items EpisodeContext ever produces for that field across the training release (dose_spec_for_
# task, computed once at release-build time from the existing context_progress/context_memory tables -- no replay
# needed). K is a property of the TASK, not of one episode, so it is known at episode start (causal): a live
# rollout never has to look at its own future to decide how many "slots" exist. dose_eligible_ranks() then picks,
# per (episode_id, task, field), a uniformly random PERMUTATION of the ranks 1..K (rank = 1st item to ever become
# true in this episode, 2nd, ...; ranks beyond an episode's actual item count are simply never reached) seeded by
# a stable hash of (episode_id, task, field) -- deterministic and identical offline/online. D<x> reveals the
# first round(x%*K) ranks of that ONE fixed permutation, so the doses NEST: D0 subset= D25 subset= D50 subset=
# D100 (every higher dose is a strict superset of every lower one's revealed ranks, never a different sample).
# A rank that is eligible AND has already happened is shown verbatim; a rank that has already happened but is
# NOT eligible is replaced by the token "withheld" (still occupies a slot, so the item COUNT -- e.g. "something
# happened 3 times" -- is visible at every dose including D0; only the CONTENT of a withheld item is hidden).
# This is a deliberate, documented design choice: D0 is not identical to N (D0 still reveals how many facts are
# currently true; N's filler count is fixed per task and never varies with the episode). A rank that has not
# happened yet is simply absent (same causal rule as I+PM: "not yet true" is not the same as "withheld").
#
# D100 (all ranks eligible) never withholds anything, so its revealed content is always exactly I+PM's content
# for that frame; see dose_prompt()'s docstring for how the shared fixed-length padding is then added on top
# (the same way N pads an all-"none" I+PM to the task's target length).

_MEMORY_PREFIX = {  # task -> (prefix stripped before splitting, item separator)
    "ButtonUnmask": ("", "; "), "ButtonUnmaskSwap": ("", "; "), "VideoUnmask": ("", "; "),
    "VideoUnmaskSwap": ("", "; "), "VideoPlaceButton": ("in the video: ", ", then "),
    "VideoPlaceOrder": ("in the video: ", ", then "), "MoveCube": ("in the video: ", ", then "),
    "InsertPeg": ("in the video: ", ", then "), "PatternLock": ("pattern in the video: ", ", "),
    "RouteStick": ("path in the video: ", ", "),
}
_HIGHLIGHT_PREFIX = "highlighted cubes: "
# also matches the MISSING marker itself, so split_items can re-parse a dose-rendered ("withheld") string, not
# only EpisodeContext's own real-item output (real text never contains the literal word "withheld").
_HIGHLIGHT_ITEM = re.compile(r"[A-Za-z]+ cube at <-?\d+, -?\d+>|%s" % re.escape(MISSING))
_ALWAYS_NONE_MEMORY = {"BinFill", "StopCube", "PickXtimes", "SwingXtimes"}
_SINGLE_ITEM_MEMORY = {"VideoRepick"}  # never more than 1 fact: whole string is the item, no separator to split on


def split_items(text: str, task: str, kind: str) -> list[str]:
    """Field text (as EpisodeContext.fields() / a release's context_progress|context_memory returns it) -> the
    ordered list of independent facts it was built from ("none" -> []). kind is "progress" or "memory"."""
    if text is None or text == NONE:
        return []
    if kind == "progress":
        return text.split("; ")  # fields() always joins progress items with "; " (see EpisodeContext.fields)
    if kind != "memory":
        raise ValueError("kind must be 'progress' or 'memory', got %r" % (kind,))
    if task in _ALWAYS_NONE_MEMORY:
        raise ValueError("%s memory is always %r, got %r" % (task, NONE, text))
    if task == "PickHighlight":
        if not text.startswith(_HIGHLIGHT_PREFIX):
            raise ValueError("PickHighlight memory %r missing prefix %r" % (text, _HIGHLIGHT_PREFIX))
        items = _HIGHLIGHT_ITEM.findall(text[len(_HIGHLIGHT_PREFIX):])
        if ", ".join(items) != text[len(_HIGHLIGHT_PREFIX):]:
            raise ValueError("PickHighlight memory %r did not round-trip through the item regex" % (text,))
        return items
    if task in _SINGLE_ITEM_MEMORY:
        return [text]
    if task not in _MEMORY_PREFIX:
        raise ValueError("unknown task %r for memory items" % (task,))
    prefix, sep = _MEMORY_PREFIX[task]
    if not text.startswith(prefix):
        raise ValueError("%s memory %r missing prefix %r" % (task, text, prefix))
    return text[len(prefix):].split(sep)


def join_items(items: list[str], task: str, kind: str) -> str:
    """Inverse of split_items: items (real text and/or the MISSING marker) -> field text. [] -> "none"."""
    if not items:
        return NONE
    if kind == "progress":
        return "; ".join(items)
    if kind != "memory":
        raise ValueError("kind must be 'progress' or 'memory', got %r" % (kind,))
    if task == "PickHighlight":
        return _HIGHLIGHT_PREFIX + ", ".join(items)
    if task in _SINGLE_ITEM_MEMORY:
        if len(items) != 1:
            raise ValueError("%s memory has at most 1 item, got %d" % (task, len(items)))
        return items[0]
    prefix, sep = _MEMORY_PREFIX[task]
    return prefix + sep.join(items)


def item_universe_sizes(task: str, rows) -> dict:
    """task: one RoboMME task name. rows: iterable of (progress_text, memory_text) of only that task's frames
    (as split_items expects) -> {"progress": K, "memory": L}, the largest item count ever seen for each field.
    Pure data scan of an existing release's stored text (or of live fields() calls); no simulator replay needed."""
    k = l = 0
    seen = False
    for p, m in rows:
        seen = True
        k = max(k, len(split_items(p, task, "progress")))
        if task not in _ALWAYS_NONE_MEMORY:
            l = max(l, len(split_items(m, task, "memory")))
    if not seen:
        raise ValueError("item_universe_sizes needs at least one row")
    return {"progress": k, "memory": l}


def dose_spec_for_task(task: str, rows, counter: Callable[[str], int]) -> dict:
    """task: one RoboMME task name. rows: iterable of (instruction, progress, memory) of only that task's frames
    (same shape as null_spec_for_task's rows) -> {"universe": item_universe_sizes(...), "target_tokens": the
    task's longest I+PM token count (identical definition to null_spec_for_task's target_tokens -- D0..D100
    share N's fixed-length target)}."""
    rows = list(rows)
    universe = item_universe_sizes(task, ((p, m) for _, p, m in rows))
    target = max(counter(pm_prompt(instr, p, m)) for instr, p, m in rows)
    return {"universe": universe, "target_tokens": int(target)}


def _stable_u64(*parts) -> int:
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:16], 16)


def _dose_permutation(episode_id: str, task: str, field: str, universe_size: int) -> list[int]:
    order = list(range(1, universe_size + 1))
    random.Random(_stable_u64("w1-robomme-dose-v1", episode_id, task, field)).shuffle(order)
    return order


def dose_eligible_ranks(episode_id: str, task: str, field: str, dose_pct: int, universe_size: int) -> set:
    """The fixed subset of item RANKS (1-based, in causal order of appearance) revealed at dose_pct for this
    (episode, task, field); nested across dose_pct by construction (see the module-level dose docstring).
    Round HALF UP (not Python's round-half-to-even): at K=1 (a common case -- BinFill/MoveCube/.../RouteStick
    progress all cap at 1 item), half-to-even would make D50 identical to D0/D25 (0.5 -> 0); half up makes D50
    the natural midpoint (0.5 -> 1, matching D100)."""
    if universe_size <= 0:
        return set()
    k = int(dose_pct / 100.0 * universe_size + 0.5)
    return set(_dose_permutation(episode_id, task, field, universe_size)[:k])


def dose_render_field(text: str, task: str, kind: str, episode_id: str, dose_pct: int, universe_size: int) -> str:
    items = split_items(text, task, kind)
    if not items:
        return NONE
    eligible = dose_eligible_ranks(episode_id, task, kind, dose_pct, universe_size)
    shown = [item if rank in eligible else MISSING for rank, item in enumerate(items, start=1)]
    return join_items(shown, task, kind)


def _fit_by_padding(build, target: int, counter: Callable[[str], int], max_iter: int = 64) -> str:
    """build(pad_n) -> str, non-decreasing in tokens as pad_n grows from 0. Returns the build() whose token
    count is closest to target (same search shape as null_prompt's, kept separate so N's code path is untouched)."""
    pad_n, best = 0, None
    for _ in range(max_iter):
        s = build(pad_n)
        d = counter(s) - target
        if best is None or abs(d) < abs(best[0]):
            best = (d, s)
        if d >= 0:
            break
        pad_n += max(1, -d)
    return best[1]


def dose_prompt(dose_pct: int, instruction: str, progress: str, memory: str, task: str, episode_id: str,
                dose_spec: dict, counter: Callable[[str], int]) -> str:
    """I+PM template at dose_pct: dose_render_field() on both lines, then padded with trailing " none" words
    (appended after the real/withheld items, never inside them) to the task's target_tokens (+-1 token; same
    target N uses). D100 never marks anything MISSING, so its revealed line content is byte-identical to
    I+PM's; only the trailing pad differs (I+PM is left at its own, frame-varying length).

    dose_spec is this ONE task's entry (like null_spec in render_prompt's N branch): {"universe": {"progress":
    K, "memory": L}, "target_tokens": T}, i.e. dose_spec_for_task(task, ...) or the release manifest's
    dose_template[task]."""
    universe, target = dose_spec["universe"], int(dose_spec["target_tokens"])
    p = dose_render_field(progress, task, "progress", episode_id, dose_pct, universe["progress"])
    m = dose_render_field(memory, task, "memory", episode_id, dose_pct, universe["memory"])

    def build(pad_n):
        if pad_n == 0:
            padded_m = m
        elif m == NONE:
            padded_m = " ".join([NONE] * pad_n)
        else:
            padded_m = m + " " + " ".join([NONE] * pad_n)
        return pm_prompt(instruction, p, padded_m)

    return _fit_by_padding(build, target, counter)


# --- (b) imperative subgoal ("planning help") --------------------------------------------------------------
#
# The benchmark's own ONLINE subgoal, info["simple_subgoal_online"] -- read live in the eval runner, and (for
# the training release, where there is no live info dict) recomputed offline by replaying each episode's own
# recorded actions through a fresh env and capturing the SAME info key at every step (a separate replay script,
# not in this repository). It names the task list's current (first not-yet-completed)
# entry, i.e. the NEXT thing to do -- already imperative ("pick up the red cube", "press the button") -- so it
# can trivially answer the task. That is the point of C as a "planning help" / oracle-adjacent condition: it is never
# combined with the information-dose conditions above, and
# is reported separately from them. Text is used verbatim (no case-folding / rewriting): it is the benchmark's
# own string, not one of EpisodeContext's own fields.

def current_subgoal(info: Optional[dict]) -> str:
    sg = (info or {}).get("simple_subgoal_online")
    sg = "" if sg is None else str(sg).strip()
    return sg or NONE


def subgoal_prompt(instruction: str, subgoal: str) -> str:
    return "%s\nsubgoal: %s" % (instruction, subgoal)


def subgoal_pm_prompt(instruction: str, subgoal: str, progress: str, memory: str) -> str:
    return "%s\nsubgoal: %s\nprogress: %s\nmemory: %s" % (instruction, subgoal, progress, memory)


# C+PM stacks a 3rd line onto I+PM, and RoboMME's worst-case template bound
# (VideoPlaceOrder's I+PM is already 113/120) shows this CAN exceed the RoboMME max_token_len (120):
# worst case 122. Unlike I+PM/N (which fit comfortably and are never guarded -- their existing behaviour is
# untouched), C+PM needs the same eval-time length guard already established for RoboCasa
# (robocasa_context.py's guard: never truncate raw text; drop whole semantic items, lowest-priority first, and
# record whether it fired). Here "lowest priority" = the highest-rank (most-recently-caused, i.e. least central)
# memory item first, then progress items, since subgoal is the condition's own point and instruction/subgoal are
# never dropped.
RUNTIME_MAX_TOKEN_LEN = 120  # the RoboMME server's max_token_len


def subgoal_pm_prompt_guarded(instruction: str, subgoal: str, progress: str, memory: str, task: str,
                              counter: Callable[[str], int], limit: int = RUNTIME_MAX_TOKEN_LEN) -> tuple:
    """C+PM, dropping whole items (never characters/tokens) until it fits `limit`: memory's highest surviving
    rank first (least-central fact), then progress's. Returns (text, guard_fired, dropped) where dropped =
    {"memory": n, "progress": n} items removed. A no-op on the training release's own rows; only a small
    tail of adversarial/near-worst-case rollouts should ever trigger it."""
    p_items = split_items(progress, task, "progress")
    m_items = [] if task in _ALWAYS_NONE_MEMORY else split_items(memory, task, "memory")
    dropped = {"memory": 0, "progress": 0}

    def render():
        p = join_items(p_items, task, "progress") if p_items else NONE
        m = join_items(m_items, task, "memory") if m_items else NONE
        return subgoal_pm_prompt(instruction, subgoal, p, m)

    text = render()
    while counter(text) > limit and (m_items or p_items):
        if m_items:
            m_items.pop()
            dropped["memory"] += 1
        else:
            p_items.pop()
            dropped["progress"] += 1
        text = render()
    return text, (dropped["memory"] + dropped["progress"]) > 0, dropped


# --- (c) key-value serialization of I+PM, identical content -------------------------------------------------

def kv_prompt(instruction: str, progress: str, memory: str) -> str:
    return "%s\nprogress=%s\nmemory=%s" % (instruction, progress, memory)


def kv_parse(text: str) -> tuple[str, str, str]:
    """Inverse of kv_prompt: -> (instruction, progress, memory). Used to verify I+PM-KV carries exactly I+PM's
    content (round-trip against pm_prompt/split_prompt-equivalent fields)."""
    lines = text.split("\n")
    instruction = lines[0]
    progress = memory = NONE
    for line in lines[1:]:
        if line.startswith("progress="):
            progress = line[len("progress="):]
        elif line.startswith("memory="):
            memory = line[len("memory="):]
        else:
            raise ValueError("I+PM-KV line not recognised: %r" % (line,))
    return instruction, progress, memory
