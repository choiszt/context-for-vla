"""C3 motion for RoboMME, v2: a state machine that follows the scripted planner the demonstrations were made with
(Context-for-VLA). One code path for the training text (release
builder: Tracker.update + motion_text on every replayed frame record, in order) and for evaluation (eval overlay:
Tracker.update + motion_text on the live frame record after every env step; the chunk prompt takes the text of its frame).

Why v2. v1 judged the motion from the frame alone with generic thresholds and agreed with what the demonstrations do next on
57% of the frames. The RoboMME demonstrations are ManiSkill motion-planner executions (robomme_env/utils/
subgoal_planner_func.py): every subgoal runs a fixed sequence of straight screw moves to waypoints at fixed heights,
rest to rest, with open_gripper / close_gripper(t=6) in between, e.g. solve_pickup = open, move to (object x, y, 15 cm),
open, move down to the object centre, close, lift to 15 cm; solve_button = move to (button x, y, 15 cm), close, press down
to the button, back to 15 cm. v2 reproduces that sequence: the current subgoal (the benchmark's online C text) names the
planner function, the waypoint comes from the object's last observed position and the planner's constants, and a small
per-episode memory (Tracker) knows where the phase began, whether the lift height / the button bottom was reached and
whether the fingers are opening or closing. The subgoal text switches before the planner function ends (a cube counts as
picked when it is ~4 cm up; a button as pressed during the press), so the end of the previous function carries over into
the next subgoal (finish the lift, the press, the return to 15 cm).

Inputs are only what has been observed (w8_text docstring): the subgoal text and its segment objects (the C / G2
grounding), positions of objects while they were visible (Tracker.last_pos; never a hidden object), the tool centre point,
finger widths, the gripper's grasp contact, and the history of these. No demonstration action is read.

Primitives (motion text 'X, then Y'; class = the motion the demonstration should show next):
  move above it / carry it / move away / push it / slide the stick   horizontal
  lower the gripper / lower it / press down                          down
  lift the gripper / lift                                            up
  close the gripper / open the gripper                               close / open
  stay still                                                         still
A move to a waypoint is named by the direction of the waypoint from where the gripper was when the phase began (a
straight screw move keeps that direction): 'move above it' when mostly horizontal, 'lower the gripper' when mostly down
(e.g. from the 52 cm start pose to 15 cm above the object), 'lift the gripper' when mostly up; '... it' while holding.

Agreement with the demonstrations (planner_classes): the planner phase of every step, recovered from the recorded joint
actions (a step whose joint targets move belongs to a path; a path is split at interior rest points; a gripper-command
change starts a 6-step gripper phase; a pause of <= 8 steps -- the planner's re-open / settle steps -- takes the class of
the next phase; a longer one is 'still'); pairing: actions[k] produced frame k, so frame k's class is that of action
k+1. agreement = CLASS[current primitive] == planner class, per frame.
Standard library only.
"""
from __future__ import annotations

import hashlib
import math

import w8_text as wt

VERSION = "w8-robomme-motion-v2"
O_X, O_Y, O_Z, O_G = 5, 6, 7, 8
TOL_CM = 1.0          # a waypoint within this distance is reached
NEAR_CM = 3.0         # ... or within this distance when the gripper has stopped (planner tracking error ~1.5 cm)
ABOVE_CM = 2.5        # horizontal distance under which the gripper is above the object it descends to
STOP_CM = 0.15        # the tool centre point moved less than this since the previous frame: stopped
OPEN_W = 0.039        # finger width (m) of a fully open gripper (4.0 cm)
SHUT_W = 0.002        # finger width of a gripper closed on nothing
GRIP_FRAMES = 5       # planner open / close_gripper(t=6): the fingers move on frames k .. k+4
TOP_CM = {"pick": 15.0, "pickbin": 20.0, "pickpeg": 20.0}      # solve_pickup / solve_pickup_bin / grasp_and_lift_peg_side
GRASP_DZ_CM = {"pick": 0.0, "pickbin": 1.0, "pickpeg": 0.0}    # tool centre point above the object at the grasp
CARRY_CM = 15.0       # solve_putonto_whenhold / solve_button: the height of the move to above the target / button
BIN_CM = 20.0         # solve_putonto_whenhold_binspecial: the drop height above the bin
SWING_CM = 10.0       # SwingXtimes: solve_swingonto_whenhold(height=0.1)
RELEASE_CM = {"PickHighlight": 1.7, "VideoRepick": 1.8}        # solve_putdown_whenhold(release_z=0.01): where it opens
RELEASE_DEFAULT_CM = 7.0                                        # solve_putdown_whenhold(release_z=0.07)
UP_CM = 14.4          # back at the 15 cm carry height after a place / press
PEG_PRE_CM = 14.5     # insert_peg: the pre-insert pose is 15 cm above the insertion height
CLASS = {"move above it": "horizontal", "carry it": "horizontal", "move away": "horizontal", "push it": "horizontal",
         "slide the stick": "horizontal",
         "lower the gripper": "down", "lower it": "down", "press down": "down",
         "lift the gripper": "up", "lift": "up",
         "close the gripper": "close", "open the gripper": "open", "stay still": "still"}
PRIMITIVES = tuple(CLASS)
MOVE = {(False, "horizontal"): "move above it", (False, "down"): "lower the gripper", (False, "up"): "lift the gripper",
        (True, "horizontal"): "carry it", (True, "down"): "lower it", (True, "up"): "lift"}


def step_kind(sub: str) -> str:
    """The planner function of a subgoal (the benchmark's C text)."""
    s = (sub or "").strip().lower()
    if s in ("all tasks completed", "none", ""):
        return "done"
    if s in ("remain static", "static"):
        return "static"
    if s.startswith("pick up the container"):
        return "pickbin"
    if s.startswith("pick up the peg"):
        return "pickpeg"
    if s.startswith("pick up"):
        return "pick"
    if s.startswith("put it into the bin"):
        return "binspecial"
    if s.startswith("place") and "target" in s:
        return "puton"
    if s.startswith(("place", "put", "drop")):
        return "putdown"
    if s.startswith("press"):
        return "press"
    if s.startswith("move to the top of the button"):
        return "ready"
    if s.startswith("move to the top of"):
        return "swing"
    if s.startswith("insert"):
        return "insert"
    if s.startswith("hook"):
        return "hook"
    if s.startswith("close the gripper and push"):
        return "push"
    if s.startswith("move"):
        return "stick"
    return "other"


def width(frame) -> float:
    f = frame["fing"] or [0.0, 0.0]
    return min(float(x) for x in f)


def holding(frame) -> bool:
    return any(o[O_G] for o in frame["objs"].values())


def _direction(d):
    hz = math.hypot(d[0], d[1])
    if max(hz, abs(d[2])) < TOL_CM:
        return None
    if abs(d[2]) >= hz:
        return "up" if d[2] > 0 else "down"
    return "horizontal"


def _dist(a, b):
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(3)))


def _hdist(a, b):
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


class Tracker:
    """What the episode has shown so far. update(frame) once per frame, in order (offline every replayed frame, online
    after every env step and at reset), then motion_text / rule once for that frame."""

    def __init__(self, scene):
        self.scene = scene
        self.kc = wt.kinds(scene)
        self.k = -1
        self.sub = None
        self.kind = None
        self.prev_kind = None
        self.top_seen = False        # this subgoal: holding at the previous pickup's lift height
        self.up_seen = False         # this subgoal: not holding, back at the carry height
        self.pressing = False        # a press has started (from 15 cm above the button); kept across the subgoal switch
        self.bottom_seen = False
        self.press_min = None
        self.prev_w = self.w = None
        self.prev_tcp = self.tcp = None
        self.close_k = self.open_k = None
        self.last_pos = {}
        self.starts = {}
        self.done = set()
        # provenance (observability audit): the frame each remembered value came from
        self.seen_k = {}           # object key -> last frame it was visible (its last_pos)
        self.start_k = {}          # phase -> frame the phase began (its starts entry)
        self.latch_k = {}          # latch name -> frame it was set
        self.sub_k = None          # frame the current subgoal text began
        self.provenance = None     # filled by rule(): the frames the last label may depend on

    def update(self, frame):
        self.k += 1
        for key, o in frame["objs"].items():
            if key in self.kc and wt.visible(self.scene, frame, key):
                self.last_pos[key] = (float(o[O_X]), float(o[O_Y]), float(o[O_Z]))
                self.seen_k[key] = self.k
        if frame["sub"] != self.sub:
            self.prev_kind = self.kind if self.sub is not None else None
            self.sub = frame["sub"]
            self.kind = step_kind(frame["sub"])
            self.top_seen = self.up_seen = False
            self.starts, self.done = {}, set()
            self.start_k = {}
            self.sub_k = self.k
            for name in ("top_seen", "up_seen"):
                self.latch_k.pop(name, None)
            if self.kind == "press":
                self.pressing = self.bottom_seen = False
                self.press_min = None
                for name in ("pressing", "bottom_seen", "press_min"):
                    self.latch_k.pop(name, None)
        z = float(frame["tcp"][2])
        held = holding(frame)
        if held and z >= TOP_CM.get(self.prev_kind, CARRY_CM) - 0.6:
            self.top_seen = True
            self.latch_k.setdefault("top_seen", self.k)
        if not held and z >= UP_CM:
            self.up_seen = True
            self.latch_k.setdefault("up_seen", self.k)
        self.prev_w, self.w = self.w, width(frame)
        self.prev_tcp, self.tcp = self.tcp, tuple(float(x) for x in frame["tcp"])
        if self.prev_w is not None and self.prev_w >= OPEN_W > self.w:
            self.close_k = self.k
        if self.prev_w is not None and self.w > self.prev_w + 2e-4 and (self.open_k is None or self.k - self.open_k > 8):
            self.open_k = self.k
        if self.kind == "press" and "ready" in self.done:
            self.pressing = True
            self.latch_k.setdefault("pressing", self.k)
        if self.pressing and not self.bottom_seen and not held and z < 8.0:
            if self.press_min is None or z < self.press_min:
                self.latch_k["press_min"] = self.k
            self.press_min = z if self.press_min is None else min(self.press_min, z)
            if z > self.press_min + 0.3 or (z < 4.5 and self.stopped()):
                self.bottom_seen = True
                self.latch_k.setdefault("bottom_seen", self.k)

    def stopped(self) -> bool:
        return self.prev_tcp is not None and _dist(self.prev_tcp, self.tcp) < STOP_CM

    def arrived(self, wp, near=NEAR_CM) -> bool:
        d = _dist(self.tcp, wp)
        return d < TOL_CM or (d < near and self.stopped())

    def closing(self) -> bool:
        return self.close_k is not None and self.k - self.close_k < GRIP_FRAMES

    def opening(self) -> bool:
        return self.open_k is not None and self.k - self.open_k < GRIP_FRAMES

    def move(self, phase, wp, held) -> str:
        """The primitive of the planner's straight move to wp: its direction from where the gripper was when the phase
        began (the current gripper position if the phase begins now)."""
        if phase not in self.starts:
            self.start_k[phase] = self.k
        start = self.starts.setdefault(phase, self.tcp)
        d = _direction([wp[i] - start[i] for i in range(3)]) or _direction([wp[i] - self.tcp[i] for i in range(3)])
        return MOVE[(held, d or "horizontal")]

    def target(self, frame):
        """(key, last observed position) of the subgoal's object: a press -> its button (the segment, else the task's
        button); otherwise the first segment object. (None, None) when it has not been seen."""
        segs = [k for k in (frame.get("seg") or []) if k is not None and k in self.kc]
        key = None
        if (frame["sub"] or "").strip().lower().startswith("press"):
            buttons = [k for k in segs if self.kc[k][0] == "button"]
            key = buttons[0] if buttons else next((k for k in sorted(self.kc) if self.kc[k][0] == "button"
                                                   and k in self.last_pos), None)
        elif segs:
            key = segs[0]
        if key is None:
            return None, None
        return key, self.last_pos.get(key)


def rule(scene, frame, tr: Tracker):
    """(current primitive, next primitive) of the frame; tr must have been updated with this frame. Sets
    tr.provenance: every frame index the label may depend on (observability audit)."""
    out = _rule(scene, frame, tr)
    key, _ = tr.target(frame)
    frames = {tr.k}
    if tr.sub_k is not None:
        frames.add(tr.sub_k)
    if key is not None and key in tr.seen_k:
        frames.add(tr.seen_k[key])
    frames.update(tr.start_k.values())
    frames.update(tr.latch_k.values())
    frames.update(k for k in (tr.close_k, tr.open_k) if k is not None)
    if tr.k > 0:
        frames.add(tr.k - 1)   # stopped() / opening(): the previous frame's tool centre point and finger width
    tr.provenance = {"frame": tr.k, "target": key, "target_seen_frame": tr.seen_k.get(key) if key else None,
                     "subgoal_began": tr.sub_k, "phase_began": dict(tr.start_k), "latches": dict(tr.latch_k),
                     "gripper_events": [tr.close_k, tr.open_k], "source_frames": sorted(f for f in frames if f is not None)}
    return out


def _rule(scene, frame, tr: Tracker):
    if scene["robot"] == "stick":
        return ("slide the stick", "stay still") if tr.kind == "stick" else ("stay still", "stay still")
    kind, prev = tr.kind, tr.prev_kind
    tcp = tr.tcp
    z = tcp[2]
    held = holding(frame)
    w = width(frame)
    _, pos = tr.target(frame)
    # the previous planner function's last move continues under the new subgoal text
    if prev in TOP_CM and held and not tr.top_seen and kind not in TOP_CM:
        return ("close the gripper", "lift") if tr.closing() else ("lift", "carry it")
    if prev == "press" and tr.pressing and not tr.bottom_seen and kind != "press" and not held and z < 8.0:
        return "press down", "lift the gripper"
    if prev in ("puton", "putdown", "press") and not held and not tr.up_seen:
        if tr.opening() and w < OPEN_W:
            return "open the gripper", "lift the gripper"
        if z < UP_CM:
            return "lift the gripper", "stay still"
    if kind in TOP_CM:
        top, gdz = TOP_CM[kind], GRASP_DZ_CM[kind]
        if held:
            if tr.closing():
                return "close the gripper", "lift"
            return ("lift", "carry it") if z < top - 0.6 and not tr.top_seen else ("stay still", "stay still")
        if pos is None:
            return ("open the gripper", "move above it") if w < OPEN_W else ("stay still", "stay still")
        h = _hdist(pos, tcp)
        if w < OPEN_W:
            if (h < ABOVE_CM and abs(z - pos[2] - gdz) < 1.5) or tr.closing():
                return "close the gripper", "lift"
            return "open the gripper", "move above it"
        reach = (pos[0], pos[1], top)
        if "reach" not in tr.done and not tr.arrived(reach) and (h > ABOVE_CM or z > top + TOL_CM):
            return tr.move("reach", reach, False), "lower the gripper"
        if z > pos[2] + gdz + TOL_CM:
            return "lower the gripper", "close the gripper"
        return "close the gripper", "lift"
    if kind == "puton":
        if held:
            if pos is None:
                return "stay still", "stay still"
            prep = (pos[0], pos[1], CARRY_CM)
            if "prep" not in tr.done and not tr.arrived(prep) and _hdist(pos, tcp) > TOL_CM:
                return tr.move("prep", prep, True), "lower it"
            tr.done.add("prep")
            if z > pos[2] + 1.2 and not (z < pos[2] + 3.0 and tr.stopped()):
                return "lower it", "open the gripper"
            return "open the gripper", "lift the gripper"
        if tr.opening() or w < 0.03:
            return "open the gripper", "lift the gripper"
        return ("lift the gripper", "stay still") if z < UP_CM else ("stay still", "stay still")
    if kind == "binspecial":
        if held:
            if pos is None:
                return "stay still", "stay still"
            prep = (pos[0], pos[1], BIN_CM)
            if "prep" not in tr.done and not tr.arrived(prep):
                return tr.move("prep", prep, True), "open the gripper"
            tr.done.add("prep")
            return "open the gripper", "move away"
        if tr.opening() or w < 0.03:
            return "open the gripper", "move away"
        return "move away", "stay still"
    if kind == "putdown":
        rz = RELEASE_CM.get(scene["task"], RELEASE_DEFAULT_CM)
        if held:
            if z > rz + TOL_CM and not (z < rz + 3.0 and tr.stopped()):
                return "lower it", "open the gripper"
            return "open the gripper", "lift the gripper"
        if tr.opening() or w < 0.03:
            return "open the gripper", "lift the gripper"
        return ("lift the gripper", "stay still") if z < UP_CM else ("stay still", "stay still")
    if kind in ("press", "ready"):
        if pos is None:
            return "stay still", "stay still"
        ready = (pos[0], pos[1], CARRY_CM)
        if "ready" not in tr.done and not tr.arrived(ready, near=2.0) and (_hdist(pos, tcp) > TOL_CM
                                                                          or z > CARRY_CM + TOL_CM):
            return tr.move("ready", ready, held), ("close the gripper" if w > SHUT_W else "press down")
        tr.done.add("ready")
        if w > SHUT_W and z > pos[2] + 5.0:
            return "close the gripper", ("press down" if kind == "press" else "stay still")
        if kind == "ready":
            return "stay still", "press down"
        if tr.bottom_seen:
            return "lift the gripper", "stay still"
        return "press down", "lift the gripper"
    if kind == "static":
        if not held and w > SHUT_W:
            return "close the gripper", "stay still"
        return "stay still", "stay still"
    if kind == "swing":
        if pos is None:
            return "stay still", "stay still"
        if _hdist(pos, tcp) > ABOVE_CM:
            return tr.move("swing", (pos[0], pos[1], SWING_CM), held), "carry it"
        return "stay still", "carry it"
    if kind == "insert":
        if pos is None or not held:
            return "stay still", "stay still"
        bz = pos[2]
        if "pre" not in tr.done:
            if tr.stopped() and z < bz + PEG_PRE_CM + 2.0 and _dist(tr.starts.setdefault("pre", tcp), tcp) > 5.0:
                tr.done.add("pre")
            else:
                return tr.move("pre", (pos[0], pos[1], bz + PEG_PRE_CM), True), "lower it"
        if "drop" not in tr.done:
            if z <= bz + 0.6 or (z < bz + 3.0 and tr.stopped()):
                tr.done.add("drop")
            else:
                return "lower it", "push it"
        return "push it", "stay still"
    if kind in ("hook", "push"):
        segs = [k for k in (frame.get("seg") or []) if k is not None]
        cube = tr.last_pos.get(segs[0]) if segs else None
        goal = tr.last_pos.get(segs[1]) if len(segs) > 1 else None
        if cube is None or goal is None:
            return "stay still", "stay still"
        dx, dy = goal[0] - cube[0], goal[1] - cube[1]
        n = math.hypot(dx, dy) or 1.0
        back = 10.0 if kind == "hook" else 5.0      # solve_push_to_target(_with_peg): start 5 / 10 cm behind the cube
        start = (cube[0] - dx / n * back, cube[1] - dy / n * back, cube[2])
        if "approach" not in tr.done:
            if z < cube[2] + 1.5 and tr.stopped() and _dist(tr.starts.setdefault("approach", tcp), tcp) > 3.0:
                tr.done.add("approach")
            else:
                return tr.move("approach", start, held), ("close the gripper" if kind == "push" else "push it")
        if kind == "push" and w > SHUT_W and not held and "closed" not in tr.done:
            if tr.closing() or w > 0.02:
                return "close the gripper", "push it"
            tr.done.add("closed")
        stop = 3.0 if kind == "hook" else 2.0
        end = (goal[0] - dx / n * stop, goal[1] - dy / n * stop)
        p0 = tr.starts.setdefault("push", tcp)
        if "pushed" not in tr.done:
            if math.hypot(end[0] - tcp[0], end[1] - tcp[1]) <= 2.0 or (tr.stopped() and _dist(p0, tcp) > 5.0):
                tr.done.add("pushed")
            else:
                return "push it", "open the gripper"
        return "open the gripper", "stay still"
    if kind == "done":
        if prev in ("hook", "push") and (tr.opening() or (w < OPEN_W and held)):
            return "open the gripper", "stay still"
        if held and prev in TOP_CM and z < TOP_CM[prev] - 0.6 and not tr.top_seen:
            return "lift", "stay still"
        if not held and z < UP_CM and not tr.up_seen and prev in ("press", "puton", "putdown"):
            return "lift the gripper", "stay still"
        return "stay still", "stay still"
    return "stay still", "stay still"


def motion_text(scene, frame, tr: Tracker) -> str:
    cur, nxt = rule(scene, frame, tr)
    return cur if nxt == cur else "%s, then %s" % (cur, nxt)


def episode_texts(scene, records, provenance=False):
    """[(motion text, current primitive)] of every frame of a replayed episode (the release builder's path); with
    provenance=True [(text, primitive, provenance)]. Causal by construction: frame k's label is computed after
    Tracker.update has seen frames 0..k only, so labels of a truncated episode equal its prefix."""
    tr = Tracker(scene)
    out = []
    for f in records:
        tr.update(f)
        cur, nxt = rule(scene, f, tr)
        text = cur if nxt == cur else "%s, then %s" % (cur, nxt)
        out.append((text, cur, tr.provenance) if provenance else (text, cur))
    return out


# ------------------------------------------------------------------------------- agreement with the demonstrations
PHASE_EPS = 1e-4       # joint-target change (rad) above which a step is part of a planner path
PHASE_SPLIT = 0.12     # interior velocity minimum below this fraction of the run's peak: a rest point between two moves
PHASE_GRIP = 6         # open_gripper / close_gripper(t=6)
PHASE_PAUSE = 8        # a pause of at most this many steps takes the next phase's class


def planner_classes(actions, tcp):
    """Per frame k: the class of the planner phase that follows frame k (action k+1), from the recorded joint actions
    (7 joint targets + gripper command, actions.npy rows of the episode) and the frames' tool centre points (cm)."""
    n = len(actions)
    g = [1 if float(a[7]) > 0 else -1 for a in actions]
    v = [max(abs(float(actions[k + 1][j]) - float(actions[k][j])) for j in range(7)) if k + 1 < n else 0.0
         for k in range(n)]
    runs, k = [], 0
    while k < n:
        mv = v[k] > PHASE_EPS
        j = k
        while j < n and (v[j] > PHASE_EPS) == mv:
            j += 1
        if mv:
            peak, cut = max(v[k:j]), [k]
            for i in range(k + 1, j - 1):
                if v[i] < PHASE_SPLIT * peak and v[i] <= v[i - 1] and v[i] <= v[i + 1] and i - cut[-1] >= 3:
                    cut.append(i)
            cut.append(j)
            runs.extend([a, b, "move"] for a, b in zip(cut[:-1], cut[1:]))
        else:
            runs.append([k, j, "static"])
        k = j
    segs = []
    for s, e, kind in runs:
        if kind == "move":
            segs.append([s, e, "move", None])
            continue
        k = s
        while k < e:
            ch = [j for j in range(max(k, 1), e) if g[j] != g[j - 1]]
            if ch and ch[0] == k:
                t = min(e, k + PHASE_GRIP)
                segs.append([k, t, "grip", "close" if g[k] < 0 else "open"])
            else:
                t = ch[0] if ch else e
                segs.append([k, t, "static", None])
            k = t
    for sg in segs:
        if sg[2] == "move":
            a, b = tcp[max(0, sg[0] - 1)], tcp[min(sg[1], n) - 1]
            sg[3] = _direction([b[i] - a[i] for i in range(3)]) or "tiny"
    for i, sg in enumerate(segs):
        if sg[2] == "static" or sg[3] == "tiny":
            if sg[1] - sg[0] <= PHASE_PAUSE:
                sg[3] = next((x[3] for x in segs[i + 1:] if x[2] == "grip" or (x[2] == "move" and x[3] != "tiny")),
                             "still")
            else:
                sg[3] = "still"
    per_step = [None] * n
    for sg in segs:
        for k in range(sg[0], sg[1]):
            per_step[k] = sg[3]
    return per_step[1:] + per_step[-1:]


def observed_class(records, k, window=5, move_cm=1.0, finger_m=0.003):
    """v1's measure (kept for comparison): what the replayed frames do over k .. k+window -- 'close' / 'open' (finger
    width change), 'up' / 'down' / 'horizontal' (dominant axis), 'still'; None past the end."""
    j = k + window
    if j >= len(records):
        return None
    a, b = records[k], records[j]
    if a["fing"] and b["fing"]:
        df = min(b["fing"]) - min(a["fing"])
        if df < -finger_m:
            return "close"
        if df > finger_m:
            return "open"
    d = [b["tcp"][i] - a["tcp"][i] for i in range(3)]
    if max(math.hypot(d[0], d[1]), abs(d[2])) < move_cm:
        return "still"
    return _direction(d) or "still"


def module_sha256() -> str:
    with open(__file__, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
