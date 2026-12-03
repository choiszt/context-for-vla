"""C3 motion for LIBERO: one state-based rule function for the training text (release builder, from the replayed frame
records) and the evaluation text (the LIBERO eval overlay, from the live frame) -- Context-for-VLA. Python 3.8, standard library + ladder_text.

motion_text(instruction, frame) -> 'close the gripper, then lift'. Inputs: the current-oracle annotation's subtask kind
(posttrain_context.produce: approach / grasp / place / open / close / turn on / release -- the nearest-unfinished-goal
step the A1-A3 hints also use), its target (ladder_text.action_target: the object to grasp, its destination while held,
the fixture of an open / close / turn-on goal), the gripper (open / closed, what it holds) and the gripper-target vector in
the robot base frame (cm; h = horizontal distance, dz = target z - gripper z). A target that is not visible
(w8_libero_text.visible: segmentation) is not used -- the rule then says only what the gripper alone implies. No
demonstration action is read.
  subtask             state                                     motion, then
  approach / grasp X  holding X                                 lift, then carry it
                      gripper closed (not holding)              open the gripper, then move above it
                      h > NEAR and h >= -dz                     move above it, then lower the gripper
                      dz < -REACH                               lower the gripper, then close the gripper
                      else                                      close the gripper, then lift
  place X on/in Y     h > NEAR and h >= drop                    carry it, then lower it
                      drop = gripper z - Y z - PLACE_HIGH > 0   lower it, then open the gripper
                      else                                      open the gripper, then lift the gripper
  open / close X      h > NEAR and h >= |dz|                    move to it, then pull it / push it
                      else                                      pull it / push it, then stay still
  turn on X           h > NEAR and h >= |dz|                    move to it, then turn the knob
                      else                                      turn the knob, then stay still
  release             -                                         open the gripper, then stay still
"""
import hashlib
import math

import ladder_text as lt
import w8_libero_text as T

VERSION = "w8-libero-motion-v1.1"   # v1.1: the step choice from observed positions (observability audit)
NEAR_CM = 4.0
REACH_CM = 3.0
PLACE_HIGH_CM = 6.0
CLASS = {"move above it": "horizontal", "carry it": "horizontal", "move to it": "horizontal",
         "lower the gripper": "down", "lower it": "down", "lift": "up", "lift the gripper": "up",
         "close the gripper": "close", "open the gripper": "open", "pull it": "horizontal", "push it": "horizontal",
         "turn the knob": "horizontal", "stay still": "still"}


class Memory:
    """Observability (scripts/audit/observability_audit.py): the current-oracle annotation chooses the step
    (posttrain_context.produce: nearest unfinished goal) from the CURRENT positions of every goal entity, visible or not.
    An observer only has the last position it saw. update(frame) once per frame, in order; observed(frame) returns the
    frame with every hidden entity at its last observed position and the producer's choice redone from those positions."""

    def __init__(self, instruction):
        self.instruction = instruction
        self.pos = {}

    def update(self, frame):
        for e, xyz in frame["ann"]["world_xyz"].items():
            if T.visible(frame, e):
                self.pos[e] = [float(v) for v in xyz]

    def observed(self, frame):
        ann = dict(frame["ann"])
        xyz = dict(ann["world_xyz"])
        for e in xyz:
            if not T.visible(frame, e) and e in self.pos:
                xyz[e] = self.pos[e]
        ann["world_xyz"] = xyz
        ann["held"] = [e for e in ann["held"] if T.visible(frame, e)]
        goals = lt.TASKS[self.instruction][3]
        eef = frame["eef_world"]
        sat = ann["current_predicates"]
        cands = [i for i, g in enumerate(goals) if (not sat[i] or g[1] in ann["held"]) and g[1] in xyz
                 and (T.visible(frame, g[1]) or g[1] in self.pos)]
        dist = lambda a: math.sqrt(sum((float(a[i]) - float(eef[i])) ** 2 for i in range(3)))  # noqa: E731
        label = lambda n: " ".join(p for p in n.split("_") if p)  # noqa: E731
        if not cands:
            ann["selected_goal"], ann["subtask"] = None, "release the gripper and let the objects settle."
        else:
            i = min(cands, key=lambda j: (goals[j][1] not in ann["held"], dist(xyz[goals[j][1]]), j))
            g = goals[i]
            if len(g) == 3 and g[1] in ann["held"]:
                sub = "place %s %s %s" % (label(g[1]), "inside" if g[0].lower() == "in" else "on", label(g[2]))
            elif len(g) == 3:
                sub = ("grasp " if dist(xyz[g[1]]) < 0.06 else "approach ") + label(g[1])
            else:
                sub = {"open": "open", "close": "close", "turnon": "turn on", "turnoff": "turn off"}[g[0].lower()] + \
                    " " + label(g[1])
            ann["selected_goal"], ann["subtask"] = i, sub + "."
        return dict(frame, ann=ann)


def subtask_kind(annotation):
    s = (annotation.get("subtask") or "").strip().lower()
    for k in ("approach", "grasp", "place", "open", "close", "turn on", "turn off", "release"):
        if s.startswith(k):
            return k
    return "other"


def _vector_cm(frame, target):
    x = frame["ann"]["world_xyz"][target]
    e = frame["eef_world"]
    R = frame["base"][1]
    d = [float(x[i]) - float(e[i]) for i in range(3)]
    return [100.0 * sum(R[i][j] * d[i] for i in range(3)) for j in range(3)]   # R^T d, cm


def rule(instruction, frame):
    ann = frame["ann"]
    kind = subtask_kind(ann)
    if kind == "release":
        return "open the gripper", "stay still"
    target = lt.action_target(instruction, ann)
    held = [e for e in ann["held"] if T.visible(frame, e)]
    is_open = min(abs(float(q)) for q in frame["fing"]) >= T.OPEN_M
    d = _vector_cm(frame, target) if target is not None and T.visible(frame, target) else None
    h = math.hypot(d[0], d[1]) if d is not None else None
    if kind in ("approach", "grasp"):
        goal = lt.TASKS[instruction][3][ann["selected_goal"]] if ann.get("selected_goal") is not None else None
        if goal is not None and goal[1] in held:
            return "lift", "carry it"
        if not is_open:
            return "open the gripper", "move above it"
        if d is None:
            return "stay still", "stay still"
        if h > NEAR_CM and h >= -d[2]:
            return "move above it", "lower the gripper"
        if d[2] < -REACH_CM:
            return "lower the gripper", ("move above it" if h > NEAR_CM else "close the gripper")
        return "close the gripper", "lift"
    if kind == "place":
        if d is None:
            return "stay still", "stay still"
        drop = -d[2] - PLACE_HIGH_CM
        if h > NEAR_CM and h >= drop:
            return "carry it", "lower it"
        if drop > 0:
            return "lower it", "open the gripper"
        return "open the gripper", "lift the gripper"
    if kind in ("open", "close", "turn on", "turn off"):
        act = {"open": "pull it", "close": "push it"}.get(kind, "turn the knob")
        if d is not None and h > NEAR_CM and h >= abs(d[2]):
            return "move to it", act
        return act, "stay still"
    return "stay still", "stay still"


def motion_text(instruction, frame, memory=None):
    """memory: a Memory updated with this frame (the release builder and the eval overlay keep one per episode)."""
    if memory is not None:
        frame = memory.observed(frame)
    cur, nxt = rule(instruction, frame)
    return cur if cur == nxt else "%s, then %s" % (cur, nxt)


def observed_class(actions, k, window=5, move=0.15, grip=True):
    """What the demonstration does over actions k .. k+window-1 (LIBERO delta-EEF actions, gripper -1 open / +1 close):
    'close' / 'open' (gripper command change), 'up' / 'down' / 'horizontal' (dominant axis of the summed translation
    command), 'still'. None past the end."""
    if k + window > len(actions):
        return None
    a = actions[k:k + window]
    if grip:
        g0 = 1 if float(actions[k - 1][6] if k > 0 else a[0][6]) > 0 else -1
        for x in a:
            g = 1 if float(x[6]) > 0 else -1
            if g != g0:
                return "close" if g > 0 else "open"
    s = [sum(float(x[i]) for x in a) for i in range(3)]
    hz = math.hypot(s[0], s[1])
    if max(hz, abs(s[2])) < move:
        return "still"
    if abs(s[2]) >= hz:
        return "up" if s[2] > 0 else "down"
    return "horizontal"


def module_sha256():
    with open(__file__, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
