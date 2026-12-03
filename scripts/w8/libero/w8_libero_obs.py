"""Observed annotations for the LIBERO ladder texts L4 / L5 / UPM / A1-A3 (ladder v5; Context-for-VLA).

The v4 texts are ladder_text renders of the current-oracle annotation (posttrain_context.produce), which reads the CURRENT
position of every goal entity, visible or not: a relation word (L4 / L5 scene) or an action hint (A1-A3: the producer's
choice of target and its offset) can change while the entity is hidden (92 + 24 frames in the audit). v5 renders the same
templates from what an observer has: every goal entity at the position it had the last time it was visible (>= 20 px of
segmentation in the agentview or the wrist camera, w8_libero_text.visible); an entity never visible so far has no
position (its pair is written with the template's existing 'X or Y is outside the front image', and it is not a
candidate target). Everything else is the corpus annotation unchanged: fixture states, goal predicates (progress), held
objects (the audit found no effective violations there). The producer's target choice (nearest unfinished goal, or the held goal
object) is redone from the observed positions -- the rule replicated by scripts/audit/observability_audit.lib_select and
w8_libero_motion.Memory (checked frame by frame against posttrain_context there).

One code path: ObservedMemory.update(frame) once per frame in order, then annotation(frame, eef_pos) -- the release
builder over the replayed records, the eval overlay over the live frame records of every env step.
Python 3.8, standard library + ladder_text + w8_libero_text.
"""
import copy
import hashlib
import math

import ladder_text as lt
import w8_libero_text as T

VERSION = "w8-libero-observed-annotation-v1"
LEVELS = ("L4", "L5", "UPM", "A1", "A2", "A3")
UNSEEN_UV = [-1.0, -1.0]     # outside [0, 1]: ladder_text.scene_facts writes 'X or Y is outside the front image'


def _label(name):
    return " ".join(p for p in name.split("_") if p)


def _dist(a, b):
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(3)))


class ObservedMemory:
    def __init__(self, instruction):
        if instruction not in lt.TASKS:
            raise ValueError("Unknown LIBERO instruction: " + instruction)
        self.instruction = instruction
        self.xyz = {}
        self.uv = {}
        self.seen_k = {}
        self.k = -1

    def update(self, frame):
        self.k += 1
        ann = frame["ann"]
        for e in ann["world_xyz"]:
            if T.visible(frame, e):
                self.xyz[e] = [float(v) for v in ann["world_xyz"][e]]
                self.uv[e] = [float(v) for v in ann["policy_uv"][e]]
                self.seen_k[e] = self.k

    def annotation(self, frame, eef_pos, eef_select=None):
        """The current-oracle annotation of the frame as an observer has it. eef_pos: the gripper position written into
        the action hints (the release's state[:3], as v4); eef_select: the gripper position the producer's choice uses
        (the simulator's, frame['eef_world']; default eef_pos)."""
        ann = copy.deepcopy(frame["ann"])
        xyz, uv = ann["world_xyz"], ann["policy_uv"]
        never = []
        for e in list(xyz):
            if T.visible(frame, e):
                continue
            if e in self.xyz:
                xyz[e] = list(self.xyz[e])
                uv[e] = list(self.uv[e])
            else:
                never.append(e)
                uv[e] = list(UNSEEN_UV)
        goals = lt.TASKS[self.instruction][3]
        sat, held = ann["current_predicates"], ann["held"]
        eef = eef_select if eef_select is not None else eef_pos
        cands = [i for i, g in enumerate(goals) if (not sat[i] or g[1] in held) and g[1] not in never]
        if not cands:
            ann["selected_goal"], ann["subtask"] = None, "release the gripper and let the objects settle."
        else:
            i = min(cands, key=lambda j: (goals[j][1] not in held, _dist(xyz[goals[j][1]], eef), j))
            g = goals[i]
            if len(g) == 3 and g[1] in held:
                sub = "place %s %s %s" % (_label(g[1]), "inside" if g[0].lower() == "in" else "on", _label(g[2]))
            elif len(g) == 3:
                sub = ("grasp " if _dist(xyz[g[1]], eef) < 0.06 else "approach ") + _label(g[1])
            else:
                sub = {"open": "open", "close": "close", "turnon": "turn on", "turnoff": "turn off"}[g[0].lower()] + \
                    " " + _label(g[1])
            ann["selected_goal"], ann["subtask"] = i, sub + "."
        ann["eef_pos"] = [float(v) for v in eef_pos]
        self.last_sources = {"frame": self.k, "remembered": {e: self.seen_k[e] for e in xyz
                                                            if not T.visible(frame, e) and e in self.seen_k},
                             "never_seen": never}
        return ann


def render(level, instruction, ann):
    return lt.render(level, instruction, ann)


def episode_texts(instruction, records, eef_rows, levels=LEVELS):
    """{level: [text per frame]} of one episode; eef_rows[k] = the release's state[row, :3] of frame k."""
    mem = ObservedMemory(instruction)
    out = {lv: [] for lv in levels}
    for k, f in enumerate(records):
        mem.update(f)
        ann = mem.annotation(f, eef_rows[k], f.get("eef_world"))
        for lv in levels:
            out[lv].append(lt.render(lv, instruction, ann))
    return out


def module_sha256():
    with open(__file__, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
