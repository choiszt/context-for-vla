"""LIBERO texts (Context-for-VLA): pure renderers of one
w8_libero_state frame record (offline replay and online eval share them). Python 3.8; imports ladder_text (names,
the projected relation rule, the task goal table) and nothing else.

The old LIBERO state levels, checked against the content definitions:
  L4 'Scene:' = C10 + C11: unary goal-fixture states ('the top drawer is open', 'the stove is off') and the front-image
     relation of each two-entity goal ('the black bowl is left of the plate'); P1. Matches the definitions, but is NOT
     visibility-checked: a projection inside the image counts, so a bowl in a closed drawer or a mug in a closed microwave
     keeps its relation after it disappears (libero_10), and an entity occluded in both cameras is still described.
  L5 adds 'Progress: done - ..; remaining - ..' (C5 + C2) and 'Holding: X' (part of C12, without the gripper state).
So the w8 levels reuse L4's vocabulary, entity names (ladder_text.name) and relation rule (ladder_text.relation) and
adapt them: only VISIBLE entities (segmentation, w8_libero_state) are described, C12 is the gripper state plus what it
holds, nothing about progress, and the unified layout (one keyed line per content, S0: empty lines omitted).

Levels (ladder-style ids; condition names as in docs/naming.md):
  ST     C[0,10,11,12]        status (C10, P0) / layout (C11, P1) / robot (C12, P0)
  STXY   C[0,10,11,12]_F[P2]  every goal entity at its front-image pixel <row, col> (the policy's 256 x 256 front image,
                              as the policy receives it: rows down, columns as the OpenPI [::-1, ::-1] convention, i.e.
                              policy_uv * 255), the gripper at robot-frame metres
  MOT    C[0,3]               motion (w8_libero_motion)
"""
import hashlib

import ladder_text as lt

VERSION = "w8-libero-text-v1"
VIS_MIN_PX = 20
OPEN_M = 0.035            # a finger joint at >= 3.5 cm is open (open 3.88-3.99 cm; closed on a handle ~0.5 cm)
LEVELS = {"ST": {"name": "C[0,10,11,12]", "lines": ["status", "layout", "robot"]},
          "STXY": {"name": "C[0,10,11,12]_F[P2]", "lines": ["status", "layout", "robot"]},
          "MOT": {"name": "C[0,3]", "lines": ["motion"]}}
OUTSIDE = "outside the front view"


def visible(frame, entity):
    v = frame["vis"][entity]
    return v[0] < 0 or max(v) >= VIS_MIN_PX


def in_image(frame, entity):
    uv = frame["ann"]["policy_uv"][entity]
    return all(0 <= float(x) <= 1 for x in uv)


def pixel(frame, entity):
    u, v = frame["ann"]["policy_uv"][entity]
    return "<%d, %d>" % (int(round(float(v) * 255)), int(round(float(u) * 255)))


def where_p2(frame, entity):
    return ("at " + pixel(frame, entity)) if in_image(frame, entity) else OUTSIDE


def unary_value(instruction, frame, entity):
    return lt._unary_value(frame["ann"], entity)


def status(instruction, frame, precision):
    out = []
    for goal in lt.TASKS[instruction][3]:
        if len(goal) != 2:
            continue
        ent = goal[1]
        if not visible(frame, ent):
            continue
        name = lt.name(instruction, ent)
        value = unary_value(instruction, frame, ent)
        if precision == "P2":
            out.append("%s %s is %s" % (name, where_p2(frame, ent), value))
        else:
            out.append("%s is %s" % (name, value))
    return "; ".join(dict.fromkeys(out))


def layout(instruction, frame, precision):
    goals = lt.TASKS[instruction][3]
    out = []
    if precision == "P2":
        seen = []
        for goal in goals:
            for ent in goal[1:]:
                if ent not in seen:
                    seen.append(ent)
        for ent in seen:
            if visible(frame, ent) and len([g for g in goals if ent in g[1:] and len(g) == 3]):
                out.append("%s is %s" % (lt.name(instruction, ent), where_p2(frame, ent)))
        return "; ".join(dict.fromkeys(out))
    uv = frame["ann"]["policy_uv"]
    for goal in goals:
        if len(goal) != 3:
            continue
        a, b = goal[1:]
        va, vb = visible(frame, a), visible(frame, b)
        if va and vb and in_image(frame, a) and in_image(frame, b):
            out.append("%s is %s %s" % (lt.name(instruction, a), lt.relation(uv[a], uv[b]), lt.name(instruction, b)))
            continue
        for ent, v in ((a, va), (b, vb)):
            if v and not in_image(frame, ent):
                out.append("%s is %s" % (lt.name(instruction, ent), OUTSIDE))
    return "; ".join(dict.fromkeys(out))


def _m(v_cm):
    s = "%.2f" % (float(v_cm) / 100.0)
    return "0.00" if s == "-0.00" else s


def robot(instruction, frame, precision):
    held = [e for e in frame["ann"]["held"] if visible(frame, e)]
    if held:
        s = "the gripper is closed, holding " + " and ".join(
            (lt.name(instruction, e) + (" " + where_p2(frame, e) if precision == "P2" else "")) for e in held)
    else:
        s = "the gripper is open" if min(abs(float(q)) for q in frame["fing"]) >= OPEN_M else "the gripper is closed"
    if precision == "P2":
        x, y, z = frame["eef"]
        s += "; the gripper is at x=%s, y=%s, z=%s m" % (_m(x), _m(y), _m(z))
    return s


def lines_prompt(instruction, pairs):
    out = [instruction]
    for key, value in pairs:
        if value:
            out.append("%s: %s" % (key, value))
    return "\n".join(out)


def render(level, instruction, frame, motion=None):
    if level in ("ST", "STXY"):
        p = "P2" if level == "STXY" else None
        return lines_prompt(instruction, [("status", status(instruction, frame, p or "P0")),
                                          ("layout", layout(instruction, frame, p or "P1")),
                                          ("robot", robot(instruction, frame, p or "P0"))])
    if level == "MOT":
        if motion is None:
            import w8_libero_motion as motion  # noqa: F811
        return lines_prompt(instruction, [("motion", motion.motion_text(instruction, frame))])
    raise ValueError("not a w8 LIBERO level: %r" % (level,))


def split_lines(level, text):
    allowed = LEVELS[level]["lines"]
    lines = text.split("\n")
    out, last = {}, -1
    for line in lines[1:]:
        key, sep, value = line.partition(": ")
        if not sep or key not in allowed or allowed.index(key) <= last or not value.strip():
            raise ValueError("%s: bad line %r" % (level, line[:80]))
        out[key] = value
        last = allowed.index(key)
    return lines[0], out


def hidden_mentioned(instruction, frame, text):
    """Independent observability check: the name of a goal entity that is not visible must not occur in a state text
    unless another visible goal entity has the same name."""
    names_vis = {lt.name(instruction, e) for e in frame["vis"] if visible(frame, e)}
    body = text.split("\n", 1)[1] if "\n" in text else ""   # the instruction line is the user's own text
    for e in frame["vis"]:
        if not visible(frame, e):
            n = lt.name(instruction, e)
            if n not in names_vis and n in body:
                return e
    return None


def module_sha256():
    with open(__file__, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
