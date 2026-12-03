"""RoboMME texts (Context-for-VLA): pure renderers.

Every text is a function of (instruction, the episode's scene constants, ONE frame record) -- w8_state.scene_info /
w8_state.frame_record, written by the offline replay (a separate script) and by the eval runner's overlay on the live
simulator. Nothing here reads history, the future, or the demonstration. Standard library only (imported by the policy
runtime for the release and by the RoboMME runtime for evaluation).

Naming (scripts/naming/condition_names.py convention): C0 task, C1 current step, C2 remaining plan,
C3 motion, C4 displacement, C10 dynamic state, C11 spatial layout, C12 robot; P0 name, P1 direction/order words, P2
coordinates; S0 = one line per content, a line without content is omitted (no 'none' lines).

Conditions (code id -> run slug, page name):
  I-fact1k   Ifact1k   C[0]_F[Lpad]          the instruction, then ' ; ' and the fact block of the task (true facts that are
                                             irrelevant to every decision; the same block the I+PM-fact1k text appends;
                                             a per-task table pad-1k.json, PaliGemma-fitted)
  I+St       Ist       C[0,10,11,12]         status (C10, P0) / layout (C11, P1) / robot (C12, P0) of what is visible now
  I+St-xy    Istxy     C[0,10,11,12]_F[P2]   the same contents, every object at its front-image pixel <row, col>, the
                                             gripper (stick tip) at robot-frame metres
  I+Plan     Iplan     C[0,2]                'next: <step>, then <step>...' -- the task list's entries after the current one
  I+Disp     Idisp     C[0,4]_F[P2]          'displacement: move 12 cm forward, 4 cm left and 3 cm down' (target - gripper)
  I+Disp-p1  Idisp1    C[0,4]_F[P1]          'displacement: move forward, left and down'
  I+Disp-p0  Idisp0    C[0,4]_F[P0]          'displacement: move toward the container'
  I+Disp-st  Idispst   C[0,4]_F[P2] statement  'displacement: the target is 12 cm forward, 4 cm left and 3 cm down'
  I+Mot      Imot      C[0,3]                'motion: close the gripper, then lift' (w8_motion v2: planner state machine)
  G-ord      Gord      C[0,1]_F[P1]          'subgoal: pick up the container 2nd from the left that hides the blue cube'

Visibility (w8_state docstring): an object is mentioned only if it covers >= scene['vis_min_px'] pixels of the front or the
wrist image of the frame. Hidden objects (a cube under a container, a binned cube) never appear in I+St / I+St-xy, are
never a displacement target, and are never counted for an ordinal.
Positions: the front ('base_camera') 256 x 256 image the policy receives, <row, col>, row 0 top (the robot base side),
col 0 left (the robot's right); P1 cells are the 2 x 2 split of w7_text.G2_SPLIT = (98, 129); robot frame =
the robot base, x forward, y left, z up.
"""
from __future__ import annotations

import hashlib
import math
import re

VERSION = "w8-robomme-text-v1.3"   # v1.3: combined contents (COMBOS); v1.2: C2 plan without unobservable content
G2_SPLIT = (98, 129)          # = scripts/w7/w7_text.G2_SPLIT, the workspace centre in the front image
PRESS_M = 0.005               # a button whose joint is >= 5 mm down is pressed (rest -0.3 mm, full press -15 mm)
LIFT_CM = 6.5                 # a container (rest centre z 5.2-5.34 cm) is lifted above this height
OPEN_M = 0.035                # a finger at >= 3.5 cm is open (open 4.0 cm; closed on a cube 1.8 cm; empty 0)
STICK_UP_CM = 3.0             # the stick tip is raised above this height
A_MIN_CM = 2.0                # displacement components below 2 cm are not named (= ladder_text.A_MIN_M)
IMAGE = 256

CONDITIONS = {
    "I-fact1k": {"slug": "Ifact1k", "name": "C[0]_F[Lpad]", "lines": [], "milestone": 1},
    "I+St": {"slug": "Ist", "name": "C[0,10,11,12]", "lines": ["status", "layout", "robot"], "milestone": 1},
    "I+St-xy": {"slug": "Istxy", "name": "C[0,10,11,12]_F[P2]", "lines": ["status", "layout", "robot"], "milestone": 1},
    "I+Plan": {"slug": "Iplan", "name": "C[0,2]", "lines": ["next"], "milestone": 2},
    "I+Disp": {"slug": "Idisp", "name": "C[0,4]_F[P2]", "lines": ["displacement"], "milestone": 2},
    "I+Disp-p1": {"slug": "Idisp1", "name": "C[0,4]_F[P1]", "lines": ["displacement"], "milestone": 2},
    "I+Disp-p0": {"slug": "Idisp0", "name": "C[0,4]_F[P0]", "lines": ["displacement"], "milestone": 2},
    "I+Disp-st": {"slug": "Idispst", "name": "C[0,4]_F[P2] (statement)", "lines": ["displacement"], "milestone": 2},
    "I+Mot": {"slug": "Imot", "name": "C[0,3]", "lines": ["motion"], "milestone": 3},
    "G-ord": {"slug": "Gord", "name": "C[0,1]_F[P1]", "lines": ["subgoal"], "milestone": 4},
}
# Combined contents. One fixed line order and key set for every combined text; an omitted
# content leaves its line out (S0). Every line is byte for byte the line of its single-content text: subgoal = the C /
# C+PM line (the benchmark's online C text, C1 at P0), next = I+Plan (C2, v1.2 wording), motion = I+Mot (C3, w8_motion
# v2), displacement = I+Disp (C4, P2 cm), progress / memory = the I+PM lines (C5; C6/C7 at P2). The condition id
# lists the contents (0 = the instruction; 6 and 7 always together: 'memory').
COMBO_ORDER = ((1, "subgoal"), (2, "next"), (3, "motion"), (4, "displacement"), (5, "progress"), (67, "memory"))
COMBOS = {
    "C012567": (1, 2, 5, 67),            # ladder level 4: C[0,1,2,5,6,7]
    "C01234567": (1, 2, 3, 4, 5, 67),    # the full combination
    "C0234567": (2, 3, 4, 5, 67),        # full - C1 (current step)
    "C0134567": (1, 3, 4, 5, 67),        # full - C2 (remaining plan)
    "C0124567": (1, 2, 4, 5, 67),        # full - C3 (motion)
    "C0123567": (1, 2, 3, 5, 67),        # full - C4 (displacement)
    "C0123467": (1, 2, 3, 4, 67),        # full - C5 (progress)
    "C012345": (1, 2, 3, 4, 5),          # full - C6/C7 (memory)
}


def _combo_name(contents):
    nums = sorted(n for c in contents for n in ((6, 7) if c == 67 else (c,)))
    return "C[%s]%s" % (",".join(str(n) for n in [0] + nums), "_F[P2]" if 67 in contents else "")


for _cid, _contents in COMBOS.items():
    CONDITIONS[_cid] = {"slug": _cid, "name": _combo_name(_contents), "contents": list(_contents),
                        "lines": [key for c, key in COMBO_ORDER if c in _contents], "milestone": "batch2"}
W8_CONDITIONS = tuple(CONDITIONS)
SLUGS = {c: v["slug"] for c, v in CONDITIONS.items()}
FRAME_CONDITIONS = tuple(c for c in CONDITIONS if c != "I-fact1k")
FIELDS = {c: list(v["lines"]) for c, v in CONDITIONS.items()}
MOTION_CONDITIONS = tuple(c for c in CONDITIONS if "motion" in CONDITIONS[c]["lines"])

KIND_WORD = {"cube": "cube", "container": "container", "button": "button", "target": "target", "bin": "bin",
             "peg": "peg", "box": "box", "stick": "stick"}
KIND_PLURAL = {"box": "boxes"}
KIND_ORDER = ("button", "bin", "box", "target", "container", "cube", "peg", "stick")
NUM = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
       10: "ten", 11: "eleven", 12: "twelve"}
CELLS = (("top left", "top right"), ("bottom left", "bottom right"))
OUTSIDE = "outside the front view"
REGION_ORDER = ("top left", "top right", "bottom left", "bottom right", OUTSIDE)


class W8TextError(ValueError):
    pass


# --------------------------------------------------------------------------------------------- frame access
O_F, O_W, O_R, O_C, O_IN, O_X, O_Y, O_Z, O_G = range(9)


def kinds(scene):
    return {o["key"]: (o["kind"], o["colour"]) for o in scene["objects"]}


def visible(scene, frame, key) -> bool:
    o = frame["objs"].get(key)
    return o is not None and max(o[O_F], o[O_W]) >= int(scene["vis_min_px"]) and o[O_R] is not None


def visible_keys(scene, frame):
    kc = kinds(scene)
    keys = [k for k in frame["objs"] if k in kc and visible(scene, frame, k)]
    return sorted(keys, key=lambda k: (KIND_ORDER.index(kc[k][0]), kc[k][1] or "", frame["objs"][k][O_C],
                                       frame["objs"][k][O_R], k))


def desc(kind, colour) -> str:
    return ((colour + " ") if colour else "") + KIND_WORD[kind]


def plural(kind, colour) -> str:
    return ((colour + " ") if colour else "") + KIND_PLURAL.get(kind, KIND_WORD[kind] + "s")


def count_phrase(n, kind, colour) -> str:
    return ("a " if n == 1 else NUM.get(n, str(n)) + " ") + (desc(kind, colour) if n == 1 else plural(kind, colour))


def join_and(items):
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def pix(frame, key) -> str:
    o = frame["objs"][key]
    return "<%d, %d>" % (o[O_R], o[O_C])


def on_front(frame, key) -> bool:
    return bool(frame["objs"][key][O_IN])


def cell(frame, key) -> str:
    if not on_front(frame, key):
        return OUTSIDE
    o = frame["objs"][key]
    return CELLS[int(o[O_R] >= G2_SPLIT[0])][int(o[O_C] >= G2_SPLIT[1])]


def descriptor_counts(scene, frame):
    """{(kind, colour): number of visible objects with that description}."""
    kc = kinds(scene)
    out = {}
    for k in visible_keys(scene, frame):
        out[kc[k]] = out.get(kc[k], 0) + 1
    return out


def ref_p0(scene, frame, key, counts=None) -> str:
    """P0 reference of one visible object: 'the red cube' when its description is unique among visible objects, else
    'a red cube'."""
    kind, colour = kinds(scene)[key]
    counts = counts if counts is not None else descriptor_counts(scene, frame)
    return ("the " if counts.get((kind, colour), 0) <= 1 else "a ") + desc(kind, colour)


def ref_p2(scene, frame, key) -> str:
    kind, colour = kinds(scene)[key]
    where = "at " + pix(frame, key) if on_front(frame, key) else OUTSIDE
    return "the %s %s" % (desc(kind, colour), where)


def be(n):
    return "is" if n == 1 else "are"


# --------------------------------------------------------------------------------------------- C10 status
def _button_pressed(frame, key):
    q = frame["st"].get(key)
    return q is not None and float(q) <= -PRESS_M


def _lifted(frame, key):
    return frame["objs"][key][O_Z] is not None and frame["objs"][key][O_Z] > LIFT_CM


def _highlighted(scene, frame, key):
    s = frame["st"].get(key)
    return isinstance(s, list) and bool(s[0]) and max(s[1], s[2]) >= int(scene["vis_min_px"])


def status(scene, frame, precision: str) -> str:
    kc = kinds(scene)
    vis = visible_keys(scene, frame)
    parts = []
    buttons = [k for k in vis if kc[k][0] == "button"]
    containers = [k for k in vis if kc[k][0] == "container"]
    lit = [k for k in vis if kc[k][0] == "cube" and _highlighted(scene, frame, k)]
    if precision == "P2":
        for k in buttons:
            parts.append("%s %s" % (ref_p2(scene, frame, k), "is pressed" if _button_pressed(frame, k) else "is not pressed"))
        up = [k for k in containers if _lifted(frame, k)]
        down = [k for k in containers if not _lifted(frame, k)]
        for group, word in ((up, "lifted"), (down, "on the table")):
            if group:
                on = [pix(frame, k) for k in group if on_front(frame, k)]
                where = join_and((["at " + join_and(on)] if on else []) + ([OUTSIDE] if len(on) < len(group) else []))
                parts.append("the %s %s %s %s" % ("container" if len(group) == 1 else "containers", where, be(len(group)),
                                                  word))
        for k in lit:
            parts.append("%s is highlighted" % ref_p2(scene, frame, k))
        return "; ".join(parts)
    # P0: names only; identical objects are counted
    if buttons:
        n_p = sum(_button_pressed(frame, k) for k in buttons)
        n = len(buttons)
        if n == 1:
            parts.append("the button is pressed" if n_p else "the button is not pressed")
        elif n_p == 0:
            parts.append("%s buttons are not pressed" % ("both" if n == 2 else "the " + NUM.get(n, str(n))))
        elif n_p == n:
            parts.append("%s buttons are pressed" % ("both" if n == 2 else "the " + NUM.get(n, str(n))))
        else:
            parts.append("%s %s %s pressed and %s %s not" % (NUM.get(n_p, str(n_p)), "button" if n_p == 1 else "buttons",
                                                          be(n_p), NUM.get(n - n_p, str(n - n_p)), be(n - n_p)))
    if containers:
        n_l = sum(_lifted(frame, k) for k in containers)
        n = len(containers)
        if n == 1:
            parts.append("the container is lifted" if n_l else "the container is on the table")
        elif n_l == 0:
            parts.append("the %s containers are on the table" % NUM.get(n, str(n)))
        elif n_l == n:
            parts.append("the %s containers are lifted" % NUM.get(n, str(n)))
        else:
            parts.append("%s %s lifted and %s %s on the table" % (count_phrase(n_l, "container", None), be(n_l),
                                                                 NUM.get(n - n_l, str(n - n_l)), be(n - n_l)))
    if lit:
        counts = descriptor_counts(scene, frame)
        by = {}
        for k in lit:
            by.setdefault(kc[k], []).append(k)
        for (kind, colour), ks in sorted(by.items(), key=lambda kv: kv[0][1] or ""):
            if len(ks) == 1:
                parts.append("%s is highlighted" % ref_p0(scene, frame, ks[0], counts))
            else:
                parts.append("%s are highlighted" % count_phrase(len(ks), kind, colour))
    return "; ".join(parts)


# --------------------------------------------------------------------------------------------- C11 layout
def layout(scene, frame, precision: str) -> str:
    kc = kinds(scene)
    vis = visible_keys(scene, frame)
    if not vis:
        return ""
    counts = descriptor_counts(scene, frame)
    if precision == "P2":
        groups = {}
        for k in vis:
            groups.setdefault(kc[k], []).append(k)
        parts = []
        for (kind, colour), ks in sorted(groups.items(), key=lambda kv: (KIND_ORDER.index(kv[0][0]), kv[0][1] or "")):
            on = [k for k in ks if on_front(frame, k)]
            off = [k for k in ks if not on_front(frame, k)]
            if on:
                if len(ks) == 1:
                    parts.append("the %s is at %s" % (desc(kind, colour), pix(frame, on[0])))
                else:
                    parts.append("%s %s at %s" % ("the " + plural(kind, colour) if len(on) > 1 else "a " + desc(kind, colour),
                                                  be(len(on)), join_and(pix(frame, k) for k in on)))
            if off:
                parts.append("%s %s %s" % (("the " + desc(kind, colour)) if len(ks) == 1 else count_phrase(len(off), kind, colour),
                                           be(len(off)), OUTSIDE))
        return "; ".join(parts)
    # P1: each visible object in one of the four front-image cells (or outside the front view), identical objects counted
    regions = {}
    for k in vis:
        regions.setdefault(cell(frame, k), {}).setdefault(kc[k], []).append(k)
    parts = []
    for region in REGION_ORDER:
        if region not in regions:
            continue
        items, total = [], 0
        for (kind, colour), ks in sorted(regions[region].items(),
                                         key=lambda kv: (KIND_ORDER.index(kv[0][0]), kv[0][1] or "")):
            n = len(ks)
            total += n
            if counts[(kind, colour)] == 1:
                items.append("the " + desc(kind, colour))
            else:
                items.append(count_phrase(n, kind, colour))
        where = region if region == OUTSIDE else "at the " + region
        parts.append("%s %s %s" % (join_and(items), be(total), where))
    return "; ".join(parts)


# --------------------------------------------------------------------------------------------- C12 robot
def _m(v_cm) -> str:
    s = "%.2f" % (float(v_cm) / 100.0)
    return "0.00" if s == "-0.00" else s


def held(scene, frame):
    return [k for k in visible_keys(scene, frame) if frame["objs"][k][O_G]]


def robot(scene, frame, precision: str) -> str:
    x, y, z = frame["tcp"]
    where = "at x=%s, y=%s, z=%s m" % (_m(x), _m(y), _m(z))
    if scene["robot"] == "stick":
        s = "the stick is raised" if z > STICK_UP_CM else "the stick touches the table"
        return s + ("; the stick tip is " + where if precision == "P2" else "")
    hs = held(scene, frame)
    counts = descriptor_counts(scene, frame)
    if hs:
        refs = [ref_p2(scene, frame, k) if precision == "P2" else ref_p0(scene, frame, k, counts) for k in hs]
        s = "the gripper is closed, holding " + join_and(refs)
    else:
        f = frame["fing"] or [0.0, 0.0]
        s = "the gripper is open" if min(f) >= OPEN_M else "the gripper is closed"
    return s + ("; the gripper is " + where if precision == "P2" else "")


# --------------------------------------------------------------------------------------------- C2 remaining plan
SKIP_PLAN = ("no record",)
# Observability (scripts/audit/observability_audit.py): the task list is the benchmark's plan, drawn at reset.
# Two kinds of entries say more than the system has seen when the plan is read:
#   PickHighlight  'pick up the <k> highlighted cube, which is <colour>': the targets are highlighted from step 10 on, so
#                  on frames 0-9 the colours and the number of targets are not observable;
#   StopCube       the run of 'remain static' entries: their number is set by the cube's speed (move_interval, drawn at
#                  reset; observable only once the cube moves) -- an exact pair at frame 0 has identical images and a
#                  different plan.
# Both are written without the unobservable part: every remaining highlighted-cube pick (and the put-downs between them)
# becomes one 'pick up the highlighted cubes', and a run of 'remain static' becomes one entry.
HIGHLIGHT_STEP = re.compile(r"^pick up the (?:\w+ )?highlighted cube\b")


def remaining_steps(scene, frame):
    """The task list's entries after the current one (task_list[tk] is the step C1 names), demonstration entries and the
    planner's 'NO RECORD' markers excluded; written without unobservable content (see above)."""
    tl = scene["task_list"]
    out = []
    for name, demo, _tmpl in tl[int(frame["tk"]) + 1:]:
        if demo or name.strip().lower() in SKIP_PLAN:
            continue
        name = name.strip()
        name = name[:1].lower() + name[1:]
        if HIGHLIGHT_STEP.match(name):
            name = "pick up the highlighted cubes"
        if scene["task"] == "PickHighlight" and name == "place the cube onto the table" and \
                out and out[-1] == "pick up the highlighted cubes":
            continue
        if out and name == out[-1] and name in ("remain static", "pick up the highlighted cubes"):
            continue
        out.append(name)
    return out


def plan(scene, frame) -> str:
    steps = remaining_steps(scene, frame)
    return ", then ".join(steps)


# --------------------------------------------------------------------------------------------- C4 displacement
NO_TARGET = ("remain static", "static", "all tasks completed", "none")
AXES = (("forward", "back"), ("left", "right"), ("up", "down"))


def target_key(scene, frame):
    """The object the current step moves the gripper to: a 'press ...' step -> the button it names (the step's segment
    when that is a button, else the task's only visible button); otherwise the step's first segment object. None when the
    step has no object (put down / remain static / done) or the object is not visible now (observability)."""
    sub = (frame["sub"] or "").strip().lower()
    if sub in NO_TARGET:
        return None
    kc = kinds(scene)
    segs = [k for k in frame["seg"] if k is not None and k in kc]
    key = None
    if sub.startswith("press"):
        buttons = [k for k in segs if kc[k][0] == "button"]
        if buttons:
            key = buttons[0]
        else:
            vis_b = [k for k in visible_keys(scene, frame) if kc[k][0] == "button"]
            key = vis_b[0] if len(vis_b) == 1 else None
    elif segs:
        key = segs[0]
    if key is None or not visible(scene, frame, key):
        return None
    return key


def displacement_cm(scene, frame, key):
    o = frame["objs"][key]
    return [o[O_X] - frame["tcp"][0], o[O_Y] - frame["tcp"][1], o[O_Z] - frame["tcp"][2]]


def whole_cm(v: float) -> int:
    r = int(math.floor(abs(float(v)) + 0.5))
    return r if v >= 0 else -r


def displacement(scene, frame, form: str) -> str:
    """form: 'P2' | 'P1' | 'P0' | 'st' (P2 as a statement). '' when the step has no visible target."""
    key = target_key(scene, frame)
    if key is None:
        return ""
    if form == "P0":
        kind, colour = kinds(scene)[key]
        return "move toward the " + desc(kind, colour)
    d = displacement_cm(scene, frame, key)
    if "top of" in (frame["sub"] or "").lower():  # 'move to the top of X': the goal is above X, its height is not X's
        d = d[:2] + [0.0]
    named = []
    for v, (pos, neg) in zip(d, AXES):
        if abs(v) < A_MIN_CM:
            continue
        word = pos if v > 0 else neg
        named.append(word if form == "P1" else "%d cm %s" % (abs(whole_cm(v)), word))
    if form == "st":
        return ("the target is " + join_and(named)) if named else "the target is at the gripper"
    return ("move " + join_and(named)) if named else "stay at the target"


# --------------------------------------------------------------------------------------------- C1 ordinal (P1)
def ordinal(k: int) -> str:
    k = int(k)
    suffix = "th" if 10 <= k % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th")
    return "%d%s" % (k, suffix)


SLOT = re.compile(r"\s*at <[^>]*>|<[^>]*>")


def rank_from_left(scene, frame, key):
    """1-based position of `key` among the visible objects of its kind (and colour) ordered by front-image column,
    then row, then key; objects off the front image are not ranked (None)."""
    kc = kinds(scene)
    same = [k for k in visible_keys(scene, frame) if kc[k] == kc[key] and on_front(frame, k)]
    if key not in same:
        return None
    same.sort(key=lambda k: (frame["objs"][k][O_C], frame["objs"][k][O_R], k))
    return same.index(key) + 1


def ordinal_subgoal(scene, frame) -> str:
    """The C text with its object located by order (P1), the way the coordinate variant fills the slot: the template's
    single ' at <>' slot becomes ' <k>th from the left' (the ordinal phrase: rank among the visible objects of the
    same kind and colour on the front image, left to right). Falls back to the C text when the template has no single slot,
    does not match the C text, the slot object is not visible / not on the front image, or it is the only visible object
    of its description (an ordinal would add nothing)."""
    name = (frame["sub"] or "none").strip() or "none"
    tmpl = frame.get("tmpl")
    if not tmpl or "<" not in tmpl:
        return name
    if " ".join(SLOT.sub("", tmpl).split()).casefold() != " ".join(name.split()).casefold():
        return name
    slots = list(re.finditer(r" at <[^>]*>", tmpl))
    if len(slots) != 1 or tmpl.count("<") != 1:
        return name
    kc = kinds(scene)
    segs = [k for k in frame["seg"] if k is not None and k in kc]
    if not segs or not visible(scene, frame, segs[0]):
        return name
    key = segs[0]
    k = rank_from_left(scene, frame, key)
    n_same = sum(1 for o in visible_keys(scene, frame) if kc[o] == kc[key] and on_front(frame, o))
    if k is None or n_same < 2:
        return name
    m = slots[0]
    return tmpl[:m.start()] + " %s from the left" % ordinal(k) + tmpl[m.end():]


# --------------------------------------------------------------------------------------------- prompts
def lines_prompt(instruction, pairs):
    out = [instruction]
    for key, value in pairs:
        if value:
            out.append("%s: %s" % (key, value))
    return "\n".join(out)


def fact_prompt(instruction: str, block: str) -> str:
    """I-fact1k: the instruction continued by ' ; ' and the task's fact block."""
    return instruction + " ; " + block if block else instruction


def w8_prompt(condition: str, instruction: str, scene=None, frame=None, pads=None, task=None, motion=None) -> str:
    if condition == "I-fact1k":
        if pads is None or task is None:
            raise W8TextError("I-fact1k needs the fact blocks (pad-1k.json) and the task")
        return fact_prompt(instruction, pads["fact"][task]["text"])
    if condition == "I+Mot":   # motion = this frame's text from w8_motion (a per-episode Tracker updated on every frame)
        if not isinstance(motion, str) or not motion:
            raise W8TextError("I+Mot needs the frame's motion text (w8_motion.Tracker.update + motion_text)")
        return lines_prompt(instruction, [("motion", motion)])
    if scene is None or frame is None:
        raise W8TextError("%s needs the scene and the frame record" % condition)
    if condition in COMBOS:
        parts = []
        for content, key in COMBO_ORDER:
            if content not in COMBOS[condition]:
                continue
            if content == 1:
                value = frame["sub"]
            elif content == 2:
                value = plan(scene, frame)
            elif content == 3:
                if not isinstance(motion, str) or not motion:
                    raise W8TextError("%s needs the frame's motion text (w8_motion)" % condition)
                value = motion
            elif content == 4:
                value = displacement(scene, frame, "P2")
            elif content == 5:
                value = frame["progress"]
            else:
                value = frame["memory"]
            parts.append((key, value))
        return lines_prompt(instruction, parts)
    if condition in ("I+St", "I+St-xy"):
        p = "P2" if condition == "I+St-xy" else None
        return lines_prompt(instruction, [("status", status(scene, frame, p or "P0")),
                                          ("layout", layout(scene, frame, p or "P1")),
                                          ("robot", robot(scene, frame, p or "P0"))])
    if condition == "I+Plan":
        return lines_prompt(instruction, [("next", plan(scene, frame))])
    if condition.startswith("I+Disp"):
        form = {"I+Disp": "P2", "I+Disp-p1": "P1", "I+Disp-p0": "P0", "I+Disp-st": "st"}[condition]
        return lines_prompt(instruction, [("displacement", displacement(scene, frame, form))])
    if condition == "G-ord":
        return lines_prompt(instruction, [("subgoal", ordinal_subgoal(scene, frame))])
    raise W8TextError("not a w8 condition: %r" % (condition,))


def split_lines(condition: str, text: str):
    """(instruction, {key: value}) of a prompt; raises W8TextError on lines the condition does not have, a repeated or
    out-of-order key, or an empty value (S0 omits empty lines). The eval server's template check."""
    if condition == "I-fact1k":
        if "\n" in text:
            raise W8TextError("I-fact1k is one line")
        return text.split(" ; ", 1)[0], {}
    allowed = FIELDS[condition]
    lines = text.split("\n")
    out, last = {}, -1
    for line in lines[1:]:
        key, sep, value = line.partition(": ")
        if not sep or key not in allowed:
            raise W8TextError("%s: unexpected line %r" % (condition, line[:80]))
        i = allowed.index(key)
        if i <= last or key in out:
            raise W8TextError("%s: line %r out of order or repeated" % (condition, key))
        if not value.strip():
            raise W8TextError("%s: empty %r line" % (condition, key))
        out[key] = value
        last = i
    return lines[0], out


def module_sha256() -> str:
    with open(__file__, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
