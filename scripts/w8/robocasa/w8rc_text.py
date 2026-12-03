"""RoboCasa365 current-state texts (Context-for-VLA):
pure renderers, standard library only.

Every text is a function of (instruction, the episode's scene constants, ONE frame record) -- w8rc_state.scene_info /
w8rc_state.frame_record, written by the offline replay (every frame of every release
demo) and by the eval runner's overlay on the live simulator (every action-chunk start). Nothing here reads history, the
future, or the demonstration. Imported by the release builder (policy runtime) and by the RoboCasa runtime (eval overlay).

Naming (scripts/naming/condition_names.py convention): C0 task, C10 dynamic state, C11 spatial layout,
C12 robot; P0 name, P1 direction words (2 x 2 cells), P2 coordinates; S0 = one line per content, a line without content is
omitted (no 'none' lines). Conditions (code id -> run slug, page name):
  I+St      Ist     C[0,10,11,12]         status (C10, P0) / layout (C11, P1) / robot (C12, P0) of what is visible now
  I+St-xy   Istxy   C[0,10,11,12]_F[P2]   the same status line; every object at its base-image pixel <row, col>; the
                                          gripper also at robot-base-frame metres
Prompt: '<instruction>\\nstatus: ...\\nlayout: ...\\nrobot: ...' (the RoboCasa task instruction as the W1 conditions use it,
ep_meta 'lang'); the robot line is always present, the other two only when they have content.

Visibility (w8rc_state docstring): an entity (task object or task fixture of robocasa_context.SceneSpec) is mentioned only
if its segmentation mask covers >= scene['vis_min_px'] pixels of at least one of the three policy cameras of this frame.
  status   the dynamic state of every VISIBLE task fixture, from robocasa_context.extract() (the W1 detector's own
           predicates): doors 'the microwave door is open / is closed / is partly open' (hinged doors: the fixture's
           is_open(0.75) / is_closed(0.05) as W1; drawers 'the drawer is ...': every joint >= 0.95 / <= 0.05); burners
           'the front left burner is on' (several: 'the front left and rear right burners are on'; none on: 'the stove
           burners are off'); water 'the sink faucet is running / is off'; toaster lever 'the toaster lever is down / up
           / partly down'; turned_on flags 'the coffee machine is on / off'; toaster oven 'the toaster oven rack is out /
           in / partly out' and its timer 'the toaster oven is on / off'. Fixture words = SceneSpec.fx_lang. A noun shared
           by >= 2 visible fixtures (two cabinets) gets 'a' instead of 'the', and equal statements merge ('two cabinet
           doors are closed').
  layout   every VISIBLE task object that is not held (EpisodeContext's held object), in SceneSpec (ep_meta) order:
           '<object> is <in|on> <support>, at the <cell>' with the support from extract()'s location (an object
           receptacle: its name, 'on' for plate/board/tray/pancake/scale categories, else 'in'; a fixture: its word, 'on'
           for counter/stove/table/island/scale/burner words, else 'in' -- robocasa_context._where's rule), shown only
           when the support itself is visible; the cell = the 2 x 2 quadrant of the base image (robot0_agentview_left,
           256 x 256, split at (128, 128)) that the object's body position projects into; a projection outside that
           image (or behind its camera) is 'outside the left view'. P2: 'at <row, col>' instead of the cell. No support:
           '<object> is at the top left'. Object names = SceneSpec.lang (unique within the episode).
  robot    'the gripper is open' / 'the gripper is closed' / 'the gripper is closed, holding the <object>' (the held
           object only when it is visible); closed = a visible object is held (EpisodeContext's held object: a big
           pastry keeps the fingers up to 0.08 m apart, as wide as an open gripper) or the two finger joints are less
           than OPEN_WIDTH_M = 0.05 m apart; open otherwise (fully open 0.079 m, a reset gripper 0.041 m; 0.05 m agrees
           best with the demonstrations' own open / close command on frames with nothing held: 95.1 % of 10,492 pilot
           frames, against 94.1 % at 0.07 m and 93.0 % at 0.02 m). P2 adds '; the
           gripper is at x=0.43, y=-0.12, z=0.95 m': the end-effector site in the mobile base's centre-site frame (x
           forward, y left, z up; = the policy state's first three numbers, robot0_base_to_eef_pos), 2 decimals.
"""
from __future__ import annotations

import hashlib
import re

VERSION = "w8-robocasa-text-v1"
SPLIT = (128, 128)            # (row, col) where the base image is cut into the 2 x 2 cells
OPEN_WIDTH_M = 0.050          # fingers at least this far apart (joint1 - joint2, m) and nothing held = open (see robot)
OUTSIDE = "outside the left view"
CELLS = (("top left", "top right"), ("bottom left", "bottom right"))
ON_OBJECT = ("plate", "board", "tray", "pancake", "scale")                 # = robocasa_context EpisodeContext._where
ON_FIXTURE = ("counter", "stove", "table", "island", "scale", "burner")    # = robocasa_context EpisodeContext._where
NUM = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
# canonical order of multi-valued fixture states (texts never depend on the order a state dict was built or stored in)
BURNER_ORDER = ("rear_left", "rear_center", "rear_right", "center_left", "center", "center_right", "front_left",
                "front_center", "front_right")

CONDITIONS = {
    "I+St": {"slug": "Ist", "name": "C[0,10,11,12]", "lines": ["status", "layout", "robot"], "layout": "P1",
             "robot": "P0"},
    "I+St-xy": {"slug": "Istxy", "name": "C[0,10,11,12]_F[P2]", "lines": ["status", "layout", "robot"], "layout": "P2",
                "robot": "P2"},
}
W8RC_CONDITIONS = tuple(CONDITIONS)
SLUGS = {c: v["slug"] for c, v in CONDITIONS.items()}
FIELDS = {c: list(v["lines"]) for c, v in CONDITIONS.items()}
# frame record object entry: [row, col, inside, loc, held]
O_ROW, O_COL, O_IN, O_LOC, O_HELD = range(5)


class W8RCTextError(ValueError):
    pass


# --------------------------------------------------------------------------------------------- scene access
def visible_set(scene, frame):
    """Entity names ('obj:<name>' / 'fx:<ref>') whose mask covers >= vis_min_px pixels of some camera in this frame."""
    k = int(scene["vis_min_px"])
    return {e for e, px in zip(scene["entities"], frame["px"]) if max(px) >= k}


def fixture_words(scene):
    return {f["key"]: f["word"] for f in scene["fixtures"]}


def object_names(scene):
    return {o["key"]: o["lang"] for o in scene["objects"]}


def join_and(items):
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def plural(noun: str) -> str:
    return noun + ("es" if re.search(r"(s|sh|ch|x|z)$", noun) else "s")


def plural_pred(pred: str) -> str:
    return "are" + pred[2:] if pred.startswith("is ") else pred


# --------------------------------------------------------------------------------------------- C10 status
def fixture_phrases(scene, frame, vis=None):
    """[(noun, predicate)] for every visible task fixture with a dynamic state, in SceneSpec order; the predicate
    starts with 'is' (singular noun) or 'are' (plural noun)."""
    vis = visible_set(scene, frame) if vis is None else vis
    out = []
    for fx in scene["fixtures"]:
        key = fx["key"]
        if "fx:" + key not in vis:
            continue
        st = frame["fx"].get(key) or {}
        if not st:
            continue
        word, feats = fx["word"], fx["features"]
        if "door" in feats and ("open" in st or "closed" in st):
            noun = word if fx["cls"] == "Drawer" else word + " door"
            out.append((noun, "is open" if st.get("open") else ("is closed" if st.get("closed") else "is partly open")))
        if "burners" in feats:
            burners = sorted(((k[len("burner:"):], bool(v)) for k, v in st.items() if k.startswith("burner:")),
                             key=lambda kv: (BURNER_ORDER.index(kv[0]) if kv[0] in BURNER_ORDER else len(BURNER_ORDER),
                                             kv[0]))
            if burners:
                on = [k.replace("_", " ") for k, v in burners if v]
                if not on:
                    out.append((word + " burners", "are off"))
                elif len(on) == 1:
                    out.append((on[0] + " burner", "is on"))
                else:
                    out.append((join_and(on) + " burners", "are on"))
        if "water" in feats and "water" in st:
            out.append((word + " faucet", "is running" if st["water"] else "is off"))
        if "toaster_lever" in feats:
            levers = sorted((k[len("lever:"):], v) for k, v in st.items() if k.startswith("lever:"))
            word_of = {"down": "is down", "up": "is up"}
            if len(levers) == 1:
                out.append((word + " lever", word_of.get(levers[0][1], "is partly down")))
            elif levers:
                values = [v for _, v in levers]
                if len(set(values)) == 1:
                    out.append((word + " levers", plural_pred(word_of.get(values[0], "is partly down"))))
                else:
                    for k, v in levers:
                        out.append(("%s lever %s" % (word, k.replace("_", " ")), word_of.get(v, "is partly down")))
        if "turned_on" in feats and not ("toaster_oven" in feats and "timer" in st):
            for k, v in sorted(st.items(), key=lambda kv: (kv[0] != "on", kv[0])):
                if k == "on":
                    out.append((word, "is on" if v else "is off"))
                elif k.startswith("on:"):
                    out.append(("%s %s" % (word, k[3:].replace("_", " ")), "is on" if v else "is off"))
        if "toaster_oven" in feats:
            for k, v in sorted(st.items()):
                if k.startswith("rack:"):
                    rack = (fx.get("rack_words") or {}).get(k, "rack")
                    out.append(("%s %s" % (word, rack), {"out": "is out", "in": "is in"}.get(v, "is partly out")))
            if "timer" in st:
                out.append((word, "is on" if st["timer"] else "is off"))
    return out


def status_items(scene, frame, vis=None):
    phrases = fixture_phrases(scene, frame, vis)
    nouns = {}
    for noun, _ in phrases:
        nouns[noun] = nouns.get(noun, 0) + 1
    items, done = [], set()
    for noun, pred in phrases:
        if nouns[noun] == 1:
            items.append("the %s %s" % (noun, pred))
            continue
        if (noun, pred) in done:
            continue
        done.add((noun, pred))
        n = sum(1 for p in phrases if p == (noun, pred))
        if pred.startswith("are "):          # already plural ('stove burners'): one statement
            items.append("the %s %s" % (noun, pred))
        elif n == 1:
            items.append("a %s %s" % (noun, pred))
        else:
            items.append("%s %s %s" % (NUM.get(n, str(n)), plural(noun), plural_pred(pred)))
    return items


def status(scene, frame) -> str:
    return "; ".join(status_items(scene, frame))


# --------------------------------------------------------------------------------------------- C11 layout
def support_phrase(scene, frame, key, vis=None):
    """'in the sink' / 'on the plate' from extract()'s location of a visible object, or None (no support, held, or
    the support itself not visible)."""
    vis = visible_set(scene, frame) if vis is None else vis
    loc = frame["obj"][key][O_LOC]
    if not loc or loc == "gripper":
        return None
    if loc.startswith("obj:"):
        r = loc[4:]
        objs = {o["key"]: o for o in scene["objects"]}
        if r not in objs or "obj:" + r not in vis:
            return None
        prep = "on" if any(w in objs[r]["cat"] for w in ON_OBJECT) else "in"
        return "%s the %s" % (prep, objs[r]["lang"])
    if loc.startswith("fx:"):
        ref = loc[3:]
        words = fixture_words(scene)
        if ref not in words or "fx:" + ref not in vis:
            return None
        word = words[ref]
        prep = "on" if any(w in word for w in ON_FIXTURE) else "in"
        same = sum(1 for f in scene["fixtures"] if f["word"] == word and "fx:" + f["key"] in vis)
        return "%s %s %s" % (prep, "the" if same == 1 else "a", word)
    return None


def where_phrase(frame, key, precision):
    row, col, inside = frame["obj"][key][O_ROW], frame["obj"][key][O_COL], frame["obj"][key][O_IN]
    if not inside:
        return OUTSIDE
    if precision == "P2":
        return "at <%d, %d>" % (row, col)
    return "at the " + CELLS[int(row >= SPLIT[0])][int(col >= SPLIT[1])]


def layout_items(scene, frame, precision, vis=None):
    vis = visible_set(scene, frame) if vis is None else vis
    items = []
    for o in scene["objects"]:
        key = o["key"]
        if "obj:" + key not in vis or frame["obj"][key][O_HELD]:
            continue
        sup = support_phrase(scene, frame, key, vis)
        where = where_phrase(frame, key, precision)
        items.append(("the %s is %s, %s" % (o["lang"], sup, where)) if sup else ("the %s is %s" % (o["lang"], where)))
    return items


def layout(scene, frame, precision) -> str:
    return "; ".join(layout_items(scene, frame, precision))


# --------------------------------------------------------------------------------------------- C12 robot
def _m(v) -> str:
    s = "%.2f" % float(v)
    return "0.00" if s == "-0.00" else s


def finger_width(frame) -> float:
    q1, q2 = frame["fing"]
    return float(q1) - float(q2)


def held_visible(scene, frame, vis=None):
    vis = visible_set(scene, frame) if vis is None else vis
    return [o for o in scene["objects"] if frame["obj"][o["key"]][O_HELD] and "obj:" + o["key"] in vis]


def robot(scene, frame, precision, vis=None) -> str:
    held = held_visible(scene, frame, vis)
    closed = bool(held) or finger_width(frame) < OPEN_WIDTH_M    # a big object keeps the fingers wide apart
    if closed and held:
        s = "the gripper is closed, holding " + join_and("the " + o["lang"] for o in held)
    elif closed:
        s = "the gripper is closed"
    else:
        s = "the gripper is open"
    if precision == "P2":
        x, y, z = frame["eef"]
        s += "; the gripper is at x=%s, y=%s, z=%s m" % (_m(x), _m(y), _m(z))
    return s


# --------------------------------------------------------------------------------------------- prompts
def lines_prompt(instruction, pairs):
    out = [instruction]
    for key, value in pairs:
        if value:
            out.append("%s: %s" % (key, value))
    return "\n".join(out)


def _parts(condition, scene, frame):
    if condition not in CONDITIONS:
        raise W8RCTextError("not a w8 RoboCasa condition: %r" % (condition,))
    spec = CONDITIONS[condition]
    vis = visible_set(scene, frame)
    return (status_items(scene, frame, vis), layout_items(scene, frame, spec["layout"], vis),
            robot(scene, frame, spec["robot"], vis))


def w8rc_prompt(condition, instruction, scene, frame) -> str:
    st, lay, rob = _parts(condition, scene, frame)
    return lines_prompt(instruction.strip(), [("status", "; ".join(st)), ("layout", "; ".join(lay)), ("robot", rob)])


def fit_prompt(condition, instruction, scene, frame, max_tokens, count):
    """Length guard (evaluation only; never fires on the training release, whose longest prompt + 8 tokens is the run's
    max_token_len): while the prompt has more than max_tokens tokens, drop the last layout item, then the last status
    item; the robot line is never dropped. Returns (text, info) with the runner's guard keys (dropped_memory = dropped
    layout items, dropped_progress = dropped status items)."""
    st, lay, rob = _parts(condition, scene, frame)
    instruction = instruction.strip()
    ns, nl = len(st), len(lay)

    def render():
        return lines_prompt(instruction, [("status", "; ".join(st[:ns])), ("layout", "; ".join(lay[:nl])), ("robot", rob)])

    text = render()
    if not max_tokens:
        n = count(text) if count else None
        return text, {"fired": False, "dropped_memory": 0, "dropped_progress": 0, "tokens_before": n, "tokens": n,
                      "dropped_layout": 0, "dropped_status": 0}
    n0 = n = count(text)
    while n > max_tokens and nl > 0:
        nl -= 1
        text = render()
        n = count(text)
    while n > max_tokens and ns > 0:
        ns -= 1
        text = render()
        n = count(text)
    if n > max_tokens:
        raise W8RCTextError("w8 prompt has %d tokens > max_token_len %d with every layout and status item dropped"
                            % (n, max_tokens))
    return text, {"fired": n0 > max_tokens, "dropped_memory": len(lay) - nl, "dropped_progress": len(st) - ns,
                  "tokens_before": n0, "tokens": n, "dropped_layout": len(lay) - nl, "dropped_status": len(st) - ns}


def split_lines(condition, text):
    """(instruction, {key: value}) of a w8 RoboCasa prompt; raises W8RCTextError on lines the condition does not have,
    a repeated or out-of-order key, an empty value (S0 omits empty lines) or a missing robot line. The eval server's
    template check."""
    if condition not in FIELDS:
        raise W8RCTextError("not a w8 RoboCasa condition: %r" % (condition,))
    allowed = FIELDS[condition]
    lines = text.split("\n")
    out, last = {}, -1
    for line in lines[1:]:
        key, sep, value = line.partition(": ")
        if not sep or key not in allowed:
            raise W8RCTextError("%s: unexpected line %r" % (condition, line[:80]))
        i = allowed.index(key)
        if i <= last or key in out:
            raise W8RCTextError("%s: line %r out of order or repeated" % (condition, key))
        if not value.strip():
            raise W8RCTextError("%s: empty %r line" % (condition, key))
        out[key] = value
        last = i
    if "robot" not in out:
        raise W8RCTextError("%s: no robot line" % condition)
    if not lines[0].strip():
        raise W8RCTextError("%s: empty instruction line" % condition)
    return lines[0], out


def module_sha256() -> str:
    with open(__file__, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
