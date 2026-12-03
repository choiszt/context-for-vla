"""RoboMME texts (Context-for-VLA): pure renderers.

Conditions (code id -> page name; each keeps the W1 template of its base, only the named part differs):
  I+PM-unk                '<instruction>\\nprogress: unknown\\nmemory: unknown': the explicit-unknown text. Training: the
                          prompt of a w7u sample whose fields are dropped (the same field-dropout mask as the +drop30 runs, which trained the bare instruction);
                          evaluation: the 'unknown' test text.
  I+M-ord                 I+M; every spatial phrase 'at <row, col>' of a memory fact replaced by the ordinal position of the
                          referenced object among the task's candidates (all objects of its kind), counted from the left
                          of the policy's front image: 'the container now 2nd from the left'. Lossless.
  I+M-met                 I+M; 'at <row, col>' -> 'at x=52, y=-8 cm': the referenced object's position in the robot base
                          frame (x forward, y to the robot's left; z dropped; whole centimetres). Lossless (checked). The
                          unit is written once per phrase so that the longest I+M-met prompt (110 PaliGemma tokens; the
                          coordinate one has 106) keeps the W1 RoboMME max_token_len 120 ('x=52 cm, y=-8 cm': 114).
  I+M-g2                  I+M; 'at <row, col>' -> 'at the top left' / 'top right' / 'bottom left' / 'bottom right': the
                          quadrant of the referenced object in the policy's front image around the workspace centre
                          G2_SPLIT = (row, col) -- one split for every task, so a word means the same image region in
                          every task. Intentionally lossy (the residual ambiguity per episode is recorded in the release manifest).
  G2                      '<instruction>\\nsubgoal: <s>': s = the benchmark's own grounded subgoal template of the current
                          subgoal (env.current_subgoal_segment, the entry whose plain name is the C text
                          info['simple_subgoal_online']) with every '<...>' slot filled by the CURRENT pixel '<row, col>'
                          of its segment object (robomme_context.FrontCamera projection, the M2 convention; the benchmark
                          itself latches a segmentation centroid). A subgoal without slots, or whose template does not
                          match the C text (e.g. 'All tasks completed'), is the C text itself; a slot whose object is
                          missing or off the image (FrontCamera.pixel clamps off-image points to the border, so a border
                          pixel counts as off-image; seen only in BinFill, 581 of 52,560 filled frames, '<0, 0>') falls
                          back to the C text -- the benchmark's own fallback for an object without visible pixels.
Narration is unchanged in every case: only the 'at <row, col>' span of a memory fact (SP-1) or the '<>' slots (PL-1) are
written differently. The candidates, positions and segments come from the simulator through w7_spatial.py (one code path
offline -- the release replay -- and online -- the eval runner); everything here is a pure function of that frame record:

  frame = {'task', 'memory' (the W1 memory text, coordinates), 'refs': [[cand_index, row, col], ...] (one per 'at <row,
           col>' span, in text order), 'cands': [[row, col, x_cm, y_cm, colour], ...] (every candidate, task order;
           a candidate without a finite simulator pose is [None, None, None, None, colour]: absent, never ranked or
           compared -- seen once, InsertPeg train ep034),
           'subgoal' (the C text), 'template' (current subgoal template or None), 'seg_pix': [[row, col] | None, ...]}

The policy's image: RoboMME's front ('base_camera') image, 256 x 256, row 0 = top, col 0 = left, exactly as stored in the
release HDF5 (front_jpeg) and as the runner sends it (no flip in w1_data.W1Inputs / robomme_eval_w1.py); in that image the
robot base is at the top (far side) and the robot's left (+y) is the image right.
Standard library only: imported by the policy runtime (release builder, training checks) and by the RoboMME simulator
runtime (eval runner, replay).
"""
from __future__ import annotations

import hashlib
import json
import math
import re

VERSION = "w7-robomme-text-v2"
NONE = "none"
UNKNOWN = "unknown"
W7 = {
    "I+PM-unk": {"slug": "IPMunk", "base": "I+PM", "fields": ["progress", "memory"], "page": "E4 unknown"},
    "I+M-ord": {"slug": "IMord", "base": "I+M", "fields": ["memory"], "page": "M2:ord", "spatial": "ord"},
    "I+M-met": {"slug": "IMmet", "base": "I+M", "fields": ["memory"], "page": "M2:met", "spatial": "met"},
    "I+M-g2": {"slug": "IMg2", "base": "I+M", "fields": ["memory"], "page": "M2:g2", "spatial": "g2"},
    "G2": {"slug": "G2", "base": "C", "fields": ["subgoal"], "page": "(G2)"},
}
W7_CONDITIONS = tuple(W7)
SPATIAL_CONDITIONS = ("I+M-ord", "I+M-met", "I+M-g2")
FRAME_CONDITIONS = SPATIAL_CONDITIONS + ("G2",)   # need the simulator frame record (w7_spatial)
SLUGS = {c: v["slug"] for c, v in W7.items()}
FIELDS = {c: list(v["fields"]) for c, v in W7.items()}
IMAGE_SIZE = 256
SPAN = re.compile(r"at <(-?\d+), (-?\d+)>")       # the spatial phrase of every W1 memory fact
SLOT = re.compile(r"<[^>]*>")                       # the benchmark's subgoal slots
STRIP_SLOT = re.compile(r" at <[^>]*>|<[^>]*>")
QUADRANTS = (("top left", "top right"), ("bottom left", "bottom right"))
# M2:g2 split (row, col), the same for every task: the workspace centre = the median position of every present candidate at
# every memory-active frame of the training demos (840,132 positions of the 9 tasks with spatial memory facts; frozen
# from the training-demo replay; the release builder re-derives and checks it). Per-task medians
# (rows 90-110, cols 125-145) and the image centre (128, 128) were the alternatives.
# Frozen before the release tables were rendered; changing it changes the texts (bump VERSION).
G2_SPLIT = (98, 129)


class W7TextError(ValueError):
    pass


# ------------------------------------------------------------------------------------------------- phrases
def ordinal(k: int) -> str:
    k = int(k)
    if 10 <= k % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th")
    return "%d%s" % (k, suffix)


def present(cand) -> bool:
    """False for a candidate recorded without a finite simulator pose (w7_spatial: row/col/x/y None): absent."""
    return cand[0] is not None and cand[1] is not None


def rank_from_left(cands, index: int) -> int:
    """1-based position of candidate `index` among the present candidates ordered by image column, then row, then
    index."""
    order = sorted((i for i in range(len(cands)) if present(cands[i])), key=lambda i: (cands[i][1], cands[i][0], i))
    return order.index(int(index)) + 1


def whole_cm(v: float) -> int:
    """Round half away from zero (numbers stay stable across platforms; -0 -> 0)."""
    r = int(math.floor(abs(float(v)) + 0.5))
    return r if v >= 0 else -r


def g2_cell(task: str, row: int, col: int) -> str:
    r0, c0 = G2_SPLIT  # the same split for every task (`task` kept for the callers)
    return QUADRANTS[int(row >= r0)][int(col >= c0)]


def spatial_phrase(mode: str, frame: dict, k: int) -> str:
    idx, row, col = frame["refs"][k]
    cand = frame["cands"][idx]
    if mode == "coord":
        return "at <%d, %d>" % (row, col)
    if mode == "ord":
        return "%s from the left" % ordinal(rank_from_left(frame["cands"], idx))
    if mode == "met":
        return "at x=%d, y=%d cm" % (whole_cm(cand[2]), whole_cm(cand[3]))
    if mode == "g2":
        return "at the " + g2_cell(frame["task"], row, col)
    raise W7TextError("unknown spatial mode %r" % (mode,))


def spatial_memory(mode: str, frame: dict) -> str:
    """The frame's memory with its k-th 'at <row, col>' span written in `mode`; 'none' stays 'none'."""
    memory = frame["memory"]
    spans = list(SPAN.finditer(memory))
    if len(spans) != len(frame["refs"]):
        raise W7TextError("%s: %d spatial spans but %d references: %r" % (frame["task"], len(spans), len(frame["refs"]),
                                                                       memory[:160]))
    out, last = [], 0
    for k, m in enumerate(spans):
        idx, row, col = frame["refs"][k]
        if (int(m.group(1)), int(m.group(2))) != (row, col) or not 0 <= idx < len(frame["cands"]):
            raise W7TextError("%s: span %d %r does not match reference %s" % (frame["task"], k, m.group(0), frame["refs"][k]))
        out += [memory[last:m.start()], spatial_phrase(mode, frame, k)]
        last = m.end()
    out.append(memory[last:])
    text = "".join(out)
    if mode != "coord" and ("<" in text or ">" in text):
        raise W7TextError("coordinate left after the %s rewrite: %r" % (mode, text[:200]))
    return text


PHRASES = {"coord": SPAN, "ord": re.compile(r"\d+(?:st|nd|rd|th) from the left"),
           "met": re.compile(r"at x=-?\d+, y=-?\d+ cm"), "g2": re.compile(r"at the (?:top|bottom) (?:left|right)")}


def narration(mode: str, memory: str):
    """(memory with every spatial phrase of `mode` replaced by a placeholder, number of phrases): equal for the coordinate
    and the rewritten memory of one frame -- the check that only the spatial phrase changed."""
    return PHRASES[mode].sub("\x00", memory), len(PHRASES[mode].findall(memory))


def g2_plain(text: str) -> str:
    """The G2 subgoal with every filled slot removed (' at <r, c>' / '<r, c>'): the C text it was made from."""
    return " ".join(STRIP_SLOT.sub("", text).split())


def on_image(p) -> bool:
    """A slot pixel the policy can see: not None and strictly inside the 256 x 256 image (robomme_context.FrontCamera
    .pixel clamps an off-image point to the border)."""
    return p is not None and 0 < int(p[0]) < IMAGE_SIZE - 1 and 0 < int(p[1]) < IMAGE_SIZE - 1


def g2_subgoal(frame: dict) -> str:
    """PL-1: the grounded subgoal of the frame (see the module docstring)."""
    name = (frame.get("subgoal") or NONE).strip() or NONE
    tmpl = frame.get("template")
    if not tmpl or not SLOT.search(tmpl):
        return name
    if " ".join(STRIP_SLOT.sub("", tmpl).split()).casefold() != " ".join(name.split()).casefold():
        return name
    slots = list(SLOT.finditer(tmpl))
    pix = list(frame.get("seg_pix") or [])
    if len(pix) == 1 and len(slots) > 1:
        pix = pix * len(slots)
    if len(pix) < len(slots) or not all(on_image(p) for p in pix[:len(slots)]):
        return name
    out, last = [], 0
    for k, m in enumerate(slots):
        out += [tmpl[last:m.start()], "<%d, %d>" % (int(pix[k][0]), int(pix[k][1]))]
        last = m.end()
    out.append(tmpl[last:])
    return "".join(out)


def unk_prompt(instruction: str) -> str:
    return "%s\nprogress: %s\nmemory: %s" % (instruction, UNKNOWN, UNKNOWN)


def w7_prompt(condition: str, instruction: str, frame: dict = None, progress: str = None, memory: str = None) -> str:
    """The w7 condition's prompt (frame: the w7_spatial record of the frame; I+PM-unk needs only the instruction)."""
    if condition == "I+PM-unk":
        return unk_prompt(instruction)
    if condition in SPATIAL_CONDITIONS:
        return "%s\nmemory: %s" % (instruction, spatial_memory(W7[condition]["spatial"], frame))
    if condition == "G2":
        return "%s\nsubgoal: %s" % (instruction, g2_subgoal(frame))
    raise W7TextError("not a w7 condition: %r" % (condition,))


def fields_of(condition: str, text: str) -> dict:
    lines = text.split("\n")
    want = W7[condition]["fields"]
    if len(lines) != 1 + len(want):
        raise W7TextError("%s prompt has %d lines: %r" % (condition, len(lines), text[:200]))
    out = {"instruction": lines[0]}
    for field, line in zip(want, lines[1:]):
        if not line.startswith(field + ": "):
            raise W7TextError("%s line %r does not start with %r" % (condition, line[:60], field + ": "))
        out[field] = line[len(field) + 2:]
    return out


def split_pm(text: str):
    lines = text.split("\n")
    if len(lines) != 3 or not lines[1].startswith("progress: ") or not lines[2].startswith("memory: "):
        raise W7TextError("not an I+PM prompt: %r" % (text[:200],))
    return lines[0], lines[1][len("progress: "):], lines[2][len("memory: "):]


# ------------------------------------------------------------------------------------------------- analysis
def consistent_count(mode: str, frame: dict, k: int, use_colour: bool) -> int:
    """m = how many candidates the k-th spatial phrase (plus the colour the text states) fits; 1 = lossless. Ordinal
    ranks are unique by construction, so 'ord' counts only candidates at the identical pixel (perceptually tied)."""
    idx = frame["refs"][k][0]
    me = frame["cands"][idx]

    def same(c):
        if not present(c):
            return False
        if use_colour and c[4] != me[4]:
            return False
        if mode in ("coord", "ord"):
            return (c[0], c[1]) == (me[0], me[1])
        if mode == "met":
            return (whole_cm(c[2]), whole_cm(c[3])) == (whole_cm(me[2]), whole_cm(me[3]))
        if mode == "g2":
            return g2_cell(frame["task"], c[0], c[1]) == g2_cell(frame["task"], me[0], me[1])
        raise W7TextError("unknown spatial mode %r" % (mode,))
    return sum(1 for c in frame["cands"] if same(c))


def frame_digest(frame: dict) -> str:
    return hashlib.sha256(json.dumps(frame, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def module_sha256() -> str:
    with open(__file__, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
