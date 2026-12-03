#!/usr/bin/env python3
"""Deterministic RGB -> colour word for the RoboMME part of the per-asset appearance table.

Caption pipeline, 2026-10-11.  Pure python (stdlib only), no VLM/LLM call.  The geometry table that uses it is
runs/caption-gen-20261011/tables/assets/robomme_geometry.{json,md}.

Vocabulary
----------
The closed vocabulary is shared with LIBERO/RoboCasa (scripts/caption_assets/label_spec.py COLORS):

    black white gray silver red orange yellow gold green blue purple pink brown beige clear

rgb_to_color_name() returns exactly one of these words, but never "silver", "gold" or "clear": silver and gold are
grey/yellow *with a metallic sheen* and clear means transparent; a plain RGB triple carries no sheen or transmission
information (and every RoboMME object is a plain non-metallic, opaque primitive), so those three words can only come
from a material label, never from this function.  Metallic grey therefore maps to gray, gold-coloured RGB to yellow
(or orange/brown), and the alpha channel is ignored.

Input
-----
* a sequence of 3 or 4 numbers (alpha ignored), or a hex string "#RRGGBB" / "RRGGBB" (always 0-255);
* scale="auto" (default): if any channel is > 1 the triple is read as 0-255, otherwise as 0-1.  RoboMME writes its
  cube colours as integer tuples such as (1, 0, 0, 1) that mean 0-1, so integer type alone is not used.  A genuine
  0-255 colour whose channels are all <= 1 (i.e. black) would be misread; pass scale="255" (or "01") to force.
* linear=False (default): the triple is a *display* colour (sRGB-like, what the image shows).  linear=True: the
  triple is a renderer base colour in linear space and is first converted with c ** (1/2.2).

Colour space of RoboMME code literals (why linear=True matters)
--------------------------------------------------------------
SAPIEN 3.0.2 treats RenderMaterial.base_color as linear: the "minimal" camera shader used by ManiSkill sensors
(sapien/vulkan_shader/minimal/gbuffer.frag) ends with ``outColorRaw = pow(color, 1/2.2)``, and ManiSkill's
``sapien_utils.hex2rgba(h, correction=True)`` pre-applies ``** 2.2`` so that hex colours show up as written.  Hence:
  * tuple/list colours in the RoboMME code (cubes (1,0,0), purple target (160,32,240)/255, board (0.8,0.6,0.4), button
    cap 0.5 grey, random peg/stick/cube colours) are linear -> name them with linear=True
    (base_color_to_color_name);
  * hex colours passed through hex2rgba (box #FFD289, MoveCube peg #EC7357) display as the hex value -> name the hex
    string with linear=False.
Checked against rendered front-camera frames of the h10 RoboMME validation replay: InsertPeg seed 13800, head colour
replayed from the seed = linear (0.312, 0.462, 0.273) -> predicted display (150, 179, 141); brightest rendered peg
pixels (146, 173, 142).  Lighting only rescales the display colour (top faces ~0.9-0.98x, camera-facing sides
~0.55-0.6x under the default ManiSkill lighting), which leaves hue and HSV saturation unchanged (value and chroma
scale); the function is meant for material colours, not for raw pixels (a white object's shaded side is a gray pixel).

Rules (applied in order on display-space HSV; H in degrees [0, 360), S = HSV saturation, V = HSV value,
L = HSL lightness = V * (1 - S/2))
-----------------------------------------------------------------------------------------------------------------
  step  condition                                                     word
  1     V < 0.20                                                      black
  2     C < 0.10  (achromatic)  and V >= 0.90                         white
        C < 0.10                and V <  0.90                         gray
        (C = chroma = max - min = S * V; a chroma floor rather than an HSV-S floor, so that pale tints such as the
         lavender peg end (215,192,221) keep their hue while dark low-chroma colours become gray)
  3     earth hues 15 <= H < 70 ("orange-yellow"):
        3a  V < 0.60                                                  brown   (dark orange/yellow, incl. olive)
        3b  20 <= H < 55 and V >= 0.85 and S < 0.55                   beige   (light, desaturated)
        3c  H < 55 and V < 0.85 and S < 0.75                          brown   (medium tan / camel / peru)
        3d  otherwise: H < 43 -> orange, else                         yellow
  4     red hues H >= 345 or H < 15:
        4a  S < 0.45 and V < 0.80                                     brown   (muted dark red, rosy brown)
        4b  L >= 0.70                                                 pink    (light red: light coral, salmon)
        4c  otherwise                                                 red
  5     310 <= H < 345 (magenta-pink): V < 0.55 -> purple, else       pink
  6     260 <= H < 310                                                purple
  7     175 <= H < 260                                                blue    (cyan H=180 falls here)
  8      70 <= H < 175                                                green

  hue bin edges (deg): red|orange 15, orange|yellow 43, yellow|green 70, green|blue 175, blue|purple 260,
                       purple|pink 310, pink|red 345

Ambiguity
---------
color_name_candidates() re-evaluates the rules on a 3x3x3 grid of perturbed display colours (H +-8 deg, S +-0.05,
V +-0.05, clipped to [0, 1]) and returns the primary word first, then every other word reached.  More than one word
means the colour sits within that margin of a rule edge (hue bin edge, achromatic floor, black/white, brown/beige/pink
lines): the primary word is still the deterministic answer, but another observer could reasonably use a neighbour
word.  name_colour_set() applies this to colours that must be told apart (InsertPeg peg head vs tail, RouteStick
sticks): a colour is "usable" for telling it apart when its candidate set shares no word with any other colour's
candidate set, and "confident" when it is also unambiguous.  insertpeg_end_colours() wraps this for the peg pair.

Proposed caption rule for random colours (InsertPeg pegs, RouteStick sticks, StopCube cube): read the base colour
from the live env (or replay the seed's torch draws), name it with linear=True; refer to an end/stick by its colour
word only if "usable", otherwise fall back to the geometric reference the generator already uses (near/far end,
left/right, index).  A description that does not need to tell objects apart may use the primary word when not
ambiguous; when ambiguous, omit the colour (or keep it only in a low-confidence field).  Rates under uniform draws
are printed by the self-test (Monte Carlo section).

Run ``python3 robomme_color.py`` for the self-test (RoboMME literals + generic colours + a Monte Carlo summary of the
random-colour tasks); exit status 0 means every assertion passed.
"""
from __future__ import annotations

import colorsys
import math
import random
import re
import sys
from typing import Dict, List, Sequence, Tuple, Union

VOCABULARY = ("black", "white", "gray", "silver", "red", "orange", "yellow", "gold", "green", "blue", "purple",
              "pink", "brown", "beige", "clear")
NEVER_FROM_RGB = ("silver", "gold", "clear")

# --- thresholds (see module docstring) --------------------------------------------------------------------------
BLACK_V_MAX = 0.20
ACHROMATIC_C_MAX = 0.10      # chroma = max - min = S * V (display, 0-1)
WHITE_V_MIN = 0.90
HUE_RED_ORANGE = 15.0
HUE_ORANGE_YELLOW = 43.0
HUE_YELLOW_GREEN = 70.0
HUE_GREEN_BLUE = 175.0
HUE_BLUE_PURPLE = 260.0
HUE_PURPLE_PINK = 310.0
HUE_PINK_RED = 345.0
EARTH_DARK_V_MAX = 0.60
BEIGE_HUE_MIN = 20.0
BEIGE_HUE_MAX = 55.0          # also the upper hue of rule 3c
BEIGE_V_MIN = 0.85
BEIGE_S_MAX = 0.55
TAN_V_MAX = 0.85
TAN_S_MAX = 0.75
RED_MUTED_S_MAX = 0.45
RED_MUTED_V_MAX = 0.80
PINK_L_MIN = 0.70
MAGENTA_DARK_V_MAX = 0.55
DISPLAY_GAMMA = 2.2           # SAPIEN/ManiSkill convention (pure power law, not the piecewise sRGB curve)
AMBIG_DH = 8.0
AMBIG_DS = 0.05
AMBIG_DV = 0.05

THRESHOLDS = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, float)}

RGBLike = Union[str, Sequence[float]]


def parse_rgb(rgb: RGBLike, scale: str = "auto") -> Tuple[float, float, float]:
    """Return (r, g, b) floats in [0, 1].  Accepts 3/4-sequences (alpha ignored) or '#RRGGBB'."""
    if isinstance(rgb, str):
        s = rgb.strip().lstrip("#")
        if not re.fullmatch(r"[0-9a-fA-F]{6}([0-9a-fA-F]{2})?", s):
            raise ValueError("bad hex colour %r" % rgb)
        return tuple(int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]
    vals = [float(x) for x in rgb]
    if len(vals) not in (3, 4):
        raise ValueError("expected 3 or 4 channels, got %d" % len(vals))
    vals = vals[:3]
    if any(math.isnan(x) or x < 0.0 for x in vals):
        raise ValueError("negative or NaN channel in %r" % (rgb,))
    if scale == "auto":
        scale = "255" if max(vals) > 1.0 + 1e-6 else "01"
    if scale == "255":
        if max(vals) > 255.0 + 1e-6:
            raise ValueError("channel > 255 in %r" % (rgb,))
        vals = [x / 255.0 for x in vals]
    elif scale == "01":
        if max(vals) > 1.0 + 1e-6:
            raise ValueError("channel > 1 in %r with scale='01'" % (rgb,))
    else:
        raise ValueError("scale must be 'auto', '01' or '255'")
    return tuple(min(1.0, x) for x in vals)  # type: ignore[return-value]


def linear_to_display(rgb: Sequence[float], gamma: float = DISPLAY_GAMMA) -> Tuple[float, float, float]:
    return tuple(max(0.0, min(1.0, c)) ** (1.0 / gamma) for c in rgb)  # type: ignore[return-value]


def to_display(rgb: RGBLike, linear: bool = False, scale: str = "auto") -> Tuple[float, float, float]:
    c = parse_rgb(rgb, scale)
    return linear_to_display(c) if linear else c


def hsv_deg(rgb01: Sequence[float]) -> Tuple[float, float, float]:
    h, s, v = colorsys.rgb_to_hsv(*rgb01)
    return (h * 360.0) % 360.0, s, v


def classify_hsv(h: float, s: float, v: float) -> str:
    """Core rule set on display-space HSV (H degrees, S and V in [0, 1])."""
    h = h % 360.0
    if v < BLACK_V_MAX:
        return "black"
    if s * v < ACHROMATIC_C_MAX:
        return "white" if v >= WHITE_V_MIN else "gray"
    if HUE_RED_ORANGE <= h < HUE_YELLOW_GREEN:                       # orange-yellow ("earth") hues
        if v < EARTH_DARK_V_MAX:
            return "brown"
        if BEIGE_HUE_MIN <= h < BEIGE_HUE_MAX and v >= BEIGE_V_MIN and s < BEIGE_S_MAX:
            return "beige"
        if h < BEIGE_HUE_MAX and v < TAN_V_MAX and s < TAN_S_MAX:
            return "brown"
        return "orange" if h < HUE_ORANGE_YELLOW else "yellow"
    if h >= HUE_PINK_RED or h < HUE_RED_ORANGE:                      # red hues
        if s < RED_MUTED_S_MAX and v < RED_MUTED_V_MAX:
            return "brown"
        if v * (1.0 - s / 2.0) >= PINK_L_MIN:
            return "pink"
        return "red"
    if h >= HUE_PURPLE_PINK:                                         # 310..345 magenta-pink
        return "purple" if v < MAGENTA_DARK_V_MAX else "pink"
    if h >= HUE_BLUE_PURPLE:
        return "purple"
    if h >= HUE_GREEN_BLUE:
        return "blue"
    return "green"                                                   # 70..175


def rgb_to_color_name(rgb: RGBLike, *, linear: bool = False, scale: str = "auto") -> str:
    """One word of VOCABULARY (never silver/gold/clear).  linear=True for renderer base colours."""
    return classify_hsv(*hsv_deg(to_display(rgb, linear, scale)))


def base_color_to_color_name(base_color: RGBLike, scale: str = "auto") -> str:
    """Name a SAPIEN RenderMaterial base_color / RoboMME code tuple (linear space)."""
    return rgb_to_color_name(base_color, linear=True, scale=scale)


def color_name_candidates(rgb: RGBLike, *, linear: bool = False, scale: str = "auto", dh: float = AMBIG_DH,
                          ds: float = AMBIG_DS, dv: float = AMBIG_DV) -> List[str]:
    """Primary word first, then all other words reached within +-dh deg, +-ds S, +-dv V (display space)."""
    h, s, v = hsv_deg(to_display(rgb, linear, scale))
    primary = classify_hsv(h, s, v)
    seen = {primary}
    for a in (-dh, 0.0, dh):
        for b in (-ds, 0.0, ds):
            for c in (-dv, 0.0, dv):
                seen.add(classify_hsv((h + a) % 360.0, min(1.0, max(0.0, s + b)), min(1.0, max(0.0, v + c))))
    return [primary] + sorted(seen - {primary})


def describe(rgb: RGBLike, *, linear: bool = False, scale: str = "auto") -> Dict[str, object]:
    d = to_display(rgb, linear, scale)
    h, s, v = hsv_deg(d)
    cands = color_name_candidates(rgb, linear=linear, scale=scale)
    return {"display_rgb255": [int(round(255 * x)) for x in d],
            "display_hex": "#%02X%02X%02X" % tuple(int(round(255 * x)) for x in d),
            "hsv": [round(h, 1), round(s, 3), round(v, 3)], "hsl_l": round(v * (1 - s / 2), 3),
            "name": cands[0], "candidates": cands, "ambiguous": len(cands) > 1}


def name_colour_set(colours: Sequence[RGBLike], *, linear: bool = True, scale: str = "auto") -> List[Dict[str, object]]:
    """Name colours that must be told apart (peg head vs tail, RouteStick sticks).

    Per colour: name, candidates, ambiguous (see describe), plus
      duplicate - its primary word equals another colour's primary word;
      overlap   - its candidate set shares a word with another colour's candidate set;
      usable    - not overlap: even at the rule margins no other colour in the set can get the same word, so the
                  word can be used to tell this colour apart (it may still be 'ambiguous' in the absolute sense);
      confident - usable and not ambiguous (the word itself is also stable).
    """
    out = [describe(c, linear=linear, scale=scale) for c in colours]
    for i, d in enumerate(out):
        others = [o for j, o in enumerate(out) if j != i]
        d["duplicate"] = any(d["name"] == o["name"] for o in others)
        d["overlap"] = any(set(d["candidates"]) & set(o["candidates"]) for o in others)  # type: ignore[arg-type]
        d["usable"] = not d["overlap"]
        d["confident"] = d["usable"] and not d["ambiguous"]
    return out


def insertpeg_end_colours(head_linear: Sequence[float]) -> Dict[str, object]:
    """InsertPeg: head = torch.rand(3) (linear base colour), tail = 1 - head; all three pegs share the pair.

    ends_by_colour: the two ends may be referred to by colour word (candidate sets disjoint).
    """
    head = parse_rgb(head_linear, "01")
    tail = tuple(1.0 - c for c in head)
    h, t = name_colour_set([head, tail], linear=True, scale="01")
    return {"head": h, "tail": t, "ends_by_colour": bool(h["usable"] and t["usable"]),
            "ends_by_colour_confident": bool(h["confident"] and t["confident"])}


# ------------------------------------------------------------------------------------------------- self-test
# (label, value, linear?, expected word, source)
ROBOMME_LITERALS = [
    ("cube red", (1, 0, 0, 1), True, "red", "BinFill.py:305 etc. (spawn_random_cube/spawn_fixed_cube colour)"),
    ("cube green", (0, 1, 0, 1), True, "green", "BinFill.py:307 etc."),
    ("cube blue", (0, 0, 1, 1), True, "blue", "BinFill.py:306 etc."),
    ("target purple rings (TARGET_PURPLE)", (160 / 255, 32 / 255, 240 / 255, 1), True, "purple",
     "object_generation.py:1215"),
    ("target gray rings (TARGET_GRAY)", (128 / 255, 128 / 255, 128 / 255, 1), True, "gray",
     "object_generation.py:1275; statechange.py:28"),
    ("target white rings / highlight disk", (1, 1, 1, 1), True, "white", "object_generation.py:1225; statechange.py:242"),
    ("container + button base (default RenderMaterial)", (1.0, 1.0, 1.0, 1.0), True, "white",
     "sapien/pysapien/render.pyi:333 default base_color; object_generation.py:769,912"),
    ("button cap", (0.5, 0.5, 0.5, 1.0), True, "gray", "object_generation.py:792"),
    ("board with hole frame ('Light brown' in code)", (0.8, 0.6, 0.4, 1.0), True, "beige", "object_generation.py:1118"),
    ("board hole insert", (0.0, 0.0, 0.0, 1.0), True, "black", "object_generation.py:1183"),
    ("highlight overlay rings / InsertPeg success rod", (1.0, 0.0, 0.0, 1.0), True, "red",
     "PatternLock.py:505; RouteStick.py:654; SwingXtimes.py:580; InsertPeg.py:507"),
    ("box with hole + success rod idle colour", "#FFD289", False, "beige", "object_generation.py:140; InsertPeg.py:504"),
    ("MoveCube peg (both ends)", "#EC7357", False, "red", "MoveCube.py:184-185; object_generation.py:45"),
    ("build_peg default tail (unused by tasks)", "#F5F5F5", False, "white", "object_generation.py:46"),
    ("TARGET_GREEN (builder never called)", (34 / 255, 139 / 255, 34 / 255, 1), True, "green",
     "object_generation.py:1335"),
    ("TARGET_RED (builder never called)", (200 / 255, 33 / 255, 33 / 255, 1), True, "red", "object_generation.py:1395"),
    ("ManiSkill actors.build_red_white_target (not used)", (194 / 255, 19 / 255, 22 / 255, 1), True, "red",
     "mani_skill/utils/building/actors/common.py:179"),
]

# generic display colours (0-255 sRGB), expected word under the rules above
GENERIC = [
    ("white", (255, 255, 255), "white"), ("black", (0, 0, 0), "black"), ("mid gray", (128, 128, 128), "gray"),
    ("very dark gray", (64, 64, 64), "gray"), ("near black", (30, 30, 30), "black"),
    ("css silver (no sheen)", (192, 192, 192), "gray"), ("css gold (no sheen)", (255, 215, 0), "yellow"),
    ("css orange", (255, 165, 0), "orange"), ("yellow", (255, 255, 0), "yellow"), ("css green", (0, 128, 0), "green"),
    ("navy", (0, 0, 128), "blue"), ("light blue", (173, 216, 230), "blue"), ("css purple", (128, 0, 128), "purple"),
    ("indigo", (75, 0, 130), "purple"), ("violet", (238, 130, 238), "purple"), ("css pink", (255, 192, 203), "pink"),
    ("hot pink", (255, 105, 180), "pink"), ("deep pink", (255, 20, 147), "pink"), ("maroon", (128, 0, 0), "red"),
    ("crimson", (220, 20, 60), "red"), ("saddle brown", (139, 69, 19), "brown"), ("sienna", (160, 82, 45), "brown"),
    ("peru", (205, 133, 63), "brown"), ("tan", (210, 180, 140), "brown"), ("xkcd beige", (230, 218, 166), "beige"),
    ("wheat", (245, 222, 179), "beige"), ("coral", (255, 127, 80), "orange"), ("yellow-green", (154, 205, 50), "green"),
    ("forest green", (34, 139, 34), "green"), ("royal blue", (65, 105, 225), "blue"),
    # documented edge cases (deterministic; flagged ambiguous by color_name_candidates)
    ("cyan", (0, 255, 255), "blue"), ("teal", (0, 128, 128), "blue"), ("turquoise", (64, 224, 208), "green"),
    ("salmon", (250, 128, 114), "pink"), ("olive", (128, 128, 0), "brown"), ("css beige (too pale)", (245, 245, 220), "white"),
]

PARSE_CASES = [((1, 0, 0), "red"), ((255, 0, 0), "red"), ((1.0, 0.0, 0.0, 1.0), "red"), ("#00FF00", "green"),
               ("0000ff", "blue"), ((0, 0, 255, 255), "blue"), ([0.5, 0.5, 0.5], "gray")]


def _fmt(d: Dict[str, object]) -> str:
    return "%-15s %-22s" % (str(d["display_rgb255"]), str(d["hsv"]))


def _monte_carlo(n: int, seed: int = 20261011) -> Dict[str, Dict[str, object]]:
    rng = random.Random(seed)
    res: Dict[str, Dict[str, object]] = {}
    # InsertPeg: one head colour per episode (torch.rand(3), linear), tail = 1 - head
    names: Dict[str, int] = {}
    same_pairs: Dict[str, int] = {}
    amb_h = amb_t = same = usable = confident = 0
    for _ in range(n):
        p = insertpeg_end_colours([rng.random() for _ in range(3)])
        hn, tn = p["head"]["name"], p["tail"]["name"]
        names[hn] = names.get(hn, 0) + 1  # type: ignore[index]
        amb_h += bool(p["head"]["ambiguous"])
        amb_t += bool(p["tail"]["ambiguous"])
        if hn == tn:
            same += 1
            same_pairs[hn] = same_pairs.get(hn, 0) + 1  # type: ignore[index]
        usable += bool(p["ends_by_colour"])
        confident += bool(p["ends_by_colour_confident"])
    res["insertpeg"] = {"n": n, "head_word_share": {k: round(v / n, 3) for k, v in sorted(names.items(), key=lambda kv: -kv[1])},
                        "head_ambiguous": round(amb_h / n, 3), "tail_ambiguous": round(amb_t / n, 3),
                        "same_word": round(same / n, 4), "same_word_by_word": dict(sorted(same_pairs.items(), key=lambda kv: -kv[1])),
                        "ends_by_colour (disjoint candidates)": round(usable / n, 3),
                        "ends_by_colour_confident (also unambiguous)": round(confident / n, 3)}
    # RouteStick: 4 independent sticks per episode
    all_distinct = all_usable = 0
    n_usable = n_conf = 0
    for _ in range(n):
        s = name_colour_set([[rng.random() for _ in range(3)] for _ in range(4)], linear=True, scale="01")
        all_distinct += len(set(d["name"] for d in s)) == 4
        all_usable += all(bool(d["usable"]) for d in s)
        n_usable += sum(bool(d["usable"]) for d in s)
        n_conf += sum(bool(d["confident"]) for d in s)
    res["routestick"] = {"n": n, "four_distinct_primary_words": round(all_distinct / n, 3),
                         "all_four_usable": round(all_usable / n, 3), "mean_usable_sticks_of_4": round(n_usable / n, 2),
                         "mean_confident_sticks_of_4": round(n_conf / n, 2)}
    # StopCube: one cube colour
    amb = 0
    for _ in range(n):
        amb += bool(describe([rng.random() for _ in range(3)], linear=True, scale="01")["ambiguous"])
    res["stopcube"] = {"n": n, "ambiguous": round(amb / n, 3)}
    return res


def _self_test(mc_samples: int = 20000) -> int:
    fails: List[str] = []
    print("RoboMME literal colours (linear=True means SAPIEN base_color; hex strings are display colours)")
    print("%-50s %-6s %-15s %-22s %-7s %-22s %s" % ("label", "space", "display RGB", "HSV", "word", "candidates", "ok"))
    for label, val, lin, exp, src in ROBOMME_LITERALS:
        d = describe(val, linear=lin)
        ok = d["name"] == exp
        if not ok:
            fails.append("literal %s: got %s expected %s" % (label, d["name"], exp))
        print("%-50s %-6s %s %-7s %-22s %s" % (label[:50], "linear" if lin else "hex", _fmt(d), d["name"],
                                              "/".join(d["candidates"]), "OK" if ok else "FAIL (want %s)" % exp))
    print()
    print("Generic display colours (0-255 sRGB)")
    for label, val, exp in GENERIC:
        d = describe(val)
        ok = d["name"] == exp
        if not ok:
            fails.append("generic %s: got %s expected %s" % (label, d["name"], exp))
        print("%-50s %-6s %s %-7s %-22s %s" % (label, "srgb", _fmt(d), d["name"], "/".join(d["candidates"]),
                                              "OK" if ok else "FAIL (want %s)" % exp))
    print()
    for val, exp in PARSE_CASES:
        got = rgb_to_color_name(val)
        if got != exp:
            fails.append("parse %r: got %s expected %s" % (val, got, exp))
    print("input parsing: %d cases %s" % (len(PARSE_CASES), "OK" if not any(f.startswith("parse") for f in fails) else "FAIL"))
    # exhaustive grid: closed vocabulary, never silver/gold/clear, both colour spaces
    grid = [i / 16.0 for i in range(17)]
    seen = set()
    for r in grid:
        for g in grid:
            for b in grid:
                for lin in (False, True):
                    w = rgb_to_color_name((r, g, b), linear=lin, scale="01")
                    seen.add(w)
                    if w not in VOCABULARY or w in NEVER_FROM_RGB:
                        fails.append("grid (%s,%s,%s) -> %s" % (r, g, b, w))
    print("grid 17^3 x 2 spaces: words used = %s; silver/gold/clear never returned: %s"
          % (sorted(seen), "OK" if not seen & set(NEVER_FROM_RGB) else "FAIL"))
    for bad, sc in (((1.2, 0, 0), "01"), ((300, 0, 0), "auto"), ((-1, 0, 0), "auto"), ("#12345", "auto"),
                    ((1, 2), "auto")):
        try:
            parse_rgb(bad, sc)
            fails.append("parse_rgb accepted %r (scale %s)" % (bad, sc))
        except ValueError:
            pass
    print("input validation: rejects out-of-range / malformed inputs %s"
          % ("OK" if not any(f.startswith("parse_rgb") for f in fails) else "FAIL"))
    if mc_samples:
        print()
        print("Monte Carlo (uniform linear colours as torch.rand(3); seed 20261011):")
        for k, v in _monte_carlo(mc_samples).items():
            print("  %-10s %s" % (k, v))
    print()
    if fails:
        print("SELF-TEST FAILED (%d):" % len(fails))
        for f in fails:
            print("  " + f)
        return 1
    print("SELF-TEST PASSED (%d literals, %d generic, %d parse cases, %d grid points)"
          % (len(ROBOMME_LITERALS), len(GENERIC), len(PARSE_CASES), 2 * 17 ** 3))
    return 0


if __name__ == "__main__":
    n = 20000
    if len(sys.argv) > 1:
        n = int(sys.argv[1])
    sys.exit(_self_test(n))
