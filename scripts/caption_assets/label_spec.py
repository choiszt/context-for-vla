"""Closed vocabularies, JSON schema, prompt templates, validator and simulator checks for the per-asset appearance
labels (caption pipeline, 2026-10-11; the labelling LLM-only design of 13:xx BJT).

Shared by the labeling driver (label_assets.py, runs on the Mac), the pass-2 selection and the merge step.
Everything sent to the provider is built here: rendered images plus neutral text (a category noun and the size);
no project, path or host names.  Pass 1 uses prompt variant A with the canonical image order; pass 2 (an independent
re-label of a 20 % sample plus flagged assets) uses the paraphrased variant B with a shuffled image order.
"""
import hashlib
import json
import random
import re

SPEC_VERSION = "asset-labels-v2-20261011"

COLORS = ["black", "white", "gray", "silver", "red", "orange", "yellow", "gold", "green", "blue", "purple", "pink",
          "brown", "beige", "clear"]
MATERIALS = ["metal", "plastic", "glass", "ceramic", "wood", "paper_cardboard", "fabric", "rubber", "stone", "food",
             "wax", "unclear"]
SHAPES = ["spherical", "round", "oval", "cylindrical", "conical", "tapered", "boxy", "rectangular", "flat", "thin",
          "elongated", "curved", "bowl_shaped", "irregular"]
PARTS = ["handle", "spout", "lid", "cap", "neck", "label", "stem", "leaf", "door", "knob", "button", "display",
         "drawer", "rim", "base", "legs", "blade", "tines", "bristles", "faucet", "basin", "shelf", "window", "grip",
         "cord", "rack", "burner", "nozzle", "wheel", "straw", "lever", "tray"]
LEGIBILITY = ["clear", "ambiguous", "unrecognizable"]
MATCH = ["yes", "no", "unsure"]
CONFIDENCE = ["high", "medium", "low"]
MAX_PHRASE_WORDS = 6
SIZE_WORDS = {"small": "-", "tiny": "-", "mini": "-", "little": "-", "miniature": "-", "large": "+", "big": "+",
              "huge": "+", "giant": "+", "tall": "+", "short": "-", "long": "+", "wide": "+", "narrow": "-",
              "oversized": "+", "jumbo": "+", "petite": "-"}

# LIBERO class names carry colour/brand words; the labeler gets a neutral noun instead (the colour words in the five
# coloured names are then a check of the labels)
LIBERO_NOUN = {
    "akita_black_bowl": "bowl", "alphabet_soup": "soup can", "basket": "basket", "bbq_sauce": "sauce bottle",
    "black_book": "book", "butter": "butter package", "chefmate_8_frypan": "frying pan",
    "chocolate_pudding": "pudding box", "cookies": "cookie box", "cream_cheese": "cream cheese package",
    "glazed_rim_porcelain_ramekin": "ramekin", "ketchup": "ketchup bottle", "milk": "milk carton", "moka_pot": "moka pot",
    "orange_juice": "juice carton", "plate": "plate", "porcelain_mug": "mug", "red_coffee_mug": "mug",
    "salad_dressing": "salad dressing bottle", "tomato_sauce": "tomato sauce can", "white_yellow_mug": "mug",
    "wine_bottle": "wine bottle", "desk_caddy": "desk caddy", "flat_stove": "stove", "microwave": "microwave",
    "white_cabinet": "cabinet", "wooden_cabinet": "cabinet", "wine_rack": "wine rack",
    "table": "table", "kitchen_table": "table", "living_room_table": "table", "study_table": "table", "floor": "floor"}
LIBERO_NAME_COLOR = {"akita_black_bowl": ["black"], "black_book": ["black"], "white_yellow_mug": ["white", "yellow"],
                     "red_coffee_mug": ["red"], "white_cabinet": ["white"]}
FIXTURE_NOUN = {
    "fridge_french_door": "French-door refrigerator", "fridge_side_by_side": "side-by-side refrigerator",
    "fridge_bottom_freezer": "bottom-freezer refrigerator", "stove": "stove", "stove_wide": "wide stove",
    "stovetop": "cooktop", "toaster_oven": "toaster oven", "coffee_machine": "coffee machine",
    "stand_mixer": "stand mixer", "electric_kettle": "electric kettle", "dish_rack": "dish rack",
    "paper_towel": "paper towel holder", "utensil_rack": "utensil rack", "knife_block": "knife block",
    "utensil_set": "utensil holder with utensils", "fruit_bowl": "fruit bowl", "tiered_basket": "tiered basket",
    "soap_dispenser": "soap dispenser", "oil_bottle": "oil bottle", "vinegar_bottle": "vinegar bottle",
    "salt_shaker": "salt shaker", "pepper_shaker": "pepper shaker", "flower_vase": "flower vase", "jar": "jar",
    "jar_lid": "jar lid", "digital_scale": "digital kitchen scale", "glass_cup": "glass cup", "window": "window",
    "hood": "range hood", "blender": "blender", "blender_lid": "blender lid", "sink": "sink", "plant": "potted plant",
    "cinnamon": "cinnamon spice jar", "turmeric": "turmeric spice jar", "paprika": "paprika spice jar",
    "microwave": "microwave", "oven": "oven", "dishwasher": "dishwasher", "toaster": "toaster", "stool": "stool"}
OBJECT_NOUN = {"kettle_non_electric": "stovetop kettle"}

# category keyword -> shape words of which at least one is expected (program check, flags only)
CATEGORY_SHAPES = [
    (("plate", "tray", "cutting_board", "placemat", "pizza", "tortilla", "pancake", "waffle"),
     {"flat", "round", "rectangular", "oval"}),
    (("bowl", "colander", "strainer"), {"bowl_shaped", "round"}),
    (("bottle", "can", "jar", "cup", "mug", "glass", "kettle", "pitcher", "jug", "shaker", "beer", "wine", "liquor",
      "soda", "water", "canned", "pot"), {"cylindrical", "tapered", "round", "conical", "bowl_shaped"}),
    (("apple", "orange", "lemon", "lime", "tomato", "onion", "peach", "plum", "kiwi", "avocado", "mango", "egg",
      "potato", "garlic", "ball", "grape", "pear", "melon", "fig"), {"spherical", "round", "oval", "irregular"}),
    (("knife", "fork", "spoon", "spatula", "ladle", "whisk", "chopstick", "scissors", "tongs", "peeler", "skewer",
      "straw"), {"thin", "elongated", "flat", "curved"}),
    (("banana", "carrot", "cucumber", "corn", "baguette", "hotdog", "sausage", "zucchini", "eggplant", "leek"),
     {"elongated", "curved", "cylindrical", "oval"}),
    (("box", "carton", "cereal"), {"boxy", "rectangular"}),
]


def _arr(enum, lo, hi):
    s = {"type": "array", "items": {"type": "string", "enum": enum}, "maxItems": hi}
    if lo:
        s["minItems"] = lo
    return s


def schema(with_crop=True):
    props = {
        "object_visible_in_views": {"type": "boolean"},
        "matches_category": {"type": "string", "enum": MATCH},
        "dominant_colors": _arr(COLORS, 1, 2),
        "secondary_colors": _arr(COLORS, 0, 3),
        "materials": _arr(MATERIALS, 1, 2),
        "shape": _arr(SHAPES, 1, 3),
        "parts": _arr(PARTS, 0, 4),
        "distinguishing_phrase": {"type": "string"},
        "confidence": {"type": "string", "enum": CONFIDENCE},
    }
    if with_crop:
        props["crop_legibility"] = {
            "type": "object", "additionalProperties": False,
            "required": ["object_visible", "category", "dominant_color"],
            "properties": {"object_visible": {"type": "boolean"},
                           "category": {"type": "string", "enum": LEGIBILITY},
                           "dominant_color": {"type": "string", "enum": LEGIBILITY}}}
    return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}


def noun(asset):
    if asset["env"] == "libero":
        return LIBERO_NOUN.get(asset["category"], asset["category"].replace("_", " "))
    if asset["kind"] == "fixture":
        return FIXTURE_NOUN.get(asset["category"], asset["category"].replace("_", " "))
    return OBJECT_NOUN.get(asset["category"], asset["category"].replace("_", " "))


# ------------------------------------------------------------------------------------------------ image roles
ROLE_FILES = [("az045", "az045.png"), ("az135", "az135.png"), ("az225", "az225.png"), ("az315", "az315.png"),
              ("top", "top.png"), ("open_az045", "open_az045.png"), ("open_az315", "open_az315.png"),
              ("crop", "scene_crop.png"), ("frame512", "scene_full_512.png"), ("frame256", "scene_full.png")]


def role_text(role, scene_kind, variant):
    side = role.startswith("az")
    if variant == "A":
        if side:
            return "the model alone on a plain grey background, seen from the side, camera 30 degrees above"
        if role == "top":
            return "the model alone on a plain grey background, seen from directly above"
        if role.startswith("open_"):
            return "the model with its doors, drawers or other moving parts opened, seen from the side"
        if role == "crop":
            return ("a crop of a 256x256 robot camera frame of a %s scene with this model placed in it, enlarged with "
                    "nearest-neighbour pixels so you see exactly what the camera resolves; the model is the object "
                    "at the centre of the crop, other objects may be around it" % scene_kind)
        if role == "frame512":
            return "a robot camera frame of a tabletop scene at 512x512 pixels"
        if role == "frame256":
            return "the same frame at the camera's native 256x256 pixels"
    else:
        if side:
            return "a side view (from about 30 degrees above) of the isolated model against flat grey"
        if role == "top":
            return "a straight-down view of the isolated model against flat grey"
        if role.startswith("open_"):
            return "a side view of the model with its movable parts (doors, drawers and the like) open"
        if role == "crop":
            return ("the model as a robot's 256x256 camera sees it inside a %s scene: a cut-out of that frame, "
                    "pixel-enlarged without smoothing; the model sits in the middle of the cut-out and neighbouring "
                    "objects may also be visible" % scene_kind)
        if role == "frame512":
            return "a 512x512 image from a robot camera looking at a tabletop scene"
        if role == "frame256":
            return "that camera image at its original 256x256 resolution"
    raise ValueError(role)


def shuffled_roles(roles, asset_id, seed="pass2"):
    r = list(roles)
    rng = random.Random(int(hashlib.sha256(("%s|%s" % (seed, asset_id)).encode()).hexdigest()[:12], 16))
    for _ in range(10):
        rng.shuffle(r)
        if r != list(roles) or len(r) < 2:
            break
    return r


def template(with_crop):
    t = ('{"object_visible_in_views": true or false, "matches_category": "yes" | "no" | "unsure", '
         '"dominant_colors": [1-2 colours], "secondary_colors": [0-3 colours], "materials": [1-2 materials], '
         '"shape": [1-3 shape words], "parts": [0-4 parts], "distinguishing_phrase": "at most %d words", '
         % MAX_PHRASE_WORDS)
    if with_crop:
        t += ('"crop_legibility": {"object_visible": true or false, "category": "clear" | "ambiguous" | '
              '"unrecognizable", "dominant_color": "clear" | "ambiguous" | "unrecognizable"}, ')
    return t + '"confidence": "high" | "medium" | "low"}'


def vocab_lines(variant):
    colour_notes = ('"silver" = grey with a metallic sheen; "gold" = yellow with a metallic sheen; "clear" = '
                    'transparent or colourless (glass, clear plastic); "beige" = tan, cream or light brown; '
                    '"gray" = non-metallic grey')
    if variant == "A":
        return ["Allowed colours: " + ", ".join(COLORS) + ". " + colour_notes + ". Judge colours under the neutral "
                "lighting of the grey-background images.",
                "Allowed materials: " + ", ".join(MATERIALS) + ' ("food" for fruit, vegetables, bread, meat and other '
                'edible items).',
                "Allowed shape words: " + ", ".join(SHAPES) + ".",
                "Allowed parts: " + ", ".join(PARTS) + "."]
    return ["Vocabulary you must stay within:",
            "  colours - " + ", ".join(COLORS) + " (" + colour_notes + "; read colours off the evenly lit "
            "grey-background views);",
            "  materials - " + ", ".join(MATERIALS) + ' (edible things such as produce, bread or meat are "food");',
            "  shape words - " + ", ".join(SHAPES) + ";",
            "  parts - " + ", ".join(PARTS) + "."]


def build_prompt(asset, size_cm, roles, scene_kind, variant="A"):
    """Text part of one labeling request. `roles` is the image order (attached in exactly this order)."""
    cat = noun(asset)
    surface = asset.get("kind") == "surface"
    with_crop = "crop" in roles or surface
    leg_src = "image %d" % (roles.index("frame256") + 1) if surface else (
        "image %d" % (roles.index("crop") + 1) if "crop" in roles else None)
    if surface:
        size_txt = "a large flat surface"
    else:
        size_txt = "%s cm (width x depth x height)" % " x ".join(
            "%.0f" % v if v >= 1 else "%.1f" % v for v in size_cm)
    img_lines = ["- Image %d: %s." % (i + 1, role_text(r, scene_kind, variant)) for i, r in enumerate(roles)]
    if variant == "A":
        lines = ["You are annotating the visual appearance of one 3D object model from a robot simulator. "
                 "Answer with one JSON object only.", "", "Images, in order:"] + img_lines
        if surface:
            lines.append('Describe the %s surface in these frames (the surface the objects stand on), not the '
                         'objects on it.' % cat)
        lines += ["", 'Simulator metadata (trust it): category "%s"; real-world size %s.'
                  % (cat, size_txt if surface else "about " + size_txt), "",
                  "Describe what the rendered model actually looks like, not what such objects usually look like. "
                  "Use only the allowed words.", "", "Fields:",
                  "- object_visible_in_views: false only if the model is missing or broken in the images.",
                  '- matches_category: does the rendered model look like a "%s"?' % cat,
                  "- dominant_colors: 1-2 colours covering most of the visible surface, most dominant first.",
                  "- secondary_colors: 0-3 further clearly visible colours (labels, caps, trims, handles); "
                  "do not repeat the dominant ones.",
                  "- materials: 1-2 materials the model appears to be made of, main first.",
                  "- shape: 1-3 words for the overall form.",
                  "- parts: 0-4 visible parts from the list that a person could use to refer to this object.",
                  "- distinguishing_phrase: at most %d lower-case words describing it by appearance so it can be told "
                  "apart from other %s models (for example colour + material or shape + one visible feature); no "
                  "brand names, no text read from labels, no size words." % (MAX_PHRASE_WORDS, cat)]
        if with_crop:
            lines.append("- crop_legibility (from %s only): object_visible = whether the object can be seen at all; "
                         "category = whether you could tell what kind of object it is from that image alone; "
                         "dominant_color = whether you could tell its main colour from that image alone." % leg_src)
        lines += ["- confidence: your overall confidence in the colour and material labels.", "",
                  "Return exactly this structure (lists hold allowed words only):", template(with_crop), ""]
        lines += vocab_lines("A")
        return "\n".join(lines)
    # ---- variant B: independent paraphrase (pass 2)
    lines = ["Task: label how a single simulated 3D object looks. The pictures below come from a robot simulator. "
             "Reply with a JSON object and nothing else.", "",
             'What the simulator says about it: it is a "%s", %s.' % (cat, "covering " + size_txt if surface else
                                                                       "roughly " + size_txt), "",
             "The %d images, numbered in the order attached:" % len(roles)] + img_lines
    if surface:
        lines.append('Label the %s itself (the surface under the objects), not the things placed on it.' % cat)
    lines += ["", "Base every answer on the rendered pixels rather than on how such things typically look, and use "
                  "only words from the vocabulary at the end.", "", "Fill in:",
              "- confidence: how sure you are about the colours and materials (high, medium or low).",
              "- materials: one or two materials it seems made of, the main one first.",
              "- dominant_colors: the one or two colours that cover most of its visible surface, the larger first.",
              "- secondary_colors: up to three other colours that are clearly present (for instance a label, cap, "
              "trim or handle); leave out colours already listed as dominant.",
              "- shape: one to three words for its overall form.",
              "- parts: up to four visible parts from the vocabulary that someone might name when pointing at it.",
              '- matches_category: whether it actually looks like a "%s" (yes, no or unsure).' % cat,
              "- object_visible_in_views: set to false only when the object is missing or broken in the pictures.",
              "- distinguishing_phrase: a lower-case description of no more than %d words that would separate it "
              "from other %s models by appearance (e.g. a colour plus a material or shape plus one visible feature); "
              "avoid brand names, any text printed on it, and words about size." % (MAX_PHRASE_WORDS, cat)]
    if with_crop:
        lines.append("- crop_legibility, judged on %s alone: object_visible (can it be seen at all), category (could "
                     "you name the kind of object), dominant_color (could you name its main colour); each of the last "
                     "two is clear, ambiguous or unrecognizable." % leg_src)
    lines += ["", "Output format (same keys, allowed words only):", template(with_crop), ""]
    lines += vocab_lines("B")
    return "\n".join(lines)


SYSTEM = "You annotate rendered images of 3D object models. Reply with a single JSON object and nothing else."


_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"), "-")


def normalize_label(obj):
    """Deterministic clean-up before validation: phrase lower-cased, unicode dashes/quotes to ASCII, trailing full
    stop and repeated spaces removed. Returns True if anything changed."""
    ph = obj.get("distinguishing_phrase") if isinstance(obj, dict) else None
    if not isinstance(ph, str):
        return False
    new = ph.translate(_DASHES).replace("\u2019", "'").replace("\u2018", "'").replace("_", " ")
    new = new.lower().strip().rstrip(".").strip()
    new = re.sub(r"\s+", " ", new)
    if new != ph:
        obj["distinguishing_phrase"] = new
        return True
    return False


def parse_json(text):
    t = (text or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
        t = re.sub(r"\n?```\s*$", "", t)
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j < i:
        raise ValueError("no JSON object")
    return json.loads(t[i:j + 1])


def validate(obj, with_crop=True):
    """List of problems (empty = valid). Never trusts the provider's structure."""
    errs = []
    sch = schema(with_crop)
    if not isinstance(obj, dict):
        return ["not an object"]
    extra = set(obj) - set(sch["properties"])
    missing = set(sch["required"]) - set(obj)
    if extra:
        errs.append("extra keys %s" % sorted(extra))
    if missing:
        errs.append("missing keys %s" % sorted(missing))
    for k, s in sch["properties"].items():
        if k not in obj:
            continue
        v = obj[k]
        if s.get("type") == "boolean" and not isinstance(v, bool):
            errs.append("%s not bool" % k)
        elif s.get("type") == "string" and "enum" in s and v not in s["enum"]:
            errs.append("%s=%r not allowed" % (k, v))
        elif s.get("type") == "array":
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                errs.append("%s not a list of strings" % k)
                continue
            bad = [x for x in v if x not in s["items"]["enum"]]
            if bad:
                errs.append("%s has %s" % (k, bad))
            if len(v) < s.get("minItems", 0) or len(v) > s["maxItems"]:
                errs.append("%s length %d" % (k, len(v)))
            if len(set(v)) != len(v):
                errs.append("%s duplicates" % k)
        elif k == "crop_legibility":
            if not isinstance(v, dict) or set(v) != {"object_visible", "category", "dominant_color"}:
                errs.append("crop_legibility keys")
            else:
                if not isinstance(v["object_visible"], bool):
                    errs.append("crop_legibility.object_visible not bool")
                for kk in ("category", "dominant_color"):
                    if v[kk] not in LEGIBILITY:
                        errs.append("crop_legibility.%s=%r" % (kk, v[kk]))
    ph = obj.get("distinguishing_phrase")
    if isinstance(ph, str):
        if len(ph.split()) == 0 or len(ph.split()) > MAX_PHRASE_WORDS:
            errs.append("phrase words %d" % len(ph.split()))
        if ph != ph.lower():
            errs.append("phrase not lower case")
        if not re.fullmatch(r"[a-z0-9 ,\-'/]+", ph):
            errs.append("phrase characters")
    elif "distinguishing_phrase" in obj:
        errs.append("phrase not string")
    if isinstance(obj.get("dominant_colors"), list) and isinstance(obj.get("secondary_colors"), list):
        if set(obj["dominant_colors"]) & set(obj["secondary_colors"]):
            errs.append("secondary repeats dominant")
    return errs


# ------------------------------------------------------------------------------------------- simulator checks
def sim_checks(asset, meta, label, scene=None):
    """Program checks of one label against simulator facts. Returns a list of flag strings (empty = consistent).
    'conflict:*' flags send the asset to pass 2; 'note:*' flags are recorded only."""
    flags = []
    if label.get("matches_category") != "yes":
        flags.append("conflict:category_match_%s" % label.get("matches_category"))
    if label.get("confidence") == "low":
        flags.append("conflict:low_confidence")
    if label.get("object_visible_in_views") is False:
        flags.append("conflict:not_visible_in_views")
    dims = meta.get("bbox_size_m")
    shape = set(label.get("shape") or [])
    if dims and asset.get("kind") != "surface":
        d = sorted(dims, reverse=True)
        d1, d2, d3 = d[0], d[1], d[2]
        if "elongated" in shape and d1 < 1.4 * d2:
            flags.append("conflict:bbox_vs_elongated")
        if "thin" in shape and d1 < 2.5 * d2 and d3 > 0.35 * d1:
            flags.append("conflict:bbox_vs_thin")
        if "flat" in shape and d3 > 0.4 * d1:
            flags.append("conflict:bbox_vs_flat")
        if "spherical" in shape and d3 < 0.6 * d1:
            flags.append("conflict:bbox_vs_spherical")
    words = set((label.get("distinguishing_phrase") or "").replace(",", " ").replace("-", " ").split())
    sw = sorted(words & set(SIZE_WORDS))
    if sw:
        flags.append("note:size_word_in_phrase:%s" % "/".join(sw))
        sc = meta.get("size_class")
        if sc:
            big = sc in ("large", "very_large")
            small = sc in ("tiny", "small")
            for w in sw:
                if (SIZE_WORDS[w] == "+" and small and w in ("large", "big", "huge", "giant", "oversized", "jumbo")) or \
                        (SIZE_WORDS[w] == "-" and big and w in ("small", "tiny", "mini", "little", "miniature",
                                                                "petite")):
                    flags.append("conflict:size_word_vs_bbox:%s/%s" % (w, sc))
    cat = asset.get("category", "")
    if asset.get("kind") == "object":
        nn = noun(asset).lower().replace("-", " ")
        toks = set(nn.split()) | set(cat.split("_"))
        if asset.get("env") == "libero":
            toks = set(nn.split())   # LIBERO class names carry brand/colour words; use the neutral noun only
        for keys, allowed in CATEGORY_SHAPES:
            if any(k in toks or cat == k for k in keys):
                if shape and not (shape & allowed):
                    flags.append("conflict:category_vs_shape:%s" % "/".join(sorted(shape)))
                break
    if asset.get("env") == "libero" and cat in LIBERO_NAME_COLOR:
        have = set(label.get("dominant_colors") or []) | set(label.get("secondary_colors") or [])
        miss = [c for c in LIBERO_NAME_COLOR[cat] if c not in have]
        if miss:
            flags.append("conflict:name_color_missing:%s" % "/".join(miss))
    leg = label.get("crop_legibility")
    if leg and scene and scene.get("visible_px") is not None:
        vp = scene["visible_px"]
        if leg.get("object_visible") is False and vp >= 100:
            flags.append("conflict:crop_says_invisible_px%d" % vp)
        if vp < 30:
            flags.append("note:crop_small_px%d" % vp)
    return flags
