"""LIBERO object-information texts C[0,8]_F[L2 / L3 / L4]: what the task objects are, how they look, how they lie (Context-for-VLA).
Python 3.8, standard library + ladder_text + objinfo_tasks; the asset phrases are read from libero_appearance.json (written
once per asset by the labelling LLM, gpt-6-astra; the closed loop never calls a model).

Levels (the generator takes the level as a parameter; the release tables are named OB2 / OB3 / OB4):
  L1  C[0]                  the instruction alone. NOT a level here: the benchmark instructions already name every task
                            object by its category, so the existing C[0] text (release table L3) is the L1 anchor.
  L2  C[0,8]_F[L2]  OB2     + the color of every task object seen so far:    "<instruction>. Objects: a white and black bowl; ..."
  L3  C[0,8]_F[L3]  OB3     + its shape and material:                         "... a white and black ceramic bowl with a wide rim; ..."
  L4  C[0,8]_F[L4]  OB4     L3 + the object's own orientation and articulation state, program-computed from the simulator at
                            every frame in which the object is observed:       "... a white and black ceramic bowl with a wide rim, upright; ..."
The text is  <instruction> + ". Objects: " + "; ".join(entries) + "."  (S0, one natural sentence field; no field when no task
object has been seen yet: the text is then the instruction alone). An entry is the object's noun phrase (L2 / L3: the
lookup phrase l2 / l3 of its asset) and, at L4, ", " + the detail:
  movable object   "upright" | "lying on its side" | "upside down", relative to GRAVITY: the angle between the object's own up
                   axis (UP_AXIS: the local axis that points up when the object rests at the start of a demo) and the world's
                   vertical (the simulator's z axis, anti-parallel to gravity, perpendicular to the horizontal table) is < 45 deg |
                   between | > 135 deg (the cosine is >= 0.7071 | between | <= -0.7071; from the stored 3 x 3 rotation of the
                   root body). The camera, the robot and every other object play no part; turning the object about the vertical
                   never changes the word; it names how the object lies, not where it is
  articulated      "open" | "closed" | "partly open" (drawers, the microwave), "on" | "off" (the stove): the simulator's own state
  fixed object     nothing (the cabinet, the wine rack, the desk caddy never move and have no state)
Entries follow objinfo_tasks.TASK_REFS (the movable object, then what it is put in or on). L2, L3 and L4 select the same objects
in the same order and share every field they have in common; each level only adds its own (L3's phrase contains L2's words in
order, L4's phrase is L3's plus the detail). The objects are the task objects the instruction itself names (checked: the
category's head word occurs in the instruction); nothing the instruction does not name is listed, no hidden target, no fixture
list.
Observability is decided per attribute (the observed-object memory; the rule: an object is observed at a frame when
its segmentation mask covers >= 20 pixels in the front or the wrist camera):
  static attributes (the noun phrase: category, color, shape, material)  written from the first frame the object is observed on
                   (history: seen so far); an object never observed is not mentioned
  dynamic attributes (orientation, articulation state)                    written ONLY while the object is observed now; an object
                   that is hidden now is written without a detail; no last-seen value is kept and no hidden object is ever read

What the text never says: where an object is, how it relates to another object, a region, a coordinate (C11, spatial, is
another content class). Identifying wording is only the instruction's own ("the black bowl between the plate and the
ramekin"), copied as it is. spatial_violations() fails any added text with a relation word, a region name, a digit or an
underscore; every table string, every decode and every audit runs it.

The lookup table (libero_appearance.json) has, per asset key of objinfo_tasks.REFS: category (CATEGORY: the BDDL object type
without appearance words, a hand-normalized registry name), and what the labelling LLM wrote from the images of the asset in one call:
color, shape, material, l2 = "<a|an> <color> <category>", l3 = "<a|an> <color> <material> <category> with <shape clause>". check_entry()
validates every entry (closed color and material vocabularies, the two templates, no spatial word, no punctuation that would
break the "; " / ", " separators).

decode(level, text) -> {'instruction', 'entries': ((phrase, detail), ...), 'refs'}: parses the text by its template and the
task's own noun phrases (the earliest alignment of the entries with objinfo_tasks.TASK_REFS), checks every phrase and detail
against the table and the ref's kind, and raises DecodeError otherwise.
"""
import hashlib
import json
from pathlib import Path
import re

import objinfo_tasks as OT

VERSION = 'ladder-text-objinfo-v1'
LEVELS = ('OB2', 'OB3', 'OB4')                  # release table ids (prompts-OB2.json ...)
LEVEL = {'OB2': 'L2', 'OB3': 'L3', 'OB4': 'L4'}  # the F[...] level of C[0,8]
NAME = {'OB2': 'C[0,8]_F[L2]', 'OB3': 'C[0,8]_F[L3]', 'OB4': 'C[0,8]_F[L4]'}
FIELD = 'Objects'
PREFIX = '. ' + FIELD + ': '
ORIENTATIONS = ('upright', 'lying on its side', 'upside down')
ORIENT_COS = 0.7071                             # cos 45 deg
DETAIL_WORDS = frozenset(ORIENTATIONS) | {'open', 'closed', 'partly open', 'on', 'off'}
TABLE = Path(__file__).with_name('libero_appearance.json')

# category of every asset key: the BDDL object type of the registry with the appearance words taken out (akita_black_bowl ->
# bowl, porcelain_mug / white_yellow_mug -> mug, black_book -> book); the grocery products keep the product name the
# instruction uses (the registry has no coarser class for them); a drawer is the articulated part of a cabinet.
CATEGORY = {
    'akita_black_bowl': 'bowl', 'alphabet_soup': 'alphabet soup', 'basket': 'basket', 'bbq_sauce': 'bbq sauce',
    'black_book': 'book', 'butter': 'butter', 'chocolate_pudding': 'chocolate pudding', 'cream_cheese': 'cream cheese',
    'desk_caddy': 'desk caddy', 'flat_stove': 'stove', 'ketchup': 'ketchup', 'microwave': 'microwave', 'milk': 'milk',
    'moka_pot': 'moka pot', 'orange_juice': 'orange juice', 'plate': 'plate', 'porcelain_mug': 'mug',
    'salad_dressing': 'salad dressing', 'tomato_sauce': 'tomato sauce', 'white_cabinet_drawer': 'drawer',
    'white_yellow_mug': 'mug', 'wine_bottle': 'wine bottle', 'wine_rack': 'wine rack', 'wooden_cabinet': 'cabinet',
    'wooden_cabinet_drawer': 'drawer',
}
# the local axis (0 x, 1 y, 2 z of the root body) of every movable asset that points up when the object rests at the start of
# a demo: its world-vertical component is >= 0.95 at frame 0 of every corpus demo (checked offline on the replayed records). HOPE grocery assets are y-up, the others z-up.
UP_AXIS = {
    'akita_black_bowl': 2, 'alphabet_soup': 1, 'basket': 2, 'bbq_sauce': 2, 'black_book': 2, 'butter': 2,
    'chocolate_pudding': 2, 'cream_cheese': 2, 'ketchup': 1, 'milk': 1, 'moka_pot': 2, 'orange_juice': 1, 'plate': 2,
    'porcelain_mug': 2, 'salad_dressing': 1, 'tomato_sauce': 1, 'white_yellow_mug': 2, 'wine_bottle': 2,
}
COLOR_BASES = ('black', 'white', 'gray', 'silver', 'red', 'orange', 'yellow', 'gold', 'green', 'blue', 'purple', 'pink',
               'brown', 'beige', 'clear')
MATERIALS = ('ceramic', 'glass', 'plastic', 'metal', 'wooden', 'cardboard', 'paper', 'fabric', 'wicker', 'rubber', 'stone',
             'porcelain')
CONFIDENCE = ('high', 'medium', 'low')
_BASE = r'(?:(?:dark |light )?(?:%s))' % '|'.join(COLOR_BASES)
COLOR_RE = re.compile(r'^%s(?: and %s)?$' % (_BASE, _BASE))
# words an added object text must never contain: relations, positions, regions, coordinates (C11, not this content class)
SPATIAL_WORDS = frozenset((
    'left', 'right', 'above', 'below', 'near', 'nearby', 'next', 'beside', 'between', 'behind', 'front', 'back', 'inside',
    'outside', 'under', 'beneath', 'over', 'atop', 'top', 'bottom', 'middle', 'center', 'centre', 'corner', 'side', 'on', 'in',
    'at', 'into', 'onto', 'from', 'toward', 'towards', 'across', 'along', 'around', 'within', 'upon', 'up', 'down', 'region',
    'table', 'edge', 'close', 'far', 'adjacent', 'opposite', 'against', 'beyond', 'surface', 'location', 'position'))
_WORD = re.compile(r"[a-z]+")


class DecodeError(ValueError):
    pass


# ---- the lookup table ------------------------------------------------------------------------------------------------------
_TABLE = {}


def table():
    if not _TABLE:
        data = json.loads(TABLE.read_text())
        if data.get('version') != 'libero-appearance-v1':
            raise ValueError('%s: unexpected version %r' % (TABLE, data.get('version')))
        _TABLE.update(data['assets'])
    return _TABLE


def article(word):
    return 'an' if word[:1] in 'aeiou' else 'a'


def spatial_violations(added):
    """Relation / position / region words, digits and underscores of the text added to an instruction (the object field).
    The exact details this module writes ('on', 'off', 'upside down', 'lying on its side', ...) are removed first when the
    caller passes decode()'s entries; for free text pass the phrase part only (see check_entry / check_text)."""
    bad = []
    if re.search(r'[\d_]', added):
        bad.append('digit or underscore')
    bad += sorted({w for w in _WORD.findall(added.lower()) if w in SPATIAL_WORDS})
    return bad


def check_entry(asset, e):
    """Problems of one lookup entry (empty list: valid)."""
    out = []
    cat = CATEGORY.get(asset)
    for k in ('category', 'color', 'shape', 'material', 'l2', 'l3', 'confidence', 'unsure'):
        if k not in e:
            out.append('missing ' + k)
    if out:
        return out
    if cat is None or e['category'] != cat:
        out.append('category %r is not %r' % (e['category'], cat))
    if not COLOR_RE.match(e['color']) or len(set(e['color'].split(' and '))) != len(e['color'].split(' and ')):
        out.append('color %r not in the vocabulary' % e['color'])
    if e['material'] not in MATERIALS:
        out.append('material %r not in the vocabulary' % e['material'])
    if not re.match(r'^[a-z][a-z -]{2,40}$', e['shape']) or spatial_violations(e['shape']):
        out.append('shape %r' % e['shape'])
    if e['confidence'] not in CONFIDENCE or not isinstance(e['unsure'], list):
        out.append('confidence / unsure')
    if out:
        return out
    art = article(e['color'])
    if e['l2'] != '%s %s %s' % (art, e['color'], cat):
        out.append('l2 %r is not "%s %s %s"' % (e['l2'], art, e['color'], cat))
    pre = '%s %s %s %s' % (art, e['color'], e['material'], cat)
    m = re.match(r'^%s with ([a-z]+(?: [a-z]+){1,7})$' % re.escape(pre), e['l3'])
    if not m:
        out.append('l3 %r is not "%s with <2-8 words>"' % (e['l3'], pre))
    for k in ('l2', 'l3'):
        v = spatial_violations(e[k].replace(cat, ' ', 1))
        if v:
            out.append('%s has spatial words %s' % (k, v))
    return out


def named_by_instruction(instruction, asset):
    """The object is one the instruction itself names: the head word of its category is in the instruction ('bowl' in 'the
    black bowl', 'rack' in 'the rack', 'pots' for 'pot' ...)."""
    head = CATEGORY[asset].split(' ')[-1]
    return head in instruction.lower()


def check_table():
    t = table()
    out = {}
    for a in OT.ASSETS:
        if a not in t:
            out[a] = ['no entry']
        else:
            p = check_entry(a, t[a])
            if p:
                out[a] = p
    extra = sorted(set(t) - set(OT.ASSETS))
    if extra:
        out['_extra'] = extra
    if set(CATEGORY) != set(OT.ASSETS) or set(UP_AXIS) != set(OT.ORIENTED_ASSETS):
        out['_tables'] = ['CATEGORY / UP_AXIS do not cover objinfo_tasks.ASSETS']
    unnamed = sorted('%s | %s' % (ins, ref) for ins, rs in OT.TASK_REFS.items() for ref in rs
                     if not named_by_instruction(ins, OT.REFS[ref][0]))
    if unnamed:
        out['_unnamed'] = unnamed        # a task object the instruction does not name must never be listed
    return out


# ---- facts -----------------------------------------------------------------------------------------------------------------
def orientation(asset, rotation):
    """'upright' | 'lying on its side' | 'upside down' of a movable asset from the 9 floats of its root-body rotation matrix
    (row-major, world = R @ local): c = the world-vertical component of the asset's own up axis."""
    if len(rotation) != 9:
        raise ValueError('a rotation has 9 floats')
    c = float(rotation[6 + UP_AXIS[asset]])
    return 'upright' if c >= ORIENT_COS else ('upside down' if c <= -ORIENT_COS else 'lying on its side')


def _level(level):
    for k, v in LEVEL.items():
        if level in (k, v):
            return v
    raise ValueError('not an object-information level: %r (L1 is the instruction alone, the existing C[0])' % (level,))


def phrase(level, asset):
    return table()[asset]['l2' if _level(level) == 'L2' else 'l3']


def allowed_details(level, ref):
    if _level(level) != 'L4':
        return ()
    asset, kind, src = OT.REFS[ref]
    if kind == 'object':
        return ORIENTATIONS
    if kind == 'state':
        return OT.STATE_VALUES[src[1]]
    return ()


def detail(level, ref, value):
    """The L4 detail of a ref from its CURRENT value (None below L4, for a fixed object and for an object that is not
    observed now: the observed-object memory gives None then)."""
    if _level(level) != 'L4' or value is None:      # value None: the object is not observed now (or fixed)
        return None
    asset, kind, src = OT.REFS[ref]
    if kind == 'object':
        return orientation(asset, value)
    if kind == 'state':
        if value not in OT.STATE_VALUES[src[1]]:
            raise ValueError('state %r of %s' % (value, ref))
        return value
    return None


def entries(level, instruction, objects):
    """[(phrase, detail)] of the observed objects [(ref, value)] (from the observed-object memory, task order)."""
    out = []
    for ref, value in objects:
        if ref not in OT.TASK_REFS[instruction]:
            raise ValueError('%s is not a task object of %r' % (ref, instruction))
        out.append((phrase(level, OT.REFS[ref][0]), detail(level, ref, value)))
    return out


def render_entries(instruction, es):
    if not es:
        return instruction
    return instruction + PREFIX + '; '.join(p if d is None else '%s, %s' % (p, d) for p, d in es) + '.'


def render(level, instruction, objects):
    """The text of a frame: level 'L2' / 'L3' / 'L4' (or the table id OB2 / OB3 / OB4), the task's instruction, the objects
    observed so far [(ref, value)]."""
    if instruction not in OT.TASK_REFS:
        raise ValueError('Unknown LIBERO instruction: ' + instruction)
    return render_entries(instruction, entries(level, instruction, objects))


# ---- decoding --------------------------------------------------------------------------------------------------------------
def decode(level, text):
    lv = _level(level)
    hits = [i for i in OT.TASK_REFS if text == i or text.startswith(i + PREFIX)]
    if len(hits) != 1:
        raise DecodeError('no task instruction starts the text: %r' % text[:80])
    ins = hits[0]
    rest = text[len(ins):]
    es = []
    if rest:
        body = rest[len(PREFIX):]
        if not body.endswith('.') or body.endswith(' .') or not body[:-1]:
            raise DecodeError('the object field must end with one period: %r' % body[-30:])
        for item in body[:-1].split('; '):
            p, sep, d = item.rpartition(', ')
            if lv == 'L4' and sep:
                if d not in DETAIL_WORDS:
                    raise DecodeError('bad detail in %r' % item)
                es.append((p, d))
            else:
                es.append((item, None))
    refs, j = [], 0
    r_all = OT.TASK_REFS[ins]
    for p, d in es:
        while j < len(r_all) and not (phrase(lv, OT.REFS[r_all[j]][0]) == p and
                                      (d is None or d in allowed_details(lv, r_all[j]))):
            j += 1
        if j == len(r_all):
            raise DecodeError('entry %r does not align with the task objects of %r' % ((p, d), ins))
        refs.append(r_all[j])
        j += 1
    bad = spatial_violations('; '.join(p for p, _ in es))
    if bad:
        raise DecodeError('spatial words in the object text: %s' % bad)
    out = {'instruction': ins, 'entries': tuple(es), 'refs': tuple(refs)}
    if render_entries(ins, es) != text:
        raise DecodeError('not canonical: %r' % text[:120])
    return out


def check_text(level, text):
    """decode() plus the spatial check on the whole added text (details included once the whitelisted ones are removed)."""
    d = decode(level, text)
    added = text[len(d['instruction']):]
    for det in sorted(DETAIL_WORDS, key=len, reverse=True):
        added = added.replace(', ' + det + ';', ';').replace(', ' + det + '.', '.')
    bad = spatial_violations(added)
    if bad:
        raise DecodeError('spatial words in the added text: %s' % bad)
    return d


def table_record():
    t = table()
    return {'version': 'libero-appearance-v1', 'file': TABLE.name, 'sha256': table_sha256(), 'assets': t,
            'category': CATEGORY, 'up_axis': UP_AXIS, 'orientation_rule': 'cos >= %s upright; <= -%s upside down; else lying on '
            'its side (angle to the vertical < 45 deg / > 135 deg)' % (ORIENT_COS, ORIENT_COS)}


def table_sha256():
    return hashlib.sha256(TABLE.read_bytes()).hexdigest()


def module_sha256():
    with open(__file__, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()
