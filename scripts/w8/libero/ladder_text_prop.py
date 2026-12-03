"""LIBERO intrinsic-property text C[0,9] (release table PROP): what each task object is for and what can be done with it or
how it behaves (Context-for-VLA, 2026-11-16; project notes). Python 3.8, standard library +
objinfo_tasks + w8_libero_text (both unchanged); the property phrases are read from libero_properties.json (written once per
object class by the labelling LLM, gpt-6-astra, label_libero_properties.py; the closed loop never calls a model).

The text is   <instruction> + ". Properties: " + "; ".join(entries) + "."
(S0, one field appended to the instruction on the same line, as C[0,8]'s ". Objects: "); while no task object has been
observed the text is the instruction alone (= C[0]). An entry is
    "the <class> <property 1>, <property 2>"          e.g. "the bowl can hold food, can break if dropped"
with the two property phrases of the object's class from the lookup table (the RoboCasa365 C[0,9] style of 2026-11-01: per
object class two short intrinsic facts from a table). The class is the object's category of C[0,8]
(ladder_text_objinfo.CATEGORY: the BDDL object type without appearance words; CLASS below is a copy, checked equal by the
release builder and the audit), so an entry names the object by its class only.

Objects: the task objects of the instruction (objinfo_tasks.TASK_REFS: the arguments of the task's BDDL goal in sentence order,
the subjects first, then the destinations), exactly the objects and the order of C[0,8]; two objects of one class (both moka
pots, the two plates, the two mugs) get the same entry, as in C[0,8]. Nothing the instruction does not name is listed.
Observability (the static-attribute rule of C[0,8], objinfo_obs): an object is OBSERVED at a frame when the segmentation mask
of the object it belongs to covers >= 20 pixels in the front or the wrist camera (w8_libero_text.visible of the visibility
row frame['vis'][objinfo_tasks.VIS_ENTITY[instruction][ref]]); fewer pixels unlock nothing. An object is listed from the first
frame it is observed and stays listed (the properties of its class cannot change: history); an object never observed so far
is not mentioned. PropMemory reads frame['vis'] and nothing else: no position, pose or state of any object ever enters.

A property phrase (check_property) completes "the <class> ...": 2-6 lowercase words, letters and single spaces only, the first
word "can" / "must" / "should" or a verb in the third person singular (is, has, holds, keeps ...); never a color, material,
shape, size or count word, a number, "the", the head word of a task-object class, or a position / relation / region word
(SPATIAL_WORDS, the list of C[0,8]; the only exception is the exact phrases ALLOWED_PHRASES, "turned on and off" /
"switched on and off"); never a current state ("is open", "is hot" ...). So the field holds class knowledge only (content
C9), nothing about how the object looks (C8), lies or what state it is in (C10), or where it is (C11).

decode(level, text) -> {'instruction', 'entries': (entry, ...), 'refs'}: parses the text by its template and the task's own
entries (the earliest alignment with objinfo_tasks.TASK_REFS), and raises DecodeError otherwise; check_text adds the wording
checks on the text added to the instruction.
"""
import hashlib
import json
from pathlib import Path
import re

import objinfo_tasks as OT
import w8_libero_text as T

VERSION = 'ladder-text-prop-v1'
LEVELS = ('PROP',)                         # release table id (prompts-PROP.json / .npy)
NAME = {'PROP': 'C[0,9]'}
FIELD = 'Properties'
PREFIX = '. ' + FIELD + ': '
TABLE = Path(__file__).with_name('libero_properties.json')
TABLE_VERSION = 'libero-properties-v1'
VIS_MIN_PX = T.VIS_MIN_PX
RULE = ('an object is listed from the first frame it is observed (segmentation mask >= %d px in the front or the wrist '
        'camera) and stays listed (class properties are static: history); an object never observed so far is not '
        'mentioned; only the visibility rows are read, no position, pose or state of any object' % VIS_MIN_PX)

# asset key (objinfo_tasks.REFS) -> class: a copy of ladder_text_objinfo.CATEGORY (the builder and the audit check equality)
CLASS = {
    'akita_black_bowl': 'bowl', 'alphabet_soup': 'alphabet soup', 'basket': 'basket', 'bbq_sauce': 'bbq sauce',
    'black_book': 'book', 'butter': 'butter', 'chocolate_pudding': 'chocolate pudding', 'cream_cheese': 'cream cheese',
    'desk_caddy': 'desk caddy', 'flat_stove': 'stove', 'ketchup': 'ketchup', 'microwave': 'microwave', 'milk': 'milk',
    'moka_pot': 'moka pot', 'orange_juice': 'orange juice', 'plate': 'plate', 'porcelain_mug': 'mug',
    'salad_dressing': 'salad dressing', 'tomato_sauce': 'tomato sauce', 'white_cabinet_drawer': 'drawer',
    'white_yellow_mug': 'mug', 'wine_bottle': 'wine bottle', 'wine_rack': 'wine rack', 'wooden_cabinet': 'cabinet',
    'wooden_cabinet_drawer': 'drawer',
}
CLASSES = tuple(sorted(set(CLASS.values())))
CONFIDENCE = ('high', 'medium', 'low')

# ---- wording rules of a property phrase --------------------------------------------------------------------------------
ALLOWED_PHRASES = ('turned on and off', 'switched on and off')    # the only phrases that may contain "on"
FIRST_WORDS = ('can', 'must', 'should')                             # or a verb in the third person singular (-s)
PROPERTY_RE = re.compile(r'^[a-z]+(?: [a-z]+){1,5}$')               # 2-6 words
MAX_PROPERTY_CHARS = 40
# position / relation / region words: the list of ladder_text_objinfo.SPATIAL_WORDS (C[0,8]), copied
SPATIAL_WORDS = frozenset((
    'left', 'right', 'above', 'below', 'near', 'nearby', 'next', 'beside', 'between', 'behind', 'front', 'back', 'inside',
    'outside', 'under', 'beneath', 'over', 'atop', 'top', 'bottom', 'middle', 'center', 'centre', 'corner', 'side', 'on', 'in',
    'at', 'into', 'onto', 'from', 'toward', 'towards', 'across', 'along', 'around', 'within', 'upon', 'up', 'down', 'region',
    'table', 'edge', 'close', 'far', 'adjacent', 'opposite', 'against', 'beyond', 'surface', 'location', 'position'))
# appearance (C8): colors (ladder_text_objinfo.COLOR_BASES and more), materials (its MATERIALS and more), shape and size
COLOR_WORDS = frozenset((
    'black', 'white', 'gray', 'grey', 'silver', 'red', 'orange', 'yellow', 'gold', 'golden', 'green', 'blue', 'purple', 'pink',
    'brown', 'beige', 'clear', 'dark', 'light', 'bright', 'pale', 'color', 'colour', 'colored', 'coloured', 'colorful',
    'colourful', 'transparent', 'shiny', 'striped', 'patterned'))
MATERIAL_WORDS = frozenset((
    'ceramic', 'ceramics', 'glass', 'plastic', 'metal', 'metallic', 'wooden', 'wood', 'cardboard', 'paper', 'fabric', 'wicker',
    'rubber', 'stone', 'porcelain', 'steel', 'aluminum', 'aluminium', 'iron', 'tin', 'leather', 'cloth', 'clay', 'made'))
SHAPE_WORDS = frozenset((
    'round', 'rounded', 'square', 'rectangular', 'cylindrical', 'oval', 'flat', 'tall', 'short', 'wide', 'narrow', 'thin',
    'thick', 'curved', 'shape', 'shaped', 'circular', 'cubic', 'spherical', 'conical', 'big', 'large', 'small', 'tiny',
    'long', 'deep', 'shallow', 'size', 'sized'))
NUMBER_WORDS = frozenset((
    'zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve', 'dozen',
    'hundred', 'half', 'twice', 'single', 'double', 'pair', 'both', 'first', 'second', 'third', 'several', 'multiple',
    'many', 'few'))
# a current state is C10, not a class property: "is <state>" as a whole phrase
STATE_WORDS = frozenset(('open', 'closed', 'on', 'off', 'hot', 'cold', 'warm', 'full', 'empty', 'wet', 'dry', 'clean',
                         'dirty', 'upright', 'lying', 'tilted'))
# a property that holds for almost any object says nothing about the class
GENERIC = frozenset(('can be lifted', 'can be moved', 'can be carried', 'can be picked', 'can be held', 'can be grasped',
                     'can be touched', 'can be handled', 'can be used', 'can be pushed', 'can be placed', 'can be put'))
# the head words of the task-object classes (and their plurals): a property never names a task object
CLASS_WORDS = frozenset(w for c in CLASSES for h in (c.split(' ')[-1],) for w in (h, h + 's', h + 'es'))
OTHER_WORDS = frozenset(('the',))
_WORD = re.compile(r'[a-z]+')


class DecodeError(ValueError):
    pass


# ---- the lookup table --------------------------------------------------------------------------------------------------
_TABLE = {}


def table():
    """{class: entry} of libero_properties.json (cached)."""
    if not _TABLE:
        data = json.loads(TABLE.read_text())
        if data.get('version') != TABLE_VERSION:
            raise ValueError('%s: unexpected version %r' % (TABLE, data.get('version')))
        _TABLE.update(data['classes'])
    return _TABLE


def table_sha256():
    return hashlib.sha256(TABLE.read_bytes()).hexdigest()


def class_of(ref):
    return CLASS[OT.REFS[ref][0]]


def _strip_allowed(text):
    for p in ALLOWED_PHRASES:
        text = text.replace(p, ' ')
    return text


def spatial_violations(added):
    """Position / relation / region words, digits and underscores of a text added to an instruction (the exact
    ALLOWED_PHRASES removed first)."""
    bad = []
    if re.search(r'[\d_]', added):
        bad.append('digit or underscore')
    bad += sorted({w for w in _WORD.findall(_strip_allowed(added.lower())) if w in SPATIAL_WORDS})
    return bad


def check_property(p):
    """Problems of one property phrase (empty list: valid)."""
    out = []
    if not isinstance(p, str) or not PROPERTY_RE.match(p) or len(p) > MAX_PROPERTY_CHARS:
        return ['%r is not 2-6 lowercase words of letters and single spaces (at most %d characters)' % (p, MAX_PROPERTY_CHARS)]
    words = p.split(' ')
    if not (words[0] in FIRST_WORDS or (words[0].endswith('s') and len(words[0]) > 1)):
        out.append('%r must start with can / must / should or a verb ending in s (is, has, holds ...)' % p)
    sp = spatial_violations(p)
    if sp:
        out.append('%r has position or relation words %s (only "turned on and off" / "switched on and off" may contain '
                   '"on")' % (p, sp))
    rest = _WORD.findall(_strip_allowed(p))
    for name, vocab in (('color', COLOR_WORDS), ('material', MATERIAL_WORDS), ('shape or size', SHAPE_WORDS),
                        ('number or count', NUMBER_WORDS), ('object-class', CLASS_WORDS), ('forbidden', OTHER_WORDS)):
        hit = sorted({w for w in rest if w in vocab})
        if hit:
            out.append('%r has %s words %s' % (p, name, hit))
    if len(words) == 2 and words[0] in ('is', 'are') and words[1] in STATE_WORDS:
        out.append('%r states a current state, not a class property' % p)
    if any(p == g or p.startswith(g + ' ') for g in GENERIC):
        out.append('%r is generic (true of almost any object): say something specific to the class' % p)
    return out


def check_entry(cls, e):
    """Problems of one lookup entry (empty list: valid)."""
    out = []
    for k in ('properties', 'use', 'handling', 'confidence', 'notes'):
        if k not in e:
            out.append('missing ' + k)
    if out:
        return out
    if cls not in CLASSES:
        out.append('%r is not a task-object class' % cls)
    ps = e['properties']
    if not isinstance(ps, list) or len(ps) != 2 or ps != [e['use'], e['handling']]:
        return out + ['properties must be [use, handling]']
    for p in ps:
        out += check_property(p)
    if ps[0] == ps[1]:
        out.append('the two properties are equal')
    if e['confidence'] not in CONFIDENCE:
        out.append('confidence %r' % e['confidence'])
    return out


def check_table():
    t = table()
    out = {}
    for c in CLASSES:
        if c not in t:
            out[c] = ['no entry']
        else:
            p = check_entry(c, t[c])
            if p:
                out[c] = p
    extra = sorted(set(t) - set(CLASSES))
    if extra:
        out['_extra'] = extra
    if set(CLASS) != set(OT.ASSETS):
        out['_tables'] = ['CLASS does not cover objinfo_tasks.ASSETS']
    return out


# ---- observed task objects ---------------------------------------------------------------------------------------------
class PropMemory:
    """The task objects observed so far (the static-attribute part of objinfo_obs.ObjectMemory): update(frame) once per frame
    in order (reads frame['vis'] only), then objects() -> the refs observed so far, in task order."""

    def __init__(self, instruction):
        if instruction not in OT.TASK_REFS:
            raise ValueError('Unknown LIBERO instruction: ' + instruction)
        self.instruction = instruction
        self.refs = OT.TASK_REFS[instruction]
        self.entity = OT.VIS_ENTITY[instruction]
        self.seen = set()
        self.first_k = {}
        self.k = -1

    def update(self, frame):
        self.k += 1
        for ref in self.refs:
            if ref not in self.seen and T.visible(frame, self.entity[ref]):
                self.seen.add(ref)
                self.first_k[ref] = self.k

    def objects(self):
        return [ref for ref in self.refs if ref in self.seen]


def episode_objects(instruction, records):
    """[objects() after every frame] of one episode; each record carries 'vis'."""
    mem = PropMemory(instruction)
    out = []
    for f in records:
        mem.update(f)
        out.append(mem.objects())
    return out


# ---- rendering ---------------------------------------------------------------------------------------------------------
def _level(level):
    if level not in LEVELS and level != NAME['PROP']:
        raise ValueError('not an intrinsic-property level: %r' % (level,))
    return 'PROP'


def entry_of_class(cls):
    p1, p2 = table()[cls]['properties']
    return 'the %s %s, %s' % (cls, p1, p2)


def entry(ref):
    return entry_of_class(class_of(ref))


def entries(instruction, refs):
    """[entry] of the observed task objects refs (PropMemory.objects(): task order)."""
    out = []
    for ref in refs:
        if ref not in OT.TASK_REFS[instruction]:
            raise ValueError('%s is not a task object of %r' % (ref, instruction))
        out.append(entry(ref))
    return out


def render_entries(instruction, es):
    if not es:
        return instruction
    return instruction + PREFIX + '; '.join(es) + '.'


def render(level, instruction, refs):
    """The text of a frame: level 'PROP', the task's instruction, the task objects observed so far [ref]."""
    _level(level)
    if instruction not in OT.TASK_REFS:
        raise ValueError('Unknown LIBERO instruction: ' + instruction)
    return render_entries(instruction, entries(instruction, refs))


# ---- decoding ----------------------------------------------------------------------------------------------------------
def decode(level, text):
    _level(level)
    hits = [i for i in OT.TASK_REFS if text == i or text.startswith(i + PREFIX)]
    if len(hits) != 1:
        raise DecodeError('no task instruction starts the text: %r' % text[:80])
    ins = hits[0]
    rest = text[len(ins):]
    es = []
    if rest:
        body = rest[len(PREFIX):]
        if not body.endswith('.') or body.endswith(' .') or not body[:-1]:
            raise DecodeError('the property field must end with one period: %r' % body[-30:])
        es = body[:-1].split('; ')
    refs, j = [], 0
    r_all = OT.TASK_REFS[ins]
    for item in es:
        while j < len(r_all) and entry(r_all[j]) != item:
            j += 1
        if j == len(r_all):
            raise DecodeError('entry %r does not align with the task objects of %r' % (item, ins))
        refs.append(r_all[j])
        j += 1
    out = {'instruction': ins, 'entries': tuple(es), 'refs': tuple(refs)}
    if render_entries(ins, es) != text:
        raise DecodeError('not canonical: %r' % text[:120])
    return out


def check_text(level, text):
    """decode() plus the wording checks on the text added to the instruction: no position / relation / region word, digit
    or underscore anywhere in it, and every property phrase valid (check_property)."""
    d = decode(level, text)
    bad = spatial_violations(text[len(d['instruction']):])
    if bad:
        raise DecodeError('spatial words in the added text: %s' % bad)
    for item, ref in zip(d['entries'], d['refs']):
        head = 'the %s ' % class_of(ref)
        if not item.startswith(head):
            raise DecodeError('entry %r does not start with %r' % (item, head))
        ps = item[len(head):].split(', ')
        if len(ps) != 2:
            raise DecodeError('entry %r does not hold two properties' % item)
        for p in ps:
            pr = check_property(p)
            if pr:
                raise DecodeError('; '.join(pr))
    return d


def table_record():
    return {'version': TABLE_VERSION, 'file': TABLE.name, 'sha256': table_sha256(), 'classes': table(), 'class': CLASS,
            'entry_template': 'the <class> <property 1>, <property 2>'}


def module_sha256():
    with open(__file__, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()
