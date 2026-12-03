"""LIBERO-Mem length conditions (Context-for-VLA). Pure text functions over the I+PM prompts of
lmem_text.py (offline: the release's I+PM rows and the corpus frame records; online: the eval runner's live I+PM prompt
and its frame records), standard library only, Python 3.8.

Conditions (names scripts/naming/condition_names.py, env code LMEM):
  I+PM-L4    C[0,5,6]_F[P2,L4]    the I+PM prompt with every progress / memory item replaced by one rewrite of its slot
                                  template. The rewrites (L4 table, >= 8 a template) were written by an isolated, tool-less
                                  rewriting LLM (gpt-6-astra) that saw only the 14 slot templates (no scene, no frame, no value), told to
                                  only expand, explain and rephrase; each passed the checks of check_table(). The program
                                  fills the values; decode_l4() recovers the I+PM items exactly. The rewrite of an item is
                                  chosen per (episode, frame, line, item) by a hash: reproducible, not a fixed prefix.
  I+PM-Lpad  C[0,5,6]_F[P2,Lpad]  (defined here but not trained: LIBERO-Mem has rewritten text only) the I+PM prompt verbatim, then a line 'facts: ' + true facts joined by '. ', sampled per
                                  (episode, frame) by a hash-seeded shuffle until the whole prompt reaches TARGET pi0.5
                                  tokens (cap MAX_TOKENS). Facts: (a) the task's other object, observed at this frame (T1,
                                  T3, T5, T6 the wine bottle; T2, T4 the bowl): which views see it, its front-image pixel
                                  while the front view sees it, that it stands on a plate (no plate position), that it is
                                  not held; (b) what the scene's object types are (true by definition); (c) the LIBERO
                                  setup (true in every episode). Never a position, displacement, count or progress of a
                                  task object, a plate, a basket or the cheese; nothing from a state not observed.
Both keep the I+PM decision facts byte for byte: L4 decodes back to them, Lpad starts with them.
"""
import hashlib
import json
import random
import re
from pathlib import Path

VERSION = 'lmem-text-len-v2'   # v2: table b, P4 / M1-M4 lengthened to about 4x tokens
CONDITIONS = ('I+PM-L4', 'I+PM-Lpad')
SLUGS = {'I+PM-L4': 'IPML4', 'I+PM-Lpad': 'IPMLpad'}
NAMES = {'I+PM-L4': 'C[0,5,6]_F[P2,L4]', 'I+PM-Lpad': 'C[0,5,6]_F[P2,Lpad]'}
TARGET = 1000                     # pi0.5 tokens of the whole Lpad prompt (BOS and the trailing newline token included)
MAX_TOKENS = 1032                 # the pi0.5 max_token_len of both conditions (the long-text cap used for RoboMME)
TABLE_FILE = 'lmem-l4-table-20261111b.json'
VIS_MIN_PX = 20

PX = r'(?:<\d+, \d+>|outside the front view)'
# id, line, the I+PM item (lmem_text.Memory.progress / memory), its placeholders in order
ATOMS = [
    ('P1', 'progress', r'picked up the (bowl|bottle) (\d+ times?)', ('object', 'count')),
    ('P2', 'progress', r'put it back on its plate (\d+ times?)', ('count',)),
    ('P3', 'progress', r'picked up a bowl (\d+ times?)', ('count',)),
    ('P4', 'progress', r'completed (\d+ moves?)', ('moves',)),
    ('P5', 'progress', r'picked up the cream cheese', ()),
    ('P6', 'progress', r'put the cream cheese in a basket', ()),
    ('P7', 'progress', r'picked up a basket', ()),
    ('P8', 'progress', r'moved a basket to the center', ()),
    ('PN', 'progress', r'none', ()),
    ('M1', 'memory', r'the (bowl|bottle) came from the plate now at (%s)' % PX, ('object', 'pixel')),
    ('M2', 'memory', r'the bowl now at (%s) came from the plate now at (%s)' % (PX, PX), ('pixel', 'pixel2')),
    ('M3', 'memory', r'the cream cheese started at (%s)' % PX, ('pixel',)),
    ('M4', 'memory', r'the cream cheese is in the basket now at (%s)' % PX, ('pixel',)),
    ('MN', 'memory', r'none', ()),
]
DEFAULT = {'P1': 'picked up the {object} {count}', 'P2': 'put it back on its plate {count}',
           'P3': 'picked up a bowl {count}', 'P4': 'completed {moves}', 'P5': 'picked up the cream cheese',
           'P6': 'put the cream cheese in a basket', 'P7': 'picked up a basket', 'P8': 'moved a basket to the center',
           'PN': 'none', 'M1': 'the {object} came from the plate now at {pixel}',
           'M2': 'the bowl now at {pixel} came from the plate now at {pixel2}', 'M3': 'the cream cheese started at {pixel}',
           'M4': 'the cream cheese is in the basket now at {pixel}', 'MN': 'none'}
VALUE_RE = {'object': r'(bowl|bottle)', 'count': r'(\d+ times?)', 'moves': r'(\d+ moves?)', 'pixel': r'(%s)' % PX,
            'pixel2': r'(%s)' % PX}
_ATOM_RE = [(i, line, re.compile(rx), names) for i, line, rx, names in ATOMS]
SEP = '; '


class LenError(ValueError):
    pass


def _h(*parts):
    return int(hashlib.sha256('|'.join(str(p) for p in parts).encode()).hexdigest(), 16)


def parse_line(line, text):
    """'progress' / 'memory' value of an I+PM prompt -> [(id, {placeholder: value})], every item matched once."""
    out = []
    for part in text.split(SEP):
        hits = [(i, dict(zip(names, m.groups()))) for i, ln, rx, names in _ATOM_RE if ln == line
                for m in [rx.fullmatch(part)] if m]
        if len(hits) != 1:
            raise LenError('%s item %r matches %d templates' % (line, part, len(hits)))
        out.append(hits[0])
    return out


def fill(template, values):
    text = template
    for k, v in values.items():
        text = text.replace('{%s}' % k, v)
    if '{' in text or '}' in text:
        raise LenError('unfilled placeholder in %r' % text)
    return text


def split_prompt(prompt):
    """I+PM prompt -> (instruction, progress value, memory value)."""
    lines = prompt.split('\n')
    if len(lines) != 3 or not lines[1].startswith('progress: ') or not lines[2].startswith('memory: '):
        raise LenError('not an I+PM prompt: %r' % prompt[:200])
    return lines[0], lines[1][len('progress: '):], lines[2][len('memory: '):]


# ---------------------------------------------------------------------------------------------------------- L4
_TABLE = {}


def load_table(path=None):
    p = Path(path) if path else Path(__file__).resolve().parent / TABLE_FILE
    key = str(p)
    if key not in _TABLE:
        rec = json.loads(p.read_text())
        problems = check_table(rec['rewrites'])
        if problems:
            raise LenError('L4 table %s fails its checks: %s' % (p, problems[:3]))
        _TABLE[key] = rec
    return _TABLE[key]


FORBIDDEN = re.compile(r'\d|;|:|"|\(|\)|\[|\]|\b(one|two|three|four|five|six|seven|eight|nine|ten|first|second|third|'
                       r'once|twice|single|both|several|all|every|left|right|top|bottom|above|below|near|far|front|'
                       r'back|behind|red|green|blue|black|white|yellow|brown|orange|purple|pink|grey|gray)\b')
NOUNS = ('bowl', 'bottle', 'plate', 'basket', 'cheese', 'cream')


def check_table(rewrites, min_variants=8):
    """[(id, problem)]: each template has >= min_variants distinct rewrites; every rewrite keeps exactly the template's
    placeholders once each, adds no digit, number word, direction, colour or punctuation of the list above, names no
    object noun the template does not name, and contains no item separator. ('front' is allowed where a placeholder
    value carries it, never in the rewrite text itself.)"""
    problems = []
    for tid, tmpl in DEFAULT.items():
        want = sorted(re.findall(r'\{(\w+)\}', tmpl))
        nouns = {n for n in NOUNS if re.search(r'\b%s\b' % n, tmpl)}
        if tmpl.count('{object}'):
            nouns |= {'bowl', 'bottle'}   # the object placeholder carries one of them
        vs = rewrites.get(tid) or []
        if len(set(vs)) < min_variants:
            problems.append((tid, '%d distinct rewrites' % len(set(vs))))
        for v in vs:
            if sorted(re.findall(r'\{(\w+)\}', v)) != want or re.sub(r'\{\w+\}', '', v).count('{') or v.count('}') != len(want):
                problems.append((tid, 'placeholders: %r' % v))
            bare = re.sub(r'\{\w+\}', ' ', v)
            own = set(re.findall(r'[a-z]+', tmpl.lower()))     # the template's own words stay allowed ('back' in P2)
            for m in FORBIDDEN.finditer(re.sub(r'\bso far\b', ' ', bare.lower())):   # 'so far' is time, not place
                if m.group(0) not in own:
                    problems.append((tid, 'forbidden %r: %r' % (m.group(0), v)))
                    break
            extra = {n for n in NOUNS if re.search(r'\b%s\b' % n, bare.lower())} - nouns
            if extra:
                problems.append((tid, 'new object %s: %r' % (sorted(extra), v)))
            if v != v.strip() or '\n' in v or v.lower().startswith(('progress', 'memory')):
                problems.append((tid, 'form: %r' % v))
    return problems


_VRE = {}


def _variant_re(variant):
    if variant in _VRE:
        return _VRE[variant]
    out, pos = [], 0
    for m in re.finditer(r'\{(\w+)\}', variant):
        out.append(re.escape(variant[pos:m.start()]))
        out.append(VALUE_RE[m.group(1)])
        pos = m.end()
    out.append(re.escape(variant[pos:]))
    names = re.findall(r'\{(\w+)\}', variant)
    _VRE[variant] = (re.compile(''.join(out)), names)
    return _VRE[variant]


def render_line_l4(line, value, episode, frame, table):
    items = parse_line(line, value)
    out = []
    for k, (tid, vals) in enumerate(items):
        variants = table['rewrites'][tid]
        v = variants[_h('lmem-L4', episode, frame, line, k, tid) % len(variants)]
        out.append(fill(v, vals))
    return SEP.join(out)


def l4_prompt(ipm_prompt, episode, frame, table=None):
    table = table or load_table()
    instr, progress, memory = split_prompt(ipm_prompt)
    return '\n'.join([instr, 'progress: ' + render_line_l4('progress', progress, episode, frame, table),
                      'memory: ' + render_line_l4('memory', memory, episode, frame, table)])


def decode_l4(prompt, table=None):
    """An I+PM-L4 prompt -> the I+PM prompt it was made from (every item decoded uniquely), or LenError."""
    table = table or load_table()
    instr, progress, memory = split_prompt(prompt)
    out = []
    for line, value in (('progress', progress), ('memory', memory)):
        ids = [i for i, ln, _, _ in ATOMS if ln == line]
        items = []
        for part in value.split(SEP):
            hits = set()
            for tid in ids:
                for v in table['rewrites'][tid]:
                    rx, names = _variant_re(v)
                    m = rx.fullmatch(part)
                    if m:
                        hits.add((tid, tuple(sorted(zip(names, m.groups())))))
            if len(hits) != 1:
                raise LenError('L4 %s item decodes %d ways: %r' % (line, len(hits), part[:120]))
            tid, vals = hits.pop()
            items.append(fill(DEFAULT[tid], dict(vals)))
        out.append(SEP.join(items))
    return '\n'.join([instr, 'progress: ' + out[0], 'memory: ' + out[1]])


# ---------------------------------------------------------------------------------------------------------- Lpad
OTHER = {1: 'wine_bottle_1', 3: 'wine_bottle_1', 5: 'wine_bottle_1', 6: 'wine_bottle_1',
         2: 'akita_black_bowl_1', 4: 'akita_black_bowl_1'}
OTHER_WORD = {'wine_bottle_1': 'wine bottle', 'akita_black_bowl_1': 'black bowl'}
TYPES = {1: ('bowl', 'bottle', 'plate'), 2: ('bowl', 'bottle', 'plate'), 3: ('bowl', 'bottle', 'plate'),
         4: ('bowl', 'bottle', 'plate'), 5: ('bowl', 'bottle', 'plate'), 6: ('bowl', 'bottle', 'plate'),
         7: ('bowl', 'plate'), 8: ('bowl', 'plate'), 9: ('basket', 'cheese'), 10: ('basket', 'cheese')}
TYPE_FACTS = {
    'bowl': ('a bowl is an open dish with a curved inside', 'a bowl is deeper than a plate',
             'a bowl can hold food or liquid', 'a bowl rests on a flat base', 'a bowl is usually lifted by its rim',
             'an empty bowl is light enough for the gripper to lift'),
    'plate': ('a plate is a flat dish', 'a plate is much wider than it is tall', 'food is often served on a plate',
              'a plate has a low raised rim', 'a plate can hold a bowl on top of it', 'a plate lies flat on the table'),
    'bottle': ('a wine bottle is made of glass', 'a wine bottle has a long narrow neck',
               'a wine bottle is taller than it is wide', 'a wine bottle stands on a round base',
               'a wine bottle is held around its body or its neck', 'a wine bottle can tip over if it is pushed'),
    'basket': ('a basket is an open container with raised sides', 'a basket can carry small items inside it',
               'a basket can be lifted and carried to another place',
               'items placed in a basket move with the basket'),
    'cheese': ('cream cheese is a soft cheese', 'cream cheese comes in a small package',
               'a package of cream cheese is small enough to grasp',
               'a package of cream cheese is light'),
}
SETUP_FACTS = (
    'the robot is a franka panda arm', 'the arm ends in a gripper with parallel fingers',
    'the gripper fingers close together to grasp an object', 'the gripper opens to release an object',
    'a camera is mounted on the robot hand', 'the hand camera moves together with the gripper',
    'a fixed camera looks at the table and the objects on it', 'the fixed camera does not move during the episode',
    'the robot base does not move during the episode', 'the arm moves by rotating its joints',
    'the scene is simulated by a physics engine', 'the simulation uses the mujoco physics engine',
    'the scene is built with the robosuite framework', 'the task comes from the libero benchmark family',
    'objects in the simulation are rigid bodies', 'gravity pulls every object down',
    'an object that is let go falls onto the surface under it', 'the table top is flat and level',
    'the camera images are square', 'the images are rendered by the simulator',
    'the lighting of the scene does not change during the episode', 'the robot receives its commands from a policy',
    'the policy chooses the next motions from the camera images and the text', 'each command moves the gripper a little',
    'commands are sent to the robot at a fixed rate', 'the controller moves the gripper in space and turns it',
    'the episode ends when the task is done or the time runs out', 'the task instruction is written in plain english',
    'the robot can lift objects off the table', 'the robot can put objects down on the table',
    'objects on the table stay where they are unless something moves them',
    'the robot does not see through solid objects', 'parts of the scene can be hidden from a camera by the arm',
    'the hand camera sees the area around the fingers', 'the fixed camera sees most of the table',
    'the arm is attached at the side of the table', 'the robot moves the gripper smoothly between commands',
    'contacts between objects are computed by the physics engine', 'friction keeps resting objects from sliding',
    'the gripper fingers are rigid', 'the simulation advances in small time steps', 'the same scene is reset at the start of every episode',
    'the starting positions of the objects vary between episodes', 'the robot starts every episode from a ready pose',
)


class Padder:
    """Observed facts about the task's other object (T1-T6), updated once per frame in order (as lmem_text.Memory)."""

    def __init__(self, task_no, scene):
        self.task_no = int(task_no)
        self.other = OTHER.get(self.task_no)
        if self.other is not None and self.other not in scene['objects']:
            raise LenError('task %d scene has no %s' % (self.task_no, self.other))
        self.plates = list(scene.get('plates') or [])
        self.now = []

    def update(self, rec):
        facts = []
        o = self.other
        if o is not None:
            w = OTHER_WORD[o]
            vis = rec['vis'][o]
            front, wrist = (vis[0] >= VIS_MIN_PX), (len(vis) > 1 and vis[1] >= VIS_MIN_PX)
            if front:
                u, v = float(rec['uv'][o][0]), float(rec['uv'][o][1])
                if 0 <= u <= 1 and 0 <= v <= 1:
                    facts.append('the %s is at <%d, %d> in the front image' % (w, int(round(v * 255)), int(round(u * 255))))
                facts.append('the front camera sees the %s' % w)
            else:
                facts.append('the front camera does not see the %s at the moment' % w)
            facts.append('the hand camera sees the %s' % w if wrist else 'the hand camera does not see the %s at the moment' % w)
            if front or wrist:
                rel = {tuple(r) for r in rec['rel']}
                if any(('on', o, p) in rel for p in self.plates):
                    facts.append('the %s stands on a plate' % w)
                facts.append('the robot is holding the %s' % w if o in set(rec['held']) else 'the robot is not holding the %s' % w)
        self.now = facts

    def facts(self):
        return list(self.now)


_COST = {}


def lpad_prompt(ipm_prompt, other_facts, task_no, episode, frame, count, target=TARGET):
    """The I+PM prompt, then 'facts: ' + facts while the whole prompt stays within target pi0.5 tokens (count: the
    whole-prompt counter, BOS and trailing newline included). Facts are taken from a hash-seeded shuffle of the pool
    (the other object's observed facts, the scene's type facts, the setup facts), reshuffled when used up; a fact's cost
    is its own count less the two framing tokens plus one for the separator, then the result is counted exactly."""
    split_prompt(ipm_prompt)
    pool = list(other_facts) + [f for t in TYPES[int(task_no)] for f in TYPE_FACTS[t]] + list(SETUP_FACTS)
    rng = random.Random(_h('lmem-Lpad', episode, frame))
    base = ipm_prompt + '\nfacts: '
    est = count(base + 'none')
    if est > target:
        raise LenError('the I+PM prompt alone passes the target')
    chosen, order = [], []
    while True:
        if not order:
            order = pool[:]
            rng.shuffle(order)
        f = order[0]
        c = _COST.get(f)
        if c is None:
            c = _COST[f] = count(f) - 1
        if est + c > target - 2:
            break
        chosen.append(order.pop(0))
        est += c
    text = base + '. '.join(chosen)
    while count(text) > target:
        chosen.pop()
        text = base + '. '.join(chosen)
    return text


def module_sha256():
    with open(__file__, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()
