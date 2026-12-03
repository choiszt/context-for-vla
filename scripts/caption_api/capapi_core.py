#!/usr/bin/env python3
"""LLM rewrites of the caption templates: templates, prompts, checks (Context-for-VLA).

Format axis L (docs/naming.md): L2 / L4 = the same information in about 2x / 4x the
PaliGemma (pi0.5) tokens; training factor "several phrasings": same-length paraphrases (a training set and a held-out set
for the test-time "unseen phrasing" probes). Same design as the earlier slot-template pipeline (scripts/caption_gen/): the LLM only
rewrites slot TEMPLATES, the program fills the values back, and every rewrite is checked by program:

  slots      the rewrite has exactly the template's slots, each once, in the same order, no stray braces;
  lexical    no new numbers / number words, colours, direction words, negation, time order (unless the unit is a
             sequence), modal / judgement / memory / visibility words (field-specific allowances), entity nouns equal,
             status words neither flipped, added nor dropped, no restating (caption_slots word lists, extended);
  decode     on every test fill: caption_slots.decode_facts of the filled original and of the filled rewrite agree
             (coordinates, numbers, colours in order; number words, directions, entities, status, negation as sets),
             and the slot values are recovered from the filled rewrite by a regex of the rewritten skeleton;
  length     PaliGemma tokens of the filled rewrite = ratio x tokens of the filled original, +- max(10 %, 1 token)
             (ratio 2 / 4 for L2 / L4, 1 for paraphrases), at the template's most frequent fill (all fills recorded).

Nothing here talks to the API; requests are JSONL rows (id, messages, meta) run by a separate request runner, which
holds the credentials. Only templates, slot descriptions, neutral example values and neutral framing leave the machine.
"""
from __future__ import annotations

import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import collections
import hashlib
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
sys.path.insert(0, str(ROOT / 'scripts/caption_gen'))
import caption_slots as cs  # noqa: E402

VERSION = 'capapi-v1-20261018'
OUT = ROOT / 'runs/caption-gen-20261018'
ENV_ABBR = {'robomme': 'mme', 'robocasa': 'rc', 'libero': 'lib'}

# ------------------------------------------------------------------------------------------------ slot kinds
NUM_WORDS = ('one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve')
ORD_WORDS = ('first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth')
MME_COLORS = ('red', 'green', 'blue', 'yellow', 'purple', 'orange', 'white', 'black')
KINDS = {  # kind -> (description for the prompt, value regex for slot recovery)
    'n': ('a count written in digits', r'\d+'),
    'color': ('a colour word', '|'.join(MME_COLORS)),
    'pos': ('a position in the front camera image, written <row, col>', r'<-?\d+, -?\d+>'),
    'num': ('a count written as a word (one, two, three ...)', '|'.join(NUM_WORDS)),
    'ord': ('an ordinal word (first, second, third ...)', '|'.join(ORD_WORDS)),
    'dir': ('a direction of the robot frame: forward, back, left, right, up or down', r'forward|back|left|right|up|down'),
    'cell': ('one of the four quarters of the front camera image: top left, top right, bottom left or bottom right',
             r'(?:top|bottom) (?:left|right)'),
    'obj': ('an object name without an article', r'.+?'),
    'np': ('a noun phrase that already includes its article, e.g. "the black bowl" or "a red cube"', r'.+?'),
    'items': ('a list of counted objects, e.g. "one blue cube" or "two red cubes and one green cube"', r'.+?'),
    'loc': ('a location phrase that already starts with "in" or "on"', r'(?:in|on) .+?'),
    'fixture': ('a kitchen fixture or appliance name', r'.+?'),
    'burner': ('a burner position, e.g. front left, rear right, center', r'.+?'),
    'rack': ('a toaster oven rack or tray, e.g. rack, top rack', r'(?:top |bottom )?(?:rack|tray)'),
    'dur': ('a duration, e.g. 1.5 s or 3+ s', r'\d+\.\d s|\d+\+ s'),
    'spouts': ('one or more faucet spout positions, e.g. left, center', r'(?:left|center|right)(?:, (?:left|center|right))*'),
    'when': ('either "after" or "before"', r'after|before'),
    'level': ('a rack level, e.g. "highest" or "second highest"', r'.+?'),
    'kind': ('a container kind, e.g. "meat" or "vegetable"', r'.+?'),
    'side': ('left or right', r'left|right'),
    'turn': ('clockwise or counterclockwise', r'clockwise|counterclockwise'),
    'end': ('an end of the peg: far or near', r'far|near'),
    'objs': ('one or more objects, each with its article or count word, e.g. "the red cube" or "the button and two '
             'blue cubes"', r'.+?'),
    'fixtures': ('a plural fixture noun, e.g. "cabinet doors" or "drawers"', r'.+?'),
    'burners': ('two or more burner positions joined by "and", e.g. "front left and rear right"', r'.+?'),
    'lever': ('a lever index, e.g. 0 or 1', r'\d+'),
    'move': ('one stick move of a pattern, e.g. forward-left', r'(?:forward|backward)(?:-(?:left|right))?|left|right'),
}
ARTICLE_KINDS = ('np', 'items', 'objs')   # values carry their own article / count word: no article before the slot
PREP_KINDS = ('loc',)                     # values start with in / on: no preposition before the slot
PH = re.compile(r'\{([a-z]+)(\d+)\}')


def slot_kind(name: str) -> str:
    return re.match(r'[a-z]+', name).group(0)


def placeholders(sk: str) -> list:
    return ['%s%s' % m.groups() for m in PH.finditer(sk)]


def fill(sk: str, values) -> str:
    values = list(values)
    if len(placeholders(sk)) != len(values):
        raise ValueError('slot/value count mismatch: %r %r' % (sk, values))
    it = iter(values)
    return PH.sub(lambda m: next(it), sk)


def template_id(env: str, content: str, field: str, sk: str) -> str:
    """Pilot ids carry the content; inventory ids (content=None) only env + field, so a unit serving several contents
    (a RoboMME step: current step C1 and remaining plan C2) is one template."""
    h = hashlib.sha1(('%s|%s|%s' % (env, field, sk)).encode()).hexdigest()[:8]
    return 'capi-%s-%s-%s' % (ENV_ABBR[env], (content or field).lower(), h)


def recover_regex(sk: str) -> re.Pattern:
    parts, last = [], 0
    for m in PH.finditer(sk):
        parts.append(re.escape(sk[last:m.start()]))
        parts.append('(%s)' % KINDS[slot_kind(m.group(1))][1])
        last = m.end()
    parts.append(re.escape(sk[last:]))
    return re.compile(''.join(parts), re.S)


def recover(sk: str, text: str):
    m = recover_regex(sk).fullmatch(text)
    return None if m is None else tuple(m.groups())


# ------------------------------------------------------------------------------------------------ field notes
# What each unit is, told to the rewriter (neutral wording; no project, benchmark or infrastructure names).
FIELD_NOTE = {
    'instruction': 'The task instruction given to a robot arm at the start of an episode (what it has to do).',
    'step': 'One step of a robot arm\'s task, written as a short command. The same rewrite is used for the step being '
            'carried out and for steps still to come, so do not anchor it in time (no "at this point", "now", '
            '"currently", "at the moment").',
    'goal': 'One goal of a robot arm\'s task: a target arrangement such as "<object> on <object>" or an action such as '
            '"open <object>". The same rewrite is used for a goal under way and for goals still to come, so do not '
            'anchor it in time (no "at this point", "now", "currently") and do not say whether it is done.',
    'motion': 'A primitive motion command for a robot arm (part of a short motion note such as "lower the gripper, '
              'then close the gripper").',
    'disp': 'The displacement note of a robot arm: how far and in which directions (forward / back, left / right, '
            'up / down, in the robot\'s own frame) it has to move to reach the object of its current step. Keep it a '
            'command and do not name what moves or what is reached unless the template does.',
    'progress': 'One item of the progress note of a robot arm: something it has completed so far in the current '
                'episode, a state change it caused, or a counter.',
    'memory': 'One item of the memory note of a robot arm: where an object was when the robot last saw it (it cannot '
              'see the object at the moment; do not mention that). A trailing "(closed)" means the place named in the '
              'note is closed now.',
    'status': 'One item of the status note of a robot arm: the current state of an object or appliance it can see '
              'right now.',
    'layout': 'One item of the layout note of a robot arm: where objects it can see right now are.',
    'robot': 'The robot state note: whether the gripper of the robot arm is open or closed and what it holds right now.',
}
FIELD_NOTE_ENV = {
    ('robomme', 'layout'): 'One item of the layout note of a robot arm: where objects it can see right now are, as one of '
                           'the four quarters of its front camera image (top left, top right, bottom left, bottom right) '
                           'or "outside the front view". Do not add the words camera, image or picture.',
    ('robocasa', 'layout'): 'One item of the layout note of a robot arm in a kitchen: where an object it can see right now '
                            'is, namely what it rests in or on (if given) and in which quarter of the robot\'s left camera '
                            'view it appears (top left, top right, bottom left, bottom right), or "outside the left view". '
                            'Do not add the words camera, image or picture.',
    ('libero', 'layout'): 'One item of the layout note of a robot arm: how two objects it can see right now are placed '
                          'relative to each other in its front camera image (near, above, below, left of, right of), or '
                          'that an object is outside the front view. Do not add the words camera, image or picture.',
    ('robocasa', 'status'): 'One item of the status note of a robot arm in a kitchen: the current state of a fixture or '
                            'appliance it can see right now (doors, burners, faucet, toaster levers, oven racks, power).',
    ('robocasa', 'instruction'): 'The task instruction given to a robot arm in a kitchen at the start of an episode.',
    ('robomme', 'progress'): 'One item of the progress note of a robot arm: actions it has completed so far in the '
                             'current episode, as counts or past-tense facts.',
    ('robomme', 'memory'): 'The memory note of a robot arm (or one item of it): facts it observed earlier, for example '
                           'in a video shown before it acted or before cubes were covered, that it cannot see at the '
                           'moment (do not mention that). A position <row, col> is the current position of that object '
                           'in the front camera image (do not add the words camera or image).',
    ('robocasa', 'progress'): 'One item of the progress note of a robot arm in a kitchen: something it has completed so far '
                              'in the current episode, a state change it caused, or a counter. Values are written without '
                              'articles ("put mug on tray").',
}


def field_note(t: dict) -> str:
    return FIELD_NOTE_ENV.get((t['env'], t['field'])) or FIELD_NOTE[t['field']]


COMMAND_FIELDS = ('instruction', 'step', 'goal', 'motion', 'disp')
STATE_FIELDS = ('status', 'layout', 'robot')
ALLOWED_EXTRA = {   # words of caption_slots' FORBIDDEN / NUMBER_WORDS / entity lists a rewrite of this field may add
    'instruction': {'task', 'tasks', 'instruction', 'instructions', 'goal', 'objective', 'you', 'your', 'need',
                    'needs', 'should', 'must', 'required', 'please', 'step', 'steps'},
    'step': {'step', 'task', 'instruction', 'instructed', 'you', 'your', 'need', 'needs', 'should', 'must', 'required',
             'please'},
    'goal': {'goal', 'task', 'step', 'instruction', 'need', 'needs', 'should', 'must', 'required', 'intended',
             'intend', 'desired'},
    'motion': {'you', 'your', 'need', 'needs', 'should', 'must', 'motion', 'step', 'instruction', 'instructed', 'task',
               'required', 'please', 'now', 'currently'},
    'disp': {'you', 'your', 'need', 'needs', 'should', 'must', 'instruction', 'instructed', 'task', 'required',
             'please', 'frame'},
    'progress': {'already', 'now', 'currently'},
    'memory': {'earlier', 'previously', 'last', 'seen', 'saw', 'see', 'visible', 'view', 'sight'},
    'status': {'now', 'currently', 'moment'},
    'layout': {'now', 'currently', 'moment'},
    'robot': {'now', 'currently', 'moment'},
}
ORDER_OK = set(cs.TEMPORAL_ORDER) | {'first', 'last', 'lastly', 'once', 'next', 'finally'}

# neutral framing idioms whose words would otherwise trip a word class (stand, far, out)
FRAME_IDIOMS = ('as things stand', 'as it stands', 'as matters stand', 'things stand', 'it stands', 'as far as',
                'so far as', 'carry out', 'carries out', 'carried out', 'carrying out', 'point in time',
                'at hand', 'take place', 'takes place', 'took place', 'taking place', 'set out', 'sets out',
                'setting out', 'spelled out', 'spells out', 'spelt out', 'laid out', 'lays out', 'point out',
                'points out', 'pointed out', 'turns out', 'turned out', 'work out', 'worked out', 'one another',
                'each other', 'ends up', 'end up', 'ended up', 'ending up')
# units shared by the current step (C1) and the remaining plan (C2) must not be anchored in time
TIME_ANCHORS = ('at this point', 'at this stage', 'at this moment', 'at the moment', 'at present', 'right now',
                'for now', 'currently', 'now', 'right away', 'immediately', 'at this time', 'presently', 'current')
TIME_NEUTRAL_FIELDS = ('step', 'goal')
_EXTRA_FORMS = [  # inflections caption_slots.STATUS_GROUPS lacks, per (group index, side)
    ((0, 0), {'opens'}), ((0, 1), {'shuts', 'shutting'}),
    ((1, 0), {'raises', 'raising'}), ((1, 1), {'lowers', 'lowering'}),
    ((2, 0), {'grasps', 'grasping', 'grabs', 'grabbing', 'takes', 'taking'}),
    ((2, 1), {'puts', 'putting', 'sets', 'setting', 'drops', 'dropping', 'releases', 'releasing', 'deposit',
              'deposits', 'depositing'}),
    ((3, 0), {'completes', 'completing', 'finishes', 'finishing', 'achieves', 'accomplishes'}),
]
STATUS_GROUPS = [[set(a), set(b)] for a, b in cs.STATUS_GROUPS]
for (gi, side), forms in _EXTRA_FORMS:
    STATUS_GROUPS[gi][side] |= forms
STATUS_GROUPS = [(a, b) for a, b in STATUS_GROUPS]


def strip_frames(text: str) -> str:
    t = ' ' + text + ' '
    for idi in FRAME_IDIOMS:
        t = re.sub(r'(?i)(?<![a-z])%s(?![a-z])' % re.escape(idi), ' ', t)
    return t


def status_words(text: str) -> set:
    t = cs._strip_idioms(strip_frames(PH.sub(' ', text)))
    for rx, rep in cs.PHRASAL:
        t = rx.sub(rep, t)
    t = re.sub(r'\b(putting|puts)\s+(?:it\s+|them\s+)?down\b', r'\1', t)
    ws = set(cs.WORD.findall(t))
    return {w for w in ws if any(w in a or w in b for a, b in STATUS_GROUPS)}


def fix_dirs(dirs: set, low: str, ordered: bool) -> set:
    dirs = set(dirs)
    if 'close' in dirs and not re.search(r'\bclose\s+to\b', low):
        dirs.discard('close')
    dirs.discard('lower')
    if ordered and 'next' in dirs and not re.search(r'\bnext\s+to\b', low):
        dirs.discard('next')
    return dirs


STOP = {'the', 'a', 'an', 'and', 'or', 'of', 'to', 'in', 'on', 'at', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
        'it', 'its', 'this', 'that', 'with', 'for', 'from', 'by', 'as', 'has', 'have', 'had', 'do', 'does', 'did', 'then',
        'so', 'than', 'there', 'here', 'which', 'who', 'what', 'where', 'when', 'into', 'onto', 'up', 'down', 'out', 'off',
        'not', 'no', 'one', 'them', 'they', 'their', 'all', 'each', 'both', 'cm'}
EXTRA_FORBIDDEN = {'purpose', 'purposes', 'i', 'me', 'my', 'mine', 'myself'}


def stem(w: str) -> str:
    for suf in ('ments', 'ment', 'ings', 'ing', 'ions', 'ion', 'ers', 'er', 'ed', 'es', 's'):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[:-len(suf)]
            break
    if len(w) >= 4 and w[-1] == w[-2]:
        w = w[:-1]
    w = w.rstrip('e') or w
    return w[:6]


def content_stems(text: str) -> collections.Counter:
    return collections.Counter(stem(w) for w in cs.words(strip_frames(PH.sub(' ', text)))
                               if len(w) >= 3 and w not in STOP)


def restated(sk: str, rewrite: str) -> list:
    """Content words of the template that the rewrite uses more often than the template (a fact said twice)."""
    o, r = content_stems(sk), content_stems(rewrite)
    return sorted(k for k, n in o.items() if r.get(k, 0) > n and k not in ('mov', 'go'))


ACTION_CLASSES = {   # synonyms within one class are interchangeable; different classes are different actions
    'pick': ('pick', 'picking', 'picked', 'grab', 'grabbing', 'take', 'taking', 'grasp', 'grasping', 'seize', 'collect'),
    'put': ('put', 'putting', 'place', 'placing', 'placed', 'set', 'setting', 'deposit', 'depositing', 'position'),
    'lift': ('lift', 'lifting', 'lifted', 'raise', 'raising', 'elevate'),
    'lower': ('lower', 'lowering', 'lowered', 'descend'),
    'press': ('press', 'pressing', 'pressed', 'depress', 'depressing'),
    'push': ('push', 'pushing', 'shove'),
    'close': ('close', 'closing', 'shut', 'shutting'),
    'open': ('open', 'opening'),
    'move': ('move', 'moving', 'moved', 'go', 'shift', 'travel'),
    'carry': ('carry', 'carrying', 'transport', 'transporting'),
    'stay': ('stay', 'staying', 'remain', 'remaining', 'hold', 'holding', 'keep'),
    'slide': ('slide', 'sliding'),
    'pull': ('pull', 'pulling'),
    'turn': ('turn', 'turning'),
    'insert': ('insert', 'inserting'),
    'hook': ('hook', 'hooking'),
}
ACTION_VERBS = {w: k for k, ws in ACTION_CLASSES.items() for w in ws}


def action_verbs(text: str) -> set:
    """Primitive action verbs of a command (motion primitives are distinct actions: push is not press, lift is not
    pick up); a rewrite of a motion / step / goal / displacement unit must keep exactly the template's set."""
    ws = cs.words(strip_frames(PH.sub(' ', text)))
    out = set()
    for i, w in enumerate(ws):
        v = ACTION_VERBS.get(w)
        if v is None:
            continue
        if v == 'close' and i + 1 < len(ws) and ws[i + 1] == 'to':
            continue                         # "close to": a spatial relation
        if v == 'turn' and i + 1 < len(ws) and ws[i + 1] in ('on', 'off'):
            v = 'turn ' + ws[i + 1]
        if v == 'push' and i + 1 < len(ws) and ws[i + 1] == 'down':
            v = 'press'                      # "push down" = press
        if v == 'stay' and w in ('holding', 'hold') and i + 1 < len(ws) and ws[i + 1] not in ('still', 'position'):
            continue                         # "holding the cube" is not "stay"
        out.add(v)
    return out


def ngrams(text: str, n: int) -> collections.Counter:
    ws = cs.words(PH.sub(' SLOT ', text))
    return collections.Counter(tuple(ws[i:i + n]) for i in range(len(ws) - n + 1) if 'slot' not in ws[i:i + n])


def repeated_ngram(text: str, n: int = 3, ref: str = '', allow: int = 1):
    """An n-gram the text repeats more often than the reference (the template) does (and more than `allow` times),
    or None."""
    r = ngrams(ref, n) if ref else collections.Counter()
    for g, k in ngrams(text, n).items():
        if k > max(allow, r.get(g, 0)):
            return ' '.join(g)
    return None


def is_ordered(field: str, sk: str) -> bool:
    if cs.unit_ordered(sk):
        return True
    return field == 'instruction' and bool(re.search(r'(?i)\b(then|first|finally|once)\b', sk))


# ------------------------------------------------------------------------------------------------ lexicon
_VOCAB = {}


def env_vocab(env: str) -> list:
    """Object / fixture names of an environment (for the entity lexicon): RoboCasa asset categories and fixture nouns,
    LIBERO entity names, RoboMME object kinds."""
    if env in _VOCAB:
        return _VOCAB[env]
    words = []
    if env == 'robocasa':
        for fn in ('rc_objects.jsonl', 'rc_fixtures.jsonl'):
            p = ROOT / 'runs/caption-gen-20261011/assets/asset_list' / fn
            if p.exists():
                for line in open(p):
                    d = json.loads(line)
                    for c in (d.get('categories') or [d.get('category')]) + (d.get('fixture_types') or []):
                        if c:
                            words.append(str(c).replace('_', ' '))
        words += ['cabinet', 'drawer', 'microwave', 'fridge', 'freezer', 'stove', 'burner', 'sink', 'faucet', 'counter',
                  'toaster', 'oven', 'dishwasher', 'coffee machine', 'kettle', 'tupperware', 'colander', 'lemonade',
                  'pastry', 'pastries', 'croissant', 'jam', 'lettuce', 'waffle', 'skin', 'spout', 'basin', 'lunch',
                  'lunches', 'vegetables', 'utensil', 'glasses', 'bowls', 'bottles', 'plastics', 'condiment', 'shaker',
                  'straw', 'dispenser', 'lever', 'timer', 'door', 'doors', 'rack', 'tray', 'scale', 'board']
    elif env == 'libero':
        sys.path.insert(0, str(ROOT / 'scripts'))
        import ladder_text as lt
        words += list(lt.NAMES.values())
        for ov in lt.OVERRIDES.values():
            words += list(ov.values())
        words += ['caddy', 'compartment', 'stove', 'microwave', 'drawer', 'cabinet', 'basket', 'plate', 'rack', 'shelf']
    elif env == 'robomme':
        words += ['cube', 'container', 'button', 'target', 'bin', 'peg', 'box', 'stick', 'block', 'video', 'table',
                  'pattern', 'path', 'area', 'areas']
    _VOCAB[env] = words
    return words


def build_lexicon(extra_words=()) -> set:
    lex = set(cs.ENTITY_BASE)
    skip = cs.DIRECTION_WORDS | cs.NUMBER_WORDS | cs.COLOR_WORDS | {
        'the', 'a', 'an', 'of', 'and', 'in', 'on', 'with', 'for', 'to', 'its', 'it', 'larger', 'smaller', 'turn', 'open',
        'close', 's', 'is', 'are', 'off', 'out', 'up', 'down', 'partly', 'highest', 'lowest', 'wide', 'non', 'electric',
        'sweet', 'canned', 'boxed', 'frozen', 'fresh', 'sliced', 'whole', 'glazed', 'digital', 'french', 'by', 'side',
        'bottom', 'top', 'meat', 'vegetable', 'highlighted', 'other', 'set', 'stand', 'holder', 'piece', 'pieces',
        'large', 'small', 'mini', 'big', 'tall', 'short', 'long', 'round', 'square', 'flat', 'thin', 'plain', 'mixed',
        'assorted', 'cut', 'raw', 'cooked', 'dried', 'ground', 'whole', 'type', 'types', 'style', 'can', 'cans'}
    for v in extra_words:
        for w in re.findall(r'[a-z]+', str(v).lower()):
            if w not in skip and len(w) > 2:
                lex.add(w)
    return lex


def _norm_words(text):
    return cs.words(PH.sub(' ', text))


def profile(text: str, lex: set, ordered: bool) -> dict:
    t = strip_frames(PH.sub(' ', text))
    ws = cs.words(t)
    low = ' ' + cs._strip_idioms(t) + ' '
    ent = {cs._lemma(w, lex) for w in ws}
    dirs = fix_dirs({w for w in ws if w in cs.DIRECTION_WORDS}, low, ordered)
    return {
        'words': set(ws), 'digits': re.findall(r'\d+', t),
        'numwords': {w for w in ws if w in cs.NUMBER_WORDS}, 'colors': {w for w in ws if w in cs.COLOR_WORDS},
        'dirs': dirs, 'neg': {w for w in ws if w in cs.NEGATION} | ({"n't"} if "n't" in low else set()),
        'order': {w for w in ws if w in cs.TEMPORAL_ORDER}, 'forbidden': {w for w in ws if w in cs.FORBIDDEN},
        'entities': {w for w in ent if w in lex}, 'restate': {p for p in cs.RESTATE if p in low},
    }


def template_allow(t: dict) -> set:
    a = set(ALLOWED_EXTRA.get(t['field'], set()))
    if t['field'] == 'memory' and '(closed)' in t['skeleton']:
        a |= {'now', 'currently'}
    if t['field'] == 'disp' and t['env'] == 'libero':
        a |= {'gripper'}
    if t['env'] == 'robocasa':
        a |= {'kitchen'}      # every RoboCasa note is about a kitchen (the field notes say so): no information
    return a


def ok_nouns(field: str) -> set:
    s = set(cs.ALWAYS_OK_NOUNS) | {'arm', 'place'}
    if field in COMMAND_FIELDS:
        s |= {'step'}
    return s | (ALLOWED_EXTRA.get(field, set()) & cs.ENTITY_BASE)


def check_lexical(t: dict, rewrite: str, lex: set) -> list:
    """Template-level rules for one rewritten skeleton of template t ([] = pass)."""
    sk, field = t['skeleton'], t['field']
    ordered = is_ordered(field, sk)
    bad = []
    if not rewrite or not rewrite.strip():
        return ['empty']
    if '\n' in rewrite:
        bad.append('newline')
    want, got = placeholders(sk), placeholders(rewrite)
    if got != want:
        bad.append('slots:%s!=%s' % (','.join(got), ','.join(want)))
    if re.search(r'[{}]', PH.sub('', rewrite)):
        bad.append('stray-brace')
    if re.search(r'(?i)^\s*(progress|memory|status|layout|robot|subgoal|next|motion|displacement|action)\s*:', rewrite):
        bad.append('field-label')
    if re.search(r'["“”]', rewrite):
        bad.append('quotes')
    for m in PH.finditer(rewrite):
        k = slot_kind(m.group(1))
        before = rewrite[:m.start()]
        if k in ARTICLE_KINDS and re.search(r'(?i)\b(the|a|an|its|their)\s+$', before):
            bad.append('article-before-%s' % m.group(0))
        if k in PREP_KINDS and re.search(r'(?i)\b(in|on|into|onto|inside|at|to|from|within)\s+$', before):
            bad.append('preposition-before-%s' % m.group(0))
    if re.search(r'(?i)\b(the|a|an)\s+(the|a|an)\b', PH.sub('X', rewrite)):
        bad.append('double-article')
    o, r = profile(sk, lex, ordered), profile(rewrite, lex, ordered)
    allow = template_allow(t) | (ORDER_OK if ordered else set())
    if r['digits']:
        bad.append('digits:%s' % ','.join(r['digits']))
    new_num = r['numwords'] - o['numwords'] - allow
    if new_num:
        bad.append('number-words:%s' % ','.join(sorted(new_num)))
    if r['colors'] - o['colors']:
        bad.append('colors:%s' % ','.join(sorted(r['colors'] - o['colors'])))
    if r['dirs'] != o['dirs']:
        bad.append('directions:+%s-%s' % (','.join(sorted(r['dirs'] - o['dirs'])), ','.join(sorted(o['dirs'] - r['dirs']))))
    if r['neg'] and not o['neg']:
        bad.append('negation:%s' % ','.join(sorted(r['neg'])))
    if o['neg'] and not r['neg']:
        bad.append('negation-dropped')
    if not ordered and (r['order'] - o['order']):
        bad.append('time-order:%s' % ','.join(sorted(r['order'] - o['order'])))
    forb = {w for w in r['forbidden'] - o['words'] - allow
            if not (len(w) >= 6 and any(len(x) >= 6 and x[:5] == w[:5] for x in o['words']))}   # inflections
    if forb:
        bad.append('forbidden:%s' % ','.join(sorted(forb)))
    okn = ok_nouns(field) | (template_allow(t) & {'gripper', 'frame', 'kitchen'})
    new_ent, lost_ent = r['entities'] - o['entities'] - okn, o['entities'] - r['entities'] - okn
    if new_ent:
        bad.append('new-entities:%s' % ','.join(sorted(new_ent)))
    if lost_ent:
        bad.append('lost-entities:%s' % ','.join(sorted(lost_ent)))
    ostat, rstat = status_words(sk), status_words(rewrite)
    for gi, (a, b) in enumerate(STATUS_GROUPS):
        oa, ob = bool(ostat & a), bool(ostat & b)
        ra, rb = rstat & a, rstat & b
        if gi == 3 and (field == 'progress' or ordered) and not ob:
            ra = set()   # a progress item is something done; in a sequence "once that is done" only orders the steps
        if oa and not ob and rb:
            bad.append('status-flip:%s' % ','.join(sorted(rb)))
        if ob and not oa and ra:
            bad.append('status-flip:%s' % ','.join(sorted(ra)))
        if not oa and not ob and (ra or rb) and not o['neg']:
            bad.append('status-added:%s' % ','.join(sorted(ra | rb)))
        if (oa and not ra) or (ob and not rb):
            bad.append('status-dropped:%s' % ','.join(sorted(ostat & (a | b))))
    if re.search(r'\b(turned|turn|is|are) on\b', sk) and not re.search(r'\bon\b', PH.sub(' ', rewrite)):
        bad.append('status-dropped:on')
    for w in cs.EXACT_STATUS:
        if (w in o['words']) != (w in r['words']):
            bad.append('status-%s' % w)
    if r['restate']:
        bad.append('restate:%s' % ','.join(sorted(r['restate'])))
    if word_count(sk) < 12:
        rep = repeated_ngram(rewrite, 3, sk)
    else:   # long units (instructions): a repeated subject such as "the robot arm" is natural; flag longer repeats
        rep = repeated_ngram(rewrite, 4, sk, allow=2)
    if rep:
        bad.append('repetition:%s' % rep)
    rs = restated(sk, rewrite)
    if rs:
        bad.append('restate-words:%s' % ','.join(rs))
    ef = (set(cs.WORD.findall(PH.sub(' ', rewrite).lower())) & EXTRA_FORBIDDEN) - o['words']
    if ef:
        bad.append('forbidden:%s' % ','.join(sorted(ef)))
    if field in ('motion', 'step', 'goal'):
        ov, rv = action_verbs(sk), action_verbs(rewrite)
        if ov != rv:
            bad.append('action-verbs:%s->%s' % (','.join(sorted(ov)), ','.join(sorted(rv))))
    if field in TIME_NEUTRAL_FIELDS:
        low = ' ' + PH.sub(' ', rewrite).lower() + ' '
        hits = [a for a in TIME_ANCHORS if re.search(r'(?<![a-z])%s(?![a-z])' % re.escape(a), low)
                and not re.search(r'(?<![a-z])%s(?![a-z])' % re.escape(a), ' ' + sk.lower() + ' ')]
        if hits:
            bad.append('time-anchor:%s' % ','.join(hits))
    return bad


def check_decode(t: dict, rewrite: str, lex: set, fills) -> list:
    """Filled original vs filled rewrite on every test fill: decoded facts equal and slot values recovered."""
    bad = []
    rx_ok = recover(t['skeleton'], fill(t['skeleton'], fills[0])) == tuple(fills[0]) if fills else False
    ordered = is_ordered(t['field'], t['skeleton'])
    okn = ok_nouns(t['field']) | (template_allow(t) & {'gripper', 'frame', 'kitchen'})
    for vals in fills:
        vals = tuple(vals)
        a, b = fill(t['skeleton'], vals), fill(rewrite, vals)
        fa, fb = cs.decode_facts(t['env'], strip_frames(a), lex), cs.decode_facts(t['env'], strip_frames(b), lex)
        for k in ('coords', 'numbers', 'colors'):
            if fa[k] != fb[k]:
                bad.append('%s:%s->%s' % (k, fa[k], fb[k]))
        allow = template_allow(t) | (ORDER_OK if ordered else set())
        extra_nw = set(fb['number_words']) - set(fa['number_words']) - allow
        if extra_nw:
            bad.append('number_words:+%s' % ','.join(sorted(extra_nw)))
        da = fix_dirs(set(fa['directions']), ' ' + a.lower() + ' ', ordered)
        db = fix_dirs(set(fb['directions']), ' ' + b.lower() + ' ', ordered)
        if da != db:
            bad.append('directions:%s->%s' % (sorted(da), sorted(db)))
        ea, eb = set(fa['entities']) - okn, set(fb['entities']) - okn
        if ea != eb:
            bad.append('entities:+%s-%s' % (','.join(sorted(eb - ea)), ','.join(sorted(ea - eb))))
        if fb['negation'] and not fa['negation']:
            bad.append('negation:%s' % ','.join(fb['negation']))
        if rx_ok:
            got = recover(rewrite, b)
            if got != vals:
                bad.append('recover:%s' % (list(got) if got else None))
    return sorted(set(bad))


# ------------------------------------------------------------------------------------------------ length
_PALI = None


def pali():
    global _PALI
    if _PALI is None:
        _PALI = cs.PaliCounter()
    return _PALI


def tol(target: float) -> float:
    return max(0.1 * target, 1.0)


def length_info(t: dict, rewrite: str, ratio: float, fills) -> list:
    """[(fill index, orig tokens, rewrite tokens, target, within)] for every fill."""
    pc = pali()
    out = []
    for i, vals in enumerate(fills):
        o = pc(fill(t['skeleton'], vals))
        n = pc(fill(rewrite, vals))
        tg = ratio * o
        out.append((i, o, n, round(tg, 2), abs(n - tg) <= tol(tg) + 1e-9))
    return out


def normalize(text: str, field: str, orig: str) -> str:
    t = str(text).strip()
    t = re.sub(r'^\s*(?:\d+[.)]|[-*•])\s+', '', t)
    t = t.strip().strip('"“”\'`').strip()
    t = re.sub(r'\s+', ' ', t)
    if field == 'instruction':
        t = t.rstrip(' ;,:')
        if orig.rstrip().endswith('.') and not t.endswith('.'):
            t += '.'
        if not orig.rstrip().endswith('.'):
            t = t.rstrip('.')
        if orig[:1].islower() and t[:1].isupper() and t[1:2].islower():
            t = t[0].lower() + t[1:]
        if orig[:1].isupper() and t[:1].islower():
            t = t[0].upper() + t[1:]
        return t
    t = t.rstrip(' .;,:')
    if len(t) > 1 and t[0].isupper() and t[1].islower() and not orig[:1].isupper():
        t = t[0].lower() + t[1:]
    return t


# ------------------------------------------------------------------------------------------------ prompts
SYSTEM = """You rewrite short notes that a robot system gives to a robot arm controller: task instructions, step commands, motion and displacement commands, and state notes (what has been done so far, remembered facts, the current state of objects, where objects are, the gripper state). The rewrites are used to study how the length and the wording of such notes affect the controller, so adding, dropping or changing any information ruins the data.

You receive a TEMPLATE: a note in which concrete values were replaced by slots in curly braces such as {n1}, {color1}, {obj1}. The request says what each slot stands for and gives example values. A program later fills your rewrite with the same values.

Hard rules. A program checks every rewrite and discards it if any rule is broken.
1. Slots: copy every slot exactly ({n1} stays {n1}); each slot exactly once and in the same order as in the template. Never add, drop, repeat, rename or reorder slots, never write words inside the braces, never write example values instead of slots.
2. No new information. Do not add: objects, places, parts, tools or body parts; colours; numbers or number words (one, two, first, second, once, twice, both, all, each, every, several, only, last, total); directions or spatial words (left, right, top, bottom, front, back, side, near, far, above, below, over, under, behind, next to, inside, outside, around, away, toward, up, down) unless the template has exactly that word; a time order (then, after, before, first, finally, next) unless the template already lists things in order; reasons, purposes, manner or quality (carefully, gently, slowly, correctly, successfully), plans, predictions or advice; words about seeing, remembering or time (visible, seen, shown, remember, still, again, already, earlier) unless the template or the note type implies them; statements about the note itself (that something is or is not visible, is remembered, is done or not done).
3. Keep all information: keep every content word of the template or use an exact synonym; never negate; never turn open into closed, on into off, picked up into put down, pressed into not pressed, done into remaining, or the reverse. Keep a command a command and a statement a statement.
4. Say each thing once: no restating, no "in other words", "that is", "namely", no "again", "same", "another" unless the template has them.
5. The text must read correctly for every listed value of each slot (articles, singular or plural). If the values of a slot already start with "the" or "a" or a count word, put no article before that slot; if they start with "in" or "on", put no preposition before it.
6. Plain English, one line per rewrite: no lists, labels, quotation marks or markdown. Digits only inside slots.

Make text longer only with fuller wording and neutral phrases that carry no information: complete sentences with an explicit subject ("the robot has ...", "it is the case that ..."), passive or descriptive forms of the same verb, and neutral framing such as "as things stand", "as recorded", "the step to carry out here is to ...", "the instruction is to ...". Write natural, fluent English and vary the wording between rewrites: do not talk about the note itself ("this note", "the note says"), and do not repeat a phrase or stack many framing phrases in one rewrite. Count words exactly: a slot counts as one word."""

EXAMPLES = {  # (template, rewrite) pairs shown in length requests; filled in by calibrate_examples() at build time
    2.0: [],
    4.0: [],
}


def word_count(sk: str) -> int:
    return len(PH.sub('X', sk).split())


def slot_lines(t: dict) -> list:
    lines = []
    fills = [f for f, _ in t['fills']]
    for j, name in enumerate(placeholders(t['skeleton'])):
        vals = list(dict.fromkeys(f[j] for f in fills))[:4]
        lines.append('- {%s}: %s; example values: %s' % (name, t.get('slot_desc', {}).get(name) or
                                                        KINDS[slot_kind(name)][0],
                                                        ', '.join('"%s"' % v for v in vals)))
    return lines


def target_words(t: dict, ratio: float, tpw: float) -> float:
    """Words (slots as one word) a rewrite needs so that, filled with the template's most frequent fill, it has
    ratio x the PaliGemma tokens of the filled original."""
    pc = pali()
    vals = t['fills'][0][0]
    o = pc(fill(t['skeleton'], vals))
    s = sum(pc(v) for v in vals)
    n = len(vals)
    need = max(1.0, ratio * o - s)
    return n + need / tpw


def spread(center: float, k: int, width: float = 0.2) -> list:
    if k == 1:
        return [max(1, int(round(center)))]
    fs = [1 - width / 2 + width * i / (k - 1) for i in range(k)]
    return [max(1, int(round(center * f))) for f in fs]


def length_messages(t: dict, ratio: float, k: int, tpw: float, feedback: str = '') -> list:
    center = target_words(t, ratio, tpw)
    targets = spread(center, k)
    fills = [f for f, _ in t['fills']][:2]
    order = ('The template lists things in time order; keep that order.' if is_ordered(t['field'], t['skeleton'])
             else 'The template states no time order; do not add one.')
    parts = [
        'Note type: %s' % field_note(t),
        'Template: "%s"' % t['skeleton'],
        ('Slots:\n' + '\n'.join(slot_lines(t))) if placeholders(t['skeleton']) else 'Slots: none.',
        'The note filled with example values: ' + '; '.join('"%s"' % fill(t['skeleton'], f) for f in fills),
        order,
        'The template has %d words (each slot counts as one word). Write %d different rewrites, each about %g times as '
        'long as the original note, with exactly these word counts (each slot counts as one word): %s.' % (
            word_count(t['skeleton']), k, ratio, ', '.join(str(x) for x in targets)),
    ]
    ex = EXAMPLES.get(ratio) or []
    if ex:
        parts.append('Examples of the kind of lengthening wanted (other notes, not this one):\n' + '\n'.join(
            '- "%s" (%d words) -> "%s" (%d words)' % (a, word_count(a), b, word_count(b)) for a, b in ex))
    if feedback:
        parts.append(feedback)
    parts.append('Reply with a JSON object: {"rewrites": ["...", "..."]} holding exactly %d rewrites in the order of the '
                 'word counts above.' % k)
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': '\n'.join(parts)}], targets


def para_messages(t: dict, k: int, avoid=(), purpose='train') -> list:
    fills = [f for f, _ in t['fills']][:2]
    w = word_count(t['skeleton'])
    lo, hi = max(1, int(math.floor(w * 0.9))), int(math.ceil(w * 1.1))
    if hi - lo < 2:
        lo, hi = max(1, w - 1), w + 1
    order = ('The template lists things in time order; keep that order.' if is_ordered(t['field'], t['skeleton'])
             else 'The template states no time order; do not add one.')
    parts = [
        'Note type: %s' % field_note(t),
        'Template: "%s"' % t['skeleton'],
        ('Slots:\n' + '\n'.join(slot_lines(t))) if placeholders(t['skeleton']) else 'Slots: none.',
        'The note filled with example values: ' + '; '.join('"%s"' % fill(t['skeleton'], f) for f in fills),
        order,
        'Write %d paraphrases of the template: the same information in different words and sentence structure, about '
        'as long as the original (%d words; each paraphrase %d to %d words, each slot counting as one word). Each '
        'paraphrase must differ in wording from the template and from the others; synonyms and reordering of '
        'clauses are welcome as long as the slots stay in their original order.' % (k, w, lo, hi),
    ]
    if avoid:
        parts.append('These paraphrases already exist; every new one must be worded differently from all of them:\n' +
                     '\n'.join('- "%s"' % a for a in avoid))
    parts.append('Reply with a JSON object: {"rewrites": ["...", "..."]} holding exactly %d paraphrases.' % k)
    return [{'role': 'system', 'content': SYSTEM.replace('Make text longer only with', 'When text must be longer, use')},
            {'role': 'user', 'content': '\n'.join(parts)}]


def parse_rewrites(content: str) -> list:
    t = (content or '').strip()
    if t.startswith('```'):
        t = re.sub(r'^```[a-zA-Z]*\n?', '', t)
        t = re.sub(r'\n?```\s*$', '', t)
    try:
        d = json.loads(t[t.find('{'):t.rfind('}') + 1])
        r = d.get('rewrites')
        if isinstance(r, list):
            return [str(x) for x in r if isinstance(x, (str, int, float))]
    except Exception:  # noqa: BLE001
        pass
    return []


# ------------------------------------------------------------------------------------------------ scoring
def score_candidate(t: dict, raw: str, ratio: float, lex: set) -> dict:
    rw = normalize(raw, t['field'], t['skeleton'])
    fills = [f for f, _ in t['fills']]
    lexb = check_lexical(t, rw, lex)
    decb = check_decode(t, rw, lex, fills) if not any(b.startswith('slots') for b in lexb) else ['skipped:slots']
    li = length_info(t, rw, ratio, fills) if not any(b.startswith('slots') for b in lexb) else []
    len_ok_top = bool(li) and li[0][4]
    frac = (sum(1 for x in li if x[4]) / len(li)) if li else 0.0
    return {'raw': raw, 'rewrite': rw, 'lexical': lexb, 'decode': decb, 'slots_ok': not any(
        b.startswith('slots') or b == 'stray-brace' for b in lexb),
        'len': [list(x) for x in li], 'len_ok_top': len_ok_top, 'len_frac': round(frac, 3),
        'ratio_top': round(li[0][2] / li[0][1], 3) if li else None,
        'accepted': not lexb and not decb and len_ok_top}


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    tmp.replace(path)


def read_jsonl(path: Path) -> list:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def sha256_file(p) -> str:
    return cs.sha256_file(p)


# ------------------------------------------------------------------------------------------------ batched requests
def template_block(t: dict) -> list:
    fills = [f for f, _ in t['fills']][:2]
    order = ('The template lists things in time order; keep that order.' if is_ordered(t['field'], t['skeleton'])
             else 'The template states no time order; do not add one.')
    return ['Note type: %s' % field_note(t), 'Template: "%s" (%d words; a slot counts as one word)' % (
        t['skeleton'], word_count(t['skeleton'])),
            ('Slots:\n' + '\n'.join(slot_lines(t))) if placeholders(t['skeleton']) else 'Slots: none.',
            'Filled with example values: ' + '; '.join('"%s"' % fill(t['skeleton'], f) for f in fills), order]


def batch_len_messages(items, k: int, tpw: float, width: float = 0.2):
    """items: [(key, template, ratios, feedback or '')] -> (messages, {(key, ratio): word targets})."""
    blocks, plan = [], {}
    for key, t, ratios, fb in items:
        lines = ['### %s' % key] + template_block(t)
        for r in ratios:
            targets = spread(target_words(t, r, tpw), k, width)
            plan[(key, r)] = targets
            lines.append('x%g: write %d different rewrites, each about %g times as long as the original, with exactly '
                         'these word counts (a slot counts as one word): %s.' % (r, k, r, ', '.join(map(str, targets))))
        if fb:
            lines.append(fb)
        blocks.append('\n'.join(lines))
    ex = []
    for r in sorted({r for _, _, rs, _ in items for r in rs}):
        ex += ['- x%g: "%s" (%d words) -> "%s" (%d words)' % (r, a, word_count(a), b, word_count(b))
               for a, b in EXAMPLES.get(r) or []]
    head = ('Rewrite each template below as asked. Every rewrite keeps all slots of its template (same order, each '
            'once), adds no information and loses none.')
    if ex:
        head += '\nExamples of the kind of lengthening wanted (other notes, not these):\n' + '\n'.join(ex)
    keys = [key for key, _, _, _ in items]
    shape = ', '.join('"%s": {%s}' % (key, ', '.join('"x%g": [...]' % r for r in rs)) for key, _, rs, _ in items)
    tail = ('Answer every template (%d templates; a long answer is expected). Reply with one JSON object: {%s}, each list '
            'holding exactly %d rewrites in the order of its word counts.' % (len(items), shape, k))
    user = head + '\n\n' + '\n\n'.join(blocks) + '\n\n' + tail
    schema = {'type': 'object', 'additionalProperties': False, 'required': keys, 'properties': {
        key: {'type': 'object', 'additionalProperties': False, 'required': ['x%g' % r for r in rs],
              'properties': {'x%g' % r: {'type': 'array', 'items': {'type': 'string'}} for r in rs}}
        for key, _, rs, _ in items}}
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}], plan, keys, schema


def batch_para_messages(items, k: int):
    """items: [(key, template, avoid list)] -> messages. Same-length paraphrases."""
    blocks = []
    for key, t, avoid in items:
        w = word_count(t['skeleton'])
        lo, hi = max(1, int(math.floor(w * 0.9))), int(math.ceil(w * 1.1))
        if hi - lo < 2:
            lo, hi = max(1, w - 1), w + 1
        lines = ['### %s' % key] + template_block(t) + [
            'Write %d paraphrases: the same information in different words and sentence structure, each %d to %d words '
            '(a slot counts as one word), each worded differently from the template and from the others.' % (k, lo, hi)]
        if avoid:
            lines.append('These paraphrases already exist; every new one must be worded differently from all of them:\n'
                         + '\n'.join('- "%s"' % a for a in avoid))
        blocks.append('\n'.join(lines))
    head = ('Paraphrase each template below as asked. A paraphrase keeps all slots of its template (same order, each '
            'once), adds no information, loses none, and is about as long as the template; synonyms and reordered '
            'clauses are welcome as long as the slots keep their order.')
    shape = ', '.join('"%s": [...]' % key for key, _, _ in items)
    tail = ('Answer every template (%d templates). Reply with one JSON object: {%s}, each list holding exactly %d '
            'paraphrases.' % (len(items), shape, k))
    sysmsg = SYSTEM.replace('Make text longer only with fuller wording', 'If a paraphrase needs extra words, use fuller '
                            'wording')
    keys = [key for key, _, _ in items]
    schema = {'type': 'object', 'additionalProperties': False, 'required': keys,
              'properties': {key: {'type': 'array', 'items': {'type': 'string'}} for key in keys}}
    return [{'role': 'system', 'content': sysmsg}, {'role': 'user', 'content': head + '\n\n' + '\n\n'.join(blocks) +
             '\n\n' + tail}], keys, schema


def parse_batch(content: str) -> dict:
    t = (content or '').strip()
    if t.startswith('```'):
        t = re.sub(r'^```[a-zA-Z]*\n?', '', t)
        t = re.sub(r'\n?```\s*$', '', t)
    try:
        d = json.loads(t[t.find('{'):t.rfind('}') + 1])
    except Exception:  # noqa: BLE001
        return {}
    return d if isinstance(d, dict) else {}


FEEDBACK_HINT = {
    'too-short': 'Earlier rewrites of this template came out too short: reach the word counts with neutral framing '
                 '(for example "the step that the robot has to perform here is to ...", "as things stand, it is the case '
                 'that ...", "as recorded at this point, ..."), never by restating or explaining the content.',
    'too-long': 'Earlier rewrites of this template came out too long: keep to the word counts.',
    'new-entities': 'Earlier rewrites added nouns that are not in the template (%s): use no new nouns.',
    'forbidden': 'Earlier rewrites used words that add meaning (%s): avoid them.',
    'directions': 'Earlier rewrites added or dropped spatial words (%s): keep exactly the template\'s spatial words.',
    'time-anchor': 'Earlier rewrites anchored the step in time (%s): do not.',
    'status': 'Earlier rewrites changed or added action / state words (%s): keep the template\'s verbs.',
    'negation': 'Earlier rewrites added or dropped a negation: keep it exactly.',
    'repetition': 'Earlier rewrites repeated a phrase: say everything once.',
    'restate-words': 'Earlier rewrites said the same thing twice (repeating %s): mention each object and action once '
                     'and lengthen only with neutral framing.',
    'meta': 'Earlier rewrites framed the note (%s): no framing at all, lengthen inside the sentence.',
    'appearance': 'Earlier rewrites added appearance words (%s): add none.',
    'manner': 'Earlier rewrites added manner or degree words (%s): add none.',
    'outside-span': 'Earlier rewrites added their extra words before or after the note: put them inside the sentence '
                    '(fuller verb phrases, words that spell out the slots, a relative clause).',
    'action-verbs': 'Earlier rewrites changed or added action verbs (%s): keep exactly the template\'s actions.',
    'number-words': 'Earlier rewrites added number words (%s): add none.',
    'article': 'Earlier rewrites put an article or preposition before a slot whose values already include one.',
    'time-order': 'Earlier rewrites added a time order (%s): add none.',
}


FEEDBACK_HINT_IN = {
    'too-short': 'Earlier rewrites of this template came out too short: reach the word counts inside the sentence, with '
                 'fuller verb phrases, words that spell out each slot and a relative clause, never with framing.',
    'restate-words': 'Earlier rewrites repeated the same words (%s): use synonyms and fuller verb phrases instead of '
                     'repeating words, and do not repeat colour or count words.',
    'repetition': 'Earlier rewrites repeated a phrase: use different words for a restatement.',
    'colors': 'Earlier rewrites repeated or added a colour word: mention each colour exactly as often as the template.',
}


def feedback_text(cands: list, mode: str = '') -> str:
    """Hints from the rejection reasons of a template's earlier candidates (for a retry request)."""
    reasons = collections.Counter()
    words = collections.defaultdict(collections.Counter)
    short = long_ = 0
    for c in cands:
        for b in c.get('lexical', []) + c.get('insentence', []) + [x for x in c.get('decode', [])
                                                                    if not x.startswith('skipped')]:
            head, _, rest = b.partition(':')
            key = ('status' if head.startswith('status') else 'article' if head.startswith(('article', 'preposition'))
                   else 'negation' if head.startswith('negation') else head)
            if key == 'time-anchor':
                words[key][rest] += 1
                reasons[key] += 1
                continue
            reasons[key] += 1
            for w in re.findall(r'[a-z]+', rest)[:3]:
                words[key][w] += 1
        if c.get('ratio_top') and c.get('target_ratio'):
            if c['ratio_top'] < 0.9 * c['target_ratio']:
                short += 1
            elif c['ratio_top'] > 1.1 * c['target_ratio']:
                long_ += 1
    out = []
    hints = dict(FEEDBACK_HINT, **FEEDBACK_HINT_IN) if mode == 'in' else FEEDBACK_HINT
    if short > long_ and short >= 2:
        out.append(hints['too-short'])
    elif long_ > short and long_ >= 2:
        out.append(hints['too-long'])
    for key, _ in reasons.most_common(3):
        h = hints.get(key)
        if h:
            out.append(h % ', '.join(w for w, _ in words[key].most_common(4)) if '%s' in h else h)
    return ' '.join(out)


# ------------------------------------------------------------------------------------------------ expansion (eval)
JOINERS = {   # list joiners scaled with the length level (PaliGemma tokens 1 / 2 / 4 and 2 / 4 / 8)
    '; ': {'L1': '; ', 'L2': '; and ', 'L4': '; and also, '},
    ', then ': {'L1': ', then ', 'L2': ', and after that ', 'L4': ', and after that has happened, '},
}


def fill_signature(t: dict, values) -> str:
    parts = []
    for name, v in zip(placeholders(t['skeleton']), values):
        parts.append(re.sub(r'\d', 'd', v) if slot_kind(name) in ('n', 'pos', 'dur', 'lever') else v)
    return '\x1f'.join(parts)


def choose_candidate(entry: dict, variant: str, values):
    """Index of the accepted candidate a fill uses: exact fill signature, else the candidate closest to the target for
    the nearest total slot length among the recorded fills, else the default."""
    sel = (entry.get('select') or {}).get(variant) or {}
    sig = fill_signature(entry, values)
    if sig in sel:
        return sel[sig]
    keyed = (entry.get('select_len') or {}).get(variant) or {}
    if keyed:
        n = sum(len(v) for v in values)
        best = min(keyed, key=lambda k: (abs(int(k) - n), int(k)))
        return keyed[best]
    return (entry.get('default') or {}).get(variant, 0)


def unit_rewrite(entry: dict, variant: str, values) -> str:
    cands = (entry.get('variants') or {}).get(variant) or []
    if not cands:
        return None
    i = choose_candidate(entry, variant, values)
    i = i if 0 <= int(i) < len(cands) else 0
    return fill(cands[int(i)]['text'], values)


# ================================================================================ in-sentence pass (L2i / L4i)
# The first pass reached 2x / 4x mostly with neutral framing preambles ("the step that the robot is instructed to
# perform ... is to", "it is the case that"), close to a constant prefix. The second pass must lengthen INSIDE the
# sentence: fuller verb phrases with the same verbs or exact synonyms, neutral words that spell out what a slot refers
# to ("the item {obj1}"), relative clauses that restate the same subject or action. Checked by the same rules plus:
META_PATTERNS = [
    r'\binstruct', r'\bthe steps?\b', r'\bthis step\b', r'\bstep that\b', r'\bthe task\b', r'\btask (?:is|that|for|it)\b',
    r'\bit is (?:indeed |also )?the case\b', r'\bis the case\b', r'\bin this case\b', r'\bspecif', r'\bas stated\b',
    r'\bstated\b', r'\bcurrent state\b', r'\bstate (?:is|of things|of affairs)\b', r'\bthings stand\b',
    r'\bas (?:it|they) stands?\b', r'\brecord', r'\bat this (?:point|stage|moment|time)\b', r'\bat present\b',
    r'\bat the moment\b', r'\bin terms of\b', r'\bwith (?:regard|respect) to\b', r'\bas far as\b', r'\bnote\b',
    r'\bthe following\b', r'\bwhat the robot\b', r'\bthe robot (?:is|has|needs|must|should) to\b',
    r'\b(?:you|the robot) (?:should|must|need|needs)\b', r'\brequire', r'\bplease\b', r'\bgo ahead\b', r'\bthe action\b',
    r'\bgoal\b', r'\bthe aim\b', r'\bobjective\b', r'\bsituation\b', r'\baffairs\b', r'\bdescri', r'\bit is true\b',
    r'\bcarr(?:y|ies|ied|ying) out\b', r'\bperform', r'\bnoted\b', r'\blogged\b', r'\bentry\b', r'\bexpress',
    r'\bwording\b', r'\bphras', r'\bas (?:given|listed|written|shown)\b', r'\bhere\b', r'\bconcern', r'\bin question\b',
    r'\bindicat', r'\bcondition\b', r'\bin the course of\b', r'\bas part of\b']
META_RX = [re.compile(p) for p in META_PATTERNS]
APPEARANCE_WORDS = {
    'small', 'smaller', 'large', 'larger', 'big', 'bigger', 'tiny', 'little', 'huge', 'tall', 'short', 'long', 'wide',
    'narrow', 'round', 'square', 'rectangular', 'flat', 'thin', 'thick', 'heavy', 'shiny', 'metal', 'metallic',
    'plastic', 'wooden', 'ceramic', 'soft', 'hard', 'smooth', 'rough', 'bright', 'dark', 'pale', 'transparent',
    'colored', 'coloured', 'striped', 'spotted', 'empty', 'full', 'hollow', 'solid', 'sturdy', 'fragile', 'new', 'old',
    'clean', 'dirty', 'hot', 'cold', 'warm', 'wet', 'dry', 'fresh', 'cubic', 'cylindrical', 'circular', 'shaped'}
MANNER_WORDS = {
    'fully', 'completely', 'entirely', 'tightly', 'firmly', 'gently', 'carefully', 'slowly', 'quickly', 'gradually',
    'slightly', 'partially', 'halfway', 'securely', 'precisely', 'exactly', 'smoothly', 'steadily', 'straight',
    'directly', 'immediately', 'safely', 'properly', 'neatly', 'firm', 'tight', 'gentle', 'careful', 'all the way'}
OUTSIDE_MAX = 0.5          # at most half of the added words before the first / after the last content anchor


def _wordlist(text: str) -> list:
    t = PH.sub(lambda m: ' __%s__ ' % m.group(0)[1:-1], text.lower())
    return re.findall(r"__[a-z]+\d+__|[a-z]+(?:'[a-z]+)?", t)


SPAN_SAME = {'push': 'press'}      # for the span measure only (the action-verb rule still keeps push and press apart)


def _anchor_key(w: str):
    if w.startswith('__'):
        return w
    if w in STOP or len(w) < 3:
        return None
    if w in ACTION_VERBS:
        v = ACTION_VERBS[w]
        return 'v:' + SPAN_SAME.get(v, v)
    for gi, (a, b) in enumerate(STATUS_GROUPS):
        if w in a:
            return 's:%d:a' % gi
        if w in b:
            return 's:%d:b' % gi
    return stem(w)


def outside_fraction(sk: str, rewrite: str):
    """(fraction of the added words that lie before the first / after the last content anchor, n anchors of the
    template). Anchors: slots, and words whose stem (or action-verb class) is one of the template's content words."""
    ow, rw = _wordlist(sk), _wordlist(rewrite)
    keys = {k for k in (_anchor_key(w) for w in ow) if k}
    if not keys:
        return 0.0, 0

    def span(ws):
        idx = [i for i, w in enumerate(ws) if _anchor_key(w) in keys]
        if not idx:
            return len(ws)
        return idx[0] + (len(ws) - 1 - idx[-1])
    added = len(rw) - len(ow)
    if added <= 0:
        return 0.0, len(keys)
    return max(0.0, (span(rw) - span(ow)) / added), len(keys)


def prefix5(text: str) -> str:
    return ' '.join(_wordlist(re.sub(r'\{[a-z]+\d+\}', '{s}', text))[:5])


def check_insentence(t: dict, rewrite: str) -> list:
    """Extra rules of the in-sentence pass: no meta / framing phrases, no appearance or manner words that the template
    does not have, added words mostly inside the content span."""
    bad = []
    low_rw = ' ' + PH.sub(' ', rewrite).lower() + ' '
    low_sk = ' ' + PH.sub(' ', t['skeleton']).lower() + ' '
    for rx in META_RX:
        if rx.search(low_rw) and not rx.search(low_sk):
            bad.append('meta:' + rx.pattern.replace('\\b', '')[:30])
            break
    rws, sks = set(cs.WORD.findall(low_rw)), set(cs.WORD.findall(low_sk))
    ap = sorted((rws & APPEARANCE_WORDS) - sks)
    if ap:
        bad.append('appearance:%s' % ','.join(ap))
    mn = sorted((rws & MANNER_WORDS) - sks)
    if mn or ('all the way' in low_rw and 'all the way' not in low_sk):
        bad.append('manner:%s' % ','.join(mn or ['all the way']))
    frac, nk = outside_fraction(t['skeleton'], rewrite)
    if nk >= 2 and frac > OUTSIDE_MAX:
        bad.append('outside-span:%.2f' % frac)
    return bad


SYSTEM_IN = """You lengthen short notes that a robot system gives to a robot arm controller (task instructions, step commands, motion and displacement commands, and state notes). The longer notes are used to study how the length of a note affects the controller, so adding, dropping or changing any information ruins the data.

You receive a TEMPLATE: a note in which concrete values were replaced by slots in curly braces such as {n1}, {color1}, {obj1}. A program later fills your rewrite with the same values.

Lengthen INSIDE the sentence, never around it:
- fuller verb phrases with the same verb or an exact synonym ("put {obj1} {loc1}" -> "put {obj1} down so that it ends up {loc1}"; "lift" -> "lift it up and raise it");
- neutral words that spell out what a slot refers to ("{obj1}" -> "the item {obj1}", "{pos1}" -> "the position {pos1}", "{n1} times" -> "{n1} separate times");
- relative clauses or appositions that restate the same subject, object or action in other words ("the gripper, the part of the arm that grips things, is open"); restating the same fact once in other words is allowed, also through its opposite ("open, not closed");
- vary the wording and the sentence structure from rewrite to rewrite, and start each rewrite with the note's own content (its subject, its verb or its object), not with an introduction.

Forbidden: any framing or preamble or tail around the note, such as "the instruction is", "the step that", "the task is to", "it is the case that", "in this case", "as specified", "the current state is that", "as things stand", "as recorded", "at this point", "in terms of", "with regard to", "please", "go ahead", "the robot has to"; any word about the note itself.

Hard rules. A program checks every rewrite and discards it if any rule is broken.
1. Slots: copy every slot exactly ({n1} stays {n1}); each slot exactly once and in the same order as in the template.
2. No new information: no new objects, places, parts of objects, tools or body parts; no colours, sizes, shapes, materials or other appearance words; no numbers or number words (one, two, first, both, all, each, only, last); no directions or spatial words (left, right, top, bottom, front, back, side, near, far, above, below, over, under, behind, inside, outside, around, away, toward, up, down) unless the template has exactly that word; no manner or degree (carefully, gently, slowly, fully, tightly, firmly, slightly); no time order unless the template already lists things in order; no reasons, purposes, plans or advice; no words about seeing, remembering or time unless the template or note type implies them.
3. Keep all information: keep every content word of the template or use an exact synonym; never negate; never turn open into closed, on into off, picked up into put down, pressed into not pressed, push into press, or the reverse; keep a command a command and a statement a statement; keep the template's action verbs (or exact synonyms) and add no other actions.
4. The text must read correctly for every listed value of each slot. If the values of a slot already start with "the" or "a" or a count word, put no article before that slot; if they start with "in" or "on", put no preposition before it.
5. Plain English, one line per rewrite, no lists, labels, quotation marks or markdown; digits only inside slots. Count words exactly: a slot counts as one word."""

IN_EXAMPLES = []    # (template, rewrite) pairs that pass the checks; filled by capapi_run


def batch_len_messages_in(items, k: int, tpw: float, width: float = 0.2):
    """Batched in-sentence length requests (same shape and schema as batch_len_messages)."""
    blocks, plan = [], {}
    for key, t, ratios, fb in items:
        lines = ['### %s' % key] + template_block(t)
        for r in ratios:
            targets = spread(target_words(t, r, tpw), k, width)
            plan[(key, r)] = targets
            lines.append('x%g: write %d different rewrites, each about %g times as long as the original, with exactly '
                         'these word counts (a slot counts as one word): %s.' % (r, k, r, ', '.join(map(str, targets))))
        if fb:
            lines.append(fb)
        blocks.append('\n'.join(lines))
    head = ('Lengthen each template below inside the sentence, as described. Every rewrite keeps all slots of its '
            'template (same order, each once), adds no information, loses none, and has no framing around it.')
    if IN_EXAMPLES:
        head += '\nExamples of the kind of lengthening wanted (other notes, not these):\n' + '\n'.join(
            '- "%s" (%d words) -> "%s" (%d words)' % (a, word_count(a), b, word_count(b)) for a, b in IN_EXAMPLES)
    keys = [key for key, _, _, _ in items]
    shape = ', '.join('"%s": {%s}' % (key, ', '.join('"x%g": [...]' % r for r in rs)) for key, _, rs, _ in items)
    tail = ('Answer every template (%d templates; a long answer is expected). Reply with one JSON object: {%s}, each list '
            'holding exactly %d rewrites in the order of its word counts.' % (len(items), shape, k))
    schema = {'type': 'object', 'additionalProperties': False, 'required': keys, 'properties': {
        key: {'type': 'object', 'additionalProperties': False, 'required': ['x%g' % r for r in rs],
              'properties': {'x%g' % r: {'type': 'array', 'items': {'type': 'string'}} for r in rs}}
        for key, _, rs, _ in items}}
    return [{'role': 'system', 'content': SYSTEM_IN}, {'role': 'user', 'content': head + '\n\n' + '\n\n'.join(blocks) +
             '\n\n' + tail}], plan, keys, schema


_COUNTERS = {}


def family_counters():
    """PaliGemma (pi0.5), Eagle (GR00T) and Hy tokenizers for reporting the lengths in each family."""
    if not _COUNTERS:
        import glob as _g
        _COUNTERS['paligemma'] = pali()
        eagle = _g.glob(str(ROOT / 'third_party/Isaac-GR00T-n16/**/Eagle-Block2A-2B-v2'), recursive=True)
        try:
            _COUNTERS['eagle'] = cs.HFCounter(Path(eagle[0]) if eagle else cs.EAGLE_DIR, 'eagle')
        except Exception:  # noqa: BLE001
            pass
        try:
            _COUNTERS['hy'] = cs.HFCounter(cs.HY_DIR, 'hy')
        except Exception:  # noqa: BLE001
            pass
    return _COUNTERS


def family_ratios(t: dict, rewrite: str) -> dict:
    vals = t['fills'][0][0]
    o, r = fill(t['skeleton'], vals), fill(rewrite, vals)
    return {name: round(c(r) / max(1, c(o)), 3) for name, c in family_counters().items()}


RESTATE_CONNECTORS = ('in other words', 'that is to say', 'i.e.', 'namely', 'which means', 'meaning', 'means',
                      'that is,')
GENERIC_NOUNS_IN = {'area', 'region', 'part', 'portion', 'state', 'status', 'spot', 'amount', 'distance', 'direction'}
DIR_OPPOSITE = {'inside': 'outside', 'outside': 'inside', 'above': 'below', 'below': 'above', 'left': 'right',
                'right': 'left', 'top': 'bottom', 'bottom': 'top', 'front': 'back', 'back': 'front', 'near': 'far',
                'far': 'near', 'up': 'down', 'down': 'up', 'forward': 'backward', 'backward': 'forward'}


def neutralize_restatement(sk: str, rewrite: str) -> str:
    """In-sentence pass: a restatement through the opposite state or direction ('open, not closed', 'outside the view,
    not inside it') and restatement connectors ('meaning', 'in other words') carry no new fact. They are removed before
    the lexical / decode checks; everything else is checked as usual."""
    low_sk = ' ' + PH.sub(' ', sk).lower() + ' '
    skw = set(cs.WORD.findall(low_sk))
    sides = set()
    for gi, (a, b) in enumerate(STATUS_GROUPS):
        if skw & a and not skw & b:
            sides |= b
        if skw & b and not skw & a:
            sides |= a
    opp = {DIR_OPPOSITE[w] for w in skw if w in DIR_OPPOSITE} - skw
    t = rewrite
    for w in sorted(sides | opp | {'within'} if 'outside' in skw else sides | opp, key=len, reverse=True):
        t = re.sub(r'(?i),?\s*\b(?:but\s+|and\s+)?(?:not|never|no longer)\s+(?:(?:at\s+all|any\s+longer|in\s+any\s+way)\s+)?'
                   r'(?:being\s+|be\s+|in\s+the\s+|the\s+)?%s\b' % re.escape(w), ' ', t)
    for conn in RESTATE_CONNECTORS:
        if conn not in low_sk:
            t = re.sub(r'(?i)\b%s\b' % re.escape(conn.rstrip(',')), ' ', t)
    return re.sub(r'\s+', ' ', t).strip()


def score_candidate_in(t: dict, raw: str, ratio: float, lex: set) -> dict:
    """score_candidate plus the in-sentence rules. Restatement is allowed: one extra
    use of each template content word, one repeat of a 3-word phrase, restatement connectors, and restating a state or
    direction through its negated opposite; generic nouns (area, part, state, distance ...) may be added."""
    c = score_candidate(t, raw, ratio, lex)
    rw = c['rewrite']
    neutral = neutralize_restatement(t['skeleton'], rw)
    if neutral != rw and C_SLOTS_OK(t, neutral):
        c2 = score_candidate(t, neutral, ratio, lex)
        lexb = c2['lexical']
        decb = c2['decode']
    else:
        lexb, decb = c['lexical'], c['decode']
    keep = []
    for b in lexb:
        head = b.split(':')[0]
        if head in ('restate-words', 'repetition', 'restate'):
            continue
        if head in ('new-entities', 'lost-entities'):
            ws = set(b.split(':', 1)[1].split(',')) - GENERIC_NOUNS_IN
            if not ws:
                continue
            b = '%s:%s' % (head, ','.join(sorted(ws)))
        if head == 'forbidden':
            ws = set(b.split(':', 1)[1].split(',')) - {'means', 'meaning', 'until'}
            if not ws:
                continue
            b = 'forbidden:%s' % ','.join(sorted(ws))
        keep.append(b)
    decb = [b for b in decb if not (b.startswith('entities:') and not (set(re.findall(r'[a-z]+', b.split(':', 1)[1]))
                                                                        - GENERIC_NOUNS_IN - {'entities'}))]
    rs = restated_n(t['skeleton'], rw, extra=1)
    if rs:
        keep.append('restate-words:%s' % ','.join(rs))
    rep = repeated_ngram(rw, 3, t['skeleton'], allow=2)
    if rep:
        keep.append('repetition:%s' % rep)
    lexb = keep
    c['decode'] = decb
    ins = check_insentence(t, rw)
    c['lexical'] = lexb
    c['insentence'] = ins
    frac, nk = outside_fraction(t['skeleton'], c['rewrite'])
    c['outside_frac'] = round(frac, 3)
    c['anchors'] = nk
    c['prefix5'] = prefix5(c['rewrite'])
    c['accepted'] = not lexb and not c['decode'] and c['len_ok_top'] and not ins
    if c['slots_ok']:
        c['family_ratio'] = family_ratios(t, c['rewrite'])
    return c


def C_SLOTS_OK(t, text):
    return placeholders(text) == placeholders(t['skeleton'])


def restated_n(sk: str, rewrite: str, extra: int = 0) -> list:
    o, r = content_stems(sk), content_stems(rewrite)
    return sorted(k for k, n in o.items() if r.get(k, 0) > n + extra and k not in ('mov', 'go'))
