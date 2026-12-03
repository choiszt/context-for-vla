#!/usr/bin/env python3
"""Slot templates for "same facts, longer text" rewrites of the VLA context text (Context-for-VLA).

Pure text transform of the prompts the existing generators already produce; nothing here reads a simulator, and the
generators (robomme_context.py, robocasa_context.py, ladder_text.py) are not changed.

  prompt  --parse_prompt-->  instruction + fields (progress / memory / scene / holding ...)
  field   --field_units-->   units; a unit = (field, skeleton with slots, slot values), e.g.
                             ("progress", "lifted {n1} containers", ("2",)); fill(skeleton, values) == unit text
  rewrite --check_rewrite--> a rewritten skeleton (same slots, same order, each once) passes the lexical rules
  expand  --expand_prompt--> every unit replaced by a rewrite of its skeleton (chosen per unit by PaliGemma length),
                             units re-joined with a length-scaled joiner, labels and instruction unchanged
  decode  --decode_facts-->  key values of a text (coordinates, numbers, colours, directions, entity words, status
                             words, negation); compare_facts() must find no difference between original and rewrite

Units (one per item of the generators' own lists):
  robomme   progress: every "; " item.  memory: every "; " item of the 4 unmask tasks; otherwise the whole field
            (lists with a prefix: "pattern in the video: ...", "in the video: ..., then ...", "highlighted cubes: ...").
            Slots: pos <r, c>, n (digits), color, move (PatternLock), side/turn (RouteStick), end/side (InsertPeg).
  robocasa  progress and memory: every "; " item, matched to one of the generator's item formats.
            Slots: obj, loc ("in X" / "on X"), fixture, burner, rack, dur, spouts, n.
  libero    scene: every "; " fact; progress: the "done - ..." and "remaining - ..." clauses; holding: whole field.
            Slots: obj, rel, state, goal (relation goal), action (action goal); values keep their "the".
Slots are positional: every occurrence gets its own slot, numbered per kind in reading order.

Length: a unit rewrite targets ratio * tokens(original unit); joiners are scaled the same way ("; " -> "; and " ->
"; and also, "), so the rewritten field is about ratio * the original field.  Tolerance max(10 % of the target,
1 token) per field and tokenizer (PaliGemma = pi0.5, Eagle = GR00T N1.6, Hy).  Which accepted rewrite (or, for the
rule control, which frame plan) a unit uses is a lookup on (template, variant, fill signature) stored in the table,
chosen when the table is built so that the most fills pass for all three tokenizers; expand_prompt() therefore needs
no tokenizer and reproduces the training text exactly at evaluation.
"""
from __future__ import annotations

import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

VERSION = 'caption-slots-v1'
NONE = 'none'
RATIOS = {'x2': 2.0, 'x4': 4.0}
LENGTHS = tuple(RATIOS)
STYLES = ('s0', 's1', 's2')
ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
PALIGEMMA_MODEL = ROOT / 'cache/big_vision/paligemma_tokenizer.model'
EAGLE_DIR = Path('/tmp/context-vla-groot-n16-20261003/Isaac-GR00T/gr00t/model/modules/nvidia/Eagle-Block2A-2B-v2')
HY_DIR = ROOT / 'weights/Hy-Embodied-0.5-VLA-UMI'

# condition -> (release prompts path stem relative to ROOT, fields)
RELEASES = {
    'libero': {
        'L4': ('datasets/ladder-20260926-v3/prompts-L4', ('scene',)),
        'L5': ('datasets/ladder-20260926-v3/prompts-L5', ('scene', 'progress', 'holding')),
    },
    'robomme': {
        'I+PM': ('datasets/w1-robomme-20260929/prompts-I+PM', ('progress', 'memory')),
        'I+P': ('datasets/w1-robomme-20260929/prompts-I+P', ('progress',)),
        'I+M': ('datasets/w1-robomme-20260929/prompts-I+M', ('memory',)),
        'I+PM-nc': ('datasets/w4-robomme-nocoord-20261003/prompts-I+PM-nc', ('progress', 'memory')),
        'I+M-nc': ('datasets/w4-robomme-nocoord-20261003/prompts-I+M-nc', ('memory',)),
    },
    'robocasa': {
        'I+PM': ('datasets/w1-robocasa-20260929/prompts-I+PM', ('progress', 'memory')),
        'I+P': ('datasets/w1-robocasa-20260929/prompts-I+P', ('progress',)),
        'I+M': ('datasets/w1-robocasa-20260929/prompts-I+M', ('memory',)),
    },
}
EPISODES = {'libero': 'datasets/ladder-20260926-v3/episodes.json',
            'robomme': 'datasets/w1-robomme-20260929/episodes.json',
            'robocasa': 'datasets/w1-robocasa-20260929/episodes.json'}
ENV_ABBR = {'libero': 'lib', 'robomme': 'mme', 'robocasa': 'rc'}
FIELD_ABBR = {'progress': 'p', 'memory': 'm', 'scene': 's', 'done': 'dn', 'remaining': 'rm', 'holding': 'h'}

SLOT_KINDS = {
    'n': 'a count, written in digits',
    'color': 'a colour word',
    'pos': 'a position in the current front camera image, written <row, col>',
    'move': 'one stick move of a pattern, e.g. forward-left',
    'side': 'left or right',
    'turn': 'clockwise or counterclockwise',
    'end': 'an end of the peg: far or near',
    'obj': 'an object name',
    'loc': 'a location phrase that already starts with "in" or "on", e.g. "in basket", "on dining table"',
    'fixture': 'a kitchen fixture or appliance, e.g. microwave, toaster oven',
    'burner': 'a burner position, e.g. front left',
    'rack': 'a toaster oven rack or tray, e.g. rack, top rack',
    'dur': 'a duration, e.g. 1.5 s or 3+ s',
    'spouts': 'one or more faucet spout positions, e.g. left, center',
    'rel': 'a spatial relation in the front camera image: near, above, below, left of or right of',
    'state': 'a state: open, closed, partly open, on or off',
    'goal': 'a goal of the form "<object> in/on <place>"; it already starts with "the"',
    'action': 'an action goal, e.g. "open the middle drawer", "turn on the stove"',
}
FIELD_NOTES = {
    ('robomme', 'progress'): 'One item of the "progress" note of a robot: actions it has completed so far in the current '
                             'episode, as counts or past-tense facts.',
    ('robomme', 'memory'): 'The "memory" note of a robot (or one item of it): facts it observed earlier, for example in a '
                           'video shown before it acted or before cubes were covered, that it cannot see now. A '
                           'position <row, col> is the current position of that object in the front camera image.',
    ('robocasa', 'progress'): 'One item of the "progress" note of a robot in a kitchen: something it has completed so '
                              'far, a fixture state change it caused, or a history counter.',
    ('robocasa', 'memory'): 'One item of the "memory" note of a robot in a kitchen: where an object was when the robot '
                            'last saw it; the object is not visible now. "(closed)" means that container is closed now.',
    ('libero', 'scene'): 'One fact of the "scene" note of a robot: the current spatial relation of two objects in the '
                         'front camera image, or the current state of an object or appliance.',
    ('libero', 'done'): 'The "done" part of the progress note of a robot: the goals of its current task that are '
                        'satisfied right now ("none" means no goal is satisfied).',
    ('libero', 'remaining'): 'The "remaining" part of the progress note of a robot: the goals of its current task that '
                             'are not satisfied right now ("none" means every goal is satisfied).',
    ('libero', 'holding'): 'The "holding" note of a robot: what it is holding in its gripper right now ("nothing" means '
                           'it holds nothing).',
}
# Field joiners: the generators join items with "; ".  Scaled so that the joiner keeps the ratio
# (PaliGemma: "; " -> 1 token, "; and " -> 2, "; and also, " -> 4).
JOINERS = {'x1': '; ', 'x2': '; and ', 'x4': '; and also, '}


class ParseError(ValueError):
    pass


@dataclass(frozen=True)
class Unit:
    field: str        # progress | memory | scene | done | remaining | holding
    skeleton: str     # text with slots {kind<i>}
    values: tuple     # slot values in slot (reading) order

    @property
    def text(self) -> str:
        return fill(self.skeleton, self.values)


PH = re.compile(r'\{([a-z]+)(\d+)\}')


def placeholders(skeleton: str) -> list:
    return ['%s%s' % m.groups() for m in PH.finditer(skeleton)]


def slot_kind(name: str) -> str:
    return re.match(r'[a-z]+', name).group(0)


def fill(skeleton: str, values) -> str:
    values = list(values)
    names = placeholders(skeleton)
    if len(names) != len(values):
        raise ParseError('slot/value count mismatch: %r %r' % (skeleton, values))
    it = iter(values)
    return PH.sub(lambda m: next(it), skeleton)


def template_id(env: str, field: str, skeleton: str) -> str:
    h = hashlib.sha1(('%s|%s|%s' % (env, field, skeleton)).encode()).hexdigest()[:8]
    return '%s-%s-%s' % (ENV_ABBR[env], FIELD_ABBR[field], h)


def _slotify(text: str, finders) -> tuple:
    """finders: [(kind, regex, group)]; earlier finders win on overlap.  -> (skeleton, values)."""
    if '{' in text or '}' in text:
        raise ParseError('braces in source text: %r' % (text,))
    spans = []
    for kind, rx, grp in finders:
        for m in rx.finditer(text):
            s, e = m.span(grp)
            if s < 0 or any(s < te and ts < e for ts, te, _, _ in spans):
                continue
            spans.append((s, e, kind, m.group(grp)))
    spans.sort()
    out, last, counts, values = [], 0, {}, []
    for s, e, kind, v in spans:
        counts[kind] = counts.get(kind, 0) + 1
        out.append(text[last:s])
        out.append('{%s%d}' % (kind, counts[kind]))
        values.append(v)
        last = e
    out.append(text[last:])
    return ''.join(out), tuple(values)


def _fullmatch_units(text: str, field: str, patterns) -> Unit:
    """patterns: [(regex, kinds)]; the first fullmatch wins; groups become slots in order."""
    for rx, kinds in patterns:
        m = rx.fullmatch(text)
        if not m:
            continue
        if len(kinds) != len(m.groups()):
            raise ParseError('pattern kinds mismatch for %r' % (rx.pattern,))
        out, last, counts, values = [], 0, {}, []
        for g, kind in enumerate(kinds, start=1):
            s, e = m.span(g)
            counts[kind] = counts.get(kind, 0) + 1
            out.append(text[last:s])
            out.append('{%s%d}' % (kind, counts[kind]))
            values.append(m.group(g))
            last = e
        out.append(text[last:])
        return Unit(field, ''.join(out), tuple(values))
    raise ParseError('no %s item format matches %r' % (field, text))


# ------------------------------------------------------------------------------------------------------- RoboMME
MME_COLORS = ('red', 'green', 'blue', 'yellow', 'purple', 'orange', 'white', 'black')
RX_POS = re.compile(r'<-?\d+, -?\d+>')
RX_NUM = re.compile(r'(?<![\w.])\d+(?![\w.])')
RX_MME_COLOR = re.compile(r'\b(?:%s)\b' % '|'.join(MME_COLORS))
MME_FINDERS = [('pos', RX_POS, 0), ('n', RX_NUM, 0), ('color', RX_MME_COLOR, 0),
               ('end', re.compile(r'grasping the (far|near) end'), 1),
               ('side', re.compile(r'from the (left|right) side of the box'), 1)]
MME_PATTERN_PREFIX = 'pattern in the video: '
MME_PATH_PREFIX = 'path in the video: '
RX_ROUTE = re.compile(r'(left|right) target (clockwise|counterclockwise)')
RX_MOVE = re.compile(r'(?:forward|backward)(?:-(?:left|right))?|left|right')


def mme_units(field: str, value: str) -> list:
    if value == NONE:
        return [Unit(field, NONE, ())]
    if field == 'progress':
        items = value.split('; ')
    elif field == 'memory':
        items = value.split('; ') if 'cube was hidden under the container' in value else [value]
    else:
        raise ParseError('robomme has no field %r' % field)
    return [mme_unit(field, it) for it in items]


def mme_unit(field: str, item: str) -> Unit:
    if field == 'memory' and item.startswith(MME_PATTERN_PREFIX):
        moves = item[len(MME_PATTERN_PREFIX):].split(', ')
        if not all(RX_MOVE.fullmatch(m) for m in moves):
            raise ParseError('PatternLock memory %r' % item)
        return Unit(field, MME_PATTERN_PREFIX + ', '.join('{move%d}' % (i + 1) for i in range(len(moves))), tuple(moves))
    if field == 'memory' and item.startswith(MME_PATH_PREFIX):
        parts = item[len(MME_PATH_PREFIX):].split(', ')
        sk, vals = [], []
        for i, p in enumerate(parts, start=1):
            m = RX_ROUTE.fullmatch(p)
            if not m:
                raise ParseError('RouteStick memory %r' % item)
            sk.append('{side%d} target {turn%d}' % (i, i))
            vals += [m.group(1), m.group(2)]
        return Unit(field, MME_PATH_PREFIX + ', '.join(sk), tuple(vals))
    return Unit(field, *_slotify(item, MME_FINDERS))


# ------------------------------------------------------------------------------------------------------ RoboCasa
_DUR = r'(\d+\.\d s|\d+\+ s)'
RC_PROGRESS = [(re.compile(p), k) for p, k in [
    (r'(\d+) earlier steps', ('n',)),
    (r'ran water at every spout position', ()),
    (r'turned on water', ()),
    (r'turned off water', ()),
    (r'turned on (.+) burner', ('burner',)),
    (r'turned off (.+) burner', ('burner',)),
    (r'pushed down (.+) lever', ('fixture',)),
    (r'(.+) lever popped up', ('fixture',)),
    (r'slid (.+) ((?:top |bottom )?(?:rack|tray)) out', ('fixture', 'rack')),
    (r'slid (.+) ((?:top |bottom )?(?:rack|tray)) in', ('fixture', 'rack')),
    (r'water ran at spout ((?:left|center|right)(?:, (?:left|center|right))*)', ('spouts',)),
    (r'set (.+) timer', ('fixture',)),
    (r'opened (.+)', ('fixture',)),
    (r'closed (.+)', ('fixture',)),
    (r'turned on (.+)', ('fixture',)),
    (r'(.+) turned off', ('fixture',)),
    (r'put (.+?) ((?:in|on) .+)', ('obj', 'loc')),
    (r'picked (.+)', ('obj',)),
    (r'(.+?) touched (.+) ' + _DUR, ('obj', 'obj', 'dur')),
    (r'(.+) under water ' + _DUR, ('obj', 'dur')),
    (r'(.+?) moved ((?:in|on) .+)', ('obj', 'loc')),
]]
RC_MEMORY = [(re.compile(p), k) for p, k in [
    (r'(.+?) ((?:in|on) .+) \(closed\)', ('obj', 'loc')),
    (r'(.+?) ((?:in|on) .+)', ('obj', 'loc')),
]]


def rc_units(field: str, value: str) -> list:
    if value == NONE:
        return [Unit(field, NONE, ())]
    pats = {'progress': RC_PROGRESS, 'memory': RC_MEMORY}.get(field)
    if pats is None:
        raise ParseError('robocasa has no field %r' % field)
    return [_fullmatch_units(it, field, pats) for it in value.split('; ')]


# -------------------------------------------------------------------------------------------------------- LIBERO
LIB_SCENE = [(re.compile(p), k) for p, k in [
    (r'(.+) or (.+) is outside the front image', ('obj', 'obj')),
    (r'(.+) is (near|above|below|left of|right of) (.+)', ('obj', 'rel', 'obj')),
    (r'(.+) is (partly open|open|closed|on|off)', ('obj', 'state')),
]]
LIB_ACTION_VERBS = ('open ', 'close ', 'turn on ', 'turn off ')


def _goal_list(prefix: str, field: str, value: str) -> Unit:
    if not value.startswith(prefix):
        raise ParseError('%s clause %r' % (field, value))
    rest = value[len(prefix):]
    if rest == NONE:
        return Unit(field, value, ())
    goals = rest.split(', ')
    counts, sk = {}, []
    for g in goals:
        kind = 'action' if g.startswith(LIB_ACTION_VERBS) else 'goal'
        counts[kind] = counts.get(kind, 0) + 1
        sk.append('{%s%d}' % (kind, counts[kind]))
    return Unit(field, prefix + ', '.join(sk), tuple(goals))


def lib_units(field: str, value: str) -> list:
    if field == 'scene':
        return [_fullmatch_units(f, 'scene', LIB_SCENE) for f in value.split('; ')]
    if field == 'progress':
        if '; remaining - ' not in value:
            raise ParseError('LIBERO progress %r' % value)
        done, rem = value.split('; remaining - ', 1)
        return [_goal_list('done - ', 'done', done), _goal_list('remaining - ', 'remaining', 'remaining - ' + rem)]
    if field == 'holding':
        if value == 'nothing':
            return [Unit('holding', 'nothing', ())]
        names = value.split(', ')
        return [Unit('holding', ', '.join('{obj%d}' % (i + 1) for i in range(len(names))), tuple(names))]
    raise ParseError('libero has no field %r' % field)


# ------------------------------------------------------------------------------------------------ prompts / fields
_LIB_L4 = re.compile(r'(?P<instr>[^.]*)\. Scene: (?P<scene>.*)\.')
_LIB_L5 = re.compile(r'(?P<instr>[^.]*)\. Scene: (?P<scene>.*?)\. Progress: (?P<progress>done - .*?; remaining - .*?)\. '
                     r'Holding: (?P<holding>.*)\.')


def condition_fields(env: str, condition: str) -> tuple:
    return RELEASES[env][condition][1]


def parse_prompt(env: str, condition: str, prompt: str) -> tuple:
    """-> (instruction, {field: value}) in the condition's field order."""
    fields = condition_fields(env, condition)
    if env == 'libero':
        m = (_LIB_L4 if condition == 'L4' else _LIB_L5).fullmatch(prompt)
        if not m:
            raise ParseError('not a %s prompt: %r' % (condition, prompt[:120]))
        return m.group('instr'), {f: m.group(f) for f in fields}
    lines = prompt.split('\n')
    if len(lines) != 1 + len(fields):
        raise ParseError('%s prompt has %d lines: %r' % (condition, len(lines), prompt[:120]))
    out = {}
    for f, line in zip(fields, lines[1:]):
        if not line.startswith(f + ': '):
            raise ParseError('%s line %r does not start with %r' % (condition, line[:60], f + ': '))
        out[f] = line[len(f) + 2:]
    return lines[0], out


def render_prompt(env: str, condition: str, instruction: str, fields: dict) -> str:
    if env == 'libero':
        text = '%s. Scene: %s.' % (instruction, fields['scene'])
        if condition == 'L5':
            text += ' Progress: %s. Holding: %s.' % (fields['progress'], fields['holding'])
        return text
    return instruction + ''.join('\n%s: %s' % (f, fields[f]) for f in condition_fields(env, condition))


def field_units(env: str, field: str, value: str) -> list:
    return {'robomme': mme_units, 'robocasa': rc_units, 'libero': lib_units}[env](field, value)


def join_units(env: str, field: str, texts, length: str = 'x1') -> str:
    """Field value from unit texts.  LIBERO progress = done clause + joiner + remaining clause."""
    return JOINERS[length].join(texts)


def prompt_units(env: str, condition: str, prompt: str) -> tuple:
    """-> (instruction, [(field, [Unit])]); raises ParseError unless the units re-render the prompt exactly."""
    instr, fields = parse_prompt(env, condition, prompt)
    out = [(f, field_units(env, f, v)) for f, v in fields.items()]
    back = render_prompt(env, condition, instr, {f: join_units(env, f, [u.text for u in us]) for f, us in out})
    if back != prompt:
        raise ParseError('round trip failed: %r -> %r' % (prompt[:200], back[:200]))
    return instr, out


def unit_ordered(unit_or_skeleton) -> bool:
    """Units whose own text states a time order (video sequences, patterns, paths)."""
    sk = unit_or_skeleton.skeleton if isinstance(unit_or_skeleton, Unit) else unit_or_skeleton
    return ', then ' in sk or sk.startswith(MME_PATTERN_PREFIX) or sk.startswith(MME_PATH_PREFIX)


# ----------------------------------------------------------------------------------------------- lexical checks
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
IDIOMS = ('so far', 'thus far', 'up to now', 'up until now', 'until now', 'as of now', 'right now', 'as well as',
          'as well', 'for now')
NUMBER_WORDS = {
    'zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve',
    'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen', 'twenty', 'thirty', 'forty',
    'fifty', 'hundred', 'thousand', 'first', 'second', 'seconds', 'third', 'fourth', 'fifth', 'sixth', 'seventh',
    'eighth', 'ninth', 'tenth', 'once', 'twice', 'thrice', 'single', 'double', 'triple', 'half', 'dozen', 'pair',
    'pairs', 'couple', 'both', 'several', 'multiple', 'many', 'few', 'all', 'every', 'each', 'numerous', 'last',
    'only', 'total', 'sole', 'solely', 'lone', 'minute', 'minutes'}
COLOR_WORDS = {'red', 'green', 'blue', 'yellow', 'purple', 'orange', 'white', 'black', 'pink', 'brown', 'gray', 'grey',
               'cyan', 'magenta', 'violet', 'golden', 'silver', 'beige', 'navy', 'teal', 'maroon'}
DIRECTION_WORDS = {
    'left', 'right', 'top', 'bottom', 'front', 'back', 'rear', 'above', 'below', 'under', 'underneath', 'over',
    'beneath', 'behind', 'beside', 'near', 'nearby', 'nearest', 'far', 'farther', 'further', 'inside', 'outside',
    'upper', 'lower', 'middle', 'center', 'centre', 'central', 'between', 'forward', 'forwards', 'backward',
    'backwards', 'clockwise', 'counterclockwise', 'anticlockwise', 'north', 'south', 'east', 'west', 'horizontal',
    'horizontally', 'vertical', 'vertically', 'diagonal', 'diagonally', 'sideways', 'leftward', 'rightward', 'upward',
    'upwards', 'downward', 'downwards', 'side', 'sides', 'next', 'close', 'closer', 'around', 'away', 'toward',
    'towards', 'across', 'along', 'beyond', 'opposite', 'adjacent', 'corner', 'edge'}
NEGATION = {'not', 'no', 'never', 'nothing', 'none', 'nobody', 'neither', 'nor', 'without', 'cannot', 'yet', 'zero'}
TEMPORAL_ORDER = {'then', 'after', 'afterwards', 'afterward', 'before', 'beforehand', 'later', 'first', 'firstly',
                  'finally', 'subsequently', 'followed', 'eventually', 'until', 'meanwhile', 'next', 'once'}
FORBIDDEN = {
    'should', 'must', 'need', 'needs', 'needed', 'will', 'shall', 'would', 'could', 'might', 'may', 'going', 'plan',
    'plans', 'planned', 'try', 'tries', 'trying', 'attempt', 'attempted', 'let', 'please', 'you', 'your', 'yours',
    'we', 'us', 'our', 'aim', 'intend', 'intends', 'intended', 'want', 'wants', 'hope', 'expect', 'expects',
    'expected', 'likely', 'probably', 'perhaps', 'maybe', 'possibly', 'presumably', 'apparently', 'seemingly',
    'because', 'therefore', 'hence', 'consequently', 'reason', 'reasons', 'means', 'meaning', 'implies', 'imply',
    'thereby', 'again', 'still', 'another', 'other', 'others', 'same', 'different', 'just', 'more', 'less', 'fewer',
    'most', 'least', 'entire', 'whole', 'success', 'successful', 'successfully', 'succeed', 'succeeded', 'correct',
    'correctly', 'incorrect', 'wrong', 'properly', 'failed', 'fail', 'fails', 'failure', 'mistake', 'mistakes',
    'error', 'errors', 'accurately', 'carefully', 'perfectly', 'ensure', 'sure', 'required', 'require', 'requires',
    'necessary', 'goal', 'goals', 'objective', 'objectives', 'task', 'tasks', 'instruction', 'instructions', 'repeat',
    'repeated', 'repeatedly', 'remember', 'recall', 'forget', 'forgot', 'forgotten', 'visible', 'invisible', 'hidden',
    'seen', 'see', 'sees', 'saw', 'view', 'sight', 'shown', 'watch', 'watched', 'currently',
    'now', 'recently', 'immediately', 'soon', 'already', 'previously', 'earlier', 'past', 'ago', 'long', 'briefly',
    'moment', 'moments', 'time', 'times'}
# FORBIDDEN words that the original text of a unit may legitimately carry (then they are allowed in its rewrite)
# or that are allowed for some fields; see _allowed_extra().
STATUS_GROUPS = [  # (group a, group b): a rewrite must not bring in one side when the original has only the other
    ({'open', 'opened', 'opening', 'opens', 'unclosed'}, {'close', 'closed', 'closing', 'closes', 'shut', 'shuts'}),
    ({'lift', 'lifted', 'lifts', 'lifting', 'raise', 'raised', 'up'}, {'lower', 'lowered', 'down'}),
    ({'pick', 'picked', 'picks', 'picking', 'grasp', 'grasped', 'grab', 'grabbed', 'take', 'took', 'taken'},
     {'put', 'placed', 'place', 'places', 'placing', 'set', 'drop', 'dropped', 'deposited', 'release', 'released'}),
    ({'done', 'completed', 'complete', 'finished', 'accomplished', 'achieved', 'satisfied', 'fulfilled', 'met'},
     {'remaining', 'remain', 'remains', 'outstanding', 'pending', 'unfinished', 'incomplete', 'unmet', 'unsatisfied',
      'unachieved', 'undone', 'left'}),
]
EXACT_STATUS = ('off', 'out')   # present in the rewrite iff present in the original
RESTATE = ('in other words', 'that is to say', 'to put it differently', 'put differently', 'once more', 'i.e.',
           'namely', 'to repeat')
ENTITY_BASE = {
    'table', 'counter', 'desk', 'floor', 'wall', 'shelf', 'rack', 'drawer', 'cabinet', 'cupboard', 'door', 'handle',
    'knob', 'lid', 'cover', 'bowl', 'plate', 'dish', 'cup', 'mug', 'glass', 'bottle', 'jar', 'box', 'basket',
    'bin', 'tray', 'pan', 'pot', 'kettle', 'sink', 'faucet', 'tap', 'spout', 'stove', 'burner', 'oven', 'microwave',
    'fridge', 'refrigerator', 'freezer', 'dishwasher', 'toaster', 'blender', 'knife', 'spoon', 'fork', 'spatula',
    'ladle', 'whisk', 'sponge', 'towel', 'cloth', 'napkin', 'board', 'scale', 'colander', 'container', 'tupperware',
    'bag', 'package', 'carton', 'food', 'fruit', 'vegetable', 'bread', 'water', 'coffee', 'tea', 'milk', 'juice',
    'sauce', 'soup', 'cheese', 'butter', 'egg', 'meat', 'fish', 'camera', 'image', 'picture', 'photo', 'frame',
    'screen', 'display', 'monitor', 'video', 'light', 'lamp', 'area', 'region', 'zone', 'surface', 'block', 'cube',
    'brick', 'ball', 'peg', 'stick', 'rod', 'pole', 'ring', 'hole', 'button', 'switch', 'lever', 'timer', 'arm',
    'hand', 'finger', 'fingers', 'gripper', 'claw', 'robot', 'person', 'human', 'user', 'operator', 'target',
    'marker', 'pattern', 'path', 'route', 'line', 'grid', 'book', 'caddy', 'compartment', 'ramekin', 'cookie',
    'wine', 'pudding', 'ketchup', 'mustard', 'cream', 'plant', 'bucket', 'hook', 'wire', 'string', 'rope', 'end',
    'tip', 'base', 'rim', 'slot', 'step', 'position', 'location', 'spot', 'point', 'place',
    'object', 'item', 'thing', 'episode', 'record', 'scene', 'room', 'kitchen', 'world', 'environment', 'workspace'}
ALWAYS_OK_NOUNS = {'robot', 'object', 'item', 'thing', 'episode', 'record', 'position', 'location', 'spot', 'point'}
ENV_OK_NOUNS = {'libero': {'gripper'}, 'robocasa': {'gripper'}, 'robomme': set()}
DROP_WORDS = {'a', 'an', 'the'}


def _lemma(w: str, vocab) -> str:
    for suf, rep in (('ies', 'y'), ('es', ''), ('s', '')):
        if w.endswith(suf) and len(w) > len(suf) + 2 and (w[:-len(suf)] + rep) in vocab:
            return w[:-len(suf)] + rep
    return w


# phrasal verbs whose particle is not a status of its own: "picked up" is a pick, "put down" / "set down" a put
PHRASAL = [(re.compile(r'\b(pick|picks|picked|picking|lift|lifts|lifted|lifting)\s+(?:it\s+|them\s+)?up\b'), r'\1'),
           (re.compile(r'\b(put|puts|putting|set|sets|setting|placed|place|places|placing)\s+(?:it\s+|them\s+)?down\b'),
            r'\1')]


def _strip_idioms(text: str) -> str:
    t = ' ' + text.lower() + ' '
    for idi in IDIOMS:
        t = re.sub(r'(?<![a-z])%s(?![a-z])' % re.escape(idi), ' ', t)
    return t


def _status_words(text: str) -> set:
    """Words of the STATUS_GROUPS in a text, after folding phrasal verbs (picked up -> picked, put down -> put)."""
    t = _strip_idioms(PH.sub(' ', text))
    for rx, rep in PHRASAL:
        t = rx.sub(rep, t)
    ws = set(WORD.findall(t))
    return {w for w in ws if any(w in a or w in b for a, b in STATUS_GROUPS)}


def words(text: str) -> list:
    return WORD.findall(_strip_idioms(text))


def _allowed_extra(env: str, field: str, orig_words: set) -> set:
    """FORBIDDEN / number words a rewrite may still use for this field (they restate the field's own semantics)."""
    ok = set()
    if field in ('done', 'remaining'):
        ok |= {'goal', 'goals', 'task'}
    if field in ('progress', 'done'):
        ok |= {'already', 'now', 'currently'}
    if field in ('scene', 'holding', 'remaining'):
        ok |= {'now', 'currently'}
    if field == 'memory':
        ok |= {'earlier', 'previously'}
        if env == 'robocasa':
            ok |= {'last', 'seen', 'saw', 'see', 'visible', 'view', 'sight'}
        if env == 'robomme' and 'video' in orig_words:
            ok |= {'shown', 'seen', 'saw', 'watched', 'demonstrated'}
        if env == 'robomme' and 'now' in orig_words:
            ok |= {'currently'}
    return ok


def lexical_profile(env: str, text: str, lexicon) -> dict:
    """Word categories of a text (slots removed if it is a skeleton)."""
    t = PH.sub(' ', text)
    ws = words(t)
    low = ' ' + _strip_idioms(t) + ' '
    ent = {_lemma(w, lexicon) for w in ws}
    ent = {w for w in ent if w in lexicon}
    return {
        'words': set(ws),
        'digits': re.findall(r'\d+', t),
        'numwords': {w for w in ws if w in NUMBER_WORDS},
        'colors': {w for w in ws if w in COLOR_WORDS},
        'dirs': {w for w in ws if w in DIRECTION_WORDS},
        'neg': {w for w in ws if w in NEGATION} | ({"n't"} if "n't" in low else set()),
        'order': {w for w in ws if w in TEMPORAL_ORDER},
        'forbidden': {w for w in ws if w in FORBIDDEN},
        'entities': ent,
        'restate': {p for p in RESTATE if p in low},
    }


def repair_rewrite(env: str, skeleton: str, rewrite: str) -> str:
    """Deterministic repairs that cannot change a fact: drop an article the rewriter put before a slot whose values
    already start with "the" (LIBERO obj / goal), and a preposition put before a location slot that already starts with
    in/on (RoboCasa loc)."""
    t = rewrite
    if env == 'libero':
        t = re.sub(r'(?i)\b(?:the|a|an)\s+(\{(?:obj|goal)\d+\})', r'\1', t)
    t = re.sub(r'(?i)\b(?:in|on|into|onto|inside|at)\s+(\{loc\d+\})', r'\1', t)
    if t and t[0].isupper() and (len(t) == 1 or t[1].islower()):
        t = t[0].lower() + t[1:]
    return t


_DONE_WORDS = r'(?:satisfied|achieved|completed|complete|done|finished|accomplished|fulfilled|met)'
_PENDING = [re.compile(p) for p in (
    r'\b(?:remains?|remaining|yet|still)\s+to\s+be\s+%s\b' % _DONE_WORDS,
    r'\b(?:has|have|is|are|was|were)\s+not\s+(?:yet\s+)?(?:been\s+)?%s\b' % _DONE_WORDS,
    r'\bnot\s+(?:yet\s+)?%s\b' % _DONE_WORDS,
    r'\b(?:has|have|is|are)\s+yet\s+to\s+be\s+%s\b' % _DONE_WORDS)]


def pending_phrases(text: str) -> tuple:
    """Remaining-clause phrasing ("remains to be satisfied", "has not yet been achieved") -> (text with these phrases
    replaced by "remaining", whether any was found).  Used only for LIBERO remaining clauses."""
    t, hit = text, False
    for rx in _PENDING:
        t, n = rx.subn(' remaining ', t)
        hit = hit or n > 0
    return t, hit


def check_rewrite(env: str, field: str, skeleton: str, rewrite: str, lexicon) -> list:
    """Template-level rules for one rewritten skeleton; returns the list of violated rules ([] = pass)."""
    bad = []
    if not rewrite or len(rewrite) < 1:
        return ['empty']
    if '\n' in rewrite:
        bad.append('newline')
    want, got = placeholders(skeleton), placeholders(rewrite)
    if got != want:
        bad.append('slots:%s!=%s' % (','.join(got), ','.join(want)))
    if re.search(r'[{}]', PH.sub('', rewrite)):
        bad.append('stray-brace')
    if re.search(r'(?i)\b(progress|memory|scene|holding|done|remaining)\s*[:=-]\s', rewrite) and not \
            re.search(r'(?i)\b(done|remaining) - ', skeleton):
        bad.append('field-label')
    if env == 'libero' and re.search(r'(?i)\b(the|a|an)\s+\{(obj|goal)\d+\}', rewrite):
        bad.append('article-before-slot')
    if re.search(r'(?i)\b(in|on|into|onto|inside|at|to|from)\s+\{loc\d+\}', rewrite):
        bad.append('preposition-before-loc')
    if re.search(r'(?i)\b(the|a|an)\s+(the|a|an)\b', PH.sub('X', rewrite)):
        bad.append('double-article')
    o = lexical_profile(env, skeleton, lexicon)
    if field == 'remaining':
        rewrite = pending_phrases(rewrite)[0]
    r = lexical_profile(env, rewrite, lexicon)
    if r['digits']:
        bad.append('digits:%s' % ','.join(r['digits']))
    ok_extra = _allowed_extra(env, field, o['words'])
    new_num = r['numwords'] - o['numwords'] - ok_extra
    if new_num:
        bad.append('number-words:%s' % ','.join(sorted(new_num)))
    if r['colors'] - o['colors']:
        bad.append('colors:%s' % ','.join(sorted(r['colors'] - o['colors'])))
    if r['dirs'] != o['dirs']:
        bad.append('directions:+%s-%s' % (','.join(sorted(r['dirs'] - o['dirs'])), ','.join(sorted(o['dirs'] - r['dirs']))))
    if r['neg'] and not o['neg']:
        bad.append('negation:%s' % ','.join(sorted(r['neg'])))
    if not unit_ordered(skeleton) and (r['order'] - o['order']):
        bad.append('time-order:%s' % ','.join(sorted(r['order'] - o['order'])))
    forb = r['forbidden'] - o['words'] - ok_extra
    if forb:
        bad.append('forbidden:%s' % ','.join(sorted(forb)))
    ok_nouns = ALWAYS_OK_NOUNS | ENV_OK_NOUNS.get(env, set()) | ok_extra
    new_ent = r['entities'] - o['entities'] - ok_nouns
    lost_ent = o['entities'] - r['entities'] - ok_nouns
    if new_ent:
        bad.append('new-entities:%s' % ','.join(sorted(new_ent)))
    if lost_ent:
        bad.append('lost-entities:%s' % ','.join(sorted(lost_ent)))
    ostat, rstat = _status_words(skeleton), _status_words(rewrite)
    for a, b in STATUS_GROUPS:
        oa, ob = bool(ostat & a), bool(ostat & b)
        ra, rb = rstat & a, rstat & b
        if oa and not ob and rb:
            bad.append('status-flip:%s' % ','.join(sorted(rb)))
        if ob and not oa and ra:
            bad.append('status-flip:%s' % ','.join(sorted(ra)))
        if not oa and not ob and (ra or rb) and not o['neg']:   # "none" -> "nothing has been done" is fine
            bad.append('status-added:%s' % ','.join(sorted(ra | rb)))
        if (oa and not ra) or (ob and not rb):
            bad.append('status-dropped:%s' % ','.join(sorted(ostat & (a | b))))
    if re.search(r'\b(turned|is) on\b', skeleton) and not re.search(r'\bon\b', PH.sub(' ', rewrite)):
        bad.append('status-dropped:on')
    if re.search(r'\bslid\b.*\bin$', skeleton) and not re.search(r'\bin\b', PH.sub(' ', rewrite)):
        bad.append('status-dropped:in')
    for w in EXACT_STATUS:
        if (w in o['words']) != (w in r['words']):
            bad.append('status-%s' % w)
    if r['restate']:
        bad.append('restate:%s' % ','.join(sorted(r['restate'])))
    return bad


# ------------------------------------------------------------------------------------------------ program decode
def decode_facts(env: str, text: str, lexicon) -> dict:
    """Key values of a (filled) text: what the program reads back from a rewrite."""
    if env == 'libero':
        text = pending_phrases(text)[0]
    coords = RX_POS.findall(text)
    rest = RX_POS.sub(' ', text)
    nums = re.findall(r'(?<![\w.])\d+(?:\.\d+)?\+?(?![\w])', rest)
    ws = words(rest)
    ent = {_lemma(w, lexicon) for w in ws}
    return {
        'coords': coords,
        'numbers': nums,
        'number_words': sorted({w for w in ws if w in NUMBER_WORDS}),
        'colors': [w for w in ws if w in COLOR_WORDS],
        'directions': sorted({w for w in ws if w in DIRECTION_WORDS}),
        'entities': sorted(w for w in ent if w in lexicon),
        'status': sorted(_status_words(rest) | {w for w in ws if w in EXACT_STATUS}),
        'negation': sorted({w for w in ws if w in NEGATION} | ({"n't"} if "n't" in text.lower() else set())),
    }


def compare_facts(env: str, field: str, orig: dict, new: dict) -> list:
    """Differences between decode_facts of an original field/unit and of its rewrite ([] = same facts)."""
    bad = []
    for k in ('coords', 'numbers', 'colors'):
        if orig[k] != new[k]:
            bad.append('%s:%s->%s' % (k, orig[k], new[k]))
    extra_nw = set(new['number_words']) - set(orig['number_words']) - (
        {'last'} if env == 'robocasa' and field == 'memory' else set())
    if extra_nw:
        bad.append('number_words:+%s' % ','.join(sorted(extra_nw)))
    if orig['directions'] != new['directions']:
        bad.append('directions:%s->%s' % (orig['directions'], new['directions']))
    ok = ALWAYS_OK_NOUNS | ENV_OK_NOUNS.get(env, set()) | ({'goal', 'task'} if field in ('done', 'remaining', 'progress')
                                                             and env == 'libero' else set())
    oe, ne = set(orig['entities']) - ok, set(new['entities']) - ok
    if oe != ne:
        bad.append('entities:+%s-%s' % (','.join(sorted(ne - oe)), ','.join(sorted(oe - ne))))
    for w in EXACT_STATUS:
        if (w in orig['status']) != (w in new['status']):
            bad.append('status:%s' % w)
    for a, b in STATUS_GROUPS:
        oa, ob = bool(set(orig['status']) & a), bool(set(orig['status']) & b)
        na, nb = set(new['status']) & a, set(new['status']) & b
        if (oa and not ob and nb) or (ob and not oa and na):
            bad.append('status-flip')
        elif not oa and not ob and (na or nb) and not orig['negation']:
            bad.append('status-added')
    if new['negation'] and not orig['negation']:
        bad.append('negation:%s' % ','.join(new['negation']))
    return bad


# ------------------------------------------------------------------------------------------------- token counting
class PaliCounter:
    """PaliGemma (pi0.5) token count of a text fragment: sentencepiece pieces of the text with '_' and newlines as
    spaces, no BOS (whole-prompt counts add BOS + newline, a constant)."""

    def __init__(self, model_path=PALIGEMMA_MODEL):
        import sentencepiece
        self.sp = sentencepiece.SentencePieceProcessor(model_file=str(model_path))
        self.name = 'paligemma'
        self._cache = {}

    def __call__(self, text: str) -> int:
        n = self._cache.get(text)
        if n is None:
            n = len(self.sp.encode(text.strip().replace('_', ' ').replace('\n', ' ')))
            if len(self._cache) < 2_000_000:
                self._cache[text] = n
        return n

    def batch(self, texts) -> list:
        return [self(t) for t in texts]


class HFCounter:
    """Text tokens of a fragment under a Hugging Face tokenizer, no special tokens (GR00T Eagle: = GrootModel.text_tokens;
    Hy: the model input path without the assistant tag, which adds a constant)."""

    def __init__(self, path, name):
        import os
        for k in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'):
            os.environ.setdefault(k, '1')
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(str(path))
        self.name = name
        self._cache = {}

    def __call__(self, text: str) -> int:
        n = self._cache.get(text)
        if n is None:
            n = len(self.tok(text, add_special_tokens=False)['input_ids'])
            if len(self._cache) < 2_000_000:
                self._cache[text] = n
        return n

    def batch(self, texts) -> list:
        todo = [t for t in dict.fromkeys(texts) if t not in self._cache]
        for i in range(0, len(todo), 4096):
            part = todo[i:i + 4096]
            for t, ids in zip(part, self.tok(part, add_special_tokens=False)['input_ids']):
                self._cache[t] = len(ids)
        return [self._cache[t] for t in texts]


def load_counters(names=('paligemma', 'eagle', 'hy')) -> dict:
    out = {}
    for n in names:
        if n == 'paligemma':
            out[n] = PaliCounter()
        elif n == 'eagle':
            out[n] = HFCounter(EAGLE_DIR, 'eagle')
        elif n == 'hy':
            out[n] = HFCounter(HY_DIR, 'hy')
        else:
            raise ValueError('unknown tokenizer %r' % n)
    return out


def tolerance(target: float) -> float:
    return max(0.1 * target, 1.0)


def within(n: float, target: float) -> bool:
    return abs(n - target) <= tolerance(target) + 1e-9


# --------------------------------------------------------------------------------- candidate selection / expansion
# The rewrite of a unit is fill(candidate, values).  Which accepted candidate (written by the rewriting LLM) or how many frames (rule) a unit
# gets is a lookup on (template, variant, fill_key), fill_key = total characters of the slot values; the lookup maps
# were chosen when the table was built (the choice that keeps the most fills with that key within the length
# rule for all three tokenizers).  So evaluation needs no tokenizer and gives the training text exactly.
def normalize_rewrite(text: str) -> str:
    t = str(text).strip()
    t = re.sub(r'^\s*(?:\d+[.)]|[-*\u2022])\s+', '', t)           # list bullets
    t = t.strip().strip('"\u201c\u201d\'`').strip()
    t = re.sub(r'\s+', ' ', t)
    t = t.rstrip(' .;,:')
    if len(t) > 1 and t[0].isupper() and t[1].islower() and not t.startswith('I '):
        t = t[0].lower() + t[1:]
    return t


def fill_key(values) -> int:
    return sum(len(v) for v in values)


SHAPE_KINDS = ('pos', 'n', 'dur')


def fill_signature(skeleton: str, values) -> str:
    """Exact lookup key of a fill: the slot values, with every digit of counts, positions and durations replaced by
    'd' (their token counts depend only on the digit pattern), so unseen coordinates of the same shape hit the key."""
    parts = []
    for name, v in zip(placeholders(skeleton), values):
        parts.append(re.sub(r'\d', 'd', v) if slot_kind(name) in SHAPE_KINDS else v)
    return '\x1f'.join(parts)


def choose(select: dict, key: int):
    """select: {fill_key (int or str): choice}; exact key, else the nearest key (ties: the smaller key)."""
    if not select:
        return None
    sel = {int(k): v for k, v in select.items()}
    if key in sel:
        return sel[key]
    best = min(sel, key=lambda k: (abs(k - key), k))
    return sel[best]


def choose_unit(t: dict, variant: str, unit: Unit):
    """Choice for a unit: exact signature map first, else the nearest total-characters key."""
    exact = (t.get('select_exact') or {}).get(variant) or {}
    sig = fill_signature(unit.skeleton, unit.values)
    if sig in exact:
        return exact[sig]
    return choose((t.get('select') or {}).get(variant) or {}, fill_key(unit.values))


def unit_rewrite(env: str, unit: Unit, table: dict, variant: str):
    """-> rewritten unit text, or None if the table has no rewrite for this template.  LLM tables: when the variant's
    pool for the template is empty, the other styles of the same model are used in table order (s0, s1, s2; logged
    in the table as style_fallback), so a few hard templates do not leave holes."""
    tid = template_id(env, unit.field, unit.skeleton)
    t = table['templates'].get(tid)
    if t is None:
        return None
    if table.get('source') == 'rule':
        choice = choose_unit(t, variant, unit)
        plans = (table.get('rule_plans') or {}).get(variant) or []
        if choice is None or not (0 <= int(choice) < len(plans)):
            return None
        return rule_text(unit.text, variant, plans[int(choice)])
    model = variant.rsplit('.', 1)[0]
    order = [variant] + [v for v in table.get('variants') or [] if v != variant and v.rsplit('.', 1)[0] == model]
    for v in order:
        cands = (t.get('variants') or {}).get(v) or []
        choice = choose_unit(t, v, unit)
        if choice is not None and 0 <= int(choice) < len(cands):
            return fill(cands[int(choice)], unit.values)
    return None


def expand_fields(env: str, condition: str, prompt: str, table: dict, variant: str) -> tuple:
    """-> (instruction, {field: (original value, rewritten value)}); raises ParseError if a unit has no rewrite."""
    instr, fu = prompt_units(env, condition, prompt)
    out = {}
    for f, units in fu:
        texts = []
        for u in units:
            txt = unit_rewrite(env, u, table, variant)
            if txt is None:
                raise ParseError('no rewrite for %s / %s' % (template_id(env, u.field, u.skeleton), variant))
            texts.append(txt)
        out[f] = (join_units(env, f, [u.text for u in units]), join_units(env, f, texts, table['length']))
    return instr, out


def expand_prompt(env: str, condition: str, prompt: str, table: dict, variant: str) -> str:
    """Eval-time entry point: a generator prompt of `condition` -> its rewrite under `table` (a
    tables/<env>-<length>[-rule].json dict) and `variant`.  Pure lookup + string fill; the training sidecars written by
    the table-assembly script are this function applied to every release entry."""
    instr, fields = expand_fields(env, condition, prompt, table, variant)
    return render_prompt(env, condition, instr, {f: new for f, (_, new) in fields.items()})


# ------------------------------------------------------------------------------------- rule-based (no LLM) frames
# Information-free frames around the verbatim unit text: "<pre 1>, <pre 2>: <unit>, <post 1>, <post 2>" (a post frame
# written "~word" is joined with a bare space, one token: "none noted").  A plan is a
# list of positions in rule_sequence(style) (the style's frame order, twice).  rule_plans() makes one greedy plan per
# extra-token budget, so the plans cover the added length in steps of a few tokens; the table stores the plans and,
# per (template, variant, fill_key), the plan index (table-assembly script).  Frames avoid every word class the checker
# watches (numbers, directions, status verbs, entity nouns, modal and time words); the table-assembly script runs
# check_rewrite on every rule text that a table uses.
RULE_FRAMES = {
    's0': {'first': 'pre',
           'pre': ['so far', 'as recorded', 'as it stands', 'for the record', 'according to the record',
                   'as recorded at this point', 'as things stand at present', 'according to the notes kept in this episode',
                   'as written in the record at this point', 'as noted in the running record of this episode',
                   'as stated plainly in the record', 'in the record that is kept for this episode',
                   'to state the content of the record in full', 'as the written record of this episode has it',
                   'in plain terms and as entered in the record', 'as documented in the notes for this episode',
                   'as listed in the log that is kept for this episode',
                   'in keeping with what the record of this episode says',
                   'according to the log entries written during this episode', 'noted', 'logged'],
           'post': ['as noted', 'as written in the record of this episode', 'as noted at this point in the record',
                    'which is how it is recorded', 'as entered in the notes', 'as the log for this episode has it',
                    'in agreement with the record', 'as the notes for this episode say',
                    'which matches the record kept so far', 'according to what has been recorded',
                    'as the running notes of this episode state', 'noted', 'logged', '~noted', '~logged']},
    's1': {'first': 'post',
           'pre': ['at this point', 'as noted', 'in the record', 'to say it plainly', 'as the record of this episode states',
                   'in the words of the record', 'as the notes of this episode report', 'by the account of the record',
                   'as the episode log records it', 'noted', 'logged'],
           'post': ['as it stands', 'according to the record', 'as noted at this point', 'for the record',
                    'as written in the record', 'as the record of this episode states', 'and that is what the record says',
                    'as stated in the notes kept for this episode', 'which is the state of the record',
                    'as listed in the record at this point', 'as recorded in plain words',
                    'in the record kept during this episode', 'and this is how it is recorded',
                    'as documented so far in this episode', 'which is what the log of this episode contains',
                    'as the record of this episode documents', 'by the account given in the notes',
                    'and the record of this episode agrees', 'as reported in the running notes',
                    'which is the content of the record at present', 'noted', 'logged', '~noted', '~logged']},
    's2': {'first': 'pre',
           'pre': ['record entry', 'status record', 'the record states', 'entry in the record',
                   'the status record for this episode states', 'the following is stated in the record',
                   'according to the status record kept for this episode', 'the record entry at this point reads',
                   'it is stated in the record that', 'status note', 'the log of this episode contains the entry',
                   'per the status log', 'logged entry', 'the episode record lists the entry',
                   'as per the status record of this episode', 'the entry written in the status log reads', 'entry',
                   'logged'],
           'post': ['as stated', 'as entered in the record', 'per the record', 'as the record reads',
                    'as entered in the status record', 'per the status record for this episode',
                    'as the status record for this episode reads', 'as logged', 'as per the log',
                    'as the log entry reads', 'as logged in the status record', 'per the entry in the episode log',
                    'noted', 'entered', '~noted', '~logged']},
}


def rule_sequence(style: str) -> list:
    """The style's frames in their adding order, twice (the second pass repeats the frames for very long units)."""
    if style.startswith('rule.'):
        style = style[len('rule.'):]
    fr = RULE_FRAMES[style]
    pre, post = [('pre', p) for p in fr['pre']], [('post', p) for p in fr['post']]
    seq = (pre + post) if fr['first'] == 'pre' else (post + pre)
    return seq + seq


def rule_text(base: str, style: str, plan) -> str:
    """The unit text with the frames of `plan` (positions in rule_sequence(style), in adding order)."""
    seq = rule_sequence(style)
    pre, post = [], []
    for j in plan:
        side, p = seq[int(j)]
        (pre if side == 'pre' else post).append(p)
    return (', '.join(pre) + ': ' if pre else '') + base + ''.join((' ' + p[1:]) if p.startswith('~') else (', ' + p)
                                                                   for p in post)


def rule_plans(style: str, counter, max_extra: int = 400) -> list:
    """Greedy plans for every extra-token budget 0..max_extra (PaliGemma), deduplicated, shortest first."""
    seq = rule_sequence(style)
    probe = 'x'
    lens = []
    for j in range(len(seq)):
        lens.append(counter(rule_text(probe, style, [j])) - counter(probe))
    plans, seen = [], set()
    for budget in range(0, max_extra + 1):
        chosen, tot = [], 0
        for j, n in enumerate(lens):
            if tot + n <= budget:
                chosen.append(j)
                tot += n
        key = tuple(chosen)
        if key not in seen:
            seen.add(key)
            plans.append(list(key))
    return plans


# -------------------------------------------------------------------------------------------------------- helpers
def sha256_file(path) -> str:
    d = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            d.update(chunk)
    return d.hexdigest()


def module_sha256() -> str:
    return sha256_file(__file__)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def dump_json(obj, path, indent=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    import os
    tmp = path.with_name('%s.%d.tmp' % (path.name, os.getpid()))   # per process: parallel writers do not collide
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False)
        f.write('\n')
    tmp.replace(path)


def entity_lexicon(env: str, slot_values=()) -> set:
    """Entity nouns for the decode: base list + the nouns of this env's slot values (object / fixture names)."""
    lex = set(ENTITY_BASE)
    skip = DIRECTION_WORDS | NUMBER_WORDS | COLOR_WORDS | {'the', 'a', 'an', 'of', 'and', 'in', 'on', 'larger',
                                                          'smaller', 'turn', 'open', 'close', 's'}
    for v in slot_values:
        for w in re.findall(r'[a-z]+', str(v).lower()):
            if w not in skip and len(w) > 2:
                lex.add(w)
    return lex


if __name__ == '__main__':
    sys.exit('library module')
