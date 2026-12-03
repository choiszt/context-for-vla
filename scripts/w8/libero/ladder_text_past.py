"""LIBERO past-observation text C[0,6]_F[P2], release level PAST (Context-for-VLA, 2026-11-16; project notes; release datasets/ladder-20260926-v8-past). Python 3.8, standard library + ladder_text (names,
the task table) + objinfo_tasks (the task objects) + w8_libero_text (the visibility rule, the STXY pixel convention); none of
them is changed.

Why a new module and not LIBERO-Mem's memory generator (scripts/liberomem/lmem_text.py, a project note):
lmem_text.Memory cannot run on the standard LIBERO corpus as it is. (1) Its inputs are lmem_state frame records (per-object 'uv',
'xyz', the relation list 'rel', the LIBERO-Mem tracker's subgoal list 'sat', 'held', 'eef'); the 1,642 demos of the v5 release
have w8 replay records instead (the posttrain_context annotation 'ann' with policy_uv / world_xyz of the BDDL goal entities, the
segmentation counts 'vis' per goal entity) plus the objinfo replay records ('obj': the state of the task's drawers, microwave
and stove). (2) Its logic is task-specific: FAMILY / SUBJECT are keyed by the LIBERO-Mem task number 1-10 ('back', 'move',
'basket' tasks, start plates, the cheese in a basket), and its sentences are those tasks' ("the bowl came from the plate now at
..."); the 40 LIBERO tasks are none of them (Memory(task_no) raises KeyError). So this module is new; it keeps LIBERO-Mem's and
the STXY text's conventions: a position is the pixel '<row, col>' = round(v * 255), round(u * 255) of the policy's 256 x 256
front image (w8_libero_text.pixel), 'outside the front view' when the projection leaves it, and an object is observed at a frame
when its segmentation mask covers >= 20 px in the front or the wrist camera (w8_libero_text.visible).

Text (one keyed field after the instruction, S0; the empty value is fixed):
  "<instruction>. Past: none."                                      while nothing observed has changed
  "<instruction>. Past: the black bowl was at <123, 87>; the top drawer was closed."
Entries, in the task's object order (objinfo_tasks.TASK_REFS: the objects the instruction names, subjects then destinations;
the fixed objects -- cabinet, wine rack, desk caddy -- never move and never have an entry):
  movable object (kind 'object')  "<name> was at <row, col>"  (or "<name> was outside the front view"): where it was
  device (kind 'state')           "<name> was <state>"        state = open | closed | partly open (drawers, microwave),
                                                               on | off (stove): what it was
Names are the instruction's own (ladder_text.name of the object's goal entity: "the black bowl", "the left plate", "the top
drawer", "the stove"; unique within every task, checked at import).

Observability (project conventions: a text holds only what was observed up to the current frame, plus the instruction):
  observed   a task object is observed at frame k when the mask of its goal entity (objinfo_tasks.VIS_ENTITY) covers >= 20 px in
             the front or the wrist camera at k. update() reads the object's position (frame['ann']['policy_uv'][entity]) or
             state (frame['obj'][ref]) ONLY at frames where it is observed: the simulator's value of a hidden object never reaches
             the memory.
  reference  the position / state at the FIRST frame the object is observed (an object never observed has no reference and no
             entry; in the corpus every movable task object is observed at frame 0, 2,973 of 2,973).
  change     a later frame at which the object is observed and its pixel is more than MOVE_PX from the reference pixel
             (Euclidean, on the integer pixel grid of the text: d^2 > MOVE_PX^2) or its state differs from the reference state.
             The change is written at the first such frame, never earlier: a move or a switch that happens while the object is
             hidden is written when an observation shows it.
  entry      from that frame on: "<name> was <reference>" -- the old value, observed at the reference frame. A past entry, once
             written, is KEPT for the rest of the episode: it is history (the object was there / in that state), also if the
             object comes back or the device is switched back; its value never changes.
Movement threshold MOVE_PX = 8 px of the 256-px front image (logs/past-20261116/threshold-stats.json, past_threshold_stats.py,
over the 1,642 demos): objects at rest do not move -- none of the 2,973 task objects is more than 2 px from its reference in
frames 0-9, before the robot reaches anything (the positions are the simulator's, not a detector's); every object a task moves
ends >= 22.0 px from its reference (1,767 objects: p01 27.5, median 97 px). 8 px is ~3 % of the image width, ~2.7 cm on the table
(median 3.0 px / cm, p10-p90 2.4-4.0): far from both, and the entry appears a median 3 frames (p90 6) after the object is 1 cm
off the table. Destinations nudged by more than 8 px while something is put on / in them (24 of 1,198: the basket shifted by a
dropped grocery, a plate pushed by the bowl; up to 20 px) were displaced by > 2.7 cm and are written as moved.

API: PastMemory(instruction).update(frame) once per frame in order (frame = a w8 frame record with 'obj' = the objinfo object
record: offline the replay records, online objinfo_state.frame_record_obj of every env step), then entries() -> [(ref, value)]
and render('PAST', instruction, entries) -> the text; decode('PAST', text) -> {'instruction', 'entries': ((ref, phrase), ...)}
parses a text by its template and the task's own names and raises DecodeError otherwise.
"""
import hashlib
import re

import ladder_text as lt
import objinfo_tasks as OT
import w8_libero_text as T

VERSION = 'ladder-text-past-v1'
LEVELS = ('PAST',)
NAME = {'PAST': 'C[0,6]_F[P2]'}
FIELD = 'Past'
PREFIX = '. ' + FIELD + ': '
EMPTY = 'none'
VIS_MIN_PX = T.VIS_MIN_PX
MOVE_PX = 8
OUTSIDE = T.OUTSIDE
KINDS = ('object', 'state')
RULE = ('reference = the position (front-image pixel <row, col>, STXY convention) or state at the first frame the task object is '
        'observed (>= %d px mask in the front or wrist camera); change = a later OBSERVED frame with the pixel more than %d px '
        'from the reference (d^2 > %d on the integer grid) or another state; entry "<name> was <reference>" from that frame '
        'on, kept for the rest of the episode (history); nothing is read from an object at a frame where it is not observed'
        % (VIS_MIN_PX, MOVE_PX, MOVE_PX * MOVE_PX))


class DecodeError(ValueError):
    pass


def _names():
    out = {}
    for ins, refs in OT.TASK_REFS.items():
        names = {ref: lt.name(ins, OT.VIS_ENTITY[ins][ref]) for ref in refs}
        tracked = [names[r] for r in refs if OT.REFS[r][1] in KINDS]
        if len(set(tracked)) != len(tracked):
            raise ValueError('object names of a task are not unique: %s' % ins)
        out[ins] = names
    return out


NAMES = _names()          # instruction -> {ref: name}


def pixel(uv):
    """(row, col) of a policy_uv pair, w8_libero_text.pixel's rounding (also outside the image)."""
    return int(round(float(uv[1]) * 255)), int(round(float(uv[0]) * 255))


def in_image(uv):
    return all(0 <= float(x) <= 1 for x in uv)


def position_phrase(value):
    """value = (row, col, inside the front image)."""
    r, c, inside = value
    return 'at <%d, %d>' % (r, c) if inside else OUTSIDE


def tracked(instruction):
    """The task objects that can have an entry (movable objects and devices), in task order."""
    return [r for r in OT.TASK_REFS[instruction] if OT.REFS[r][1] in KINDS]


class PastMemory:
    """Observer state over one episode's frame records (update once per frame, in order)."""

    def __init__(self, instruction):
        if instruction not in OT.TASK_REFS:
            raise ValueError('Unknown LIBERO instruction: ' + instruction)
        self.instruction = instruction
        self.refs = tracked(instruction)
        self.entity = OT.VIS_ENTITY[instruction]
        self.ref_value = {}       # ref -> (frame, value) of the first observation
        self.past = {}            # ref -> frame at which the change was observed (the entry exists from then on)
        self.k = -1

    def update(self, frame):
        self.k += 1
        for ref in self.refs:
            if not T.visible(frame, self.entity[ref]):
                continue                                   # hidden: nothing of this object is read
            if OT.REFS[ref][1] == 'object':
                uv = frame['ann']['policy_uv'][self.entity[ref]]
                r, c = pixel(uv)
                now = (r, c, in_image(uv))
            else:
                now = frame['obj'][ref]
                if now not in OT.STATE_VALUES[OT.REFS[ref][2][1]]:
                    raise ValueError('state %r of %s' % (now, ref))
            if ref not in self.ref_value:
                self.ref_value[ref] = (self.k, now)
                continue
            if ref in self.past:
                continue                                   # history: kept as it is
            old = self.ref_value[ref][1]
            if OT.REFS[ref][1] == 'object':
                changed = (now[0] - old[0]) ** 2 + (now[1] - old[1]) ** 2 > MOVE_PX * MOVE_PX
            else:
                changed = now != old
            if changed:
                self.past[ref] = self.k

    def entries(self):
        """[(ref, reference value)] of the objects whose change has been observed, task order."""
        return [(ref, self.ref_value[ref][1]) for ref in self.refs if ref in self.past]

    def provenance(self):
        return {'k': self.k, 'reference': {r: v[0] for r, v in self.ref_value.items()}, 'changed': dict(self.past)}


def phrase(ref, value):
    return position_phrase(value) if OT.REFS[ref][1] == 'object' else value


def render_phrases(instruction, items):
    """items = [(ref, phrase)] in task order."""
    body = '; '.join('%s was %s' % (NAMES[instruction][ref], p) for ref, p in items)
    return instruction + PREFIX + (body or EMPTY) + '.'


def render(level, instruction, entries):
    """The text of a frame: level 'PAST', the task's instruction, PastMemory.entries()."""
    if level not in LEVELS:
        raise ValueError('not a past-observation level: %r' % (level,))
    if instruction not in OT.TASK_REFS:
        raise ValueError('Unknown LIBERO instruction: ' + instruction)
    order = tracked(instruction)
    refs = [r for r, _ in entries]
    if len(set(refs)) != len(refs) or any(r not in order for r in refs) or refs != sorted(refs, key=order.index):
        raise ValueError('entries are not task objects in task order: %r' % (refs,))
    return render_phrases(instruction, [(ref, phrase(ref, v)) for ref, v in entries])


_POS = re.compile(r'^at <(\d{1,3}), (\d{1,3})>$')


def valid_phrase(ref, p):
    kind = OT.REFS[ref][1]
    if kind == 'object':
        if p == OUTSIDE:
            return True
        m = _POS.match(p)
        return bool(m) and all(0 <= int(x) <= 255 and str(int(x)) == x for x in m.groups())
    if kind == 'state':
        return p in OT.STATE_VALUES[OT.REFS[ref][2][1]]
    return False


def decode(level, text):
    if level not in LEVELS:
        raise ValueError('not a past-observation level: %r' % (level,))
    hits = [i for i in OT.TASK_REFS if text.startswith(i + PREFIX)]
    if len(hits) != 1:
        raise DecodeError('no task instruction starts the text: %r' % text[:80])
    ins = hits[0]
    body = text[len(ins) + len(PREFIX):]
    if not body.endswith('.') or body.endswith(' .') or len(body) < 2:
        raise DecodeError('the past field must end with one period: %r' % body[-30:])
    body = body[:-1]
    items = []
    if body != EMPTY:
        order = tracked(ins)
        j = 0
        for part in body.split('; '):
            ref = next((r for r in order[j:] if part.startswith(NAMES[ins][r] + ' was ')), None)
            if ref is None:
                raise DecodeError('entry %r is not a task object of %r in task order' % (part, ins))
            p = part[len(NAMES[ins][ref] + ' was '):]
            if not valid_phrase(ref, p):
                raise DecodeError('bad value %r for %s' % (p, ref))
            items.append((ref, p))
            j = order.index(ref) + 1
    if render_phrases(ins, items) != text:
        raise DecodeError('not canonical: %r' % text[:120])
    return {'instruction': ins, 'entries': tuple(items)}


def episode_texts(instruction, records):
    """[text per frame] and [entries per frame] of one episode (records carry 'vis', 'ann' and 'obj')."""
    mem = PastMemory(instruction)
    texts, ents = [], []
    for f in records:
        mem.update(f)
        e = mem.entries()
        ents.append(e)
        texts.append(render('PAST', instruction, e))
    return texts, ents


def module_sha256():
    with open(__file__, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()
