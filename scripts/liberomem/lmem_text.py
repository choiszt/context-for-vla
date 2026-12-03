"""LIBERO-Mem texts (Context-for-VLA): pure renderers over the
lmem_state frame records of one episode, offline (release builder, audits) and online (evaluation runner) through the same
Memory.update() / Memory.texts() calls, once per frame in order. Python 3.8, standard library only.

Levels (condition IDs as RoboMME / RoboCasa; names scripts/naming/condition_names.py, env code LMEM):
  I     C[0]            the benchmark instruction (BDDL :language)
  I+P   C[0,5]          + 'progress: ...'  steps completed so far, counts only, no positions
  I+M   C[0,6]_F[P2]    + 'memory: ...'    observed facts that the current images cannot tell (identical bowls / plates,
                                           the cheese inside a basket), objects at their front-image pixel <row, col>
  I+PM  C[0,5,6]_F[P2]  both lines
Unified template: one keyed line per field, fixed order, 'none' when a
field has nothing yet (as the RoboMME / RoboCasa I+PM tables). Pixels: the LIBERO front-image pixel convention (as in w8_libero_text), '<row, col>' =
round(policy_uv * 255) in the policy's 256 x 256 front image; 'outside the front view' when the projection leaves it.

Content by task family (T = the paper's task number):
  back    T1-T6  subject = the bowl (T1, T3, T5, T6) or the bottle (T2, T4), goal On(subject, its start plate) N times
          progress  'picked up the bowl 2 times; put it back on its plate 1 time'
          memory    'the bowl came from the plate now at <r, c>'
  move    T7, T8 two / three identical bowls moved between plates through the empty plate
          progress  'picked up a bowl 3 times; completed 2 moves'
          memory    'the bowl now at <r, c> came from the plate now at <r, c>; ...' (one item per bowl, ordered by the
                    start plate's front-image column, then row)
  basket  T9, T10 the cream cheese into a basket, then that basket (T9) / the other one (T10) to the centre
          progress  ordered first occurrences: 'picked up the cream cheese', 'put the cream cheese in a basket',
                    'picked up a basket', 'moved a basket to the center'
          memory    'the cream cheese started at <r, c>' (+ '; the cream cheese is in the basket now at <r, c>')
Counts of completed subgoals are the benchmark tracker's (rec['sat']: Sequence subgoals, the same code online).

Observability (a context may only contain what has been observed): an object is VISIBLE at a frame iff its mask has >= 20 px in the front
or the wrist render of that frame. Every value a text uses was observed at or before the frame:
  - positions: the last frame the object was visible (an object never seen has no position and no item);
  - a start plate: the first frame at which the object rests on a plate (On, not held) with both visible;
  - the cheese's start: its first visible frame; 'in the basket': set at a frame where In(cheese, basket) holds with the
    cheese and that basket visible, kept until the cheese is picked up again;
  - a pick-up: the object visible, >= LIFT_M = 2 cm above its first visible (resting) height and within NEAR_M (per
    object class) of the gripper, for PICK_ON consecutive frames (ended by PICK_OFF consecutive frames otherwise). Geometry, not the
    simulator's grasp test: LIBERO's two-finger contact check misses bowls lifted by the rim (e.g. a bowl lifted 8 cm in one T8 demo);
  - subgoal counts: the tracker (audited: the subject must be visible when a subgoal is registered).
Memory.provenance() returns the source frame of every value for scripts/liberomem/lmem_audit.py.
"""
import hashlib

VERSION = 'lmem-text-v1'
VIS_MIN_PX = 20
LIFT_M = 0.02
# gripper-to-object-centre distance while an object is carried (measured on replayed demos: bowl 0.046-0.076 m, bottle
# 0.137, cheese 0.028, basket 0.133-0.149; the cheese inside a carried basket sits 0.13-0.15 m away and is NOT picked up)
NEAR_M = {'akita_black_bowl': 0.10, 'wine_bottle': 0.18, 'cream_cheese': 0.06, 'basket': 0.20}
PICK_ON = 3
PICK_OFF = 3
OUTSIDE = 'outside the front view'
LEVELS = {'I': 'C[0]', 'I+P': 'C[0,5]', 'I+M': 'C[0,6]_F[P2]', 'I+PM': 'C[0,5,6]_F[P2]'}
FAMILY = {1: 'back', 2: 'back', 3: 'back', 4: 'back', 5: 'back', 6: 'back', 7: 'move', 8: 'move', 9: 'basket',
          10: 'basket'}
SUBJECT = {1: 'akita_black_bowl_1', 2: 'wine_bottle_1', 3: 'akita_black_bowl_1', 4: 'wine_bottle_1',
           5: 'akita_black_bowl_1', 6: 'akita_black_bowl_1'}
CHEESE = 'cream_cheese_1'


def visible(rec, o):
    return max(rec['vis'][o]) >= VIS_MIN_PX


def pixel(uv):
    u, v = float(uv[0]), float(uv[1])
    if 0 <= u <= 1 and 0 <= v <= 1:
        return '<%d, %d>' % (int(round(v * 255)), int(round(u * 255)))
    return OUTSIDE


def times(n, word='time'):
    return '%d %s' % (n, word if n == 1 else word + 's')


def word(obj):
    return 'bottle' if obj.startswith('wine_bottle') else 'bowl'


class Memory:
    """Observer state over one episode's frame records (update once per frame, in order)."""

    def __init__(self, task_no, scene):
        self.task_no = int(task_no)
        self.family = FAMILY[self.task_no]
        self.objects = list(scene['objects'])
        self.plates = list(scene['plates'])
        self.baskets = list(scene['baskets'])
        self.bowls = [o for o in self.objects if o.startswith('akita_black_bowl_')]
        if self.family == 'back':
            self.movables = [SUBJECT[self.task_no]]
        elif self.family == 'move':
            self.movables = list(self.bowls)
        else:
            self.movables = []
        self.pickables = list(self.movables) if self.family != 'basket' else [CHEESE] + list(self.baskets)
        self.k = -1
        self.uv, self.seen_k = {}, {}
        self.origin = {}                  # movable -> [plate, frame]
        self.rest_z, self.rest_k = {}, {}
        self.on_run = {o: 0 for o in self.pickables}
        self.off_run = {o: 0 for o in self.pickables}
        self.lifting = {o: False for o in self.pickables}
        self.picks = {o: [] for o in self.pickables}     # frames at which each pick-up was counted
        self.start = None                 # basket family: [uv, frame] of the cheese's first visible position
        self.cheese_in = None             # [basket, frame]
        self.events = []                  # basket family: [text, frame] in order of first occurrence
        self.sat = []
        self.sat_k = []                   # frame at which each subgoal first appeared in rec['sat']

    def update(self, rec):
        self.k += 1
        k = self.k
        for o in self.objects:
            if visible(rec, o):
                self.uv[o] = list(rec['uv'][o])
                self.seen_k[o] = k
        rel = {tuple(r) for r in rec['rel']}
        held = set(rec['held'])
        for o in self.movables:
            if o in self.origin or o in held or not visible(rec, o):
                continue
            for p in self.plates:
                if ('on', o, p) in rel and visible(rec, p):
                    self.origin[o] = [p, k]
                    break
        eef = rec['eef']
        for o in self.pickables:
            vis = visible(rec, o)
            xyz = rec['xyz'][o]
            if vis and o not in self.rest_z:
                self.rest_z[o], self.rest_k[o] = float(xyz[2]), k     # its first visible height: resting at the start
            lifted = (vis and o in self.rest_z and float(xyz[2]) - self.rest_z[o] >= LIFT_M
                      and sum((float(a) - float(b)) ** 2 for a, b in zip(eef, xyz)) ** 0.5 < NEAR_M[o.rsplit('_', 1)[0]])
            if lifted:
                self.on_run[o] += 1
                self.off_run[o] = 0
            else:
                self.on_run[o] = 0
                self.off_run[o] += 1
                if self.off_run[o] >= PICK_OFF:
                    self.lifting[o] = False
            if not self.lifting[o] and self.on_run[o] >= PICK_ON:
                self.lifting[o] = True
                self.picks[o].append(k)
        if len(rec['sat']) > len(self.sat):
            self.sat_k += [k] * (len(rec['sat']) - len(self.sat))
        self.sat = [list(s) for s in rec['sat']]
        if self.family == 'basket':
            if self.start is None and visible(rec, CHEESE):
                self.start = [list(rec['uv'][CHEESE]), k]
            if visible(rec, CHEESE):
                # seen inside a basket that is itself visible -> remembered until the cheese is picked up again (the
                # contain-region test itself flickers once the basket is carried and set down)
                inside = [b for b in self.baskets if visible(rec, b) and ('in', CHEESE, b + '_contain_region') in rel]
                if inside and (self.cheese_in is None or self.cheese_in[0] != inside[0]):
                    self.cheese_in = [inside[0], k]
            if self.cheese_in is not None and self.picks[CHEESE] and self.picks[CHEESE][-1] > self.cheese_in[1]:
                self.cheese_in = None
            have = {e[0] for e in self.events}
            todo = []
            if self.picks[CHEESE]:
                todo.append('picked up the cream cheese')
            if len(self.sat) >= 1:
                todo.append('put the cream cheese in a basket')
            if any(self.picks[b] for b in self.baskets):
                todo.append('picked up a basket')
            if len(self.sat) >= 2:
                todo.append('moved a basket to the center')
            for t in todo:
                if t not in have:
                    self.events.append([t, k])

    # ------------------------------------------------------------------ texts
    def progress(self):
        m = len(self.sat)
        if self.family == 'back':
            o = SUBJECT[self.task_no]
            parts = []
            if self.picks[o]:
                parts.append('picked up the %s %s' % (word(o), times(len(self.picks[o]))))
            if m:
                parts.append('put it back on its plate %s' % times(m))
        elif self.family == 'move':
            n = sum(len(self.picks[o]) for o in self.bowls)
            parts = []
            if n:
                parts.append('picked up a bowl %s' % times(n))
            if m:
                parts.append('completed %s' % times(m, 'move'))
        else:
            parts = [e[0] for e in self.events]
        return '; '.join(parts) if parts else 'none'

    def memory(self):
        if self.family == 'back':
            o = SUBJECT[self.task_no]
            if o not in self.origin:
                return 'none'
            return 'the %s came from the plate now at %s' % (word(o), pixel(self.uv[self.origin[o][0]]))
        if self.family == 'move':
            items = []
            for o in self.bowls:
                if o in self.origin:
                    pu = self.uv[self.origin[o][0]]
                    items.append(((round(float(pu[0]), 4), round(float(pu[1]), 4)),
                                  'the bowl now at %s came from the plate now at %s' % (pixel(self.uv[o]), pixel(pu))))
            return '; '.join(t for _, t in sorted(items)) if items else 'none'
        items = []
        if self.start is not None:
            items.append('the cream cheese started at %s' % pixel(self.start[0]))
        if self.cheese_in is not None:
            items.append('the cream cheese is in the basket now at %s' % pixel(self.uv[self.cheese_in[0]]))
        return '; '.join(items) if items else 'none'

    def texts(self):
        return {'progress': self.progress(), 'memory': self.memory()}

    def provenance(self):
        """Source frame of every value the current texts use (lmem_audit H-src)."""
        src = {'k': self.k, 'uv_seen': dict(self.seen_k), 'origin': {o: list(v) for o, v in self.origin.items()},
               'picks': {o: list(v) for o, v in self.picks.items()}, 'sat_k': list(self.sat_k)}
        if self.family == 'basket':
            src.update({'start': self.start[1] if self.start else None,
                        'cheese_in': list(self.cheese_in) if self.cheese_in else None,
                        'events': [list(e) for e in self.events]})
        return src


def prompt(level, instruction, texts):
    if level not in LEVELS:
        raise ValueError('Unknown LIBERO-Mem level: ' + str(level))
    lines = [instruction]
    if level in ('I+P', 'I+PM'):
        lines.append('progress: ' + texts['progress'])
    if level in ('I+M', 'I+PM'):
        lines.append('memory: ' + texts['memory'])
    return '\n'.join(lines)


def episode_texts(task_no, scene, records):
    """[{progress, memory}] for every frame of one episode (the release builder's and the audits' entry point)."""
    mem = Memory(task_no, scene)
    out = []
    for rec in records:
        mem.update(rec)
        out.append(mem.texts())
    return out


def module_sha256():
    with open(__file__, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()
