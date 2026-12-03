"""Test-time state-text probes of the +dyn LIBERO evaluation.

Used by the LIBERO evaluation next to the runner (scripts/run_ladder_eval.py) and ladder_text_formats.py (the S1j JSON /
S1c code renderer). Python 3.8, standard library + ladder_text (+ ladder_text_formats for the formats).
Every probe starts from the correct text of the frame in the run's own format: L5 = ladder_text.render('L5',
instruction, the observed annotation w8_libero_obs.ObservedMemory.annotation(frame)) -- the v5 text; L5J / L5B =
ladder_text_formats.render(level, instruction, the same annotation) -- the formats text. Probe ids are
'L5' + format ('' plain, 'J' JSON = S1j, 'B' code = S1c, BDDL-style predicates) + kind:

  W    legal wrong value: the text of a donor frame (DonorLibrary.lookup): among the frames of the task's training
       demonstrations, the one nearest in normalized time that differs from the current frame in at least one field
       (Scene, Progress, Holding); the next nearest if the nearest differs in none. Formats: the donor frame's facts
       (ladder_text_formats.decode of its L5 text, the release's own round trip) rendered in the run's format, i.e. the
       donor frame's L5J / L5B row of the release.
  T    stale: the same episode's correct text STALE_STEPS environment steps earlier (frame 0 before step 50).
  FS / FP / FH   one field wrong: the correct text with only Scene / Progress (done and remaining) / Holding taken from
       the W donor frame (a donor that differs in another field leaves the text unchanged; logged as equal).
  XV   every fact inverted (diagnostic): ladder_text.render_false_state of the observed annotation (relations mirrored,
       articulation flipped, progress and holding inverted; 'near' stays 'near'); formats: its facts in the format.
  Z    format probe: the frame's own fields with every value replaced by 'none' (same instruction, same number of Scene
       facts, done / remaining goals and held objects, same arity). Plain text: an empty list keeps its single word
       ('done - none'; 'Holding: nothing' -> 'none'); JSON / code keep an empty list / null / '(:holding)' as it is.
  GSWAP / GSWAPJ / GSWAPB (instruction runs): the swapped-in task's instruction as L3 / L3J / L3B (SWAP_LEVEL).

Time alignment (verified against the corpus builder and run_ladder_eval.py): a corpus frame k is
the observation before the k-th recorded action after reset, set_init_state and 10 settle steps of [0]*6 + [-1] (idle
actions dropped); the runner's step t is the observation after reset, set_init_state and the same 10 settle steps
(LIBERO_DUMMY_ACTION) followed by t policy actions. Step t and frame k = t are therefore both "t actions after the
settled start". A demonstration of T frames puts frame k at normalized time k / T; a live step t at t / t_ref, t_ref =
the task's median training-demonstration length (frames) in the library.
"""
import bisect
import gzip
import hashlib
import json
import pathlib

import ladder_text

VERSION = 'libero-dyn-probes-v1'
LIBRARY_VERSION = 'dyn-donor-library-v1'
KINDS = ('W', 'T', 'FS', 'FP', 'FH', 'XV', 'Z')
FORMATS = {'': 'L5', 'J': 'L5J', 'B': 'L5B'}
L5_PROBES = tuple('L5' + f + k for f in ('', 'J', 'B') for k in KINDS)
DONOR_KINDS = ('W', 'FS', 'FP', 'FH')
DONOR_PROBES = tuple(c for c in L5_PROBES if c[2:].lstrip('JB') in DONOR_KINDS)
SWAP_LEVEL = {'GSWAP': 'L3', 'GSWAPJ': 'L3J', 'GSWAPB': 'L3B'}
FIELDS = ('scene', 'progress', 'holding')
ONE_FIELD = {'FS': 0, 'FP': 1, 'FH': 2}
STALE_STEPS = 50
KIND_DESCRIPTION = {
    'W': 'legal wrong value: the nearest-in-normalized-time training frame of the task that differs in >= 1 field '
         '(Scene / Progress / Holding)',
    'T': 'stale: the episode\'s own correct text %d environment steps earlier (frame 0 before step %d)'
         % (STALE_STEPS, STALE_STEPS),
    'FS': 'one field wrong: Scene from the W donor frame, Progress and Holding correct',
    'FP': 'one field wrong: Progress from the W donor frame, Scene and Holding correct',
    'FH': 'one field wrong: Holding from the W donor frame, Scene and Progress correct',
    'XV': 'every fact inverted (diagnostic): render_false_state of the observed annotation; near is not inverted',
    'Z': 'format probe: the frame\'s own fields, every value replaced by none',
}
DEFAULT_LIBRARY = pathlib.Path(__file__).resolve().parent / 'dyn_assets' / 'donor-library-v1.json.gz'


def parse(condition):
    """'L5JFS' -> ('L5J', 'FS'); 'L5W' -> ('L5', 'W')."""
    if condition not in L5_PROBES:
        raise ValueError('Not a dyn L5 probe: ' + str(condition))
    rest = condition[2:]
    f = rest[0] if rest[:1] in ('J', 'B') and rest[1:] in KINDS else ''
    return FORMATS[f], rest[len(f):]


def description(condition):
    level, kind = parse(condition)
    return '%s (in %s)' % (KIND_DESCRIPTION[kind], level)


def _formats():
    import ladder_text_formats
    return ladder_text_formats


# ------------------------------------------------------------------------------------------------ L5 text fields
def split_l5(text, instruction):
    """(scene, progress, holding) of an L5 text '<instruction>. Scene: <facts>. Progress: done - ..; remaining - ...
    Holding: <held>.' (ladder_text.render 'L5' / render_false_state)."""
    head = instruction + '. Scene: '
    if not text.startswith(head) or not text.endswith('.'):
        raise ValueError('Not an L5 text of %r: %r' % (instruction, text[:80]))
    body = text[len(head):-1]
    scene, sep1, rest = body.partition('. Progress: ')
    progress, sep2, holding = rest.partition('. Holding: ')
    if not sep1 or not sep2 or '. Progress: ' in rest or '. Holding: ' in holding:
        raise ValueError('L5 fields not found in %r' % text[:120])
    if not progress.startswith('done - ') or '; remaining - ' not in progress:
        raise ValueError('Unexpected Progress field: %r' % progress)
    return scene, progress, holding


def join_l5(instruction, scene, progress, holding):
    return '%s. Scene: %s. Progress: %s. Holding: %s.' % (instruction, scene, progress, holding)


def none_text(text, instruction):
    """Plain L5Z: the same fields and item counts, every value 'none' (empty lists keep their single 'none')."""
    scene, progress, holding = split_l5(text, instruction)
    done, _, remaining = progress[len('done - '):].partition('; remaining - ')

    def nones(items, sep, empty):
        n = 0 if items == empty else len(items.split(sep))
        return sep.join(['none'] * max(1, n))
    return join_l5(instruction, nones(scene, '; ', None),
                   'done - %s; remaining - %s' % (nones(done, ', ', 'none'), nones(remaining, ', ', 'none')),
                   nones(holding, ', ', 'nothing'))


def _arity(fact_or_goal):
    if fact_or_goal[0] in ('rel', 'out'):
        return 2
    if fact_or_goal[0] == 'state':
        return 1
    return len(fact_or_goal) - 1


def none_format(level, facts):
    """JSON / code (S1c) L5Z from the frame's facts: every predicate word and name -> 'none', same arity and counts."""
    fmt = _formats()
    ins = facts['instruction']
    if level == 'L5J':
        atom = lambda x: {'none': ['none'] * _arity(x)}  # noqa: E731
        held = facts['holding']
        return fmt._dumps({'instruction': fmt.json_instruction(ins), 'scene': [atom(x) for x in facts['scene']],
                           'progress': {'done': [atom(g) for g in facts['done']],
                                        'remaining': [atom(g) for g in facts['remaining']]},
                           'holding': None if not held else 'none' if len(held) == 1 else ['none'] * len(held)})
    if level == 'L5B':
        atom = lambda x: '(%s)' % ' '.join(['none'] * (1 + _arity(x)))  # noqa: E731
        return '(:instruction %s) %s (:progress %s %s) %s' % (
            fmt.bddl_instruction(ins), fmt._bsection('scene', [atom(x) for x in facts['scene']]),
            fmt._bsection('done', [atom(g) for g in facts['done']]),
            fmt._bsection('remaining', [atom(g) for g in facts['remaining']]),
            fmt._bsection('holding', ['none'] * len(facts['holding'])))
    raise ValueError('none_format: ' + str(level))


def swap_text(condition, target_instruction):
    """GSWAP / GSWAPJ / GSWAPB: the swapped-in task's instruction in L3 / L3J / L3B."""
    level = SWAP_LEVEL[condition]
    return target_instruction if level == 'L3' else _formats().render(level, target_instruction)


# ------------------------------------------------------------------------------------------------ donor library
class DonorLibrary:
    """Per-frame L5 fields of the training demonstrations of every task (build_donor_library.py)."""

    def __init__(self, path=None):
        self.path = pathlib.Path(path or DEFAULT_LIBRARY)
        raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        data = json.loads(gzip.decompress(raw).decode('utf-8'))
        if data.get('version') != LIBRARY_VERSION:
            raise ValueError('Unexpected donor library version: %r' % data.get('version'))
        self.meta = {k: v for k, v in data.items() if k not in ('strings', 'tasks')}
        self.strings = data['strings']
        self.tasks = data['tasks']
        self._index = {}

    def t_ref(self, instruction):
        return int(self.tasks[instruction]['t_ref'])

    def fields(self, ids):
        return tuple(self.strings[f][i] for f, i in zip(FIELDS, ids))

    def index(self, instruction):
        """Distinct normalized times of the task (ascending) and, per time, its frames ordered by (episode, frame)."""
        if instruction not in self._index:
            if instruction not in self.tasks:
                raise ValueError('Task not in the donor library: ' + instruction)
            groups = {}
            for demo in self.tasks[instruction]['demos']:
                T = int(demo['frames'])
                for k, ids in enumerate(demo['fields']):
                    groups.setdefault(k / T, []).append((int(demo['episode_index']), k, tuple(ids)))
            taus = sorted(groups)
            self._index[instruction] = (taus, [sorted(groups[t]) for t in taus])
        return self._index[instruction]

    def lookup(self, instruction, tau, current, exclude_episode=None):
        """The donor frame for a current frame at normalized time `tau` with fields `current`: candidates in order of
        (|tau' - tau|, tau', episode, frame); the first whose fields differ in at least one. None if no frame of the
        task (other than exclude_episode's) differs."""
        taus, groups = self.index(instruction)
        current = tuple(current)
        hi = bisect.bisect_left(taus, tau)
        lo = hi - 1
        skipped = 0
        while lo >= 0 or hi < len(taus):
            if hi >= len(taus) or (lo >= 0 and tau - taus[lo] <= taus[hi] - tau):
                pick, lo = lo, lo - 1
            else:
                pick, hi = hi, hi + 1
            for episode, k, ids in groups[pick]:
                if episode == exclude_episode:
                    continue
                fields = self.fields(ids)
                differs = [f for f, a, b in zip(FIELDS, fields, current) if a != b]
                if differs:
                    return {'episode_index': episode, 'frame': k, 'tau': taus[pick],
                            'delta_tau': abs(taus[pick] - tau), 'skipped': skipped, 'fields': fields,
                            'differs': differs}
                skipped += 1
        return None


_LIBRARY = {}


def library(path=None):
    key = str(path or DEFAULT_LIBRARY)
    if key not in _LIBRARY:
        _LIBRARY[key] = DonorLibrary(path)
    return _LIBRARY[key]


# ------------------------------------------------------------------------------------------------ one episode
class EpisodeProbe:
    """Serves one probe condition through an episode. Per frame t: correct = record(t, annotation) renders the frame's
    correct text in the run's format; at a chunk start serve(t, annotation) -> (text, info); then compare(t) counts
    the frames whose served text differs from that frame's correct text."""

    def __init__(self, condition, instruction, donors=None):
        self.condition, self.instruction = condition, instruction
        self.level, self.kind = parse(condition)
        self.donors = donors if donors is not None or self.kind not in DONOR_KINDS else library()
        self.t_ref = self.donors.t_ref(instruction) if self.kind in DONOR_KINDS else None
        self.history = {}
        self.plain = None
        self.served = None
        self.calls = []
        self.frames = self.frames_differ = 0

    def render(self, annotation):
        plain = ladder_text.render('L5', self.instruction, annotation)
        if self.level == 'L5':
            return plain, plain
        return _formats().render(self.level, self.instruction, annotation), plain

    def record(self, step, annotation):
        correct, self.plain = self.render(annotation)
        self.history[step] = correct
        return correct

    def serve(self, step, annotation):
        ins, kind, level = self.instruction, self.kind, self.level
        correct = self.history[step]
        info = {'step': step}
        if kind == 'T':
            source = max(0, step - STALE_STEPS)
            text = self.history[source]
            info['source_step'] = source
        elif kind in DONOR_KINDS:
            current = split_l5(self.plain, ins)
            tau = step / float(self.t_ref)
            donor = self.donors.lookup(ins, tau, current)
            info['tau'] = round(tau, 5)
            if donor is None:
                text = correct
                info['donor'] = None
            else:
                fields = list(donor['fields'])
                if kind in ONE_FIELD:
                    i = ONE_FIELD[kind]
                    fields = list(current)
                    fields[i] = donor['fields'][i]
                    info['replacement_equal'] = donor['fields'][i] == current[i]
                plain = join_l5(ins, *fields)
                text = plain if level == 'L5' else self._format_text(plain)
                info['donor'] = {k: donor[k] for k in ('episode_index', 'frame', 'skipped', 'differs')}
                info['donor']['tau'] = round(donor['tau'], 5)
        elif kind == 'XV':
            plain = ladder_text.render_false_state(ins, annotation)
            text = plain if level == 'L5' else self._format_text(plain)
        else:  # Z
            text = none_text(self.plain, ins) if level == 'L5' else none_format(level, _formats().facts(ins, annotation))
        info['equal'] = text == correct
        self.served = text
        self.calls.append(info)
        return text, info

    def _format_text(self, plain):
        """A plain L5 text of the task (donor, one-field or inverted) in the run's format: its facts, rendered."""
        fmt = _formats()
        return fmt.render_facts(self.level, fmt.decode('L5', plain))

    def compare(self, step):
        if self.served is not None:
            self.frames += 1
            self.frames_differ += self.served != self.history[step]

    def summary(self):
        n = len(self.calls)
        out = {'probe': self.condition, 'level': self.level, 'kind': self.kind, 'version': VERSION, 'calls': n,
               'calls_differ': sum(not x['equal'] for x in self.calls),
               'frames': self.frames, 'frames_differ': self.frames_differ,
               'equal_steps': [x['step'] for x in self.calls if x['equal']]}
        out['calls_differ_fraction'] = out['calls_differ'] / n if n else None
        out['frames_differ_fraction'] = self.frames_differ / self.frames if self.frames else None
        if self.kind in DONOR_KINDS:
            donors = [x for x in self.calls if x.get('donor')]
            out.update(t_ref=self.t_ref, library_sha256=self.donors.sha256,
                       no_donor_calls=n - len(donors),
                       fields_differ={f: sum(f in x['donor']['differs'] for x in donors) for f in FIELDS},
                       donor_episodes=sorted({x['donor']['episode_index'] for x in donors}),
                       fallback_calls=sum(1 for x in donors if x['donor']['skipped']),
                       max_delta_tau=max([abs(x['donor']['tau'] - x['tau']) for x in donors] or [0.0]))
            if self.kind in ONE_FIELD:
                out['replacement_equal_steps'] = [x['step'] for x in self.calls if x.get('replacement_equal')]
        if self.kind == 'T':
            out['stale_equal_steps'] = out['equal_steps']
        return out
