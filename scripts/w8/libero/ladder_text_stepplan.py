"""LIBERO current-step and remaining-plan texts: C[0,1]_F[P0] and C[0,2] (Context-for-VLA).
Python 3.8, standard library + ladder_text (names, the goal table, goal phrases); ladder_text.py is read, never changed.

Levels (release tables ST1 / RP2; on LIBERO the instruction fixes the task, so the step and the plan follow from it
and from what the cameras show, so these texts restate what the policy can already infer):
  ST1  C[0,1]_F[P0]  "<instruction>. Current step: <step>."   the step the current-oracle producer (posttrain_context.produce)
                     would be at: approach X | grasp X | place X inside|on Y | open | close | turn on | turn off X, or "release
                     the gripper and let the objects settle" when nothing is left. Objects by name (P0: ladder_text.name: "the
                     black bowl", "the stove"), no coordinates, no relation of the current scene.
  RP2  C[0,2]        "<instruction>. Remaining plan: <goal>, <goal>."   the task's goals that do not hold yet, in the goal
                     order of ladder_text.TASKS (the BDDL goal, Turnon included), each written as in the remaining part of
                     L5 / L5J / L5B (ladder_text.goal_phrase); the field is left out when every goal holds (the text is then
                     the instruction alone, S0: empty fields omitted).
Observability (the rule of the observability audit): both are rendered
from w8_libero_obs.ObservedMemory.annotation(): the target the producer picks (nearest unfinished goal, or the held goal
object) is redone from the positions an observer has (a goal entity at the position it had when it was last visible >= 20 px in
the front or the wrist camera; an entity never seen is no candidate), the goal predicates (progress) and the held objects are
the corpus annotation as v5 reads them. RP2 is therefore exactly L5's remaining part and carries L5's one documented boundary
case (one episode, 6 frames: the predicate of a cup pushed into the microwave turns true one frame after the cup was last
visible); the audit requires the same count and the same frames as L5's.

facts(instruction, annotation) -> {'step': (goal index | None, verb), 'remaining': (goal indexes)}; render(level, instruction,
annotation) writes the text; decode(level, text) parses it by its template and the task's own phrases (every step phrase and
goal phrase of the task is a table entry, unique) and raises DecodeError otherwise.
"""
import hashlib

import ladder_text as lt

VERSION = 'ladder-text-stepplan-v1'
LEVELS = ('ST1', 'RP2')
NAME = {'ST1': 'C[0,1]_F[P0]', 'RP2': 'C[0,2]'}
FIELD = {'ST1': 'Current step', 'RP2': 'Remaining plan'}
SETTLE = 'release the gripper and let the objects settle'
UNARY_VERB = {'open': 'open', 'close': 'close', 'turnon': 'turn on', 'turnoff': 'turn off'}
BINARY_VERBS = ('approach', 'grasp', 'place')


class DecodeError(ValueError):
    pass


def _producer(goals, sel, verb):
    """The producer's own wording of a step ('place akita black bowl 1 inside plate 1'), to check ann['subtask'] against."""
    import re
    label = lambda n: re.sub(r'_+', ' ', n).strip()  # noqa: E731
    g = goals[sel]
    if len(g) == 3:
        if verb == 'place':
            return 'place %s %s %s.' % (label(g[1]), 'inside' if g[0].lower() == 'in' else 'on', label(g[2]))
        return '%s %s.' % (verb, label(g[1]))
    return '%s %s.' % (UNARY_VERB[g[0].lower()], label(g[1]))


def facts(instruction, annotation):
    goals = lt.TASKS[instruction][3]
    sel, sub = annotation['selected_goal'], annotation['subtask']
    if sel is None:
        if sub != SETTLE + '.':
            raise ValueError('no selected goal but subtask %r' % sub)
        step = (None, 'release')
    else:
        g = goals[sel]
        if len(g) == 3:
            verb = sub.split(' ', 1)[0]
            if verb not in BINARY_VERBS:
                raise ValueError('subtask %r of goal %d' % (sub, sel))
        else:
            verb = UNARY_VERB[g[0].lower()]
        if _producer(goals, sel, verb) != sub:
            raise ValueError('subtask %r is not the producer wording of goal %d / %s' % (sub, sel, verb))
        step = (sel, verb)
    pred = annotation['current_predicates']
    if len(pred) != len(goals):
        raise ValueError('goal / predicate count mismatch for: ' + instruction)
    return {'instruction': instruction, 'step': step, 'remaining': tuple(i for i, ok in enumerate(pred) if not ok)}


def step_phrase(instruction, step):
    sel, verb = step
    if sel is None:
        return SETTLE
    g = lt.TASKS[instruction][3][sel]
    if len(g) == 3:
        if verb == 'place':
            return 'place %s %s %s' % (lt.name(instruction, g[1]), 'inside' if g[0].lower() == 'in' else 'on',
                                       lt.name(instruction, g[2]))
        return '%s %s' % (verb, lt.name(instruction, g[1]))
    return '%s %s' % (verb, lt.name(instruction, g[1]))


def render_facts(level, f):
    ins = f['instruction']
    if level == 'ST1':
        return '%s. %s: %s.' % (ins, FIELD[level], step_phrase(ins, f['step']))
    if level == 'RP2':
        goals = lt.TASKS[ins][3]
        if not f['remaining']:
            return ins
        return '%s. %s: %s.' % (ins, FIELD[level], ', '.join(lt.goal_phrase(ins, goals[i]) for i in f['remaining']))
    raise ValueError('not a step / plan level: %r' % (level,))


def render(level, instruction, annotation):
    return render_facts(level, facts(instruction, annotation))


# ---- decoding --------------------------------------------------------------------------------------------------------------
def _step_table(instruction):
    out = {SETTLE: (None, 'release')}
    goals = lt.TASKS[instruction][3]
    for i, g in enumerate(goals):
        verbs = BINARY_VERBS if len(g) == 3 else (UNARY_VERB[g[0].lower()],)
        for v in verbs:
            p = step_phrase(instruction, (i, v))
            if p in out:
                raise ValueError('step phrase %r of %r is not unique' % (p, instruction))
            out[p] = (i, v)
    return out


def _plan_table(instruction):
    out = {}
    for i, g in enumerate(lt.TASKS[instruction][3]):
        p = lt.goal_phrase(instruction, g)
        if p in out:
            raise ValueError('goal phrase %r of %r is not unique' % (p, instruction))
        out[p] = i
    return out


STEPS = {ins: _step_table(ins) for ins in lt.TASKS}
PLANS = {ins: _plan_table(ins) for ins in lt.TASKS}


def decode(level, text):
    hits = [i for i in lt.TASKS if text == i or text.startswith(i + '. ')]
    if len(hits) != 1:
        raise DecodeError('no task instruction starts the text: %r' % text[:80])
    ins = hits[0]
    rest = text[len(ins):]
    if level == 'ST1':
        head = '. %s: ' % FIELD[level]
        if not rest.startswith(head) or not rest.endswith('.'):
            raise DecodeError('bad step field: %r' % rest[:60])
        step = STEPS[ins].get(rest[len(head):-1])
        if step is None:
            raise DecodeError('not a step of the task: %r' % rest[len(head):])
        out = {'instruction': ins, 'step': step, 'remaining': None}
    elif level == 'RP2':
        if rest == '':
            rem = ()
        else:
            head = '. %s: ' % FIELD[level]
            if not rest.startswith(head) or not rest.endswith('.') or len(rest) == len(head) + 1:
                raise DecodeError('bad plan field: %r' % rest[:60])
            rem = tuple(PLANS[ins].get(x, -1) for x in rest[len(head):-1].split(', '))
            if -1 in rem or list(rem) != sorted(set(rem)):
                raise DecodeError('not goals of the task in goal order: %r' % rest[len(head):])
        out = {'instruction': ins, 'step': None, 'remaining': rem}
    else:
        raise ValueError('not a step / plan level: %r' % (level,))
    want = dict(out, step=out['step'] or (None, 'release'), remaining=out['remaining'] or ())
    if level == 'ST1':
        if render_facts(level, dict(want, remaining=())) != text:
            raise DecodeError('not canonical: %r' % text[:100])
    elif render_facts(level, want) != text:
        raise DecodeError('not canonical: %r' % text[:100])
    return out


def module_sha256():
    with open(__file__, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()
