"""RoboCasa365 remaining-steps text C[0,2]: a causal adapter over the per-step ground truth.

Remaining plan includes the current unfinished goal (LIBERO RP2 convention).
Independent goals are separated by semicolons, not a demonstrator-specific
"then" order. Task structure is programmatic; no official future segment order
or environment success bit is read. Hidden predicates do not advance counters.

The task predicates are reused read-only from robocasa_steps. Unlike its old
tracker, registered stateful callbacks are not called when their source entities
are hidden. Semantic metadata dependencies and the live adapter still require
32-task audits before any release. This file explicitly provides no C1 fallback.
"""
from __future__ import annotations

import copy
import inspect
from collections import OrderedDict

VERSION = 'robocasa-observable-plan-candidate-v1'
TRAINABLE_CONDITIONS = ()
CONDITION = 'I+Plan'
VIS_MIN_PX = 20
STABLE, UNDO = 3, 10


class MissingObservation(KeyError):
    pass


class ObservedSignals(dict):
    def __missing__(self, key):
        raise MissingObservation(key)


def closure_signals(fn, signal_names):
    """Conservative callback dependency inventory, not two sample executions.

    Captured dictionaries/lists can over-approximate dependencies; this loses
    coverage rather than treating a missing branch as observed. Runtime reads
    still fail closed. No environment or builder object is recursively read.
    """
    found, visited = set(), set()

    def visit(x):
        if isinstance(x, str):
            if x in signal_names:
                found.add(x)
            return
        if id(x) in visited:
            return
        visited.add(id(x))
        if isinstance(x, dict):
            for k, v in x.items():
                visit(k); visit(v)
        elif isinstance(x, (list, tuple, set, frozenset)):
            for v in x:
                visit(v)
        elif inspect.isfunction(x):
            visit(x.__defaults__)
            visit(x.__kwdefaults__)
            for cell in x.__closure__ or ():
                try:
                    visit(cell.cell_contents)
                except ValueError:
                    pass
    visit(fn)
    return found


def normalize_task_sources(task_name, plan, aliases):
    """Remove incidental scene-existence dependencies from C2 wording.

    This does not change the frozen step detector. WashLettuce's optional
    carrying container affects its pick wording, which C2 never emits; its
    wash predicate and instruction only concern the lettuce and sink. Tool
    selection depends on the named food, not unrelated distractors.
    """
    if task_name == 'WashLettuce':
        for p in plan:
            if p['key'] == 'wash_lettuce':
                assert not p['moved'] and p['release'] is False
                p['subject'] = ['lettuce']
                p['pick_text'] = 'pick up the lettuce'
                for field in ('predicate_entities', 'text_entities'):
                    p[field] = sorted(set(p[field]) - {'obj:lettuce_container'})
    if task_name == 'CuttingToolSelection':
        for p in plan:
            p['text_entities'] = sorted(set(p['text_entities']) | {'obj:food'})


class PlanState:
    """Record-driven causal state; unknown is distinct from false."""
    def __init__(self, metadata):
        if metadata['version'] != VERSION:
            raise ValueError('wrong plan record version')
        self.meta = copy.deepcopy(metadata)
        self.plan = self.meta['plan']
        self.keys = {s['key']: i for i, s in enumerate(self.plan)}
        if len(self.keys) != len(self.plan):
            raise ValueError('duplicate stage key')
        self.req = [[self.keys[k] for k in s['requires']] for s in self.plan]
        if any(j >= i for i, req in enumerate(self.req) for j in req):
            raise ValueError('plan dependencies must be acyclic and ordered')
        self.done = [False] * len(self.plan)
        self.run = [0] * len(self.plan)
        self.off = [0] * len(self.plan)
        self.moved = [False] * len(self.plan)
        self.seen_at, self.events, self.witnesses = {}, [], {}
        self.t = -1
        self.last_record = None

    def advance(self, record):
        self.t += 1
        if int(record['t']) != self.t or len(record['stages']) != len(self.plan):
            raise ValueError('noncontiguous frame or wrong plan width')
        visible = set(record['visible'])
        if not visible <= set(self.meta['entities']):
            raise ValueError('unknown visibility entity')
        for ent in visible:
            self.seen_at.setdefault(ent, self.t)
        held = record.get('held') or ''
        if 'obj:' + held not in visible:
            held = ''
        for i, st in enumerate(self.plan):
            if held in st['subject'] and held:
                self.moved[i] = True
            # Predicate provenance is checked again at the pure-record boundary.
            eligible = set(st['predicate_entities']) <= visible
            v = record['stages'][i] if eligible else {}
            cond, released = v.get('condition'), v.get('released')
            if (cond is not None and type(cond) is not bool) or (released is not None and type(released) is not bool):
                raise ValueError('predicates must be bool or unknown')
            if cond is None or released is None:
                # Missing frames break a consecutive witness. Do not undo a
                # previously witnessed fact merely because it became hidden.
                self.run[i] = self.off[i] = 0
                continue
            self.run[i] = self.run[i] + 1 if cond and released else 0
            self.off[i] = self.off[i] + 1 if not cond else 0
            deps_done = all(self.done[j] for j in self.req[i])
            names_known = set(st['text_entities']) <= self.seen_at.keys()
            if not self.done[i] and self.run[i] >= STABLE and deps_done and names_known and (
                    not st['moved'] or self.moved[i]):
                self.done[i] = True
                self.events.append([self.t, 'done', st['key']])
                self.witnesses[st['key']] = dict(frame=self.t, entities=st['predicate_entities'])
            elif self.done[i] and st['persistent'] and self.off[i] >= UNDO:
                self.done[i] = False
                self.moved[i] = False
                self.events.append([self.t, 'undone', st['key']])
        self.last_record = copy.deepcopy(record)
        return self.fields()

    def fields(self):
        remaining = {i for i, s in enumerate(self.plan)
                     if not self.done[i] and set(s['text_entities']) <= self.seen_at.keys()}
        # Respect physical prerequisites (put food in before closing the oven).
        # Tie-break independent goals by text/key, never future execution order
        # or metadata-dependent insertion order. Keep repeated equal phrases.
        ordered = []
        while remaining:
            ready = [i for i in remaining if not remaining.intersection(self.req[i])]
            if not ready:
                raise ValueError('cyclic remaining plan')
            i = min(ready, key=lambda j: (self.plan[j]['text'], self.plan[j]['key']))
            ordered.append(self.plan[i]['text'])
            remaining.remove(i)
        text = '; '.join(ordered)
        instruction = self.meta['instruction']
        return dict(plan=text, prompt=instruction + ('\nremaining plan: ' + text if text else ''))

    def snapshot(self):
        return dict(t=self.t, fields=self.fields(), done=list(self.done), events=copy.deepcopy(self.events),
                    seen_at=dict(self.seen_at), witnesses=copy.deepcopy(self.witnesses))


class EpisodePlan:
    """Live candidate. Supply bound pixel counts to reuse a runner's visibility.

    Otherwise it renders the existing three 256px segmentation cameras. It does
    not construct/advance a second v24 context or render RGB. Rendering memory
    and current semantic exceptions are deliberately not called accepted here.
    """
    def __init__(self, env, instruction, task_builder=None):
        import robocasa_steps as rs
        import robocasa_context_v24 as v24
        # Only the frozen v24 scene/alias setup is reused; observe() is never
        # called, so its C5/C6 extraction and rendering do not run a second time.
        self.scene = v24.EpisodeContext(env, instruction)
        self.task = rs.build(env) if task_builder is None else task_builder(env, rs)
        self.rs = rs
        self.emap = self.scene.entity_map(env)
        self.entities = list(self.emap.entities)
        self.aliases = dict(self.scene._aliases)
        self.grips = OrderedDict()
        names = set(self.task.signal_names) | {'touch:' + o for o in self.task.B.subjects}
        entity_of = dict(self.task.signal_entities)
        entity_of.update({'touch:' + o: ('obj:' + o,) for o in self.task.B.subjects})
        self.plan = self.task.plan()
        for p, st in zip(self.plan, self.task.stages):
            uses = set(p['uses'])
            for fn in (st['cond'], st['placed'], st['release'] if callable(st['release']) else None):
                uses |= closure_signals(fn, names)
            ents = {e for n in uses for e in entity_of.get(n, ())}
            # Subject release and grasp are only read when the subject is visible.
            ents |= {'obj:' + o for o in p['subject']}
            p['predicate_entities'] = sorted(self.aliases.get(e, e) for e in ents)
            p['text_entities'] = list(p['predicate_entities'])
            p['uses'] = sorted(uses)
        task_name = self.task.task
        # Metadata chosen from invisible objects needs its own witness; merely
        # masking this frame's numeric predicates would not cover these choices.
        if task_name == 'StackBowlsCabinet':
            self._add_text_gates(('obj:bowl1', 'obj:bowl2'))
        if task_name == 'ArrangeBreadBasket':
            self._add_text_gates(('fx:' + self.task.B.canon('cab'),))
        normalize_task_sources(task_name, self.plan, self.aliases)
        if task_name == 'RecycleBottlesByType':
            # Repair the old table's unconditional last "glass" phrase locally;
            # never mutate the frozen task definition or its consumers.
            for p in self.plan:
                if p['key'] == 'mystery_middle':
                    kind = self.task.B.meta['mystery_type']
                    p['text'] = 'put the %s bottle with the %s group' % (kind, 'plastics' if kind == 'plastic' else 'glass')
                    p['text_entities'] = sorted(set(p['text_entities']) | {'obj:mystery_middle'})
        self.state = PlanState(dict(version=VERSION, task=task_name, instruction=instruction,
                                    entities=self.entities, plan=self.plan))
        self.render_calls = 0

    def _add_text_gates(self, entities):
        for p in self.plan:
            p['text_entities'] = sorted(set(p['text_entities']) | {self.aliases.get(e, e) for e in entities})

    def metadata(self):
        return copy.deepcopy(self.state.meta)

    def observe(self, env, pixels=None):
        import numpy as np
        import w8rc_state as ws
        if pixels is None:
            pixels = ws.entity_pixels(env, self.emap)
            self.render_calls += 3
        px = np.asarray(pixels)
        if px.shape != (len(self.entities), 3) or px.dtype.kind not in 'iu' or np.any(px < 0) or np.any(px > 65536):
            raise ValueError('invalid visibility counts')
        visible = {e for e, p in zip(self.entities, px) if max(p) >= VIS_MIN_PX}
        s = ObservedSignals()
        for name, fn, entities in self.task.B.signals:
            required = {self.aliases.get(e, e) for e in entities}
            if not required:
                raise ValueError('signal has no declared observation sources: ' + name)
            if required <= visible:
                s[name] = fn(env)
        objects = tuple(o for o in self.task.B.subjects if 'obj:' + o in visible)
        if objects not in self.grips:
            if len(self.grips) >= 2:
                self.grips.popitem(last=False)
            self.grips[objects] = self.rs._Grip(env, objects)
        touch, held = self.grips[objects].read(env)
        for o, value in zip(objects, touch):
            s['touch:' + o] = bool(value)
        # No hidden held identity is exposed. Each subject-free predicate reads
        # only its own currently observed contact, not a guessed global release.
        s['held'] = held or ''
        values = []
        for p, st in zip(self.plan, self.task.stages):
            if not set(p['predicate_entities']) <= visible:
                values.append({})
                continue
            try:
                cond = bool(st['cond'](s))
                rel = st['release']
                if callable(rel):
                    released = bool(rel(s))
                elif rel and st['subject']:
                    released = not any(s['touch:' + o] for o in st['subject'])
                else:
                    released = True
                values.append(dict(condition=cond, released=released))
            except MissingObservation:
                values.append({})
        record = dict(t=self.state.t + 1, visible=sorted(visible), stages=values, held=held or '')
        self.state.advance(record)
        return record

    def fields(self):
        return self.state.fields()
