"""Unreleased C1 target selector. Pure, causal, and independent of rendering.

This API selects an intended interaction target; it does not claim to recover
the demonstrator's future intention. Inputs are visibility-gated observations.
Unknown targets are explicit and must never be filled from simulator metadata.
"""
from __future__ import annotations

import copy
import math
from collections import deque

TARGET_API_VERSION = 'robocasa-causal-target-v2'
TRAINABLE_CONDITIONS = ()


class CausalTargetState:
    def __init__(self, metadata):
        from robocasa_plan_v1 import PlanState
        self.plan = PlanState(metadata)
        self.specs = copy.deepcopy(metadata['subtasks'])
        if len(self.specs) != len(self.plan.plan):
            raise ValueError('subtask/goal widths differ')
        self.active = None
        self.acquired = set()
        self.release_run = [0] * len(self.specs)
        self.last_seen = {}
        self.positions = {}
        self.base_previous = None
        self.base_speed = deque(maxlen=7)
        self.output = self._unknown('no_observation')

    def _unknown(self, reason, *, key=None):
        return dict(api_version=TARGET_API_VERSION, status='unknown',
                    frame=self.plan.t, stage_key=key, phase='unknown', skill='',
                    entity=None, component=None, target_status='unknown',text='none',
                    selection_basis=reason, evidence={})

    def advance(self, record):
        self.plan.advance(record)
        visible = set(record['visible'])
        t = self.plan.t
        for ent in visible:
            self.last_seen[ent] = t
        # Ignore hidden numeric values even if an upstream record contains them.
        for ent, xyz in record.get('positions', {}).items():
            if ent in visible:
                if len(xyz) != 3 or not all(math.isfinite(x) for x in xyz):
                    raise ValueError('invalid observed position')
                self.positions[ent] = list(xyz)
        eef = record.get('eef')
        if eef is None or len(eef) != 3 or not all(math.isfinite(x) for x in eef):
            raise ValueError('robot eef observation is required')
        base = record.get('base_xy')
        if base is not None:
            if len(base) != 2 or not all(math.isfinite(x) for x in base):
                raise ValueError('invalid robot base observation')
            if self.base_previous is not None:
                self.base_speed.append(math.dist(base, self.base_previous))
            self.base_previous = list(base)
        held = record.get('held') or ''
        if 'obj:' + held not in visible:
            held = ''
        for i, st in enumerate(self.plan.plan):
            carried=tuple(st['subject'])+tuple(self.specs[i].get('carry_surrogates',()))
            if held and held in carried:
                self.acquired.add(i)
                self.release_run[i] = 0
            if self.plan.done[i]:
                self.acquired.discard(i)
            elif st['subject'] and all('obj:' + o in visible for o in st['subject']):
                # A current visible release permits another pick. Hidden held
                # values cannot turn a remembered carry into a fresh pick.
                # Unknown completion evidence must not reset a remembered
                # carry into an invented fresh pick at the original source.
                v=record['stages'][i]
                if (not held and set(st['predicate_entities'])<=visible
                        and v.get('condition') is False):
                    self.release_run[i] += 1
                    if self.release_run[i] >= 3:
                        self.acquired.discard(i)
            else:
                self.release_run[i] = 0

        ready = [i for i in range(len(self.specs)) if not self.plan.done[i]
                 and all(self.plan.done[j] for j in self.plan.req[i])]
        if all(self.plan.done):
            self.active = None
            self.output = dict(api_version=TARGET_API_VERSION,status='known',frame=t,
                stage_key=None,phase='done',skill='done',entity=None,component=None,
                target_status='none',
                text='task complete',selection_basis='all_goals_observably_completed',
                evidence={e:self.last_seen[e] for st in self.plan.plan
                          for e in st['text_entities']})
            return self.current_target()

        def phase(i):
            sp = self.specs[i]
            if sp.get('pick') and i not in self.acquired:
                return 'pick'
            return sp['phase']

        def entry(i):
            sp = self.specs[i]
            return sp['pick'] if phase(i) == 'pick' else sp['action']

        def known(i):
            return set(entry(i)['sources']) <= self.last_seen.keys()

        named = [i for i in ready if known(i)]
        carrying = [i for i in named if held and held in
                    tuple(self.plan.plan[i]['subject'])+tuple(self.specs[i].get('carry_surrogates',()))]
        candidates = [i for i in named if entry(i)['entity'] in visible
                      and entry(i)['entity'] in self.positions]
        nearest=min(candidates,key=lambda i:(math.dist(self.positions[entry(i)['entity']],eef),
                                             self.plan.plan[i]['key'])) if candidates else None
        approach_switch=(nearest is not None and self.active in ready and self.active not in self.acquired
                         and nearest!=self.active and entry(self.active)['entity'] in visible
                         and entry(self.active)['entity'] in self.positions
                         and math.dist(self.positions[entry(nearest)['entity']],eef)<0.35
                         and math.dist(self.positions[entry(nearest)['entity']],eef)+0.15<
                             math.dist(self.positions[entry(self.active)['entity']],eef))
        if carrying:
            choice, basis = min(carrying), 'currently_visible_grasp'
        elif approach_switch:
            choice,basis=nearest,'current_visible_approach_revises_initial_target'
        elif self.active in ready:
            choice, basis = self.active, 'continue_observed_goal'
        else:
            if candidates:
                choice = min(candidates, key=lambda i: (
                    math.dist(self.positions[entry(i)['entity']], eef),
                    self.plan.plan[i]['key']))
                basis = 'nearest_currently_visible_ready_target'
            else:
                self.active = None
                self.output = self._unknown('no_observed_ready_target')
                return self.current_target()
        self.active = choice
        st, sp = self.plan.plan[choice], self.specs[choice]
        ent = entry(choice)
        if not known(choice):
            self.output = self._unknown('phase_target_not_observed', key=st['key'])
            return self.current_target()
        ph = phase(choice)
        skill = sp['pick_skill'] if ph == 'pick' else sp['skill']
        text = ent['text']
        # Trailing proprioceptive evidence only, never centered smoothing,
        # final navigation displacement, actions, or a future destination.
        navigating = (len(self.base_speed) >= 3
                      and sum(self.base_speed) / len(self.base_speed) > 0.004)
        if navigating and ent.get('navigation'):
            ph, skill, text = 'navigate', 'NavigateKitchen', ent['navigation']
        self.output = dict(api_version=TARGET_API_VERSION, status='known', frame=t,
                           stage_key=st['key'], phase=ph, skill=skill,
                           entity=None if ent.get('ambiguous_target') else ent['entity'],
                           component=None if ent.get('ambiguous_target') else ent.get('component'),
                           target_status='ambiguous' if ent.get('ambiguous_target') else 'unique',
                           text=text, selection_basis=basis,
                           evidence={e: self.last_seen[e] for e in ent['sources']})
        return self.current_target()

    def current_target(self):
        """Return a detached descriptor; no coordinates or hidden-state reads."""
        return copy.deepcopy(self.output)

    def snapshot(self):
        return dict(plan=self.plan.snapshot(), target=self.current_target(),
                    active=self.active, acquired=sorted(self.acquired),release_run=list(self.release_run))
