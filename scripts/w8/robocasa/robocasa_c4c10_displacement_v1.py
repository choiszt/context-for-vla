"""Unreleased C4 adapter for the pinned causal-target-v2 interface.

Only current, known, unique targets may supply geometry. Missing metric
anchors remain explicit missing evidence, never fixture-centre fallbacks.
This initial candidate resolves object centres; fixture anchors need the
separate inventory/geometry acceptance before a training publication.
"""
from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path

from robocasa_c4c10_v1 import displacement, rotate_world_vector_to_base
from robocasa_subtask_context_v2 import EpisodeContext as TargetContext
from robocasa_causal_target_v2 import CausalTargetState
from robocasa_context_v23 import PromptTokenizer

VERSION='robocasa-c4c10-displacement-candidate-v1'
GUARD_VERSION='c4c10-displacement-reject-overflow-v1'
CONDITIONS=('I','I+Disp')
TRAINABLE_CONDITIONS=()
TARGET_API='robocasa-causal-target-v2'
EXPECTED_TARGET_CODE={
    'robocasa_subtask_context_v2':'218a565986e7a6f1727ddd2db0b2cb6fc4e5d4afaea77e74c1fe0e4ae5c2ecc6',
    'robocasa_subtask_v2':'58efb7d06309520a2656734825cb412d6ba07cc1670e8088674aba2598cabbe2',
    'robocasa_causal_target_v2':'dd031ac6e825b34faab38b2cd54addc16cd797b0a9c46e6636cee865e66082e8',
    'robocasa_plan_v1':'af128ccba7789274b2df1390a98fc363c9df735bb4d7976c336d0bb5fbbc3232',
}


def verify_target_code():
    import importlib
    for name,digest in EXPECTED_TARGET_CODE.items():
        mod=importlib.import_module(name)
        if hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()!=digest:
            raise ValueError('causal target dependency changed: '+name)


def target_gate(target,visible,t):
    if target.get('api_version')!=TARGET_API or target.get('frame')!=t:
        raise ValueError('target API or prefix frame differs')
    if target.get('status')!='known':return 'target_unknown'
    if target.get('target_status')!='unique':return 'target_'+str(target.get('target_status'))
    ent=target.get('entity')
    if not isinstance(ent,str) or not ent.startswith(('obj:','fx:')):return 'target_missing'
    if ent not in visible:return 'target_not_currently_visible'
    if target.get('evidence',{}).get(ent)!=t:raise ValueError('target lacks same-frame visual witness')
    if any(type(v) is not int or v<0 or v>t for v in target['evidence'].values()):
        raise ValueError('target contains invalid/future witness')
    if target.get('phase') in ('wait','done'):return 'no_current_eef_motion_target'
    return None


def finite_vec(value,n):
    if len(value)!=n or not all(math.isfinite(float(v)) for v in value):raise ValueError('invalid observed geometry')
    return [float(v) for v in value]


def render_target(target,record,geometry):
    """Pure label kernel. Hidden or unselected geometry cannot enter the text."""
    reason=target_gate(target,set(record['visible']),record['t'])
    if reason:return dict(displacement='',reason=reason,anchor=None)
    ent=target['entity'];component=target.get('component')
    anchor=geometry.get('anchors',{}).get(ent)
    if anchor is None:return dict(displacement='',reason='metric_anchor_unresolved',anchor=None)
    if anchor.get('frame')!=record['t'] or anchor.get('entity')!=ent or anchor.get('component')!=component:
        raise ValueError('anchor does not bind current target')
    # This candidate deliberately has no generic facility centre rule.
    if not ent.startswith('obj:') or component is not None or anchor.get('kind')!='object_body_center':
        return dict(displacement='',reason='metric_anchor_rule_not_accepted',anchor=None)
    point=finite_vec(anchor['point_world'],3);eef=finite_vec(record['eef'],3)
    rot=finite_vec(geometry['base_rotation9'],9)
    vector=rotate_world_vector_to_base(rot,[x-y for x,y in zip(point,eef)])
    return dict(displacement=displacement(vector),reason='resolved',anchor=copy.deepcopy(anchor))


class RecordContext:
    def __init__(self,metadata):
        self.metadata=copy.deepcopy(metadata);self.causal=CausalTargetState(metadata)
        self.result=None;self.target=None

    @property
    def t(self):return self.causal.plan.t

    @property
    def events(self):return self.causal.plan.events

    def advance(self,record,geometry):
        self.target=self.causal.advance(copy.deepcopy(record))
        self.result=render_target(self.target,record,geometry)
        return self.fields()

    def fields(self):
        if self.result is None:raise ValueError('observe before rendering')
        return {'displacement':self.result['displacement']}

    def prompt(self,condition,n_tokens=None,tokenizer=None):
        if condition not in CONDITIONS:raise ValueError('unknown C4 condition: '+condition)
        instruction=self.metadata['instruction'].strip();value=self.fields()['displacement']
        return instruction+('\ndisplacement: '+value if condition=='I+Disp' and value else '')

    def prompt_guarded(self,condition,max_tokens,tokenizer,n_tokens=None):
        if tokenizer is None:raise ValueError('bound tokenizer required')
        prompt=self.prompt(condition);count=tokenizer.count(prompt)
        if max_tokens and count>max_tokens:raise ValueError('C4 prompt exceeds cap; truncation refused')
        return prompt,dict(fired=False,dropped_memory=0,dropped_progress=0,tokens_before=count,tokens=count)

    def snapshot(self):
        return dict(frame=self.t,target=copy.deepcopy(self.target),result=copy.deepcopy(self.result),fields=self.fields())


class EpisodeContext(RecordContext):
    def __init__(self,env,instruction):
        verify_target_code()
        self.selector=TargetContext(env,instruction)
        super().__init__(self.selector.subtask_metadata())
        site=env.robots[0].robot_model.base.correct_naming('center')
        self.base_site=int(env.sim.model.site_name2id(site))
        self.last_record=self.last_geometry=None

    @property
    def render_calls(self):return self.selector.render_calls

    @property
    def px(self):return self.selector.px

    @property
    def entities(self):return self.selector.entities

    def observe(self,env,pixels=None):
        record=self.selector.observe(env,pixels=pixels)
        target=self.selector.current_target();anchors={}
        if target_gate(target,set(record['visible']),record['t']) is None:
            ent=target['entity']
            if ent.startswith('obj:') and target.get('component') is None:
                # These positions were read only for currently visible entities
                # by the pinned upstream observer; do not query hidden objects.
                anchors[ent]=dict(entity=ent,component=None,frame=record['t'],kind='object_body_center',
                                  point_world=finite_vec(record['positions'][ent],3))
        geometry=dict(base_rotation9=finite_vec(env.sim.data.site_xmat[self.base_site],9),anchors=anchors)
        self.advance(record,geometry)
        if self.target!=target:raise ValueError('live/record causal selector differs')
        self.last_record=copy.deepcopy(record);self.last_geometry=copy.deepcopy(geometry)
        return self.fields()
