"""RoboCasa365 displacement C[0,4]_F[P2·cm]: adds source-pinned, unique fixture metric points.

No new renderer. All fixture geometry follows the current visible causal
target. Multi-button and unsupported placement regions remain unresolved.
"""
import copy
import hashlib
import inspect
from pathlib import Path

import robocasa_c4c10_displacement_v1 as base
from c4c10_anchor_inventory import fixture_inventory, current_fixture_candidates
from c4c10_metric_anchors_v2 import resolve, SOURCE_PINS

VERSION='robocasa-c4c10-displacement-candidate-v4'
GUARD_VERSION=base.GUARD_VERSION
CONDITIONS=('I','I+Disp')
TRAINABLE_CONDITIONS=()
EXPECTED_TARGET_CODE=base.EXPECTED_TARGET_CODE
PromptTokenizer=base.PromptTokenizer


class RecordContext(base.RecordContext):
    def advance(self,record,geometry):
        self.target=self.causal.advance(copy.deepcopy(record))
        if self.target.get('phase') == 'navigate':
            reason=base.target_gate(self.target,set(record['visible']),record['t'])
            self.result=dict(displacement='',reason=reason or 'no_current_eef_motion_target',anchor=None)
        elif (self.target.get('entity') or '').startswith('fx:'):
            found=resolve(self.target,record,self.metadata['metric_fixture_inventory'],
                          geometry.get('fixture_candidates'),self.metadata['metric_fixture_source_pins'])
            anchor=found['anchor']
            if anchor is None:self.result=dict(displacement='',reason=found['reason'],anchor=None)
            else:
                point=base.finite_vec(anchor['point_world'],3);eef=base.finite_vec(record['eef'],3)
                rot=base.finite_vec(geometry['base_rotation9'],9)
                vector=base.rotate_world_vector_to_base(rot,[x-y for x,y in zip(point,eef)])
                self.result=dict(displacement=base.displacement(vector),reason='resolved',anchor=anchor)
        else:self.result=base.render_target(self.target,record,geometry)
        return self.fields()


class EpisodeContext(RecordContext):
    render_calls=base.EpisodeContext.render_calls
    px=base.EpisodeContext.px
    entities=base.EpisodeContext.entities

    def __init__(self,env,instruction):
        base.verify_target_code()
        self.selector=base.TargetContext(env,instruction)
        inventory=fixture_inventory(env,self.selector);sources={}
        for fx in self.selector.scene.spec.fixtures.values():
            cls=type(fx).__name__
            if cls not in SOURCE_PINS:continue
            digest=hashlib.sha256(Path(inspect.getfile(type(fx))).read_bytes()).hexdigest()
            if digest!=SOURCE_PINS[cls]:raise ValueError('runtime fixture source differs: '+cls)
            if cls in sources and sources[cls]!=digest:raise ValueError('mixed runtime fixture classes')
            sources[cls]=digest
        metadata=self.selector.subtask_metadata()
        metadata.update(metric_fixture_inventory=inventory,metric_fixture_source_pins=sources)
        super().__init__(metadata)
        site=env.robots[0].robot_model.base.correct_naming('center')
        self.base_site=int(env.sim.model.site_name2id(site))
        self.last_record=self.last_geometry=None

    def observe(self,env,pixels=None):
        record=self.selector.observe(env,pixels=pixels)
        target=self.selector.current_target();anchors={}
        needs_point=target.get('phase') not in ('navigate', 'wait', 'done')
        if needs_point and base.target_gate(target,set(record['visible']),record['t']) is None:
            ent=target['entity']
            if ent.startswith('obj:') and target.get('component') is None:
                anchors[ent]=dict(entity=ent,component=None,frame=record['t'],kind='object_body_center',
                                  point_world=base.finite_vec(record['positions'][ent],3))
        world=(current_fixture_candidates(env,target,record,self.metadata['metric_fixture_inventory'])
               if needs_point else None)
        geometry=dict(base_rotation9=base.finite_vec(env.sim.data.site_xmat[self.base_site],9),
                      anchors=anchors,fixture_candidates=world)
        self.advance(record,geometry)
        if self.target!=target:raise ValueError('live/record causal selector differs')
        self.last_record=copy.deepcopy(record);self.last_geometry=copy.deepcopy(geometry)
        return self.fields()
