"""Candidate fixture interaction-point rules. Not a published generator.

Never uses a fixture centre, a future action, or an arbitrary first button.
The caller must bind the actual runtime fixture class source to these pins.
Only the current selected, unique, visible target's geometry may be read.
"""
from robocasa_c4c10_displacement_v1 import finite_vec, target_gate

SOURCE_PINS={
    'ToasterOven':'04643ec4f177344942347b2d321ccb201cafe64b6fe2bf875297718efd678bb7',
    'CoffeeMachine':'0f8b06825811b5e208d3809e042eef1580063c3e795ad7f1c4073b30421f23db',
}


def resolve(target,record,inventory,world,source_pins):
    reason=target_gate(target,set(record['visible']),record['t'])
    if reason:return dict(anchor=None,reason=reason)
    ent=target['entity']
    if not ent.startswith('fx:'):return dict(anchor=None,reason='not_a_fixture_target')
    schema=inventory[ent];cls=schema['fixture_class'];component=target.get('component')
    phase=target['phase'];skill=target['skill'];prefix=schema['naming_prefix']
    if cls not in SOURCE_PINS:return dict(anchor=None,reason='fixture_rule_not_reviewed')
    if source_pins.get(cls)!=SOURCE_PINS[cls]:raise ValueError('actual runtime fixture source not pinned')
    kind=name=joint=rule=None;candidates=[]
    if cls=='ToasterOven' and phase=='execute':
        if component=='door' and skill in ('OpenToasterOvenDoor','CloseToasterOvenDoor'):
            kind,name,joint,rule='geoms','door_handle_main','door_joint','toaster-oven-door-handle-v1'
        elif component=='timer' and skill in ('TurnOnToasterOven','TurnOffToasterOven'):
            kind,name,joint,rule='geoms','knob_time_main','knob_time_joint','toaster-oven-timer-knob-v1'
    elif cls=='CoffeeMachine':
        if component=='dispenser' and phase=='place' and skill=='CoffeeSetupMug':
            kind,name,rule='sites','receptacle_place_site','coffee-receptacle-placement-site-v1'
        elif component=='start_button' and phase=='execute' and skill=='StartCoffeeMachine':
            kind,rule='geoms','coffee-single-start-button-v1'
            candidates=[x for x in schema[kind] if x['name'] and x['name'].startswith(prefix)
                        and 'start_button' in x['name'][len(prefix):]]
    if kind is None:return dict(anchor=None,reason='semantic_metric_rule_not_reviewed')
    if name is not None:candidates=[x for x in schema[kind] if x['name']==prefix+name]
    if len(candidates)!=1:
        return dict(anchor=None,reason='metric_point_ambiguous' if candidates else 'metric_point_missing')
    selected=candidates[0]
    if joint is not None:
        joints=[x for x in schema['joints'] if x['name']==prefix+joint]
        if len(joints)!=1 or joints[0]['body']!=selected['body']:
            return dict(anchor=None,reason='interaction_geom_not_on_named_joint_body')
    if world is None or (world['entity'],world['frame'],world['component'])!=(ent,record['t'],component):
        raise ValueError('current fixture geometry not bound to target')
    point=finite_vec(world[kind][str(selected['id'])],3)
    anchor=dict(entity=ent,component=component,frame=record['t'],point_world=point,
                kind='fixture_interaction_point',rule=rule,primitive_kind=kind,
                primitive_id=selected['id'],primitive_name=selected['name'],fixture_class=cls,
                fixture_source_sha256=SOURCE_PINS[cls])
    return dict(anchor=anchor,reason='resolved_candidate_metric_anchor')
