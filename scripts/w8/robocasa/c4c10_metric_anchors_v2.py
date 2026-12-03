"""Source-pinned semantic interaction points, with explicit unresolved cases.

Only one current visible causal target can select geometry. Navigation,
unspecified burner/placement regions and multi-control appliances stay empty.
Moving handles are bound to the named joint's body subtree and current pose.
"""
from c4c10_metric_anchors_v1 import resolve as resolve_v1, SOURCE_PINS as V1_PINS
from robocasa_c4c10_displacement_v1 import finite_vec, target_gate

SOURCE_PINS = dict(V1_PINS, **{
    'Microwave': '8f1c8ffd1c3643a70fa55931f0fa85a285eb3e7605ea4f1ce0d6ad082d4843b9',
    'Sink': '714d0e2962d3cb7cfcecbe2268e5c0db969c38168c959e6d066a0acae8de86d4',
    'Stove': '556ef57873bc4c07e2296bb42353666a19731c1c5bc77c9fc867e50aafde0d11',
    'Stovetop': '556ef57873bc4c07e2296bb42353666a19731c1c5bc77c9fc867e50aafde0d11',
    'Toaster': '97cf3123e158ad82636ce17e198c5d08ca052349cb210985691da2e0a1a23d57',
    'Dishwasher': 'f34bff6b715ad4003219d9badd80de8d6fa0d54836b3e774507de4158d25bac1',
    'SingleCabinet': '5c49fa3fb08f64263879fae2b51beb47cfe54951ff5ba3259aaff63c0b1d5661',
    'Drawer': '5c49fa3fb08f64263879fae2b51beb47cfe54951ff5ba3259aaff63c0b1d5661',
})
LOCATIONS = {'rear_left', 'rear_center', 'rear_right', 'front_left', 'front_center',
             'front_right', 'center', 'left', 'right'}


def missing(reason):
    return dict(anchor=None, reason=reason)


def descendant(body, ancestor, schema):
    parents = {x['id']: x['parent'] for x in schema['bodies']}
    seen = set()
    while body in parents and body not in seen:
        if body == ancestor:
            return True
        seen.add(body)
        body = parents[body]
    return False


def resolve(target, record, inventory, world, source_pins):
    reason = target_gate(target, set(record['visible']), record['t'])
    if reason:
        return missing(reason)
    ent = target['entity']
    if not ent.startswith('fx:'):
        return missing('not_a_fixture_target')
    schema = inventory[ent]
    cls, prefix = schema['fixture_class'], schema['naming_prefix']
    if cls in V1_PINS:
        return resolve_v1(target, record, inventory, world, source_pins)
    if cls not in SOURCE_PINS:
        return missing('fixture_rule_not_reviewed')
    if source_pins.get(cls) != SOURCE_PINS[cls]:
        raise ValueError('actual runtime fixture source not pinned')
    phase, skill, component = target['phase'], target['skill'], target.get('component')
    kind = name = joint = rule = None
    if cls == 'Microwave' and phase == 'execute':
        if component == 'door' and skill in ('OpenMicrowave', 'CloseMicrowave'):
            kind, name, joint, rule = 'geoms', 'door_handle_main', 'microjoint', 'microwave-door-handle-v2'
        elif component == 'start_button' and skill == 'TurnOnMicrowave':
            kind, name, rule = 'geoms', 'start_button', 'microwave-start-button-v2'
        elif component == 'stop_button' and skill == 'TurnOffMicrowave':
            kind, name, rule = 'geoms', 'stop_button', 'microwave-stop-button-v2'
    elif cls == 'Sink' and phase == 'execute':
        if component == 'handle' and skill in ('TurnOnSinkFaucet', 'TurnOffSinkFaucet'):
            kind, name, joint, rule = 'geoms', 'handle_main', 'handle_joint', 'sink-faucet-handle-v2'
        elif component == 'spout' and skill == 'TurnSinkSpout':
            kind, name, joint, rule = 'geoms', 'spout_main', 'spout_joint', 'sink-spout-handle-v2'
        # The wash_lettuce stage targets water flow, not the rotation handle.
        # A reviewed placement/flow-region rule is still required there.
    elif cls in ('Stove', 'Stovetop') and phase in ('execute', 'place'):
        loc = component.split(':', 1)[1] if isinstance(component, str) and component.startswith('burner:') else None
        if loc not in LOCATIONS:
            return missing('burner_location_not_unique')
        if phase == 'execute' and skill in ('TurnOnStove', 'TurnOffStove'):
            kind, name, joint, rule = 'geoms', 'knob_' + loc + '_main', 'knob_' + loc + '_joint', 'stove-selected-knob-v2'
        elif phase == 'place' and skill in ('PickPlaceCabinetToStove', 'PickPlaceCounterToStove', 'Place'):
            kind, name, rule = 'sites', 'burner_' + loc + '_place_site', 'stove-selected-placement-site-v2'
    elif cls == 'Toaster' and phase == 'press' and component == 'lever' and skill == 'TurnOnToaster':
        levers = [x for x in schema['joints'] if x['name'] and x['name'].startswith(prefix)
                  and 'lever' in x['name'][len(prefix):]]
        if len(levers) != 1:
            return missing('toaster_lever_not_unique')
        kind, name, joint, rule = 'geoms', 'lever_handle', 'lever_joint', 'toaster-single-lever-v2'
    elif cls == 'Dishwasher' and phase == 'execute' and component == 'door' and skill in ('OpenDishwasher', 'CloseDishwasher'):
        kind, name, joint, rule = 'geoms', 'door_handle_main', 'door_joint', 'dishwasher-door-handle-v2'
    elif cls == 'SingleCabinet' and phase == 'execute' and component == 'door' and skill in ('OpenCabinet', 'CloseCabinet'):
        kind, name, joint, rule = 'sites', 'door_handle_default_site', 'doorhinge', 'single-cabinet-handle-site-v2'
    elif cls == 'Drawer' and phase == 'execute' and component == 'drawer' and skill in ('OpenDrawer', 'CloseDrawer'):
        kind, name, joint, rule = 'sites', 'door_handle_default_site', 'slidejoint', 'drawer-handle-site-v2'
    if kind is None:
        return missing('semantic_metric_rule_not_reviewed')
    points = [x for x in schema[kind] if x['name'] == prefix + name]
    if len(points) != 1:
        return missing('metric_point_ambiguous' if points else 'metric_point_missing')
    selected = points[0]
    if joint:
        joints = [x for x in schema['joints'] if x['name'] == prefix + joint]
        if len(joints) != 1 or not descendant(selected['body'], joints[0]['body'], schema):
            return missing('interaction_point_not_on_named_joint_subtree')
    if world is None or (world['entity'], world['frame'], world['component']) != (ent, record['t'], component):
        raise ValueError('current fixture geometry not bound to target')
    anchor = dict(entity=ent, component=component, frame=record['t'],
                  point_world=finite_vec(world[kind][str(selected['id'])], 3),
                  kind='fixture_interaction_point', rule=rule, primitive_kind=kind,
                  primitive_id=selected['id'], primitive_name=selected['name'], fixture_class=cls,
                  fixture_source_sha256=SOURCE_PINS[cls])
    return dict(anchor=anchor, reason='resolved_candidate_metric_anchor')
