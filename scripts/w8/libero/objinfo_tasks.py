"""Task objects of the LIBERO object-information texts C[0,8]_F[L2 / L3 / L4] (Context-for-VLA).
Python 3.8, standard library + ladder_text (import-time checks only).

What a "task object" is. The objects the task is about: the arguments of the task's BDDL goal (ladder_text.TASKS), each
mapped to the simulator object that owns it (a goal region counts with the object or drawer it belongs to); a region of
the table itself (main_table_stove_front_region, living_room_table_plate_right_region) is not an object. Objects that
only appear in the instruction as identifying wording (the ramekin and the cookie box of the LIBERO-spatial bowl phrases,
the second bowl) are not task objects: they are wording, not object information, and the simulator is never asked about
them. A task object is a REF (referent):
  object   a movable object (a bowl, a plate, a bottle ...): its own orientation is read from the simulator
  state    an articulated part or appliance (a drawer, the stove, the microwave): its own state is read
  fixture  a fixed object (the cabinet, the wine rack, the desk caddy): neither (it never moves)
Drawers are refs of their own (the goal region of the drawer: 'the middle drawer' of the cabinet is the ref
wooden_cabinet_1_middle_region); 'the top of the cabinet' is the ref wooden_cabinet_1 (a fixture).

Order of the refs in a text: the subjects of the task's goals in the sentence's order (the object that moves, the
fixture that is operated), then the destinations (the plate, the basket, the stove ...), repeats dropped. The sentence
order is the one of ladder_text_formats.INSTRUCTION (checked offline when the tables are built).

Visibility (w8_libero_state / w8_libero_text): a ref is observed at a frame when the segmentation mask of the object it
belongs to covers >= 20 pixels in the front or the wrist camera; VIS_ENTITY[instruction][ref] is the goal entity whose
visibility row (frame['vis'][entity]) is that of the ref (the rows of the entities of one object are equal).

Nothing here says where an object is, or how it relates to another object: the content class is C8-C10 (what an object
is, how it looks, how it lies, what state it is in), never C11 (spatial).
"""
import hashlib

import ladder_text as lt

VERSION = 'objinfo-tasks-v1'

# ref id -> (asset key, kind, state source). The asset key names the entry of libero_appearance.json (the category and
# the LLM-written appearance of the asset) and, for movable objects, the entry of ladder_text_objinfo.UP_AXIS.
# state source = (the simulator state entity, 'open' | 'turn'): 'open' reads is_open() / is_close(), 'turn' turn_on(),
# exactly as posttrain_context.produce reads the fixture states of the unary goals.
REFS = {
    'akita_black_bowl_1': ('akita_black_bowl', 'object', None),
    'alphabet_soup_1': ('alphabet_soup', 'object', None),
    'basket_1': ('basket', 'object', None),
    'bbq_sauce_1': ('bbq_sauce', 'object', None),
    'black_book_1': ('black_book', 'object', None),
    'butter_1': ('butter', 'object', None),
    'chocolate_pudding_1': ('chocolate_pudding', 'object', None),
    'cream_cheese_1': ('cream_cheese', 'object', None),
    'ketchup_1': ('ketchup', 'object', None),
    'milk_1': ('milk', 'object', None),
    'moka_pot_1': ('moka_pot', 'object', None),
    'moka_pot_2': ('moka_pot', 'object', None),
    'orange_juice_1': ('orange_juice', 'object', None),
    'plate_1': ('plate', 'object', None),
    'plate_2': ('plate', 'object', None),
    'porcelain_mug_1': ('porcelain_mug', 'object', None),
    'salad_dressing_1': ('salad_dressing', 'object', None),
    'tomato_sauce_1': ('tomato_sauce', 'object', None),
    'white_yellow_mug_1': ('white_yellow_mug', 'object', None),
    'wine_bottle_1': ('wine_bottle', 'object', None),
    'flat_stove_1': ('flat_stove', 'state', ('flat_stove_1', 'turn')),
    'microwave_1': ('microwave', 'state', ('microwave_1', 'open')),
    'wooden_cabinet_1_top_region': ('wooden_cabinet_drawer', 'state', ('wooden_cabinet_1_top_region', 'open')),
    'wooden_cabinet_1_middle_region': ('wooden_cabinet_drawer', 'state', ('wooden_cabinet_1_middle_region', 'open')),
    'white_cabinet_1_bottom_region': ('white_cabinet_drawer', 'state', ('white_cabinet_1_bottom_region', 'open')),
    'wooden_cabinet_1': ('wooden_cabinet', 'fixture', None),
    'wine_rack_1': ('wine_rack', 'fixture', None),
    'desk_caddy_1': ('desk_caddy', 'fixture', None),
}
ASSETS = tuple(sorted({v[0] for v in REFS.values()}))
ORIENTED_ASSETS = tuple(sorted({v[0] for v in REFS.values() if v[1] == 'object'}))
STATE_VALUES = {'open': ('open', 'closed', 'partly open'), 'turn': ('on', 'off')}

# goal entity (every one of ladder_text.NAMES) -> ref id; None = a region of the table itself (not an object)
ENTITY_REF = {
    'akita_black_bowl_1': 'akita_black_bowl_1', 'alphabet_soup_1': 'alphabet_soup_1',
    'basket_1_contain_region': 'basket_1', 'bbq_sauce_1': 'bbq_sauce_1', 'black_book_1': 'black_book_1',
    'butter_1': 'butter_1', 'chocolate_pudding_1': 'chocolate_pudding_1', 'cream_cheese_1': 'cream_cheese_1',
    'desk_caddy_1_back_contain_region': 'desk_caddy_1', 'flat_stove_1': 'flat_stove_1',
    'flat_stove_1_cook_region': 'flat_stove_1', 'ketchup_1': 'ketchup_1',
    'living_room_table_plate_right_region': None, 'main_table_stove_front_region': None, 'microwave_1': 'microwave_1',
    'microwave_1_heating_region': 'microwave_1', 'milk_1': 'milk_1', 'moka_pot_1': 'moka_pot_1',
    'moka_pot_2': 'moka_pot_2', 'orange_juice_1': 'orange_juice_1', 'plate_1': 'plate_1', 'plate_2': 'plate_2',
    'porcelain_mug_1': 'porcelain_mug_1', 'salad_dressing_1': 'salad_dressing_1', 'tomato_sauce_1': 'tomato_sauce_1',
    'white_cabinet_1_bottom_region': 'white_cabinet_1_bottom_region', 'white_yellow_mug_1': 'white_yellow_mug_1',
    'wine_bottle_1': 'wine_bottle_1', 'wine_rack_1_top_region': 'wine_rack_1',
    'wooden_cabinet_1_middle_region': 'wooden_cabinet_1_middle_region',
    'wooden_cabinet_1_top_region': 'wooden_cabinet_1_top_region', 'wooden_cabinet_1_top_side': 'wooden_cabinet_1',
}

# instruction -> refs in text order (subjects of the sentence's goals, then destinations; see the module docstring)
TASK_REFS = {
    'pick up the black bowl between the plate and the ramekin and place it on the plate': ('akita_black_bowl_1', 'plate_1'),
    'pick up the black bowl from table center and place it on the plate': ('akita_black_bowl_1', 'plate_1'),
    'pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate': ('akita_black_bowl_1', 'plate_1'),
    'pick up the black bowl next to the cookie box and place it on the plate': ('akita_black_bowl_1', 'plate_1'),
    'pick up the black bowl next to the plate and place it on the plate': ('akita_black_bowl_1', 'plate_1'),
    'pick up the black bowl next to the ramekin and place it on the plate': ('akita_black_bowl_1', 'plate_1'),
    'pick up the black bowl on the cookie box and place it on the plate': ('akita_black_bowl_1', 'plate_1'),
    'pick up the black bowl on the ramekin and place it on the plate': ('akita_black_bowl_1', 'plate_1'),
    'pick up the black bowl on the stove and place it on the plate': ('akita_black_bowl_1', 'plate_1'),
    'pick up the black bowl on the wooden cabinet and place it on the plate': ('akita_black_bowl_1', 'plate_1'),
    'pick up the alphabet soup and place it in the basket': ('alphabet_soup_1', 'basket_1'),
    'pick up the bbq sauce and place it in the basket': ('bbq_sauce_1', 'basket_1'),
    'pick up the butter and place it in the basket': ('butter_1', 'basket_1'),
    'pick up the chocolate pudding and place it in the basket': ('chocolate_pudding_1', 'basket_1'),
    'pick up the cream cheese and place it in the basket': ('cream_cheese_1', 'basket_1'),
    'pick up the ketchup and place it in the basket': ('ketchup_1', 'basket_1'),
    'pick up the milk and place it in the basket': ('milk_1', 'basket_1'),
    'pick up the orange juice and place it in the basket': ('orange_juice_1', 'basket_1'),
    'pick up the salad dressing and place it in the basket': ('salad_dressing_1', 'basket_1'),
    'pick up the tomato sauce and place it in the basket': ('tomato_sauce_1', 'basket_1'),
    'open the middle drawer of the cabinet': ('wooden_cabinet_1_middle_region',),
    'open the top drawer and put the bowl inside': ('wooden_cabinet_1_top_region', 'akita_black_bowl_1'),
    'push the plate to the front of the stove': ('plate_1',),
    'put the bowl on the plate': ('akita_black_bowl_1', 'plate_1'),
    'put the bowl on the stove': ('akita_black_bowl_1', 'flat_stove_1'),
    'put the bowl on top of the cabinet': ('akita_black_bowl_1', 'wooden_cabinet_1'),
    'put the cream cheese in the bowl': ('cream_cheese_1', 'akita_black_bowl_1'),
    'put the wine bottle on the rack': ('wine_bottle_1', 'wine_rack_1'),
    'put the wine bottle on top of the cabinet': ('wine_bottle_1', 'wooden_cabinet_1'),
    'turn on the stove': ('flat_stove_1',),
    'turn on the stove and put the moka pot on it': ('flat_stove_1', 'moka_pot_1'),
    'put the black bowl in the bottom drawer of the cabinet and close it': ('akita_black_bowl_1', 'white_cabinet_1_bottom_region'),
    'put the yellow and white mug in the microwave and close it': ('white_yellow_mug_1', 'microwave_1'),
    'put both moka pots on the stove': ('moka_pot_1', 'moka_pot_2', 'flat_stove_1'),
    'put both the alphabet soup and the cream cheese box in the basket': ('alphabet_soup_1', 'cream_cheese_1', 'basket_1'),
    'put both the alphabet soup and the tomato sauce in the basket': ('alphabet_soup_1', 'tomato_sauce_1', 'basket_1'),
    'put both the cream cheese box and the butter in the basket': ('cream_cheese_1', 'butter_1', 'basket_1'),
    'put the white mug on the left plate and put the yellow and white mug on the right plate':
        ('porcelain_mug_1', 'white_yellow_mug_1', 'plate_1', 'plate_2'),
    'put the white mug on the plate and put the chocolate pudding to the right of the plate':
        ('porcelain_mug_1', 'chocolate_pudding_1', 'plate_1'),
    'pick up the book and place it in the back compartment of the caddy': ('black_book_1', 'desk_caddy_1'),
}


def _vis_entities():
    out = {}
    for ins, (_, _, _, goals) in lt.TASKS.items():
        entities = [e for g in goals for e in g[1:]]
        refs = []
        for e in entities:
            r = ENTITY_REF[e]
            if r is not None and r not in refs:
                refs.append(r)
        if set(refs) != set(TASK_REFS[ins]) or len(set(TASK_REFS[ins])) != len(TASK_REFS[ins]):
            raise ValueError('TASK_REFS differs from the refs of the BDDL goal: %s' % ins)
        out[ins] = {r: next(e for e in entities if ENTITY_REF[e] == r) for r in refs}
    if set(out) != set(TASK_REFS) or set(ENTITY_REF) != set(lt.NAMES) or any(r not in REFS for r in ENTITY_REF.values()
                                                                             if r is not None):
        raise ValueError('objinfo_tasks tables are incomplete')
    return out


VIS_ENTITY = _vis_entities()      # instruction -> {ref: goal entity whose visibility row is the ref's}


def refs(instruction):
    return TASK_REFS[instruction]


def module_sha256():
    with open(__file__, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()
