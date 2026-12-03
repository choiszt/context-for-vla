"""Nested text-condition ladder shared by corpus packing and rollout evaluation.

Every level is rendered from the same record: the original LIBERO instruction,
the BDDL goal list of the task, and one ``posttrain_context.produce`` annotation
of the *current* simulator state. Levels are cumulative in information:

  L0  empty text
  L1  action verbs only
  L2  verbs with their direct objects; no qualifiers, locations or destinations
  L3  original instruction (the native pi05_libero prompt)
  L4  L3 + projected spatial/articulation facts of the goal entities
  L5  L4 + goal progress (satisfied / remaining goals) and held objects
  L5N control: L3 + an information-free suffix in the L5 template, padded to the task's
      longest L5 token count ("Scene: none ... none. Progress: none. Holding: none."),
      identical for every frame of the task (tests extra length without information)
  Filler controls (v3), information-free and constant per task, to test the length/format effect:
  PS  the L5N template with 3 "none" words (short)     PL  the L5N template padded to 180 tokens (long)
  PR  the L5N template with neutral random words, as long as L5N
  PI  the instruction repeated word by word after itself, as long as L5N
Evaluation-only condition L5X (v3): L5 text of the current state made false but kept in the
training vocabulary (relations mirrored, articulation flipped, goal progress and holding inverted),
to test whether a policy reads the state text or ignores it.
v4 adds the unified text template shared with RoboMME / RoboCasa ("<instruction>\\nfield: value"),
so that one text variable covers all three environments:
  UPM  (P+M): "<instruction>\\nprogress: <completed goals; picked up X>\\nmemory: none". Progress lists only what is
       done (satisfied goals as past-tense events, then held objects as "picked up X"), never what remains; LIBERO has
       no facts that were seen earlier and are hidden now, so memory is always "none".
  UN   ∅(P+M): the UPM template with "none" fillers, constant per task, as long as the task's longest UPM prompt.
  K1/K2/K5/K10  candidate-count dial (instruction axis): "the task is one of: <c1>; <c2>; ..." listing K candidate
       instructions, sorted, fixed groups of the 10 libero_goal tasks (one shared scene); every other task lists only
       itself. K10/K5/K2/K1 leave log2(K) bits of the goal tasks' identity open (historical v0/v1 measure).
  A1/A2/A3  action hint: "<instruction>\\naction: move to <target>: <offset>", the current target (the posttrain_context
       nearest-unfinished-goal heuristic: the object to grasp, or its destination while it is held, or the fixture of an
       open/close/turn-on goal) relative to the gripper in the robot base frame (+x forward, +y left, +z up):
       A1 directions, A2 directions with whole centimetres, A3 metres to two decimals; "action: none" when every goal
       holds. Requires annotation['eef_pos'] (the gripper position of the same frame: state[:3] offline,
       obs['robot0_eef_pos'] online).
  AN   ∅(A): "<instruction>\\naction: none none ...", constant per task, as long as the task's longest A1-A3 prompt.

L4/L5 read privileged current state only (oracle); no demonstration action,
future state or episode outcome enters any level. L1/L2 are a fixed table
authored from the 40 instructions, versioned with this file.

dyn1 (the LIBERO evaluation copy, scripts/dyn_eval/; it is installed in the evaluation as
scripts/ladder_text.py, the repository's scripts/ladder_text.py is unchanged): every render is byte-identical to
ladder-text-v4 (VERSION unchanged; MODULE names this copy). Two robustness changes only:
  * name() never raises: an entity outside NAMES / OVERRIDES (e.g. a distractor the policy grasped) gets the name the
    format texts give it (scripts/w8/libero/ladder_text_formats.py: its table names
    SCENE_NAMES, e.g. cookies_1 'the cookie box', else fallback 'the ' + the ID with spaces, instance number kept, which
    never equals a registered name); entities named by the fallback are collected in UNMAPPED (the runner logs them).
    The training texts name goal entities only: posttrain_context.produce lists goal entities in world_xyz / policy_uv
    and only goal subjects in held, so no training or online L4 / L5 text reaches SCENE_NAMES or the fallback.
  * check_annotation(instruction, annotation, goal_state) also checks predicate identity: the simulator's parsed goal
    (domain.parsed_problem['goal_state']: which predicates, with which arguments, in which order) must equal the task
    table (check_goal_identity); without goal_state it is the v4 check.
"""
import itertools
import math
import random

# v2 adds L5N; v3 adds PS/PL/PR/PI and the L5X condition. L0-L5 and L5N renders are unchanged from v2.
# v4 adds the unified-template levels; every v3 render is unchanged.
VERSION = 'ladder-text-v4'
MODULE = 'ladder-text-v4+dyn1'  # this copy: v4 renders + the robustness changes in the module docstring
LEVELS = ('L0', 'L1', 'L2', 'L3', 'L4', 'L5', 'L5N', 'PS', 'PL', 'PR', 'PI',
          'UPM', 'UN', 'K1', 'K2', 'K5', 'K10', 'A1', 'A2', 'A3', 'AN')
STATE_LEVELS = ('L4', 'L5', 'UPM', 'A1', 'A2', 'A3')  # need a current-state annotation (A* also its eef_pos)
PS_SCENE_NONES = 3

# instruction -> (suite, L1, L2, BDDL goal list in producer order)
TASKS = {
    # libero_spatial: two identical black bowls; destination is always the plate.
    'pick up the black bowl between the plate and the ramekin and place it on the plate':
        ('libero_spatial', 'pick up and place', 'pick up the black bowl and place it', [('on', 'akita_black_bowl_1', 'plate_1')]),
    'pick up the black bowl from table center and place it on the plate':
        ('libero_spatial', 'pick up and place', 'pick up the black bowl and place it', [('on', 'akita_black_bowl_1', 'plate_1')]),
    'pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate':
        ('libero_spatial', 'pick up and place', 'pick up the black bowl and place it', [('on', 'akita_black_bowl_1', 'plate_1')]),
    'pick up the black bowl next to the cookie box and place it on the plate':
        ('libero_spatial', 'pick up and place', 'pick up the black bowl and place it', [('on', 'akita_black_bowl_1', 'plate_1')]),
    'pick up the black bowl next to the plate and place it on the plate':
        ('libero_spatial', 'pick up and place', 'pick up the black bowl and place it', [('on', 'akita_black_bowl_1', 'plate_1')]),
    'pick up the black bowl next to the ramekin and place it on the plate':
        ('libero_spatial', 'pick up and place', 'pick up the black bowl and place it', [('on', 'akita_black_bowl_1', 'plate_1')]),
    'pick up the black bowl on the cookie box and place it on the plate':
        ('libero_spatial', 'pick up and place', 'pick up the black bowl and place it', [('on', 'akita_black_bowl_1', 'plate_1')]),
    'pick up the black bowl on the ramekin and place it on the plate':
        ('libero_spatial', 'pick up and place', 'pick up the black bowl and place it', [('on', 'akita_black_bowl_1', 'plate_1')]),
    'pick up the black bowl on the stove and place it on the plate':
        ('libero_spatial', 'pick up and place', 'pick up the black bowl and place it', [('on', 'akita_black_bowl_1', 'plate_1')]),
    'pick up the black bowl on the wooden cabinet and place it on the plate':
        ('libero_spatial', 'pick up and place', 'pick up the black bowl and place it', [('on', 'akita_black_bowl_1', 'plate_1')]),
    # libero_object: target object differs; destination is always the basket.
    'pick up the alphabet soup and place it in the basket':
        ('libero_object', 'pick up and place', 'pick up the alphabet soup and place it', [('in', 'alphabet_soup_1', 'basket_1_contain_region')]),
    'pick up the bbq sauce and place it in the basket':
        ('libero_object', 'pick up and place', 'pick up the bbq sauce and place it', [('in', 'bbq_sauce_1', 'basket_1_contain_region')]),
    'pick up the butter and place it in the basket':
        ('libero_object', 'pick up and place', 'pick up the butter and place it', [('in', 'butter_1', 'basket_1_contain_region')]),
    'pick up the chocolate pudding and place it in the basket':
        ('libero_object', 'pick up and place', 'pick up the chocolate pudding and place it', [('in', 'chocolate_pudding_1', 'basket_1_contain_region')]),
    'pick up the cream cheese and place it in the basket':
        ('libero_object', 'pick up and place', 'pick up the cream cheese and place it', [('in', 'cream_cheese_1', 'basket_1_contain_region')]),
    'pick up the ketchup and place it in the basket':
        ('libero_object', 'pick up and place', 'pick up the ketchup and place it', [('in', 'ketchup_1', 'basket_1_contain_region')]),
    'pick up the milk and place it in the basket':
        ('libero_object', 'pick up and place', 'pick up the milk and place it', [('in', 'milk_1', 'basket_1_contain_region')]),
    'pick up the orange juice and place it in the basket':
        ('libero_object', 'pick up and place', 'pick up the orange juice and place it', [('in', 'orange_juice_1', 'basket_1_contain_region')]),
    'pick up the salad dressing and place it in the basket':
        ('libero_object', 'pick up and place', 'pick up the salad dressing and place it', [('in', 'salad_dressing_1', 'basket_1_contain_region')]),
    'pick up the tomato sauce and place it in the basket':
        ('libero_object', 'pick up and place', 'pick up the tomato sauce and place it', [('in', 'tomato_sauce_1', 'basket_1_contain_region')]),
    # libero_goal: one shared scene; only the goal differs.
    'open the middle drawer of the cabinet':
        ('libero_goal', 'open', 'open the drawer', [('open', 'wooden_cabinet_1_middle_region')]),
    'open the top drawer and put the bowl inside':
        ('libero_goal', 'open and put', 'open the drawer and put the bowl', [('in', 'akita_black_bowl_1', 'wooden_cabinet_1_top_region')]),
    'push the plate to the front of the stove':
        ('libero_goal', 'push', 'push the plate', [('on', 'plate_1', 'main_table_stove_front_region')]),
    'put the bowl on the plate':
        ('libero_goal', 'put', 'put the bowl', [('on', 'akita_black_bowl_1', 'plate_1')]),
    'put the bowl on the stove':
        ('libero_goal', 'put', 'put the bowl', [('on', 'akita_black_bowl_1', 'flat_stove_1_cook_region')]),
    'put the bowl on top of the cabinet':
        ('libero_goal', 'put', 'put the bowl', [('on', 'akita_black_bowl_1', 'wooden_cabinet_1_top_side')]),
    'put the cream cheese in the bowl':
        ('libero_goal', 'put', 'put the cream cheese', [('on', 'cream_cheese_1', 'akita_black_bowl_1')]),
    'put the wine bottle on the rack':
        ('libero_goal', 'put', 'put the wine bottle', [('on', 'wine_bottle_1', 'wine_rack_1_top_region')]),
    'put the wine bottle on top of the cabinet':
        ('libero_goal', 'put', 'put the wine bottle', [('on', 'wine_bottle_1', 'wooden_cabinet_1_top_side')]),
    'turn on the stove':
        ('libero_goal', 'turn on', 'turn on the stove', [('turnon', 'flat_stove_1')]),
    # libero_10: long-horizon, two goals each (BDDL may contain goals the text omits).
    'turn on the stove and put the moka pot on it':
        ('libero_10', 'turn on and put', 'turn on the stove and put the moka pot',
         [('turnon', 'flat_stove_1'), ('on', 'moka_pot_1', 'flat_stove_1_cook_region')]),
    'put the black bowl in the bottom drawer of the cabinet and close it':
        ('libero_10', 'put and close', 'put the black bowl and close the drawer',
         [('close', 'white_cabinet_1_bottom_region'), ('in', 'akita_black_bowl_1', 'white_cabinet_1_bottom_region')]),
    'put the yellow and white mug in the microwave and close it':
        ('libero_10', 'put and close', 'put the yellow and white mug and close the microwave',
         [('in', 'white_yellow_mug_1', 'microwave_1_heating_region'), ('close', 'microwave_1')]),
    'put both moka pots on the stove':
        ('libero_10', 'put', 'put both moka pots',
         [('on', 'moka_pot_1', 'flat_stove_1_cook_region'), ('on', 'moka_pot_2', 'flat_stove_1_cook_region'), ('turnon', 'flat_stove_1')]),
    'put both the alphabet soup and the cream cheese box in the basket':
        ('libero_10', 'put', 'put both the alphabet soup and the cream cheese box',
         [('in', 'alphabet_soup_1', 'basket_1_contain_region'), ('in', 'cream_cheese_1', 'basket_1_contain_region')]),
    'put both the alphabet soup and the tomato sauce in the basket':
        ('libero_10', 'put', 'put both the alphabet soup and the tomato sauce',
         [('in', 'alphabet_soup_1', 'basket_1_contain_region'), ('in', 'tomato_sauce_1', 'basket_1_contain_region')]),
    'put both the cream cheese box and the butter in the basket':
        ('libero_10', 'put', 'put both the cream cheese box and the butter',
         [('in', 'cream_cheese_1', 'basket_1_contain_region'), ('in', 'butter_1', 'basket_1_contain_region')]),
    'put the white mug on the left plate and put the yellow and white mug on the right plate':
        ('libero_10', 'put and put', 'put the white mug and put the yellow and white mug',
         [('on', 'porcelain_mug_1', 'plate_1'), ('on', 'white_yellow_mug_1', 'plate_2')]),
    'put the white mug on the plate and put the chocolate pudding to the right of the plate':
        ('libero_10', 'put and put', 'put the white mug and put the chocolate pudding',
         [('on', 'porcelain_mug_1', 'plate_1'), ('on', 'chocolate_pudding_1', 'living_room_table_plate_right_region')]),
    'pick up the book and place it in the back compartment of the caddy':
        ('libero_10', 'pick up and place', 'pick up the book and place it',
         [('in', 'black_book_1', 'desk_caddy_1_back_contain_region')]),
}

NAMES = {
    'akita_black_bowl_1': 'the black bowl', 'alphabet_soup_1': 'the alphabet soup',
    'basket_1_contain_region': 'the basket', 'bbq_sauce_1': 'the bbq sauce', 'black_book_1': 'the book',
    'butter_1': 'the butter', 'chocolate_pudding_1': 'the chocolate pudding', 'cream_cheese_1': 'the cream cheese',
    'desk_caddy_1_back_contain_region': 'the back compartment of the caddy', 'flat_stove_1': 'the stove',
    'flat_stove_1_cook_region': 'the stove', 'ketchup_1': 'the ketchup',
    'living_room_table_plate_right_region': 'the area right of the plate',
    'main_table_stove_front_region': 'the front of the stove', 'microwave_1': 'the microwave',
    'microwave_1_heating_region': 'the microwave', 'milk_1': 'the milk', 'moka_pot_1': 'the moka pot',
    'moka_pot_2': 'the second moka pot', 'orange_juice_1': 'the orange juice', 'plate_1': 'the plate',
    'plate_2': 'the right plate', 'porcelain_mug_1': 'the white mug', 'salad_dressing_1': 'the salad dressing',
    'tomato_sauce_1': 'the tomato sauce', 'white_cabinet_1_bottom_region': 'the bottom drawer',
    'white_yellow_mug_1': 'the yellow and white mug', 'wine_bottle_1': 'the wine bottle',
    'wine_rack_1_top_region': 'the rack', 'wooden_cabinet_1_middle_region': 'the middle drawer',
    'wooden_cabinet_1_top_region': 'the top drawer', 'wooden_cabinet_1_top_side': 'the top of the cabinet',
}
# Task-specific names keep the instruction's own vocabulary.
OVERRIDES = {
    'put the white mug on the left plate and put the yellow and white mug on the right plate': {'plate_1': 'the left plate'},
    'put both moka pots on the stove': {'moka_pot_1': 'the first moka pot'},
    'put both the alphabet soup and the cream cheese box in the basket': {'cream_cheese_1': 'the cream cheese box'},
    'put both the cream cheese box and the butter in the basket': {'cream_cheese_1': 'the cream cheese box'},
}
UNARY_VALUES = ('partly open', 'open', 'closed', 'on', 'off')
VERBS = {'open': 'open', 'close': 'close', 'turnon': 'turn on', 'turnoff': 'turn off'}
# dyn1: names of entities outside NAMES = ladder_text_formats.TABLE_NAMES['*'] (the format texts' table names; never part
# of a training text, which names goal entities only); everything else falls back as ladder_text_formats.fallback_name.
SCENE_NAMES = {'main_table_between_plate_ramekin_region': 'the area between the plate and the ramekin',
               'main_table_table_center': 'the table center',
               'main_table_next_to_box_region': 'the area next to the cookie box',
               'main_table_next_to_plate_region': 'the area next to the plate',
               'main_table_next_to_ramekin_region': 'the area next to the ramekin',
               'cookies_1': 'the cookie box', 'glazed_rim_porcelain_ramekin_1': 'the ramekin'}
UNMAPPED = set()  # entities name() named with the fallback (logged by the runner)


def producer_label(name):
    """Mirror posttrain_context.label, used inside annotation fact strings."""
    return ' '.join(part for part in name.split('_') if part)


def name(instruction, entity):
    known = OVERRIDES.get(instruction, {}).get(entity) or NAMES.get(entity) or SCENE_NAMES.get(entity)
    if known:
        return known
    UNMAPPED.add(entity)
    return 'the ' + str(entity).replace('_', ' ')  # = ladder_text_formats.fallback_name


def relation(subject_uv, reference_uv, near_threshold=0.03):
    """Identical rule to libero_conditions.projected_relation (policy image frame)."""
    dx = float(subject_uv[0]) - float(reference_uv[0])
    dy = float(subject_uv[1]) - float(reference_uv[1])
    if not all(math.isfinite(v) for v in (dx, dy)):
        raise ValueError('Non-finite projected position')
    if math.hypot(dx, dy) < near_threshold:
        return 'near'
    if abs(dx) >= abs(dy):
        return 'right of' if dx > 0 else 'left of'
    return 'below' if dy > 0 else 'above'


def _unary_value(annotation, entity):
    prefix = producer_label(entity) + ' is '
    for fact in annotation['scene'].rstrip('.').split('; '):
        if fact.startswith(prefix) and fact[len(prefix):] in UNARY_VALUES:
            return fact[len(prefix):]
    raise ValueError('Missing articulation/state fact for ' + entity)


MIRROR = {'left of': 'right of', 'right of': 'left of', 'above': 'below', 'below': 'above', 'near': 'near'}
FLIP_UNARY = {'open': 'closed', 'closed': 'open', 'partly open': 'closed', 'on': 'off', 'off': 'on'}


def scene_facts(instruction, annotation, false_state=False):
    goals = TASKS[instruction][3]
    uv = annotation['policy_uv']
    facts = []
    for goal in goals:
        if len(goal) == 3:
            a, b = goal[1:]
            if all(0 <= v <= 1 for v in list(uv[a]) + list(uv[b])):
                rel = relation(uv[a], uv[b])
                facts.append('%s is %s %s' % (name(instruction, a), MIRROR[rel] if false_state else rel, name(instruction, b)))
            else:
                facts.append('%s or %s is outside the front image' % (name(instruction, a), name(instruction, b)))
        else:
            value = _unary_value(annotation, goal[1])
            facts.append('%s is %s' % (name(instruction, goal[1]), FLIP_UNARY[value] if false_state else value))
    return list(dict.fromkeys(facts))


def goal_phrase(instruction, goal):
    if len(goal) == 3:
        return '%s %s %s' % (name(instruction, goal[1]), 'in' if goal[0] == 'in' else 'on', name(instruction, goal[2]))
    return '%s %s' % (VERBS[goal[0]], name(instruction, goal[1]))


def progress(instruction, annotation, false_state=False):
    goals = TASKS[instruction][3]
    satisfied = annotation['current_predicates']
    if len(satisfied) != len(goals):
        raise ValueError('Goal/predicate count mismatch for: ' + instruction)
    if false_state:
        satisfied = [not ok for ok in satisfied]
    done = [goal_phrase(instruction, g) for g, ok in zip(goals, satisfied) if ok]
    remaining = [goal_phrase(instruction, g) for g, ok in zip(goals, satisfied) if not ok]
    held_entities = annotation['held']
    if false_state:
        # Inverted grasp: nothing when something is held, else the first object a goal moves.
        movable = [g[1] for g in goals if len(g) == 3]
        held_entities = [] if held_entities else movable[:1]
    held = [name(instruction, h) for h in held_entities]
    return 'Progress: done - %s; remaining - %s. Holding: %s.' % (
        ', '.join(done) or 'none', ', '.join(remaining) or 'none', ', '.join(held) or 'nothing')


# L5N: number of "none" words in the Scene field so that the PaliGemma token count equals the task's
# longest L5 prompt in the ladder release (computed with the pinned tokenizer; 40/40 exact).
L5N_SCENE_NONES = {
    "open the middle drawer of the cabinet": 15,
    "open the top drawer and put the bowl inside": 23,
    "pick up the alphabet soup and place it in the basket": 21,
    "pick up the bbq sauce and place it in the basket": 21,
    "pick up the black bowl between the plate and the ramekin and place it on the plate": 21,
    "pick up the black bowl from table center and place it on the plate": 21,
    "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate": 21,
    "pick up the black bowl next to the cookie box and place it on the plate": 21,
    "pick up the black bowl next to the plate and place it on the plate": 21,
    "pick up the black bowl next to the ramekin and place it on the plate": 21,
    "pick up the black bowl on the cookie box and place it on the plate": 21,
    "pick up the black bowl on the ramekin and place it on the plate": 21,
    "pick up the black bowl on the stove and place it on the plate": 21,
    "pick up the black bowl on the wooden cabinet and place it on the plate": 21,
    "pick up the book and place it in the back compartment of the caddy": 26,
    "pick up the butter and place it in the basket": 18,
    "pick up the chocolate pudding and place it in the basket": 21,
    "pick up the cream cheese and place it in the basket": 21,
    "pick up the ketchup and place it in the basket": 18,
    "pick up the milk and place it in the basket": 18,
    "pick up the orange juice and place it in the basket": 21,
    "pick up the salad dressing and place it in the basket": 21,
    "pick up the tomato sauce and place it in the basket": 21,
    "push the plate to the front of the stove": 24,
    "put both moka pots on the stove": 56,
    "put both the alphabet soup and the cream cheese box in the basket": 42,
    "put both the alphabet soup and the tomato sauce in the basket": 40,
    "put both the cream cheese box and the butter in the basket": 38,
    "put the black bowl in the bottom drawer of the cabinet and close it": 34,
    "put the bowl on the plate": 21,
    "put the bowl on the stove": 21,
    "put the bowl on top of the cabinet": 27,
    "put the cream cheese in the bowl": 23,
    "put the white mug on the left plate and put the yellow and white mug on the right plate": 50,
    "put the white mug on the plate and put the chocolate pudding to the right of the plate": 45,
    "put the wine bottle on the rack": 21,
    "put the wine bottle on top of the cabinet": 27,
    "put the yellow and white mug in the microwave and close it": 36,
    "turn on the stove": 13,
    "turn on the stove and put the moka pot on it": 34
}


# ladder-text-v3 filler tables, computed by make_filler_tables.py with the pinned PaliGemma tokenizer.
# PL: "none" count in Scene reaching 180 tokens. PR: neutral words in Scene, token count equal to L5N
# (at most 1 short). PI: number of instruction words repeated after the instruction, same target.
PL_SCENE_NONES = {
    "open the middle drawer of the cabinet": 159,
    "open the top drawer and put the bowl inside": 157,
    "pick up the alphabet soup and place it in the basket": 155,
    "pick up the bbq sauce and place it in the basket": 155,
    "pick up the black bowl between the plate and the ramekin and place it on the plate": 148,
    "pick up the black bowl from table center and place it on the plate": 152,
    "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate": 147,
    "pick up the black bowl next to the cookie box and place it on the plate": 150,
    "pick up the black bowl next to the plate and place it on the plate": 151,
    "pick up the black bowl next to the ramekin and place it on the plate": 150,
    "pick up the black bowl on the cookie box and place it on the plate": 151,
    "pick up the black bowl on the ramekin and place it on the plate": 151,
    "pick up the black bowl on the stove and place it on the plate": 152,
    "pick up the black bowl on the wooden cabinet and place it on the plate": 151,
    "pick up the book and place it in the back compartment of the caddy": 152,
    "pick up the butter and place it in the basket": 156,
    "pick up the chocolate pudding and place it in the basket": 155,
    "pick up the cream cheese and place it in the basket": 155,
    "pick up the ketchup and place it in the basket": 156,
    "pick up the milk and place it in the basket": 156,
    "pick up the orange juice and place it in the basket": 155,
    "pick up the salad dressing and place it in the basket": 155,
    "pick up the tomato sauce and place it in the basket": 155,
    "push the plate to the front of the stove": 157,
    "put both moka pots on the stove": 158,
    "put both the alphabet soup and the cream cheese box in the basket": 153,
    "put both the alphabet soup and the tomato sauce in the basket": 154,
    "put both the cream cheese box and the butter in the basket": 154,
    "put the black bowl in the bottom drawer of the cabinet and close it": 152,
    "put the bowl on the plate": 160,
    "put the bowl on the stove": 160,
    "put the bowl on top of the cabinet": 158,
    "put the cream cheese in the bowl": 159,
    "put the white mug on the left plate and put the yellow and white mug on the right plate": 147,
    "put the white mug on the plate and put the chocolate pudding to the right of the plate": 148,
    "put the wine bottle on the rack": 159,
    "put the wine bottle on top of the cabinet": 157,
    "put the yellow and white mug in the microwave and close it": 154,
    "turn on the stove": 162,
    "turn on the stove and put the moka pot on it": 154
}
PR_SCENE_WORDS = {
    "open the middle drawer of the cabinet": "sonnet forest tiger zebra galaxy harbor ember dolphin rocket gondola journey willow season meadow comet",
    "open the top drawer and put the bowl inside": "journey wisteria comet galaxy breeze kayak island violin raven rocket sonnet melody planet orchid horizon season maple vortex dolphin thunder gondola lantern",
    "pick up the alphabet soup and place it in the basket": "ember kayak violin opal tiger forest thunder rocket saddle canyon raven harbor tundra poem jasmine cactus melody island bamboo horizon comet",
    "pick up the bbq sauce and place it in the basket": "cactus season dolphin anchor wisteria velvet rocket journey maple quartz thunder gondola violin sequoia willow lantern quiet pebble melody",
    "pick up the black bowl between the plate and the ramekin and place it on the plate": "falcon kayak story melody planet tulip forest zenith dolphin zebra cactus journey jasmine bamboo maple orchid glacier comet wisteria season",
    "pick up the black bowl from table center and place it on the plate": "lantern breeze kayak anchor galaxy tundra meadow melody bamboo ember zebra wisteria pebble willow opal harbor season raven maple vortex",
    "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate": "poem anchor raven journey comet canyon maple melody velvet horizon vortex tiger willow tulip kayak lagoon lantern gondola quiet story saddle",
    "pick up the black bowl next to the cookie box and place it on the plate": "rocket quiet sonnet canyon poem zenith journey tundra galaxy quartz cactus melody breeze harbor piano horizon anchor planet saddle bamboo tulip",
    "pick up the black bowl next to the plate and place it on the plate": "sonnet willow tundra anchor horizon season thunder falcon rocket quiet saddle meadow jasmine zebra orchid lagoon sequoia bamboo cactus galaxy",
    "pick up the black bowl next to the ramekin and place it on the plate": "harbor forest melody glacier falcon planet zebra orchid sonnet dolphin rocket journey breeze quartz galaxy raven season meadow tulip opal comet",
    "pick up the black bowl on the cookie box and place it on the plate": "bamboo canyon piano zebra meadow planet violin saddle wisteria willow season rocket tiger pebble maple melody dolphin comet falcon sonnet",
    "pick up the black bowl on the ramekin and place it on the plate": "velvet piano season opal planet gondola sequoia falcon bamboo violin tundra harbor comet zenith willow quartz journey anchor horizon kayak",
    "pick up the black bowl on the stove and place it on the plate": "vortex falcon pebble meadow sequoia wisteria opal breeze tundra melody sonnet quiet piano season saddle zebra tulip forest cactus",
    "pick up the black bowl on the wooden cabinet and place it on the plate": "raven planet galaxy anchor story saddle sequoia lagoon poem breeze velvet lantern zenith season wisteria zebra vortex island journey",
    "pick up the book and place it in the back compartment of the caddy": "saddle harbor quiet raven anchor comet velvet cactus rocket forest willow lagoon glacier story tulip jasmine thunder opal tiger planet bamboo zebra lantern poem breeze zenith",
    "pick up the butter and place it in the basket": "zebra tiger pebble kayak vortex planet violin velvet willow piano quartz maple orchid harbor poem anchor zenith lagoon",
    "pick up the chocolate pudding and place it in the basket": "meadow cactus falcon quiet canyon dolphin galaxy vortex velvet jasmine ember breeze lantern sonnet anchor forest maple melody comet zenith island",
    "pick up the cream cheese and place it in the basket": "harbor ember poem willow opal quartz comet sonnet saddle zebra planet breeze meadow falcon gondola tundra pebble lagoon kayak island glacier",
    "pick up the ketchup and place it in the basket": "dolphin sonnet story bamboo gondola raven rocket meadow breeze cactus tundra ember willow horizon kayak zebra pebble tulip",
    "pick up the milk and place it in the basket": "story tulip canyon wisteria zebra pebble tiger harbor season maple violin anchor glacier thunder rocket planet raven",
    "pick up the orange juice and place it in the basket": "velvet breeze thunder quiet season sonnet meadow dolphin anchor tiger opal story orchid tulip journey poem forest kayak quartz cactus comet",
    "pick up the salad dressing and place it in the basket": "thunder kayak journey quiet raven tundra cactus poem glacier story island jasmine galaxy rocket season saddle maple opal sonnet lantern pebble",
    "pick up the tomato sauce and place it in the basket": "rocket vortex raven willow island pebble horizon planet dolphin quartz saddle piano meadow sequoia breeze orchid gondola jasmine forest velvet",
    "push the plate to the front of the stove": "planet galaxy vortex anchor dolphin zebra sonnet melody bamboo falcon velvet horizon journey tundra story meadow opal ember zenith raven sequoia maple forest",
    "put both moka pots on the stove": "velvet violin jasmine season lantern galaxy cactus zebra gondola tundra poem pebble sonnet piano saddle maple tiger tulip orchid bamboo sequoia zenith meadow falcon glacier quartz ember forest anchor opal melody story thunder dolphin rocket canyon comet quiet vortex kayak lagoon willow horizon wisteria harbor island raven planet journey breeze velvet violin jasmine season",
    "put both the alphabet soup and the cream cheese box in the basket": "horizon dolphin quartz comet breeze opal journey raven galaxy zenith wisteria tulip orchid island planet lantern saddle zebra kayak forest vortex pebble sonnet rocket willow tiger gondola falcon poem maple velvet harbor anchor cactus ember season meadow lagoon sequoia piano",
    "put both the alphabet soup and the tomato sauce in the basket": "anchor lantern planet melody harbor bamboo kayak raven sonnet breeze tiger sequoia zebra jasmine maple opal season falcon journey saddle willow forest cactus zenith piano violin glacier island comet quiet story orchid vortex galaxy horizon poem quartz wisteria",
    "put both the cream cheese box and the butter in the basket": "sonnet maple breeze pebble lantern jasmine lagoon quiet gondola zebra meadow season dolphin tundra comet horizon vortex forest tiger orchid tulip zenith harbor rocket piano willow raven sequoia poem island thunder bamboo canyon journey anchor glacier violin",
    "put the black bowl in the bottom drawer of the cabinet and close it": "pebble lantern tiger bamboo orchid meadow falcon zenith velvet tulip story journey tundra canyon comet anchor zebra lagoon kayak melody quiet vortex cactus sonnet piano raven willow glacier jasmine horizon planet violin quartz maple",
    "put the bowl on the plate": "ember journey piano rocket quartz cactus raven planet dolphin season lagoon jasmine comet wisteria lantern glacier zenith bamboo island maple",
    "put the bowl on the stove": "vortex maple zebra raven sequoia sonnet meadow opal quiet season tulip poem story lantern orchid kayak tiger piano bamboo tundra",
    "put the bowl on top of the cabinet": "ember canyon harbor saddle glacier lantern jasmine comet gondola planet falcon rocket island bamboo raven tulip meadow quartz horizon tundra vortex zebra opal anchor dolphin kayak lagoon",
    "put the cream cheese in the bowl": "raven galaxy sonnet poem wisteria cactus tundra planet zenith falcon season story anchor bamboo violin tulip rocket journey horizon orchid sequoia",
    "put the white mug on the left plate and put the yellow and white mug on the right plate": "kayak pebble thunder glacier island story wisteria raven anchor maple tiger orchid planet lagoon melody quiet saddle zenith zebra piano sonnet sequoia falcon forest tundra meadow opal velvet galaxy breeze poem vortex journey canyon ember jasmine violin willow season horizon lantern rocket cactus comet gondola tulip quartz dolphin",
    "put the white mug on the plate and put the chocolate pudding to the right of the plate": "lagoon jasmine tulip comet breeze vortex saddle journey pebble meadow galaxy horizon sequoia harbor willow forest zebra melody season zenith quartz maple poem opal violin lantern gondola story bamboo thunder falcon anchor piano glacier orchid cactus raven velvet quiet sonnet tundra tiger canyon planet",
    "put the wine bottle on the rack": "falcon season kayak maple lagoon planet jasmine tiger piano meadow anchor quartz bamboo cactus comet melody canyon quiet breeze forest island",
    "put the wine bottle on top of the cabinet": "piano wisteria tundra gondola quiet planet glacier violin kayak velvet anchor cactus rocket quartz tulip opal breeze sonnet saddle dolphin lantern tiger galaxy pebble willow season",
    "put the yellow and white mug in the microwave and close it": "kayak harbor zenith breeze sequoia horizon melody quartz falcon lagoon thunder vortex pebble jasmine willow lantern tulip quiet raven anchor sonnet tundra orchid saddle forest maple piano galaxy violin cactus island tiger velvet glacier season",
    "turn on the stove": "island breeze saddle poem sequoia galaxy vortex planet thunder comet rocket",
    "turn on the stove and put the moka pot on it": "lantern tundra jasmine sequoia forest tiger lagoon gondola thunder island breeze orchid quartz violin season willow rocket wisteria journey cactus poem galaxy velvet kayak saddle zenith falcon piano comet ember harbor vortex"
}
PI_REPEAT_WORDS = {
    "open the middle drawer of the cabinet": 23,
    "open the top drawer and put the bowl inside": 31,
    "pick up the alphabet soup and place it in the basket": 30,
    "pick up the bbq sauce and place it in the basket": 30,
    "pick up the black bowl between the plate and the ramekin and place it on the plate": 29,
    "pick up the black bowl from table center and place it on the plate": 30,
    "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate": 31,
    "pick up the black bowl next to the cookie box and place it on the plate": 31,
    "pick up the black bowl next to the plate and place it on the plate": 30,
    "pick up the black bowl next to the ramekin and place it on the plate": 29,
    "pick up the black bowl on the cookie box and place it on the plate": 30,
    "pick up the black bowl on the ramekin and place it on the plate": 28,
    "pick up the black bowl on the stove and place it on the plate": 30,
    "pick up the black bowl on the wooden cabinet and place it on the plate": 30,
    "pick up the book and place it in the back compartment of the caddy": 35,
    "pick up the butter and place it in the basket": 27,
    "pick up the chocolate pudding and place it in the basket": 30,
    "pick up the cream cheese and place it in the basket": 30,
    "pick up the ketchup and place it in the basket": 27,
    "pick up the milk and place it in the basket": 27,
    "pick up the orange juice and place it in the basket": 30,
    "pick up the salad dressing and place it in the basket": 30,
    "pick up the tomato sauce and place it in the basket": 30,
    "push the plate to the front of the stove": 32,
    "put both moka pots on the stove": 52,
    "put both the alphabet soup and the cream cheese box in the basket": 50,
    "put both the alphabet soup and the tomato sauce in the basket": 47,
    "put both the cream cheese box and the butter in the basket": 46,
    "put the black bowl in the bottom drawer of the cabinet and close it": 42,
    "put the bowl on the plate": 28,
    "put the bowl on the stove": 28,
    "put the bowl on top of the cabinet": 34,
    "put the cream cheese in the bowl": 30,
    "put the white mug on the left plate and put the yellow and white mug on the right plate": 58,
    "put the white mug on the plate and put the chocolate pudding to the right of the plate": 53,
    "put the wine bottle on the rack": 28,
    "put the wine bottle on top of the cabinet": 35,
    "put the yellow and white mug in the microwave and close it": 44,
    "turn on the stove": 19,
    "turn on the stove and put the moka pot on it": 39
}


# ---- ladder-text-v4: unified template ---------------------------------------------------------------------------
PAST = {'open': 'opened', 'close': 'closed', 'turnon': 'turned on', 'turnoff': 'turned off'}
GOAL_SUITE = sorted(t for t, v in TASKS.items() if v[0] == 'libero_goal')
# Fixed candidate groups of the K dial (seeded shuffle of the sorted goal tasks, then consecutive chunks; every task of a
# group renders the same text, so the text never singles out the true task inside its group).
_KDIAL_ORDER = list(GOAL_SUITE)
random.Random('ladder-text-v4:kdial').shuffle(_KDIAL_ORDER)
KDIAL_GROUPS = {k: [sorted(_KDIAL_ORDER[i:i + k]) for i in range(0, len(_KDIAL_ORDER), k)] for k in (1, 2, 5, 10)}
A_MIN_M = 0.02  # offsets below 2 cm are not named in A1/A2
AXES = (('forward', 'back'), ('left', 'right'), ('up', 'down'))
# Filler tables (computed with the pinned PaliGemma tokenizer over every frame of the ladder release): UN_PROGRESS_NONES = "none" count in the progress line so that UN has the token count of the
# task's longest UPM prompt; AN_ACTION_NONES = "none" count in the action line matching the longest A1-A3 prompt.
UN_PROGRESS_NONES = {
    "open the middle drawer of the cabinet": 4,
    "open the top drawer and put the bowl inside": 14,
    "pick up the alphabet soup and place it in the basket": 13,
    "pick up the bbq sauce and place it in the basket": 13,
    "pick up the black bowl between the plate and the ramekin and place it on the plate": 13,
    "pick up the black bowl from table center and place it on the plate": 13,
    "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate": 13,
    "pick up the black bowl next to the cookie box and place it on the plate": 13,
    "pick up the black bowl next to the plate and place it on the plate": 13,
    "pick up the black bowl next to the ramekin and place it on the plate": 13,
    "pick up the black bowl on the cookie box and place it on the plate": 13,
    "pick up the black bowl on the ramekin and place it on the plate": 13,
    "pick up the black bowl on the stove and place it on the plate": 13,
    "pick up the black bowl on the wooden cabinet and place it on the plate": 13,
    "pick up the book and place it in the back compartment of the caddy": 15,
    "pick up the butter and place it in the basket": 11,
    "pick up the chocolate pudding and place it in the basket": 13,
    "pick up the cream cheese and place it in the basket": 7,
    "pick up the ketchup and place it in the basket": 11,
    "pick up the milk and place it in the basket": 11,
    "pick up the orange juice and place it in the basket": 13,
    "pick up the salad dressing and place it in the basket": 13,
    "pick up the tomato sauce and place it in the basket": 13,
    "push the plate to the front of the stove": 14,
    "put both moka pots on the stove": 32,
    "put both the alphabet soup and the cream cheese box in the basket": 23,
    "put both the alphabet soup and the tomato sauce in the basket": 21,
    "put both the cream cheese box and the butter in the basket": 20,
    "put the black bowl in the bottom drawer of the cabinet and close it": 14,
    "put the bowl on the plate": 13,
    "put the bowl on the stove": 13,
    "put the bowl on top of the cabinet": 16,
    "put the cream cheese in the bowl": 14,
    "put the white mug on the left plate and put the yellow and white mug on the right plate": 27,
    "put the white mug on the plate and put the chocolate pudding to the right of the plate": 25,
    "put the wine bottle on the rack": 13,
    "put the wine bottle on top of the cabinet": 16,
    "put the yellow and white mug in the microwave and close it": 17,
    "turn on the stove": 4,
    "turn on the stove and put the moka pot on it": 20
}
AN_ACTION_NONES = {
    "open the middle drawer of the cabinet": 24,
    "open the top drawer and put the bowl inside": 24,
    "pick up the alphabet soup and place it in the basket": 24,
    "pick up the bbq sauce and place it in the basket": 24,
    "pick up the black bowl between the plate and the ramekin and place it on the plate": 24,
    "pick up the black bowl from table center and place it on the plate": 24,
    "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate": 24,
    "pick up the black bowl next to the cookie box and place it on the plate": 24,
    "pick up the black bowl next to the plate and place it on the plate": 24,
    "pick up the black bowl next to the ramekin and place it on the plate": 24,
    "pick up the black bowl on the cookie box and place it on the plate": 24,
    "pick up the black bowl on the ramekin and place it on the plate": 24,
    "pick up the black bowl on the stove and place it on the plate": 24,
    "pick up the black bowl on the wooden cabinet and place it on the plate": 24,
    "pick up the book and place it in the back compartment of the caddy": 27,
    "pick up the butter and place it in the basket": 23,
    "pick up the chocolate pudding and place it in the basket": 24,
    "pick up the cream cheese and place it in the basket": 24,
    "pick up the ketchup and place it in the basket": 23,
    "pick up the milk and place it in the basket": 23,
    "pick up the orange juice and place it in the basket": 24,
    "pick up the salad dressing and place it in the basket": 24,
    "pick up the tomato sauce and place it in the basket": 24,
    "push the plate to the front of the stove": 26,
    "put both moka pots on the stove": 26,
    "put both the alphabet soup and the cream cheese box in the basket": 25,
    "put both the alphabet soup and the tomato sauce in the basket": 24,
    "put both the cream cheese box and the butter in the basket": 25,
    "put the black bowl in the bottom drawer of the cabinet and close it": 24,
    "put the bowl on the plate": 24,
    "put the bowl on the stove": 24,
    "put the bowl on top of the cabinet": 26,
    "put the cream cheese in the bowl": 24,
    "put the white mug on the left plate and put the yellow and white mug on the right plate": 26,
    "put the white mug on the plate and put the chocolate pudding to the right of the plate": 27,
    "put the wine bottle on the rack": 24,
    "put the wine bottle on top of the cabinet": 26,
    "put the yellow and white mug in the microwave and close it": 26,
    "turn on the stove": 23,
    "turn on the stove and put the moka pot on it": 25
}


def unified_progress(instruction, annotation):
    """Completed goals (as past-tense events, goal order) followed by the held objects; 'none' if nothing yet."""
    goals = TASKS[instruction][3]
    satisfied = annotation['current_predicates']
    if len(satisfied) != len(goals):
        raise ValueError('Goal/predicate count mismatch for: ' + instruction)
    items = []
    for goal, ok in zip(goals, satisfied):
        if not ok:
            continue
        if len(goal) == 3:
            items.append('put %s %s %s' % (name(instruction, goal[1]), 'in' if goal[0] == 'in' else 'on',
                                           name(instruction, goal[2])))
        else:
            items.append('%s %s' % (PAST[goal[0]], name(instruction, goal[1])))
    items += ['picked up %s' % name(instruction, h) for h in annotation['held']]
    return '; '.join(dict.fromkeys(items)) or 'none'


def kdial_text(instruction, k):
    if instruction not in GOAL_SUITE:
        return 'the task is one of: ' + instruction
    group = next(g for g in KDIAL_GROUPS[k] if instruction in g)
    return 'the task is one of: ' + '; '.join(group)


def action_target(instruction, annotation):
    """Entity the producer's subtask points at: the object to approach/grasp, its destination while it is held, or the
    fixture of a unary goal; None once every goal holds (posttrain_context.produce selection, unchanged)."""
    chosen = annotation.get('selected_goal')
    if chosen is None:
        return None
    goal = TASKS[instruction][3][chosen]
    if len(goal) == 3 and goal[1] in annotation['held']:
        return goal[2]
    return goal[1]


def action_hint(instruction, annotation, granularity):
    target = action_target(instruction, annotation)
    if target is None:
        return 'none'
    eef = annotation.get('eef_pos')
    if eef is None or len(eef) != 3:
        raise ValueError('Action hints need annotation["eef_pos"] (gripper position of the same frame)')
    delta = [float(annotation['world_xyz'][target][i]) - float(eef[i]) for i in range(3)]
    if not all(math.isfinite(v) for v in delta):
        raise ValueError('Non-finite action offset')
    label = name(instruction, target)
    if granularity == 'A3':
        return 'move to %s: dx %s dy %s dz %s' % (label, *[('%+.2f' % v).replace('-0.00', '+0.00') for v in delta])
    parts = []
    for v, (pos, neg) in zip(delta, AXES):
        if abs(v) < A_MIN_M:
            continue
        word = pos if v > 0 else neg
        parts.append(word if granularity == 'A1' else '%d cm %s' % (int(round(abs(v) * 100)), word))
    return 'move to %s: %s' % (label, ', '.join(parts) if parts else 'at the gripper')


def render_v4(level, instruction, annotation=None):
    if level == 'UN':
        return '%s\nprogress: %s\nmemory: none' % (instruction, ' '.join(['none'] * UN_PROGRESS_NONES[instruction]))
    if level == 'AN':
        return '%s\naction: %s' % (instruction, ' '.join(['none'] * AN_ACTION_NONES[instruction]))
    if level in ('K1', 'K2', 'K5', 'K10'):
        return kdial_text(instruction, int(level[1:]))
    if annotation is None:
        raise ValueError(level + ' requires a current-state annotation')
    if annotation.get('producer') != 'current-oracle-v1':
        raise ValueError('Unexpected annotation producer: ' + str(annotation.get('producer')))
    if level == 'UPM':
        return '%s\nprogress: %s\nmemory: none' % (instruction, unified_progress(instruction, annotation))
    if level in ('A1', 'A2', 'A3'):
        return '%s\naction: %s' % (instruction, action_hint(instruction, annotation, level))
    raise ValueError('Unknown level: ' + str(level))


def render(level, instruction, annotation=None):
    if instruction not in TASKS:
        raise ValueError('Unknown LIBERO instruction: ' + instruction)
    if level in ('UPM', 'UN', 'K1', 'K2', 'K5', 'K10', 'A1', 'A2', 'A3', 'AN'):
        return render_v4(level, instruction, annotation)
    if level == 'L0':
        return ''
    if level == 'L1':
        return TASKS[instruction][1]
    if level == 'L2':
        return TASKS[instruction][2]
    if level == 'L3':
        return instruction
    if level in ('L5N', 'PS', 'PL', 'PR'):
        scene = {'L5N': lambda: ' '.join(['none'] * L5N_SCENE_NONES[instruction]),
                 'PS': lambda: ' '.join(['none'] * PS_SCENE_NONES),
                 'PL': lambda: ' '.join(['none'] * PL_SCENE_NONES[instruction]),
                 'PR': lambda: PR_SCENE_WORDS[instruction]}[level]()
        return '%s. Scene: %s. Progress: none. Holding: none.' % (instruction, scene)
    if level == 'PI':
        words = itertools.islice(itertools.cycle((instruction + '.').split()), PI_REPEAT_WORDS[instruction])
        return instruction + '. ' + ' '.join(words)
    if annotation is None:
        raise ValueError(level + ' requires a current-state annotation')
    if annotation.get('producer') != 'current-oracle-v1':
        raise ValueError('Unexpected annotation producer: ' + str(annotation.get('producer')))
    text = instruction + '. Scene: ' + '; '.join(scene_facts(instruction, annotation)) + '.'
    if level == 'L4':
        return text
    if level == 'L5':
        return text + ' ' + progress(instruction, annotation)
    raise ValueError('Unknown level: ' + str(level))


def render_false_state(instruction, annotation):
    """L5X: the L5 layout with every current-state fact made false (in-vocabulary; see module docstring)."""
    if annotation is None or annotation.get('producer') != 'current-oracle-v1':
        raise ValueError('L5X requires a current-oracle-v1 annotation')
    return (instruction + '. Scene: ' + '; '.join(scene_facts(instruction, annotation, false_state=True)) + '. '
            + progress(instruction, annotation, false_state=True))


def goal_identity(goal_state):
    """The simulator's parsed goal as table tuples: (predicate lower-cased, arguments...), in the parsed order."""
    return [tuple([str(g[0]).lower()] + [str(x) for x in g[1:]]) for g in goal_state]


def check_goal_identity(instruction, goal_state):
    """dyn1: the parsed BDDL goal (which predicates, with which arguments, in which order) equals the task table."""
    if instruction not in TASKS:
        raise ValueError('Unknown LIBERO instruction: ' + instruction)
    got, want = goal_identity(goal_state), [tuple(g) for g in TASKS[instruction][3]]
    if got != want:
        raise ValueError('Goal predicates differ from the task table for %r: simulator %r, table %r'
                         % (instruction, got, want))
    return True


def check_annotation(instruction, annotation, goal_state=None):
    """Reject annotations whose fact order disagrees with the task goal table (dyn1: and, given the simulator's parsed
    goal, whose predicate identity differs from it; the annotation's entities must be exactly the goal entities)."""
    if goal_state is not None:
        check_goal_identity(instruction, goal_state)
        entities = {x for g in TASKS[instruction][3] for x in g[1:]}
        for key in ('world_xyz', 'policy_uv'):
            if key in annotation and set(annotation[key]) != entities:
                raise ValueError('Annotation %s entities %s differ from the goal entities %s'
                                 % (key, sorted(annotation[key]), sorted(entities)))
    goals = TASKS[instruction][3]
    facts = annotation['scene'].rstrip('.').split('; ')
    for goal in goals:
        head = producer_label(goal[1]) + (' is ' if len(goal) == 2 else '')
        if not any(f.startswith(head) or f.startswith(producer_label(goal[1]) + ' or ') for f in facts):
            raise ValueError('Annotation lacks a fact for goal %r in %r' % (goal, instruction))
    if len(annotation['current_predicates']) != len(goals):
        raise ValueError('Predicate count mismatch')
    return True
