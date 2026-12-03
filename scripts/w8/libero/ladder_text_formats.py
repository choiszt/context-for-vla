"""LIBERO ladder texts in two more formats: S1j (compact JSON) and S1b (BDDL-style predicates) (Context-for-VLA).
Python 3.8, standard library + ladder_text.

Levels (ids used in this file; the unified condition names are given alongside):
  L5J  C[0,2,5,10,11,12]_F[S1j]  the state description of L5 as one compact JSON object
  L5B  C[0,2,5,10,11,12]_F[S1b]  the state description of L5 as BDDL-style predicates over the simulator's object IDs
  L3J  C[0]_F[S1j]               the instruction alone: its predicates as a JSON object
  L3B  C[0]_F[S1b]               the instruction alone: its predicates in BDDL syntax
L5 and L3 (ladder_text) are the plain-text levels of the same facts; render_facts('L5' / 'L3', ...) writes them from
the same facts byte for byte as ladder_text.render (checked on every corpus frame offline).

Same facts, only the format differs. Every level renders facts(instruction, annotation), read from the record L5
renders (ladder_text.render('L5', ...): offline the release builder's, online the eval overlay's w8_libero_obs observed
annotation), in ID space:
  scene        L5's Scene, the same relations (never physical On / In): one fact per goal of ladder_text.TASKS (the
               BDDL goal), goal order, repeats dropped (ladder_text.scene_facts):  ('rel', a, b, w)  w = ladder_text.
               relation of the policy front-image projections of the goal object a and its destination b ('left of',
               'right of', 'above', 'below', 'near');  ('out', a, b)  a or b projects outside the front image (or was
               never seen);  ('state', e, v)  the fixture value of a one-entity goal ('partly open', 'open', 'closed',
               'on', 'off')
  done / remaining  L5's Progress: the goals of ladder_text.TASKS (Turnon included) that hold / do not hold yet
  holding      L5's Holding: the held objects (annotation['held'])
  instruction  INSTRUCTION[sentence] = (init, goal): what the sentence says, as predicates (the hand-written table
               below). The plain-text levels write the sentence itself.
Nothing else is read, so a format text depends on exactly the state L5 depends on (observability as L5).

S1j, json.dumps(separators=(',', ':')): no space or line break outside the names.
  L3J  {"init":[P,...],"goal":[P,...]}
  L5J  {"instruction":<the L3J object>,"scene":[P,...],"progress":{"done":[P,...],"remaining":[P,...]},"holding":H}
  P    {"<words>":["<name>",...]} with the plain text's words: goals and :init predicates "on", "in", "open",
       "close", "turn on", "turn off" (ladder_text.goal_phrase); scene facts "left of" ... "near" and "outside the
       front image" (two names: goal object, destination), "partly open", "open", "closed", "on", "off" (one name)
  H    null (nothing held), "<name>" (one object), ["<name>",...] (two or more; never in the corpus)
  Empty lists are []; every key is always present, in this order.
S1b, one line, single spaces:
  L3B  (:init A...) (:goal (And A...))
  L5B  (:instruction (:init A...) (:goal (And A...))) (:scene A...) (:progress (:done A...) (:remaining A...))
       (:holding ID...)
  A    (Pred ID...): goals and :init predicates with the predicates of the LIBERO .bddl files (On, In, Open, Close,
       Turnon, Turnoff; that spelling); scene relations LeftOf, RightOf, Above, Below, Near, OutsideFrontImage (two
       IDs, goal object and destination: (LeftOf moka_pot_1 flat_stove_1_cook_region) = 'the moka pot is left of the
       stove'; OutsideFrontImage = 'a or b is outside the front image'); fixture states with the BDDL state predicates
       Open, Close (closed), Turnon (on), Turnoff (off), and PartlyOpen (no BDDL predicate).
  An empty section keeps its keyword: (:init), (:done), (:holding).
Instruction part: the :init predicates are FIXED reference statements that tell an object from another of its kind --
where it stood at the start, as in the task's .bddl :init (the LIBERO-spatial bowl's location phrase, the left / right
plate); they stay true however the object moves, and the current scene never contains them.

Names and IDs. BDDL writes the simulator IDs: the goal entities of the BDDL goal (moka_pot_1, flat_stove_1_cook_region:
the entity whose projection L5 compares, named 'the stove' like flat_stove_1, the stove of Turnon and of its on / off
state) and the :init entities of the table. JSON writes names: ladder_text.name() for every entity ladder_text names
(all goal entities: the names L5 writes), TABLE_NAMES for the entities only the table mentions. Instances are told apart
as in the plain text: moka_pot_1 / moka_pot_2 = the first / second moka pot, plate_1 / plate_2 = the left / right plate.
An object nobody names (none in the corpus: the producer's held objects are goal objects; e.g. a distractor in the
gripper of another producer) is never an error: plain text and JSON write fallback_name(ID) = 'the ' + the ID with
spaces ('red_coffee_mug_1' -> 'the red coffee mug 1'), BDDL the ID; the decoders read it back (the table names contain
no digits, so a fallback name with its instance number never equals one; check_names verifies every object, fixture and
region ID of the 40 .bddl files). ladder_text's own L5 would raise KeyError there; render_facts('L5') does not.

Decoders: decode(level, text) -> facts, for L5 / L5J / L5B (every field) and L3 / L3J / L3B (the instruction): the
plain text is parsed by its template and the task's names, the JSON by json.loads, the BDDL by an s-expression parser;
each checks the task's structure (one scene fact per goal in goal order; done and remaining split the goals) and
raises DecodeError otherwise. A JSON / BDDL instruction must read back to exactly one table entry (40 / 40 distinct).
name() is not one-to-one: 'the stove' is flat_stove_1 (Turnon goal, on / off state) and flat_stove_1_cook_region (the
destination of On goals), 'the microwave' microwave_1 (Close goal, open / closed state) and microwave_1_heating_region
(the destination of In). The decoders read a name by its ROLE within the task, i.e. by predicate arity and argument
position: the argument of a one-argument predicate (Turnon / Open / Close goals, fixture states) is the fixture; the
second argument of a two-argument predicate (On / In goals, scene relations) is the destination region or object; the
first argument and a held object are the goal object. Within each of the 40 tasks every (name, role) pair names one
entity (checked at import), so the reading is unique.
"""
import hashlib
import json
import re

import ladder_text as lt

VERSION = 'ladder-text-formats-v1'
LEVELS = ('L5J', 'L5B', 'L3J', 'L3B')
STATE_LEVELS = ('L5J', 'L5B')     # need the current-state (observed) annotation, as L5
TASK_LEVELS = ('L3J', 'L3B')      # constant per task, as L3
PLAIN = {'L5J': 'L5', 'L5B': 'L5', 'L3J': 'L3', 'L3B': 'L3'}   # the plain-text level of the same facts
FORMAT = {'L5J': 'S1j', 'L5B': 'S1b', 'L3J': 'S1j', 'L3B': 'S1b'}
RELATIONS = ('left of', 'right of', 'above', 'below', 'near')
OUTSIDE = 'outside the front image'
UNARY_VALUES = tuple(lt.UNARY_VALUES)          # 'partly open', 'open', 'closed', 'on', 'off'
GOAL_WORDS = {'on': 'on', 'in': 'in', 'open': 'open', 'close': 'close', 'turnon': 'turn on', 'turnoff': 'turn off'}
BDDL_GOAL = {'on': 'On', 'in': 'In', 'open': 'Open', 'close': 'Close', 'turnon': 'Turnon', 'turnoff': 'Turnoff'}
BDDL_RELATION = {'left of': 'LeftOf', 'right of': 'RightOf', 'above': 'Above', 'below': 'Below', 'near': 'Near',
                 OUTSIDE: 'OutsideFrontImage'}
BDDL_STATE = {'open': 'Open', 'closed': 'Close', 'partly open': 'PartlyOpen', 'on': 'Turnon', 'off': 'Turnoff'}
BINARY = ('on', 'in')
ID_RE = re.compile(r'[a-z0-9]+(?:_[a-z0-9]+)*')
FALLBACK_RE = re.compile(r'the [a-z0-9]+(?: [a-z0-9]+)*')

# ---- the hand-written instruction table (all 40 sentences) ----------------------------------------------------------
# sentence -> (init, goal), ladder_text.TASKS tuples. goal: one predicate per action of the sentence, in the sentence's
# order, the action's outcome as BDDL states it (VERBS below: pick up + place on / put on / push to -> On, pick up +
# place in / put in -> In, open -> Open, close -> Close, turn on -> Turnon), with the object and destination the
# sentence names. It equals the task's BDDL goal (ladder_text.TASKS, the .bddl :goal) except where ALIGNED says how the
# sentence differs. init: the FIXED reference statement of a phrase that tells an object from another of its kind, as
# the predicate of the task's .bddl :init: the bowl of the ten LIBERO-spatial tasks (they all share the goal
# (On akita_black_bowl_1 plate_1); the second bowl, akita_black_bowl_2, stands elsewhere) and the left / right plate of
# LIVING_ROOM_SCENE5. Progress and the remaining goals do not use this table: they come from the BDDL goal (Turnon
# included), the same in every format.
INSTRUCTION = {
    # libero_spatial
    'pick up the black bowl between the plate and the ramekin and place it on the plate':
        ((('on', 'akita_black_bowl_1', 'main_table_between_plate_ramekin_region'),),
         (('on', 'akita_black_bowl_1', 'plate_1'),)),
    'pick up the black bowl from table center and place it on the plate':
        ((('on', 'akita_black_bowl_1', 'main_table_table_center'),),
         (('on', 'akita_black_bowl_1', 'plate_1'),)),
    'pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate':
        ((('in', 'akita_black_bowl_1', 'wooden_cabinet_1_top_region'),),
         (('on', 'akita_black_bowl_1', 'plate_1'),)),
    'pick up the black bowl next to the cookie box and place it on the plate':
        ((('on', 'akita_black_bowl_1', 'main_table_next_to_box_region'),),
         (('on', 'akita_black_bowl_1', 'plate_1'),)),
    'pick up the black bowl next to the plate and place it on the plate':
        ((('on', 'akita_black_bowl_1', 'main_table_next_to_plate_region'),),
         (('on', 'akita_black_bowl_1', 'plate_1'),)),
    'pick up the black bowl next to the ramekin and place it on the plate':
        ((('on', 'akita_black_bowl_1', 'main_table_next_to_ramekin_region'),),
         (('on', 'akita_black_bowl_1', 'plate_1'),)),
    'pick up the black bowl on the cookie box and place it on the plate':
        ((('on', 'akita_black_bowl_1', 'cookies_1'),),
         (('on', 'akita_black_bowl_1', 'plate_1'),)),
    'pick up the black bowl on the ramekin and place it on the plate':
        ((('on', 'akita_black_bowl_1', 'glazed_rim_porcelain_ramekin_1'),),
         (('on', 'akita_black_bowl_1', 'plate_1'),)),
    'pick up the black bowl on the stove and place it on the plate':
        ((('on', 'akita_black_bowl_1', 'flat_stove_1_cook_region'),),
         (('on', 'akita_black_bowl_1', 'plate_1'),)),
    'pick up the black bowl on the wooden cabinet and place it on the plate':
        ((('on', 'akita_black_bowl_1', 'wooden_cabinet_1_top_side'),),
         (('on', 'akita_black_bowl_1', 'plate_1'),)),
    # libero_object
    'pick up the alphabet soup and place it in the basket':
        ((), (('in', 'alphabet_soup_1', 'basket_1_contain_region'),)),
    'pick up the bbq sauce and place it in the basket':
        ((), (('in', 'bbq_sauce_1', 'basket_1_contain_region'),)),
    'pick up the butter and place it in the basket':
        ((), (('in', 'butter_1', 'basket_1_contain_region'),)),
    'pick up the chocolate pudding and place it in the basket':
        ((), (('in', 'chocolate_pudding_1', 'basket_1_contain_region'),)),
    'pick up the cream cheese and place it in the basket':
        ((), (('in', 'cream_cheese_1', 'basket_1_contain_region'),)),
    'pick up the ketchup and place it in the basket':
        ((), (('in', 'ketchup_1', 'basket_1_contain_region'),)),
    'pick up the milk and place it in the basket':
        ((), (('in', 'milk_1', 'basket_1_contain_region'),)),
    'pick up the orange juice and place it in the basket':
        ((), (('in', 'orange_juice_1', 'basket_1_contain_region'),)),
    'pick up the salad dressing and place it in the basket':
        ((), (('in', 'salad_dressing_1', 'basket_1_contain_region'),)),
    'pick up the tomato sauce and place it in the basket':
        ((), (('in', 'tomato_sauce_1', 'basket_1_contain_region'),)),
    # libero_goal
    'open the middle drawer of the cabinet':
        ((), (('open', 'wooden_cabinet_1_middle_region'),)),
    'open the top drawer and put the bowl inside':
        ((), (('open', 'wooden_cabinet_1_top_region'), ('in', 'akita_black_bowl_1', 'wooden_cabinet_1_top_region'))),
    'push the plate to the front of the stove':
        ((), (('on', 'plate_1', 'main_table_stove_front_region'),)),
    'put the bowl on the plate':
        ((), (('on', 'akita_black_bowl_1', 'plate_1'),)),
    'put the bowl on the stove':
        ((), (('on', 'akita_black_bowl_1', 'flat_stove_1_cook_region'),)),
    'put the bowl on top of the cabinet':
        ((), (('on', 'akita_black_bowl_1', 'wooden_cabinet_1_top_side'),)),
    'put the cream cheese in the bowl':
        ((), (('in', 'cream_cheese_1', 'akita_black_bowl_1'),)),
    'put the wine bottle on the rack':
        ((), (('on', 'wine_bottle_1', 'wine_rack_1_top_region'),)),
    'put the wine bottle on top of the cabinet':
        ((), (('on', 'wine_bottle_1', 'wooden_cabinet_1_top_side'),)),
    'turn on the stove':
        ((), (('turnon', 'flat_stove_1'),)),
    # libero_10
    'turn on the stove and put the moka pot on it':
        ((), (('turnon', 'flat_stove_1'), ('on', 'moka_pot_1', 'flat_stove_1_cook_region'))),
    'put the black bowl in the bottom drawer of the cabinet and close it':
        ((), (('in', 'akita_black_bowl_1', 'white_cabinet_1_bottom_region'), ('close', 'white_cabinet_1_bottom_region'))),
    'put the yellow and white mug in the microwave and close it':
        ((), (('in', 'white_yellow_mug_1', 'microwave_1_heating_region'), ('close', 'microwave_1'))),
    'put both moka pots on the stove':
        ((), (('on', 'moka_pot_1', 'flat_stove_1_cook_region'), ('on', 'moka_pot_2', 'flat_stove_1_cook_region'))),
    'put both the alphabet soup and the cream cheese box in the basket':
        ((), (('in', 'alphabet_soup_1', 'basket_1_contain_region'), ('in', 'cream_cheese_1', 'basket_1_contain_region'))),
    'put both the alphabet soup and the tomato sauce in the basket':
        ((), (('in', 'alphabet_soup_1', 'basket_1_contain_region'), ('in', 'tomato_sauce_1', 'basket_1_contain_region'))),
    'put both the cream cheese box and the butter in the basket':
        ((), (('in', 'cream_cheese_1', 'basket_1_contain_region'), ('in', 'butter_1', 'basket_1_contain_region'))),
    'put the white mug on the left plate and put the yellow and white mug on the right plate':
        ((('on', 'plate_1', 'living_room_table_plate_left_region'), ('on', 'plate_2', 'living_room_table_plate_right_region')),
         (('on', 'porcelain_mug_1', 'plate_1'), ('on', 'white_yellow_mug_1', 'plate_2'))),
    'put the white mug on the plate and put the chocolate pudding to the right of the plate':
        ((), (('on', 'porcelain_mug_1', 'plate_1'), ('on', 'chocolate_pudding_1', 'living_room_table_plate_right_region'))),
    'pick up the book and place it in the back compartment of the caddy':
        ((), (('in', 'black_book_1', 'desk_caddy_1_back_contain_region'),)),
}
# The checklist per sentence. VERBS: the sentence's action per goal predicate, in order (its outcome must be
# the predicate: VERB_OUTCOME); BINDING: the phrase behind each :init reference statement.
VERB_OUTCOME = {'pick up and place on': 'on', 'pick up and place in': 'in', 'put on': 'on', 'put in': 'in',
                'push to': 'on', 'put to the right of': 'on', 'open': 'open', 'close': 'close', 'turn on': 'turnon'}
VERBS = dict(
    [(s, ('pick up and place on',)) for s in INSTRUCTION if lt.TASKS[s][0] == 'libero_spatial'] +
    [(s, ('pick up and place in',)) for s in INSTRUCTION if lt.TASKS[s][0] == 'libero_object'] + [
        ('open the middle drawer of the cabinet', ('open',)),
        ('open the top drawer and put the bowl inside', ('open', 'put in')),
        ('push the plate to the front of the stove', ('push to',)),
        ('put the bowl on the plate', ('put on',)),
        ('put the bowl on the stove', ('put on',)),
        ('put the bowl on top of the cabinet', ('put on',)),
        ('put the cream cheese in the bowl', ('put in',)),
        ('put the wine bottle on the rack', ('put on',)),
        ('put the wine bottle on top of the cabinet', ('put on',)),
        ('turn on the stove', ('turn on',)),
        ('turn on the stove and put the moka pot on it', ('turn on', 'put on')),
        ('put the black bowl in the bottom drawer of the cabinet and close it', ('put in', 'close')),
        ('put the yellow and white mug in the microwave and close it', ('put in', 'close')),
        ('put both moka pots on the stove', ('put on', 'put on')),
        ('put both the alphabet soup and the cream cheese box in the basket', ('put in', 'put in')),
        ('put both the alphabet soup and the tomato sauce in the basket', ('put in', 'put in')),
        ('put both the cream cheese box and the butter in the basket', ('put in', 'put in')),
        ('put the white mug on the left plate and put the yellow and white mug on the right plate', ('put on', 'put on')),
        ('put the white mug on the plate and put the chocolate pudding to the right of the plate',
         ('put on', 'put to the right of')),
        ('pick up the book and place it in the back compartment of the caddy', ('pick up and place in',))])
BINDING = {
    'pick up the black bowl between the plate and the ramekin and place it on the plate': ('between the plate and the ramekin',),
    'pick up the black bowl from table center and place it on the plate': ('from table center',),
    'pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate':
        ('in the top drawer of the wooden cabinet',),
    'pick up the black bowl next to the cookie box and place it on the plate': ('next to the cookie box',),
    'pick up the black bowl next to the plate and place it on the plate': ('next to the plate',),
    'pick up the black bowl next to the ramekin and place it on the plate': ('next to the ramekin',),
    'pick up the black bowl on the cookie box and place it on the plate': ('on the cookie box',),
    'pick up the black bowl on the ramekin and place it on the plate': ('on the ramekin',),
    'pick up the black bowl on the stove and place it on the plate': ('on the stove',),
    'pick up the black bowl on the wooden cabinet and place it on the plate': ('on the wooden cabinet',),
    'put the white mug on the left plate and put the yellow and white mug on the right plate': ('left', 'right'),
}
ALIGNED = {'put both moka pots on the stove': 'no Turnon: the BDDL goal adds (Turnon flat_stove_1)',
           'open the top drawer and put the bowl inside': 'Open added: the BDDL goal has only In',
           'put the cream cheese in the bowl': 'In, not On: the BDDL goal is On',
           'put the black bowl in the bottom drawer of the cabinet and close it':
               'sentence order In, Close: the BDDL goal lists Close first'}
# JSON names of the entities only the instruction table mentions (ladder_text.NAMES names every goal entity); a task
# entry wins: in LIVING_ROOM_SCENE5 living_room_table_plate_right_region is where the right plate stands, not 'the area
# right of the plate' of LIVING_ROOM_SCENE6 (ladder_text.NAMES), and it is no goal entity there.
TABLE_NAMES = {
    '*': {'main_table_between_plate_ramekin_region': 'the area between the plate and the ramekin',
          'main_table_table_center': 'the table center',
          'main_table_next_to_box_region': 'the area next to the cookie box',
          'main_table_next_to_plate_region': 'the area next to the plate',
          'main_table_next_to_ramekin_region': 'the area next to the ramekin',
          'cookies_1': 'the cookie box', 'glazed_rim_porcelain_ramekin_1': 'the ramekin'},
    'put the white mug on the left plate and put the yellow and white mug on the right plate': {
        'living_room_table_plate_left_region': 'the left side of the table',
        'living_room_table_plate_right_region': 'the right side of the table'},
}


class DecodeError(ValueError):
    pass


def _goals(instruction):
    return [tuple(g) for g in lt.TASKS[instruction][3]]


def fallback_name(entity):
    """The name of an entity no table names: 'the ' + its ID with spaces (BDDL writes the ID itself)."""
    return 'the ' + str(entity).replace('_', ' ')


def _registered(instruction, entity):
    task = TABLE_NAMES.get(instruction, {})
    if entity in task:
        return task[entity]
    if entity in lt.NAMES:
        return lt.name(instruction, entity)
    return TABLE_NAMES['*'].get(entity)


def name(instruction, entity):
    """The plain-text / JSON name: ladder_text.name for the entities ladder_text names (every goal entity: the names L5
    writes), else the table's (task entry first), else fallback_name. Never raises."""
    n = _registered(instruction, entity)
    return n if n is not None else fallback_name(entity)


def _roles(instruction):
    """{entity: {'subject' | 'reference' | 'unary'}} over the task's BDDL goal and its instruction-table predicates."""
    init, goal = INSTRUCTION[instruction]
    out = {}
    for p in _goals(instruction) + list(init) + list(goal):
        if len(p) == 3:
            out.setdefault(p[1], set()).add('subject')
            out.setdefault(p[2], set()).add('reference')
        else:
            out.setdefault(p[1], set()).add('unary')
    return out


def _build():
    if set(INSTRUCTION) != set(lt.TASKS) or set(VERBS) != set(lt.TASKS):
        raise ValueError('the instruction table must cover exactly the 40 ladder_text tasks')
    roles, lookup, registered = {}, {}, {}
    for ins in lt.TASKS:
        goals = _goals(ins)
        init, goal = INSTRUCTION[ins]
        if ins in ALIGNED:
            if tuple(goal) == tuple(goals):
                raise ValueError('aligned goal equals the BDDL goal: ' + ins)
        elif tuple(goal) != tuple(goals):
            raise ValueError('instruction goal differs from the BDDL goal without an alignment note: ' + ins)
        if [VERB_OUTCOME[v] for v in VERBS[ins]] != [p[0] for p in goal]:
            raise ValueError('the actions %s do not match the goal predicates of %r' % (VERBS[ins], ins))
        if len(BINDING.get(ins, ())) != len(init):
            raise ValueError('one :init reference statement per binding phrase: ' + ins)
        for p in list(init) + list(goal):
            if p[0] not in BDDL_GOAL or len(p) != (3 if p[0] in BINARY else 2):
                raise ValueError('bad table predicate %r' % (p,))
        goal_entities = {x for g in goals for x in g[1:]}
        if goal_entities & set(TABLE_NAMES.get(ins, {})):
            raise ValueError('TABLE_NAMES renames a goal entity of ' + ins)
        r = roles[ins] = _roles(ins)
        look = lookup[ins] = {}
        for e, rs in r.items():
            if _registered(ins, e) is None:
                raise ValueError('table entity without a name: %s (%r)' % (e, ins))
            for role in rs:
                key = (name(ins, e), role)
                if look.setdefault(key, e) != e:
                    raise ValueError('%r names two entities in %r' % (key, ins))
        reg = registered[ins] = {}
        for e in set(lt.NAMES) | set(TABLE_NAMES['*']) | set(TABLE_NAMES.get(ins, {})):
            n = _registered(ins, e)
            if any(c.isdigit() for c in n):
                raise ValueError('registered names have no digits (fallback names keep theirs): %r' % n)
            reg.setdefault(n, set()).add(e)
    by_predicates = {}
    for ins, v in INSTRUCTION.items():
        if by_predicates.setdefault(v, ins) != ins:
            raise ValueError('two sentences share the predicates %r' % (v,))
    return roles, lookup, registered, by_predicates


_ROLES, _LOOKUP, _REGISTERED, _BY_PREDICATES = _build()


# ---- facts ----------------------------------------------------------------------------------------------------------
def facts(instruction, annotation):
    """The facts of the L5 text of this annotation (ladder_text.scene_facts / progress in ID space)."""
    if instruction not in lt.TASKS:
        raise ValueError('Unknown LIBERO instruction: ' + instruction)
    goals = _goals(instruction)
    uv = annotation['policy_uv']
    scene = []
    for g in goals:
        if len(g) == 3:
            a, b = g[1:]
            if all(0 <= v <= 1 for v in list(uv[a]) + list(uv[b])):
                f = ('rel', a, b, lt.relation(uv[a], uv[b]))
            else:
                f = ('out', a, b)
        else:
            f = ('state', g[1], lt._unary_value(annotation, g[1]))
        if f not in scene:
            scene.append(f)
    satisfied = annotation['current_predicates']
    if len(satisfied) != len(goals):
        raise ValueError('Goal/predicate count mismatch for: ' + instruction)
    return {'instruction': instruction, 'scene': scene,
            'done': [g for g, ok in zip(goals, satisfied) if ok],
            'remaining': [g for g, ok in zip(goals, satisfied) if not ok],
            'holding': [str(h) for h in annotation['held']]}


# ---- render ---------------------------------------------------------------------------------------------------------
def _dumps(obj):
    return json.dumps(obj, separators=(',', ':'), ensure_ascii=True)


def _jgoal(ins, p):
    return {GOAL_WORDS[p[0]]: [name(ins, x) for x in p[1:]]}


def _jfact(ins, f):
    if f[0] == 'rel':
        return {f[3]: [name(ins, f[1]), name(ins, f[2])]}
    if f[0] == 'out':
        return {OUTSIDE: [name(ins, f[1]), name(ins, f[2])]}
    return {f[2]: [name(ins, f[1])]}


def json_instruction(ins):
    init, goal = INSTRUCTION[ins]
    return {'init': [_jgoal(ins, p) for p in init], 'goal': [_jgoal(ins, p) for p in goal]}


def _batom(pred, ids):
    return '(%s %s)' % (pred, ' '.join(ids))


def _bsection(key, items):
    return '(:%s)' % ' '.join([key] + list(items))


def _bgoal(p):
    return _batom(BDDL_GOAL[p[0]], p[1:])


def _bfact(f):
    if f[0] == 'rel':
        return _batom(BDDL_RELATION[f[3]], f[1:3])
    if f[0] == 'out':
        return _batom(BDDL_RELATION[OUTSIDE], f[1:3])
    return _batom(BDDL_STATE[f[2]], f[1:2])


def bddl_instruction(ins):
    init, goal = INSTRUCTION[ins]
    return '%s (:goal (And %s))' % (_bsection('init', [_bgoal(p) for p in init]), ' '.join(_bgoal(p) for p in goal))


def _pfact(ins, f):
    if f[0] == 'rel':
        return '%s is %s %s' % (name(ins, f[1]), f[3], name(ins, f[2]))
    if f[0] == 'out':
        return '%s or %s is %s' % (name(ins, f[1]), name(ins, f[2]), OUTSIDE)
    return '%s is %s' % (name(ins, f[1]), f[2])


def _pgoal(ins, g):
    if len(g) == 3:
        return '%s %s %s' % (name(ins, g[1]), 'in' if g[0] == 'in' else 'on', name(ins, g[2]))
    return '%s %s' % (GOAL_WORDS[g[0]], name(ins, g[1]))


def render_facts(level, f):
    """The text of one level from facts (L5 / L3: the plain text, = ladder_text.render whenever every name is
    registered; L5J / L5B / L3J / L3B: the formats)."""
    ins = f['instruction']
    if level == 'L3':
        return ins
    if level == 'L3J':
        return _dumps(json_instruction(ins))
    if level == 'L3B':
        return bddl_instruction(ins)
    if level == 'L5':
        return '%s. Scene: %s. Progress: done - %s; remaining - %s. Holding: %s.' % (
            ins, '; '.join(dict.fromkeys(_pfact(ins, x) for x in f['scene'])),
            ', '.join(_pgoal(ins, g) for g in f['done']) or 'none',
            ', '.join(_pgoal(ins, g) for g in f['remaining']) or 'none',
            ', '.join(name(ins, h) for h in f['holding']) or 'nothing')
    if level == 'L5J':
        held = [name(ins, h) for h in f['holding']]
        return _dumps({'instruction': json_instruction(ins), 'scene': [_jfact(ins, x) for x in f['scene']],
                       'progress': {'done': [_jgoal(ins, g) for g in f['done']],
                                    'remaining': [_jgoal(ins, g) for g in f['remaining']]},
                       'holding': None if not held else held[0] if len(held) == 1 else held})
    if level == 'L5B':
        return '(:instruction %s) %s (:progress %s %s) %s' % (
            bddl_instruction(ins), _bsection('scene', [_bfact(x) for x in f['scene']]),
            _bsection('done', [_bgoal(g) for g in f['done']]), _bsection('remaining', [_bgoal(g) for g in f['remaining']]),
            _bsection('holding', f['holding']))
    raise ValueError('Unknown level: ' + str(level))


def render(level, instruction, annotation=None):
    """The text of a format level; L5J / L5B need the annotation L5 would render (the observed one, w8_libero_obs)."""
    if instruction not in lt.TASKS:
        raise ValueError('Unknown LIBERO instruction: ' + instruction)
    if level in TASK_LEVELS:
        return render_facts(level, {'instruction': instruction})
    if level not in STATE_LEVELS:
        raise ValueError('Unknown level: ' + str(level))
    if annotation is None:
        raise ValueError(level + ' requires a current-state annotation')
    if annotation.get('producer') != 'current-oracle-v1':
        raise ValueError('Unexpected annotation producer: ' + str(annotation.get('producer')))
    return render_facts(level, facts(instruction, annotation))


# ---- decode ---------------------------------------------------------------------------------------------------------
def _entity(ins, look, label, role):
    """A name (look given: plain text, JSON) or an ID (look None: BDDL) of the task in that role."""
    e = look.get((label, role)) if look is not None else (label if role in _ROLES[ins].get(label, ()) else None)
    if e is None:
        raise DecodeError('%r is no %s entity of %r' % (label, role, ins))
    return e


def _held(ins, label, by_id=False):
    """A held object: a goal object of the task, else any object (a name another table gives it, its fallback name, or
    its ID in BDDL)."""
    if by_id:
        if not ID_RE.fullmatch(label):
            raise DecodeError('not an ID: %r' % label)
        return label
    e = _LOOKUP[ins].get((label, 'subject'))
    if e is not None:
        return e
    hits = _REGISTERED[ins].get(label, ())
    if len(hits) == 1:
        return next(iter(hits))
    if not hits and FALLBACK_RE.fullmatch(label):
        e = label[len('the '):].replace(' ', '_')
        if _registered(ins, e) is None:
            return e
    raise DecodeError('%r names no single object of %r' % (label, ins))


def _checked(ins, f):
    """The task's structure: one scene fact per goal (goal order; repeats dropped); done and remaining split the goals
    in goal order; held objects are distinct."""
    goals = _goals(ins)
    keys = []
    for g in goals:
        k = (g[1], g[2]) if len(g) == 3 else (g[1],)
        if k not in keys:
            keys.append(k)
    got = [(x[1], x[2]) if x[0] in ('rel', 'out') else (x[1],) for x in f['scene']]
    if got != keys:
        raise DecodeError('scene facts %r do not follow the goals of %r' % (got, ins))
    done, remaining = f['done'], f['remaining']
    if ([g for g in goals if g in done] != done or [g for g in goals if g in remaining] != remaining
            or len(done) + len(remaining) != len(goals) or set(done) & set(remaining)):
        raise DecodeError('done / remaining do not split the goals of %r' % ins)
    if len(set(f['holding'])) != len(f['holding']):
        raise DecodeError('held objects repeat: %r' % (f['holding'],))
    return f


def _occurrences(text, sep):
    i = text.find(sep)
    while i >= 0:
        yield text[:i], text[i + len(sep):]
        i = text.find(sep, i + 1)


def _one(readings, what):
    readings = list(dict.fromkeys(readings))
    if len(readings) != 1:
        raise DecodeError('%s: %d readings' % (what, len(readings)))
    return readings[0]


def _plain_fact(ins, look, s):
    out = []
    tail = ' is ' + OUTSIDE
    if s.endswith(tail):
        for a, b in _occurrences(s[:-len(tail)], ' or '):
            if (a, 'subject') in look and (b, 'reference') in look:
                out.append(('out', look[(a, 'subject')], look[(b, 'reference')]))
    for w in RELATIONS:
        for a, b in _occurrences(s, ' is %s ' % w):
            if (a, 'subject') in look and (b, 'reference') in look:
                out.append(('rel', look[(a, 'subject')], look[(b, 'reference')], w))
    for v in UNARY_VALUES:
        if s.endswith(' is ' + v) and (s[:-len(' is ' + v)], 'unary') in look:
            out.append(('state', look[(s[:-len(' is ' + v)], 'unary')], v))
    return _one(out, 'scene fact %r' % s)


def _plain_goal(ins, look, s):
    out = []
    for pred in ('open', 'close', 'turnon', 'turnoff'):
        head = GOAL_WORDS[pred] + ' '
        if s.startswith(head) and (s[len(head):], 'unary') in look:
            out.append((pred, look[(s[len(head):], 'unary')]))
    for pred in BINARY:
        for a, b in _occurrences(s, ' %s ' % pred):
            if (a, 'subject') in look and (b, 'reference') in look:
                out.append((pred, look[(a, 'subject')], look[(b, 'reference')]))
    g = _one(out, 'goal phrase %r' % s)
    if g not in _goals(ins):
        raise DecodeError('goal %r is not a goal of %r' % (g, ins))
    return g


_L5_TAIL = re.compile(r'(.*)\. Progress: done - (.*); remaining - (.*)\. Holding: (.*)\.')


def _decode_plain(level, text):
    if level == 'L3':
        if text not in lt.TASKS:
            raise DecodeError('not a LIBERO instruction: %r' % text[:80])
        return {'instruction': text}
    ins = _one([s for s in lt.TASKS if text.startswith(s + '. Scene: ')], 'instruction of %r' % text[:80])
    m = _L5_TAIL.fullmatch(text[len(ins) + len('. Scene: '):])
    if m is None:
        raise DecodeError('not the L5 template: %r' % text[:120])
    scene, done, remaining, held = m.groups()
    look = _LOOKUP[ins]
    goals = lambda s: [] if s == 'none' else [_plain_goal(ins, look, x) for x in s.split(', ')]  # noqa: E731
    return _checked(ins, {'instruction': ins, 'scene': [_plain_fact(ins, look, x) for x in scene.split('; ')],
                          'done': goals(done), 'remaining': goals(remaining),
                          'holding': [] if held == 'nothing' else [_held(ins, x) for x in held.split(', ')]})


def _keys(obj, keys):
    if not isinstance(obj, dict) or list(obj) != list(keys):
        raise DecodeError('expected an object with the keys %s, got %r' % (keys, obj if not isinstance(obj, dict)
                                                                           else list(obj)))
    return obj


def _list(obj):
    if not isinstance(obj, list):
        raise DecodeError('expected a list, got %r' % (obj,))
    return obj


def _jatom(x):
    if not isinstance(x, dict) or len(x) != 1:
        raise DecodeError('a predicate is one {"words": [names]} pair, got %r' % (x,))
    (words, args), = x.items()
    if not isinstance(args, list) or not args or not all(isinstance(a, str) for a in args):
        raise DecodeError('bad arguments %r' % (args,))
    return words, args


def _jgoal_decode(ins, look, x):
    words, args = _jatom(x)
    pred = {v: k for k, v in GOAL_WORDS.items()}.get(words)
    if pred is None or len(args) != (2 if pred in BINARY else 1):
        raise DecodeError('not a goal predicate: %r' % (x,))
    if pred in BINARY:
        return (pred, _entity(ins, look, args[0], 'subject'), _entity(ins, look, args[1], 'reference'))
    return (pred, _entity(ins, look, args[0], 'unary'))


def _jfact_decode(ins, look, x):
    words, args = _jatom(x)
    if len(args) == 2 and (words in RELATIONS or words == OUTSIDE):
        a, b = _entity(ins, look, args[0], 'subject'), _entity(ins, look, args[1], 'reference')
        return ('out', a, b) if words == OUTSIDE else ('rel', a, b, words)
    if len(args) == 1 and words in UNARY_VALUES:
        return ('state', _entity(ins, look, args[0], 'unary'), words)
    raise DecodeError('not a scene fact: %r' % (x,))


def _json_instruction_decode(obj):
    _keys(obj, ('init', 'goal'))
    hits = []
    for ins in lt.TASKS:            # read with each task's names; exactly one task must read back its own entry
        try:
            look = _LOOKUP[ins]
            got = (tuple(_jgoal_decode(ins, look, x) for x in _list(obj['init'])),
                   tuple(_jgoal_decode(ins, look, x) for x in _list(obj['goal'])))
        except DecodeError:
            continue
        if got == INSTRUCTION[ins]:
            hits.append(ins)
    return _one(hits, 'JSON instruction %r' % (obj,))


def _decode_json(level, text):
    try:
        obj = json.loads(text)
    except ValueError as e:
        raise DecodeError('not JSON: %s' % e)
    if level == 'L3J':
        return {'instruction': _json_instruction_decode(obj)}
    _keys(obj, ('instruction', 'scene', 'progress', 'holding'))
    ins = _json_instruction_decode(obj['instruction'])
    look = _LOOKUP[ins]
    progress = _keys(obj['progress'], ('done', 'remaining'))
    held = obj['holding']
    if held is None:
        holding = []
    elif isinstance(held, str):
        holding = [_held(ins, held)]
    elif isinstance(held, list) and len(held) >= 2 and all(isinstance(h, str) for h in held):
        holding = [_held(ins, h) for h in held]
    else:
        raise DecodeError('holding is null, a name or a list of two or more names: %r' % (held,))
    return _checked(ins, {'instruction': ins, 'scene': [_jfact_decode(ins, look, x) for x in _list(obj['scene'])],
                          'done': [_jgoal_decode(ins, look, x) for x in _list(progress['done'])],
                          'remaining': [_jgoal_decode(ins, look, x) for x in _list(progress['remaining'])],
                          'holding': holding})


_TOKEN = re.compile(r'\(|\)|[^\s()]+')


def _sexprs(text):
    tokens = _TOKEN.findall(text)
    pos = [0]

    def node():
        if pos[0] >= len(tokens) or tokens[pos[0]] != '(':
            raise DecodeError('expected "(" at token %d' % pos[0])
        pos[0] += 1
        out = []
        while True:
            if pos[0] >= len(tokens):
                raise DecodeError('unbalanced parentheses')
            t = tokens[pos[0]]
            if t == ')':
                pos[0] += 1
                return out
            if t == '(':
                out.append(node())
            else:
                out.append(t)
                pos[0] += 1
    items = []
    while pos[0] < len(tokens):
        items.append(node())
    return items


def _head(x, key):
    """The items of a (:key item...) section: lists (predicates, sections), or IDs for :holding."""
    item = str if key == ':holding' else list
    if not isinstance(x, list) or not x or x[0] != key or not all(isinstance(y, item) for y in x[1:]):
        raise DecodeError('expected a (%s ...) section, got %r' % (key, x))
    return x[1:]


def _batom_decode(x, table):
    if not isinstance(x, list) or len(x) < 2 or not all(isinstance(y, str) for y in x):
        raise DecodeError('not a predicate: %r' % (x,))
    key = {v: k for k, v in table.items()}.get(x[0])
    if key is None:
        raise DecodeError('unknown predicate %r' % x[0])
    return key, tuple(x[1:])


def _bgoal_decode(ins, x):
    pred, args = _batom_decode(x, BDDL_GOAL)
    if len(args) != (2 if pred in BINARY else 1):
        raise DecodeError('wrong arity: %r' % (x,))
    if ins is not None:
        roles = ('subject', 'reference') if pred in BINARY else ('unary',)
        args = tuple(_entity(ins, None, a, r) for a, r in zip(args, roles))
    return (pred,) + args


def _bfact_decode(ins, x):
    if isinstance(x, list) and x and x[0] in BDDL_STATE.values():
        value, args = _batom_decode(x, BDDL_STATE)
        if len(args) != 1:
            raise DecodeError('wrong arity: %r' % (x,))
        return ('state', _entity(ins, None, args[0], 'unary'), value)
    words, args = _batom_decode(x, BDDL_RELATION)
    if len(args) != 2:
        raise DecodeError('wrong arity: %r' % (x,))
    a, b = _entity(ins, None, args[0], 'subject'), _entity(ins, None, args[1], 'reference')
    return ('out', a, b) if words == OUTSIDE else ('rel', a, b, words)


def _bddl_instruction_decode(items):
    if len(items) != 2:
        raise DecodeError('the instruction is (:init ...) (:goal (And ...))')
    init = _head(items[0], ':init')
    goal = _head(items[1], ':goal')
    if len(goal) != 1 or not goal[0] or goal[0][0] != 'And' or len(goal[0]) < 2:
        raise DecodeError('the goal is (:goal (And ...))')
    got = (tuple(_bgoal_decode(None, x) for x in init), tuple(_bgoal_decode(None, x) for x in goal[0][1:]))
    if got not in _BY_PREDICATES:
        raise DecodeError('predicates of no instruction: %r' % (got,))
    return _BY_PREDICATES[got]


def _decode_bddl(level, text):
    items = _sexprs(text)
    if level == 'L3B':
        return {'instruction': _bddl_instruction_decode(items)}
    if len(items) != 4:
        raise DecodeError('L5B has four sections, got %d' % len(items))
    ins = _bddl_instruction_decode(_head(items[0], ':instruction'))
    progress = _head(items[2], ':progress')
    if len(progress) != 2:
        raise DecodeError('(:progress (:done ...) (:remaining ...))')
    return _checked(ins, {'instruction': ins, 'scene': [_bfact_decode(ins, x) for x in _head(items[1], ':scene')],
                          'done': [_bgoal_decode(ins, x) for x in _head(progress[0], ':done')],
                          'remaining': [_bgoal_decode(ins, x) for x in _head(progress[1], ':remaining')],
                          'holding': [_held(ins, h, by_id=True) for h in _head(items[3], ':holding')]})


def decode(level, text):
    """The facts a text states: L5 / L5J / L5B -> {'instruction', 'scene', 'done', 'remaining', 'holding'};
    L3 / L3J / L3B -> {'instruction'}. Raises DecodeError on anything that is not a well-formed text of the level."""
    if level in ('L3', 'L5'):
        return _decode_plain(level, text)
    if level in ('L3J', 'L5J'):
        return _decode_json(level, text)
    if level in ('L3B', 'L5B'):
        return _decode_bddl(level, text)
    raise ValueError('Unknown level: ' + str(level))


# ---- checks ---------------------------------------------------------------------------------------------------------
def check_annotation(instruction, annotation, l5_text=None):
    """One frame's round trip: the facts of the annotation, the L5 text (given, e.g. the release row, else ladder_text's
    render, which must equal render_facts('L5')) and every format text decode to the same facts. Returns
    {level: text}; raises ValueError otherwise."""
    f = facts(instruction, annotation)
    if l5_text is None:
        l5_text = lt.render('L5', instruction, annotation)
        if render_facts('L5', f) != l5_text:
            raise ValueError('render_facts(L5) differs from ladder_text: %r' % l5_text)
    if decode('L5', l5_text) != f:
        raise ValueError('L5 does not decode to the annotation\'s facts: %r' % l5_text)
    out = {}
    for level in LEVELS:
        out[level] = render_facts(level, f)
        want = f if level in STATE_LEVELS else {'instruction': instruction}
        if decode(level, out[level]) != want:
            raise ValueError('%s does not decode to the facts: %r' % (level, out[level]))
    return out


def check_names(instruction, objects, others=()):
    """Naming is total and one-to-one for a task's scene: every object ID (that a gripper can hold) round-trips as the
    held object in all three formats; every fixture / region ID gets a name that is no other entity's. Raises
    ValueError listing the failures; returns {ID: name}."""
    bad, out = [], {}
    for e in list(objects) + list(others):
        n = out[e] = name(instruction, e)
        if _registered(instruction, e) is None and n in _REGISTERED[instruction]:
            bad.append('%s: fallback name %r is a registered name' % (e, n))
    for e in objects:
        for level in ('L5', 'L5J', 'L5B'):
            f = {'instruction': instruction, 'scene': [], 'done': [], 'remaining': [], 'holding': [e]}
            goals = _goals(instruction)
            f['remaining'] = goals
            for g in goals:
                k = ('out', g[1], g[2]) if len(g) == 3 else ('state', g[1], 'off')
                if k not in f['scene']:
                    f['scene'].append(k)
            try:
                if decode(level, render_facts(level, f))['holding'] != [e]:
                    bad.append('%s: %s reads back another object' % (e, level))
            except DecodeError as err:
                bad.append('%s: %s %s' % (e, level, err))
    if bad:
        raise ValueError('; '.join(bad[:10]))
    return out


def table_record():
    """The hand-written table and names, JSON-ready (for manifests)."""
    return {'instruction': {ins: {'init': [list(p) for p in v[0]], 'goal': [list(p) for p in v[1]],
                                  'actions': list(VERBS[ins]), 'binding': list(BINDING.get(ins, ())),
                                  'aligned': ALIGNED.get(ins)} for ins, v in INSTRUCTION.items()},
            'verb_outcome': VERB_OUTCOME, 'table_names': TABLE_NAMES}


def module_sha256():
    with open(__file__, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()
