"""RoboCasa365 next step C[0,1]: official skill vocabulary and wording with causal boundaries.

The official completed-trajectory resolver is never called. Its static language
templates are adapted below; object/fixture slots come from the current scene
and can only be emitted with a recorded visual witness. This is a diagnostic
candidate, not an accepted publication. Source deviations are reported by task.
"""
from __future__ import annotations

import copy

from robocasa_plan_v1 import EpisodePlan
from robocasa_causal_target_v2 import CausalTargetState, TARGET_API_VERSION

VERSION = 'robocasa-causal-subtask-candidate-v2'
TRAINABLE_CONDITIONS = ()


def build_c1_task(env, rs):
    """Own task instance; never change frozen robocasa_steps or its registry."""
    task = rs.build(env)
    b = task.B
    if task.task == 'WashLettuce':
        # C2's outcome is washing. C1 also has the officially named transfer.
        inside = b.inside('lettuce', 'sink')
        b.stage('lettuce_in_sink', 'place the lettuce in the sink',
                lambda s: s[inside], subject='lettuce', release=True,
                pick_text='pick up the lettuce from the counter', moved=False)
        b.stages = [b.stages[-1]] + b.stages[:-1]
        # Both water-first and lettuce-first are valid. Never impose the
        # completed demonstration's ordering on the causal candidate.
        b.stages[1]['requires'] = ()
        # Completion remains the observed wash count, never simulator success.
    if task.task == 'ArrangeBreadBasket':
        # The chosen plan fills the basket before transporting it. This is a
        # task-policy prerequisite, not an order inferred from future actions.
        for st in b.stages:
            if st['key'] == 'basket_on_counter':
                st['requires'] = ('bread_in_basket',)
    if task.task == 'GatherTableware':
        for st in b.stages:
            if st['key'] == 'gather_tableware':
                st['subject'] = ('glass3',)
    if task.task == 'ScrubCuttingBoard':
        # Official C1 labels the scrub, not the later optional release.
        b.stages = [s for s in b.stages if s['key'] != 'release_sponge']
    return rs.TaskDef(task.task, b)


def build_specs(ctx):
    """Explicit goal -> official skill mapping, with phase-specific witnesses.

    Generic source/destination descriptions are retained where an official
    phrase depends on the eventual demonstration order. Those differences are
    intentional and are not silently scored as exact official matches.
    """
    b, task = ctx.task.B, ctx.task.task
    obj = lambda x: 'obj:' + x
    fx = lambda x: ctx.aliases.get('fx:' + b.canon(x), 'fx:' + b.canon(x))
    lang = b.lang
    out = {}

    def atom(key, skill, text, target, component=None, phase='execute', sources=()):
        out[key] = dict(skill=skill, pick_skill=skill, phase=phase, pick=None,
                        action=dict(entity=target, component=component, text=text,
                                    sources=sorted(set((target,) + tuple(sources)))))

    def move(key, subject, dest, skill, pick_text, place_text, *,
             phase='place', pick_skill=None, component=None, sources=(),
             pick_sources=(), nav_pick=None, nav_place=None):
        out[key] = dict(skill=skill, pick_skill=pick_skill or skill, phase=phase,
                        pick=dict(entity=obj(subject), component=None, text=pick_text,
                                  sources=sorted(set((obj(subject),) + tuple(pick_sources))),
                                  navigation=nav_pick),
                        action=dict(entity=dest, component=component, text=place_text,
                                    sources=sorted(set((obj(subject), dest) + tuple(sources))),
                                    navigation=nav_place))

    if task == 'ArrangeBreadBasket':
        if any(p['key'] == 'open_cabinet' for p in ctx.plan):
            atom('open_cabinet', 'OpenCabinet', 'open the cabinet door above', fx('cab'), 'door')
        move('bread_in_basket', 'bread', obj('basket'), 'PickPlaceCabinetToCounter',
             'pick up the %s from the cabinet' % lang('bread'), 'place the bread in the basket',
             pick_sources=(fx('cab'),))
        move('basket_on_counter', 'basket', fx('dining_table'), 'PickPlaceCounterToCounter',
             'pick up the basket', 'place the basket on the dining counter',
             nav_place='navigate to the dining counter')
    elif task == 'ArrangeTea':
        for key, o, skill, source in [('kettle_on_tray', 'obj2', 'PickPlaceCounterToCounter', 'counter'),
                                      ('mug_on_tray', 'obj', 'PickPlaceCabinetToCounter', 'cabinet')]:
            move(key, o, obj('container'), skill, 'pick up the %s from the %s' % (lang(o), source),
                 'place the %s on the tray' % lang(o))
        atom('close_cabinet', 'CloseCabinet', 'close the cabinet doors', fx('cab'), 'door')
    elif task == 'BreadSelection':
        for o, key, source in [('croissant','croissant_on_board','counter'), ('jam','jam_on_board','cabinet')]:
            move(key, o, obj('cutting_board'), 'PickPlace%sToCounter' % source.title(),
                 'pick up the %s from the %s' % (lang(o),source), 'place the %s on the cutting board' % lang(o),
                 nav_place='navigate to the cutting board')
    elif task == 'CategorizeCondiments':
        for key,o,other in [('shaker_in_cabinet','obj2','cab_obj2'), ('bottle_in_cabinet','obj1','cab_obj1')]:
            move(key,o,obj(other),'PickPlaceCounterToCabinet', 'pick up the %s from the counter' % lang(o),
                 'place the %s next to the %s in the cabinet' % (lang(o),lang(other)), sources=(fx('cab'),))
    elif task == 'CuttingToolSelection':
        tool = b.meta['correct_tool']
        move('tool_on_board',tool,obj('food_container'),'PickPlaceDrawerToCounter',
             'pick up the %s from the open drawer' % tool,'place the %s on the cutting board' % tool,
             pick_sources=(obj('food'),), sources=(obj('food'),))
    elif task == 'DeliverStraw':
        atom('open_drawer','OpenDrawer','open the drawer in front of the robot',fx('drawer'),'drawer')
        move('straw_in_glass','straw',obj('glass_cup'),'PickPlaceDrawerToCounter',
             'pick up the straw from the drawer','place the straw in the glass cup',
             pick_sources=(fx('drawer'),),nav_place='navigate to the cup on the dining counter')
    elif task == 'GarnishPancake':
        atom('open_fridge','OpenFridge','open the fridge',fx('fridge'),'fridge_door')
        move('strawberry_on_pancake','strawberry',obj('pancake'),'PickPlaceFridgeToCounter',
             'pick up the %s from the fridge' % lang('strawberry'), 'place the %s on the pancake' % lang('strawberry'),
             pick_sources=(fx('fridge'),),nav_place='navigate to the pancake on the dining counter')
    elif task == 'GatherTableware':
        # glass3 is the task-defined lone mug, not a future-displacement argmax.
        # Its identity cannot be emitted before its own visual witness. The
        # exact destination remains ambiguous to C4 until resolved separately.
        noun=lang('glass3')
        move('gather_tableware','glass3',obj('glass1'),'PickPlaceCabinetToCabinet',
             'pick up the %s from the cabinet' % noun,
             'place the %s in the cabinet with the other %ss' % (noun,noun),
             sources=(obj('glass2'),),
             nav_pick='navigate to the other open cabinet holding the lone mug',
             nav_place='navigate back to the other cabinet where the other %ss are' % noun)
        atom('sort_tableware','MoveBowlAside','move the bowl to the opposite side of the mugs',
             obj('bowl'),sources=(obj('glass1'),obj('glass2'),obj('glass3')))
    elif task == 'GetToastedBread':
        atom('start_toaster','TurnOnToaster','push down the lever of the toaster',fx('toaster'),'lever',phase='press')
        atom('wait_for_toaster','TurnOnToaster','wait for the toaster to finish and the lever to pop up',
             fx('toaster'),'lever',phase='wait')
        move('bread_on_plate','obj',obj('plate'),'PickPlaceToasterToCounter',
             'pick up the bread from the toaster','place the bread on the plate',
             pick_sources=(fx('toaster'),),nav_place='navigate to the plate on the dining counter')
    elif task == 'HeatKebabSandwich':
        for o in ('kebab','baguette'):
            move(o+'_in_oven',o,fx('toaster_oven'),'PickPlaceCounterToToasterOven',
                 'pick up the %s from the plate' % lang(o),'place the %s in the toaster oven' % lang(o),
                 nav_place='navigate to the toaster oven')
        atom('close_oven','CloseToasterOvenDoor','close the toaster oven door',fx('toaster_oven'),'door')
        atom('set_timer','TurnOnToasterOven','set the toaster oven timer',fx('toaster_oven'),'timer')
    elif task == 'KettleBoiling':
        for p in ctx.plan:
            if p['subject']:
                o=p['subject'][0]
                move(p['key'],o,fx('stove'),'PickPlaceCounterToStove',
                     'pick up the %s from the counter' % lang(o),'place the %s on the stove burner' % lang(o))
            else:
                atom(p['key'],'TurnOnStove','turn on the burner where the kettle is placed',fx('stove'),'burner',
                     sources=(obj('obj'),))
    elif task == 'LoadDishwasher':
        for p in ctx.plan:
            if p['subject']:
                o=p['subject'][0]
                move(p['key'],o,fx('dishwasher'),'PickPlaceCounterToDishwasher',
                     'pick up the %s from the counter' % lang(o),'place the %s in the dishwasher' % lang(o))
            else: atom(p['key'],'CloseDishwasher','close the dishwasher',fx('dishwasher'),'door')
    elif task == 'MakeIceLemonade':
        atom('open_fridge','OpenFridge','open the fridge door',fx('fridge'),'fridge_door')
        for p in ctx.plan:
            if not p['subject']: continue
            o=p['subject'][0]; lemon='lemon' in p['key']; dest=next(e for e in p['predicate_entities'] if e.startswith('obj:') and e[4:] not in p['subject'])
            move(p['key'],o,dest,'PickPlaceFridgeToCounter' if lemon else 'PickPlaceCounterToCounter',
                 'pick up the lemon wedge from the fridge' if lemon else 'pick up an ice cube from the bowl',
                 'place the lemon wedge in the glass of lemonade' if lemon else 'place the ice cube in the glass of lemonade',
                 nav_place='navigate to the counter with the lemonade glass')
    elif task in ('PackIdenticalLunches','PortionHotDogs','RecycleBottlesByType'):
        for p in ctx.plan:
            o=p['subject'][0]
            if task=='PackIdenticalLunches':
                source='fridge'; dest=obj('tupperware1'); noun=lang(o); place='place the %s in a tupperware' % noun
            elif task=='PortionHotDogs':
                source='bowl'; dest=obj('plate1'); noun='bun' if o.startswith('hotdog') else 'sausage'; place='place the %s on either plate' % noun
            else:
                source='middle'; noun='plastic bottle' if 'plastic' in p['text'] else 'glass bottle'
                destinations=[e for e in p['predicate_entities'] if e.startswith('obj:') and e!=obj(o)]
                dest=destinations[0]; place='place the %s next to the other %ss' % (noun,noun)
            move(p['key'],o,dest,'PickPlaceFridgeToCounter' if task=='PackIdenticalLunches' else 'PickPlaceCounterToCounter',
                 'pick up a %s from the %s' % (noun,source),place,
                 sources=tuple(e for e in p['text_entities'] if e!=obj(o)))
            if task=='PackIdenticalLunches':
                out[p['key']]['pick']['navigation']='navigate to the fridge'
                out[p['key']]['action']['navigation']='navigate to a tupperware on the counter'
            elif task=='PortionHotDogs':
                out[p['key']]['action']['navigation']='navigate to either plate on the dining counter'
    elif task == 'PanTransfer':
        move('dump_vegetables','vegetable_container',obj('plate'),'Tilt',
             'pick up the pan from the stove','tilt the pan to dump the %s onto the plate' % lang('vegetable'),
             phase='tilt',pick_skill='Pick',sources=(obj('vegetable'),),pick_sources=(fx('stove'),))
        move('return_pan','vegetable_container',fx('stove'),'Place',
             'pick up the pan from the stove','return the pan to the stove',pick_skill='Pick')
    elif task == 'PreSoakPan':
        for key,o in [('pan_in_sink','obj1'),('sponge_in_sink','obj2')]:
            move(key,o,fx('sink'),'PickPlaceCounterToSink','pick up the %s from the counter' % lang(o),
                 'place the %s in the sink' % lang(o))
        atom('turn_on_water','TurnOnSinkFaucet','turn on the sink faucet',fx('sink'),'handle')
    elif task == 'PrepareCoffee':
        move('mug_under_dispenser','obj',fx('coffee_machine'),'CoffeeSetupMug',
             'pick up the %s from the cabinet' % lang('obj'),
             'place the %s under the coffee machine dispenser' % lang('obj'),component='dispenser')
        atom('start_coffee','StartCoffeeMachine','press the start button on the coffee machine',fx('coffee_machine'),'start_button')
    elif task == 'RinseSinkBasin':
        atom('turn_on_sink','TurnOnSinkFaucet','turn on the sink',fx('sink'),'handle')
        atom('rinse_basin','TurnSinkSpout','move the spout to wash all locations of the sink basin',fx('sink'),'spout')
    elif task == 'ScrubCuttingBoard':
        move('scrub_board','sponge',obj('cutting_board'),'ScrubCuttingBoard',
             'pick up the sponge from the counter','scrub the cutting board',phase='execute',pick_skill='PickUpSponge',
             nav_place='navigate to the cutting board')
    elif task == 'SearingMeat':
        burner=b.meta['knob'].replace('_',' ')
        move('pan_on_burner','pan',fx('stove'),'PickPlaceCabinetToStove','pick up the pan from the cabinet',
             'place the pan on the %s burner' % burner,component='burner:'+b.meta['knob'],nav_place='navigate to the stove')
        move('meat_in_pan','meat',obj('pan'),'PickPlaceCounterToStove','pick up the %s from the counter' % lang('meat'),
             'place the %s on the pan' % lang('meat'))
        atom('turn_on_burner','TurnOnStove','turn on the %s burner' % burner,fx('stove'),'burner:'+b.meta['knob'])
    elif task == 'SeparateFreezerRack':
        for key,o,noun,rack in [('meat_container','meat_tupperware','meat container','second highest rack'),
                                ('vegetable_container','veg_tupperware','vegetable container','highest rack')]:
            move(key,o,fx('fridge'),'PickPlaceCounterToFreezer','pick up the %s from the counter' % noun,
                 'place the %s on the %s of the freezer' % (noun,rack),component='freezer:'+rack,
                 nav_place='navigate to the freezer',sources=tuple(ctx.plan[[p['key'] for p in ctx.plan].index(key)]['text_entities']))
    elif task == 'SetUpCuttingStation':
        move('knife_on_board','knife',obj('receptacle'),'PickPlaceDrawerToCounter','pick up the knife from the drawer',
             'place the knife on the cutting board',nav_place='navigate to the cutting board')
        move('meat_on_board','meat',obj('receptacle'),'PickPlaceCounterToCounter','pick up the %s from the plate' % lang('meat'),
             'place the %s on the cutting board' % lang('meat'),nav_place='navigate to the cutting board')
    elif task == 'StackBowlsCabinet':
        for size in ('smaller','larger'):
            o=b.meta['instruction_'+size+'_bowl']
            move(size+'_bowl_in_cabinet',o,fx('cabinet'),'PickPlaceCounterToCabinet',
                 'pick up the %s bowl from the counter' % size,'place the %s bowl in the cabinet' % size,
                 pick_sources=(obj('bowl1'),obj('bowl2')),sources=(obj('bowl1'),obj('bowl2')),
                 nav_place='navigate to the cabinet')
        smaller=b.meta['instruction_smaller_bowl']; larger=b.meta['instruction_larger_bowl']
        move('stack_bowls',smaller,obj(larger),'PickPlaceCounterToCabinet','pick up the smaller bowl',
             'stack the smaller bowl on top of the larger bowl in the cabinet',sources=(fx('cabinet'),),
             pick_sources=(obj(larger),))
    elif task in ('SteamInMicrowave','WaffleReheat'):
        if task=='SteamInMicrowave':
            move('vegetable_in_bowl','vegetable',obj('bowl'),'PickPlaceSinkToCounter',
                 'pick up the %s from the sink' % lang('vegetable'),'place the %s in the bowl' % lang('vegetable'))
            o='bowl'; pick='pick up the bowl'; place='place the bowl in the microwave'
        else:
            atom('open_microwave','OpenMicrowave','open the microwave',fx('microwave'),'door')
            o='waffle_container'; pick='pick up the %s with the waffle from the counter' % lang(o)
            place='place the %s with the waffle in the microwave' % lang(o)
        move('bowl_in_microwave',o,fx('microwave'),'PickPlaceCounterToMicrowave',pick,place,
             nav_place='navigate to the microwave',pick_sources=(obj('waffle'),) if task=='WaffleReheat' else ())
        atom('close_microwave','CloseMicrowave','close the microwave door',fx('microwave'),'door')
        atom('start_microwave','TurnOnMicrowave','turn on the microwave',fx('microwave'),'start_button')
    elif task == 'StirVegetables':
        for o in ('veg1','veg2'):
            move(o+'_in_pot',o,obj('pot'),'PickPlaceCounterToStove','pick up the %s from the counter' % lang(o),
                 'place the %s in the pot' % lang(o),nav_place='navigate to the stove')
        move('stir_vegetables','spatula',obj('pot'),'StirVegetables','pick up the spatula from the counter',
             'stir the vegetables in the pot',phase='execute',pick_skill='PickUpSpatula',
             sources=(obj('veg1'),obj('veg2')),nav_place='navigate to the stove')
    elif task == 'StoreLeftoversInBowl':
        for key,o in [('chicken_in_bowl','chicken_drumstick'),('vegetable_in_bowl','vegetable')]:
            move(key,o,obj('bowl'),'PickPlaceCounterToCounter','pick up the %s from the plate' % lang(o),
                 'place the %s in the bowl' % lang(o))
        move('bowl_in_fridge','bowl',fx('fridge'),'PickPlaceCounterToFridge','pick up the bowl','place the bowl in the fridge',
             nav_place='navigate to the fridge')
    elif task == 'WashFruitColander':
        for p in ctx.plan:
            if p['subject']:
                o=p['subject'][0]; dest=fx('sink') if o=='colander' else obj('colander'); target='sink' if o=='colander' else 'colander'
                move(p['key'],o,dest,'PickPlaceCounterToSink','pick up the %s from the counter' % lang(o),
                     'place the %s in the %s' % (lang(o),target))
        atom('turn_on_faucet','TurnOnSinkFaucet','turn on the sink faucet',fx('sink'),'handle')
        atom('rinse_colander','TurnSinkSpout','turn the sink spout over the colander',fx('sink'),'spout',sources=(obj('colander'),))
    elif task == 'WashLettuce':
        move('lettuce_in_sink','lettuce',fx('sink'),'PickPlaceCounterToSink','pick up the lettuce from the counter',
             'place the lettuce in the sink')
        # The optional colander may be grasped instead of the lettuce itself.
        # Its existence alone does not change a label: the pure state machine
        # requires a currently visible grasp of this surrogate.
        if b.has_obj('lettuce_container'):
            out['lettuce_in_sink']['carry_surrogates']=['lettuce_container']
        atom('turn_on_sink','TurnOnSinkFaucet','turn on the water in the sink',fx('sink'),'handle')
        atom('wash_lettuce','TurnOnSinkFaucet','turn on the water in the sink and run it over the lettuce',fx('sink'),'spout',
             sources=(obj('lettuce'),))
    elif task == 'WeighIngredients':
        move('food_on_scale','obj',obj('digital_scale'),'PickPlaceCabinetToCounter','pick up the %s from the cabinet' % lang('obj'),
             'place the %s on the digital scale' % lang('obj'))
        atom('close_cabinet','CloseCabinet','close the cabinet',fx('cab'),'door')
    else:
        raise ValueError('no explicit C1 skill specification: '+task)
    keys=[p['key'] for p in ctx.plan]
    if set(out)!=set(keys):
        raise ValueError('C1 stage map mismatch: '+str((task,set(keys)-set(out),set(out)-set(keys))))
    result=[out[k] for k in keys]
    # A choice between physically legal destinations is not a unique metric
    # target. C1 can state the generic goal; C4 must omit a displacement until a
    # later version resolves that choice from observed evidence.
    if task in ('PackIdenticalLunches','PortionHotDogs','RecycleBottlesByType','GatherTableware'):
        for sp in result:sp['action']['ambiguous_target']=True
    for sp in result:
        for entry in (sp['pick'],sp['action']):
            if entry is not None and not set(entry['sources'])<=set(ctx.entities):
                raise ValueError('C1 target/source outside scene: '+str((task,entry)))
    return result


class EpisodeSubtask(EpisodePlan):
    def __init__(self, env, instruction):
        super().__init__(env,instruction,task_builder=build_c1_task)
        meta=self.metadata()
        meta['subtask_version']=VERSION
        meta['subtasks']=build_specs(self)
        self.causal=CausalTargetState(meta)
        self._target_bodies={}
        for e in self.entities:
            if e.startswith('obj:'):
                self._target_bodies[e]=int(env.obj_body_id[e[4:]])
            else:
                fixture=self.scene.spec.fixtures[e[3:]]
                self._target_bodies[e]=int(env.sim.model.body_name2id(fixture.root_body))
        self._eef=env.robots[0].eef_site_id['right']
        try: self._base=int(env.sim.model.body_name2id('mobilebase0_base'))
        except Exception: self._base=None

    def observe(self, env, pixels=None):
        # Retain the same pixel counts for an audit/consumer without rendering
        # them a second time. The standalone online path still renders 3 maps.
        import numpy as np
        import w8rc_state as ws
        if pixels is None:
            pixels=ws.entity_pixels(env,self.emap)
            self.render_calls+=3
        self.px=np.asarray(pixels).copy()
        record=super().observe(env,pixels)
        record['positions']={e:[float(x) for x in env.sim.data.body_xpos[self._target_bodies[e]]]
                             for e in record['visible']}
        record['eef']=[float(x) for x in env.sim.data.site_xpos[self._eef]]
        record['base_xy']=([float(x) for x in env.sim.data.body_xpos[self._base][:2]]
                           if self._base is not None else None)
        self.causal.advance(record)
        return record

    def current_target(self):
        """API for C4: read after observe(); unknown means no displacement label."""
        return self.causal.current_target()

    def fields(self):
        return {'subtask':self.current_target()['text']}

    def subtask_metadata(self):
        return copy.deepcopy(self.causal.plan.meta)
