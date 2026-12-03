"""Evaluation-only LIBERO test texts of the P1 probes (Context-for-VLA, 2026-10-11; project notes,
closure plan a project note 2.3 / 2.6).

Built on ladder-text-v3 (scripts/ladder_text.py), which is not modified: every existing level and L5X renders exactly
as before. The conditions here exist only at test time (no model was trained on them).

P1-4  single-field wrong state (2.3). The L5 text of the current state with exactly ONE field made false, each the way
      L5X makes that field false (ladder_text.render_false_state); the other fields and the layout are L5's:
        L5XS  Scene    : goal relations mirrored (left<->right, above<->below; 'near' stays), articulation flipped
                         (open<->closed, partly open->closed, on<->off)
        L5XP  Progress : done and remaining goal sets swapped (every goal predicate inverted)
        L5XH  Holding  : 'nothing' when an object is held, else the first object a goal moves
      L5XS + L5XP + L5XH change disjoint fields and together give L5X; render() verifies both properties on every call
      (raises on any violation). A variant equals L5 on chunks where its field cannot change (e.g. Holding of a task
      with no movable goal object while nothing is held, a 'near' relation); the runner traces record every prompt.
P1-5  equal-length padding for L5N-trained models (2.6). Constant per task; token count equal to the task's L5N text
      under the evaluated model's own prompt tokenization (scripts/p1/make_p1_padding_tables.py, checked against the
      counts the servers recorded for L5N and L3 prompts: 40/40 tasks each, both families):
        <F>PAD  instruction + '.' + n x ' .'                          (no template; one filler token repeated)
        <F>RND  instruction + '. ' + neutral random words + '.'        (no template; ladder-text-v3 PR word pool)
        <F>UNK  '<instruction>. Scene: unknown x m. Progress: unknown. Holding: unknown.'  (L5N template, none->unknown)
      F = H: Hy-Embodied-0.5-VLA tokenizer (text + assistant tag); F = O: OpenVLA-OFT Llama-2 prompt
      ("In: What action should the robot take to <text>?\\nOut:" + '▁').
"""
import ladder_text

VERSION = 'ladder-text-p1-20261011'
FIELD_CONDITIONS = ('L5XS', 'L5XP', 'L5XH')
PADDING_FAMILIES = {'H': 'hy-vla', 'O': 'openvla-oft'}
PADDING_KINDS = ('PAD', 'RND', 'UNK')
PADDING_CONDITIONS = tuple(f + k for f in PADDING_FAMILIES for k in PADDING_KINDS)
CONDITIONS = FIELD_CONDITIONS + PADDING_CONDITIONS
NEEDS_ANNOTATION = FIELD_CONDITIONS
MARKERS = ('. Scene: ', '. Progress: ', '. Holding: ')


def progress_text(instruction, annotation, false_progress=False, false_holding=False):
    """ladder_text.progress with the two inversions of its false_state separated (progress, holding)."""
    goals = ladder_text.TASKS[instruction][3]
    satisfied = annotation['current_predicates']
    if len(satisfied) != len(goals):
        raise ValueError('Goal/predicate count mismatch for: ' + instruction)
    if false_progress:
        satisfied = [not ok for ok in satisfied]
    done = [ladder_text.goal_phrase(instruction, g) for g, ok in zip(goals, satisfied) if ok]
    remaining = [ladder_text.goal_phrase(instruction, g) for g, ok in zip(goals, satisfied) if not ok]
    held_entities = annotation['held']
    if false_holding:
        movable = [g[1] for g in goals if len(g) == 3]
        held_entities = [] if held_entities else movable[:1]
    held = [ladder_text.name(instruction, h) for h in held_entities]
    return 'Progress: done - %s; remaining - %s. Holding: %s.' % (
        ', '.join(done) or 'none', ', '.join(remaining) or 'none', ', '.join(held) or 'nothing')


def fields(text):
    """(instruction, scene, progress, holding) of an L5-layout text."""
    i = text.index(MARKERS[0])
    j = text.index(MARKERS[1], i)
    k = text.index(MARKERS[2], j)
    if text.count(MARKERS[0]) != 1 or text.count(MARKERS[1]) != 1 or text.count(MARKERS[2]) != 1:
        raise ValueError('Ambiguous L5 layout: %r' % text)
    return text[:i], text[i + len(MARKERS[0]):j], text[j + len(MARKERS[1]):k], text[k + len(MARKERS[2]):]


def render_field(condition, instruction, annotation):
    if annotation is None or annotation.get('producer') != 'current-oracle-v1':
        raise ValueError(condition + ' requires a current-oracle-v1 annotation')
    scene_false = condition == 'L5XS'
    text = (instruction + '. Scene: ' + '; '.join(ladder_text.scene_facts(instruction, annotation, false_state=scene_false))
            + '. ' + progress_text(instruction, annotation, false_progress=condition == 'L5XP',
                                   false_holding=condition == 'L5XH'))
    # every call: the variant equals L5 outside its field and L5X inside it, and the separated inversions recompose
    true, false = ladder_text.render('L5', instruction, annotation), ladder_text.render_false_state(instruction, annotation)
    if progress_text(instruction, annotation) != ladder_text.progress(instruction, annotation) or \
            progress_text(instruction, annotation, True, True) != ladder_text.progress(instruction, annotation, True):
        raise ValueError('progress_text no longer mirrors ladder_text.progress')
    got, t, f = fields(text), fields(true), fields(false)
    which = {'L5XS': 1, 'L5XP': 2, 'L5XH': 3}[condition]
    want = tuple(f[n] if n == which else t[n] for n in range(4))
    if got != want:
        raise ValueError('%s differs from L5/L5X outside or inside its field: %r' % (condition, text))
    return text


def render_padding(condition, instruction):
    family, kind = condition[0], condition[1:]
    row = PADDING[family][instruction]
    if kind == 'PAD':
        return instruction + '.' + ' .' * row['pad']
    if kind == 'RND':
        return instruction + '. ' + row['rnd'] + '.'
    return '%s. Scene: %s. Progress: unknown. Holding: unknown.' % (instruction, ' '.join(['unknown'] * row['unk']))


def render(condition, instruction, annotation=None):
    if instruction not in ladder_text.TASKS:
        raise ValueError('Unknown LIBERO instruction: ' + instruction)
    if condition in FIELD_CONDITIONS:
        return render_field(condition, instruction, annotation)
    if condition in PADDING_CONDITIONS:
        return render_padding(condition, instruction)
    raise ValueError('Unknown P1 condition: ' + str(condition))


def describe():
    return {'version': VERSION, 'base': ladder_text.VERSION, 'field_conditions': list(FIELD_CONDITIONS),
            'padding_conditions': {c: PADDING_FAMILIES[c[0]] for c in PADDING_CONDITIONS},
            'notes': {'L5XS': 'L5 with the Scene field as in L5X', 'L5XP': 'L5 with the Progress field as in L5X',
                      'L5XH': 'L5 with the Holding field as in L5X',
                      'PAD': "instruction + '.' + n x ' .' (L5N token count, model's own tokenizer)",
                      'RND': "instruction + '. ' + neutral words + '.' (L5N token count)",
                      'UNK': 'L5N template with none -> unknown (L5N token count)'}}


# Per-task padding tables (scripts/p1/make_p1_padding_tables.py; runs/p1-probes/padding-tables-{hy,oft}.json):
# pad = number of ' .' tokens, rnd = neutral words, unk = 'unknown' words in Scene. Exactly the L5N token count of the
# task for every task in both families.
PADDING_H = {
    "open the middle drawer of the cabinet": {"pad": 26, "rnd": "story tulip tundra gondola breeze saddle zenith piano bamboo season cactus comet glacier island raven dolphin rocket maple galaxy anchor canyon", "unk": 15},
    "open the top drawer and put the bowl inside": {"pad": 34, "rnd": "harbor opal orchid bamboo ember thunder jasmine maple piano pebble galaxy horizon season sonnet lagoon tundra zebra sequoia poem lantern forest violin island", "unk": 23},
    "pick up the alphabet soup and place it in the basket": {"pad": 32, "rnd": "gondola sonnet poem zenith dolphin lantern canyon wisteria lagoon velvet planet rocket tiger saddle kayak tundra meadow galaxy story cactus comet", "unk": 21},
    "pick up the bbq sauce and place it in the basket": {"pad": 32, "rnd": "dolphin vortex galaxy falcon cactus zebra saddle canyon pebble tundra willow journey piano horizon violin tulip sonnet raven anchor zenith kayak breeze thunder", "unk": 21},
    "pick up the black bowl between the plate and the ramekin and place it on the plate": {"pad": 32, "rnd": "willow poem opal orchid island horizon dolphin raven ember quartz velvet zenith glacier zebra season falcon thunder saddle anchor bamboo forest violin canyon", "unk": 21},
    "pick up the black bowl from table center and place it on the plate": {"pad": 32, "rnd": "journey zebra piano zenith saddle willow melody ember galaxy sonnet bamboo orchid tundra kayak lantern rocket horizon anchor forest lagoon jasmine cactus", "unk": 21},
    "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate": {"pad": 32, "rnd": "galaxy falcon violin breeze gondola harbor horizon velvet anchor lagoon wisteria kayak saddle quiet sequoia raven zebra tiger comet canyon quartz", "unk": 21},
    "pick up the black bowl next to the cookie box and place it on the plate": {"pad": 32, "rnd": "sequoia vortex island pebble breeze orchid quiet sonnet saddle dolphin harbor thunder season velvet quartz piano falcon violin willow tundra ember melody", "unk": 21},
    "pick up the black bowl next to the plate and place it on the plate": {"pad": 32, "rnd": "meadow anchor galaxy wisteria kayak quartz falcon dolphin opal zenith zebra quiet vortex breeze tiger lantern violin ember pebble piano saddle", "unk": 21},
    "pick up the black bowl next to the ramekin and place it on the plate": {"pad": 32, "rnd": "quiet cactus planet tulip thunder raven velvet orchid ember galaxy jasmine violin journey breeze kayak glacier lagoon sequoia zenith zebra", "unk": 21},
    "pick up the black bowl on the cookie box and place it on the plate": {"pad": 32, "rnd": "canyon tundra gondola maple wisteria piano season story lagoon sonnet cactus galaxy velvet willow violin lantern island thunder pebble tulip tiger", "unk": 21},
    "pick up the black bowl on the ramekin and place it on the plate": {"pad": 32, "rnd": "lagoon meadow journey quiet lantern harbor galaxy velvet forest story piano willow sonnet orchid maple pebble rocket bamboo season zenith island zebra", "unk": 21},
    "pick up the black bowl on the stove and place it on the plate": {"pad": 32, "rnd": "horizon vortex saddle planet falcon ember lagoon violin meadow sequoia story quiet bamboo melody velvet thunder jasmine lantern galaxy piano tulip", "unk": 21},
    "pick up the black bowl on the wooden cabinet and place it on the plate": {"pad": 32, "rnd": "gondola vortex comet tiger maple jasmine forest glacier opal lantern poem melody piano sequoia velvet rocket breeze lagoon quiet saddle wisteria", "unk": 21},
    "pick up the book and place it in the back compartment of the caddy": {"pad": 37, "rnd": "lagoon thunder tiger melody galaxy opal zebra sequoia story glacier falcon horizon lantern vortex canyon season quiet raven cactus wisteria comet tulip kayak piano maple", "unk": 26},
    "pick up the butter and place it in the basket": {"pad": 29, "rnd": "wisteria opal velvet planet jasmine ember vortex dolphin zenith tiger glacier anchor season harbor bamboo raven breeze saddle violin canyon", "unk": 18},
    "pick up the chocolate pudding and place it in the basket": {"pad": 32, "rnd": "meadow breeze wisteria willow poem zebra island thunder story tulip lantern dolphin melody falcon anchor journey planet bamboo canyon comet ember zenith", "unk": 21},
    "pick up the cream cheese and place it in the basket": {"pad": 32, "rnd": "maple island zenith falcon pebble raven piano cactus harbor thunder planet violin tulip jasmine comet sequoia gondola dolphin lantern poem forest", "unk": 21},
    "pick up the ketchup and place it in the basket": {"pad": 29, "rnd": "anchor thunder sonnet violin vortex tulip lagoon orchid glacier story zenith piano dolphin willow raven season breeze lantern jasmine", "unk": 18},
    "pick up the milk and place it in the basket": {"pad": 29, "rnd": "meadow falcon orchid ember dolphin story piano lantern zenith cactus vortex forest harbor jasmine kayak quiet sonnet poem thunder", "unk": 18},
    "pick up the orange juice and place it in the basket": {"pad": 32, "rnd": "zebra sequoia lantern falcon planet horizon zenith tundra willow breeze poem glacier thunder orchid vortex comet raven sonnet island season journey rocket", "unk": 21},
    "pick up the salad dressing and place it in the basket": {"pad": 32, "rnd": "kayak falcon wisteria opal horizon season melody breeze canyon journey pebble meadow gondola violin zebra quartz jasmine bamboo tulip zenith", "unk": 21},
    "pick up the tomato sauce and place it in the basket": {"pad": 32, "rnd": "pebble opal raven willow journey gondola meadow sonnet zebra falcon anchor piano galaxy forest canyon sequoia lagoon velvet poem", "unk": 21},
    "push the plate to the front of the stove": {"pad": 35, "rnd": "bamboo wisteria pebble forest falcon thunder ember galaxy glacier piano cactus orchid saddle island opal melody quartz kayak journey lantern rocket gondola raven", "unk": 24},
    "put both moka pots on the stove": {"pad": 67, "rnd": "gondola poem bamboo canyon story horizon season tundra piano lantern dolphin comet rocket breeze kayak island planet galaxy glacier raven quiet orchid sequoia anchor falcon melody journey thunder velvet tulip saddle pebble meadow tiger violin harbor cactus zenith maple quartz opal willow lagoon sonnet wisteria jasmine", "unk": 56},
    "put both the alphabet soup and the cream cheese box in the basket": {"pad": 53, "rnd": "dolphin lantern violin island vortex willow tiger season galaxy bamboo story kayak cactus tundra journey tulip sequoia horizon canyon forest glacier melody poem orchid breeze gondola anchor planet falcon opal lagoon piano quiet jasmine rocket maple velvet raven", "unk": 42},
    "put both the alphabet soup and the tomato sauce in the basket": {"pad": 51, "rnd": "dolphin sequoia opal piano vortex lantern jasmine canyon quiet tundra maple tulip comet zebra wisteria season anchor orchid kayak island horizon bamboo saddle ember cactus falcon forest journey zenith velvet rocket glacier thunder quartz breeze tiger", "unk": 40},
    "put both the cream cheese box and the butter in the basket": {"pad": 49, "rnd": "opal melody zebra anchor tundra meadow glacier sequoia quiet zenith tulip harbor comet piano velvet planet willow falcon thunder vortex jasmine sonnet island quartz lantern maple horizon lagoon violin breeze pebble saddle story rocket", "unk": 38},
    "put the black bowl in the bottom drawer of the cabinet and close it": {"pad": 45, "rnd": "dolphin gondola thunder pebble vortex falcon journey melody glacier breeze velvet forest sequoia saddle tundra comet canyon ember violin piano orchid island zebra lantern wisteria willow zenith jasmine kayak", "unk": 34},
    "put the bowl on the plate": {"pad": 32, "rnd": "horizon sequoia quiet island violin season glacier falcon zenith orchid saddle lantern tulip zebra kayak dolphin jasmine comet thunder sonnet piano", "unk": 21},
    "put the bowl on the stove": {"pad": 32, "rnd": "thunder island journey orchid zenith canyon gondola tulip horizon forest rocket piano ember poem saddle opal breeze planet falcon bamboo jasmine sonnet", "unk": 21},
    "put the bowl on top of the cabinet": {"pad": 38, "rnd": "story breeze cactus tulip gondola raven meadow wisteria piano kayak violin sonnet rocket dolphin lagoon harbor season quiet island ember falcon willow anchor forest quartz", "unk": 27},
    "put the cream cheese in the bowl": {"pad": 34, "rnd": "willow kayak season jasmine saddle island raven lagoon glacier piano thunder melody bamboo vortex tiger cactus rocket sequoia wisteria lantern quartz falcon", "unk": 23},
    "put the white mug on the left plate and put the yellow and white mug on the right plate": {"pad": 61, "rnd": "canyon tiger glacier zenith cactus opal sonnet story thunder lantern wisteria falcon rocket gondola pebble dolphin violin breeze maple saddle melody poem harbor tundra orchid willow zebra planet island tulip vortex journey sequoia ember forest galaxy comet raven velvet anchor kayak season", "unk": 50},
    "put the white mug on the plate and put the chocolate pudding to the right of the plate": {"pad": 56, "rnd": "pebble glacier opal comet breeze gondola zenith piano sonnet melody violin season meadow tiger velvet lagoon wisteria horizon sequoia island tulip bamboo anchor willow cactus kayak zebra quartz raven thunder forest falcon lantern ember story planet", "unk": 45},
    "put the wine bottle on the rack": {"pad": 32, "rnd": "meadow raven tulip wisteria bamboo ember glacier zenith lagoon violin thunder pebble rocket maple quiet saddle canyon gondola kayak planet", "unk": 21},
    "put the wine bottle on top of the cabinet": {"pad": 38, "rnd": "gondola tulip cactus orchid journey opal saddle pebble galaxy raven season island comet lantern rocket meadow kayak bamboo tundra melody glacier quartz quiet breeze thunder story falcon", "unk": 27},
    "put the yellow and white mug in the microwave and close it": {"pad": 47, "rnd": "bamboo maple violin thunder velvet sonnet rocket meadow zenith journey galaxy comet forest dolphin breeze island story quiet piano sequoia wisteria planet tundra gondola tiger lantern saddle opal season canyon raven harbor jasmine", "unk": 36},
    "turn on the stove": {"pad": 24, "rnd": "melody orchid zenith journey breeze story tundra sonnet falcon raven saddle poem piano dolphin velvet planet vortex", "unk": 13},
    "turn on the stove and put the moka pot on it": {"pad": 45, "rnd": "zebra melody gondola horizon lagoon rocket opal raven sonnet piano season falcon dolphin pebble poem planet willow violin tundra glacier thunder wisteria orchid vortex cactus island meadow bamboo saddle anchor canyon comet", "unk": 34},
}
PADDING_O = {
    "open the middle drawer of the cabinet": {"pad": 28, "rnd": "story tulip tundra gondola breeze saddle zenith piano bamboo season cactus", "unk": 15},
    "open the top drawer and put the bowl inside": {"pad": 36, "rnd": "harbor opal orchid bamboo ember thunder jasmine maple piano pebble galaxy horizon season sonnet lagoon tundra", "unk": 23},
    "pick up the alphabet soup and place it in the basket": {"pad": 34, "rnd": "gondola sonnet poem zenith dolphin lantern canyon wisteria lagoon velvet planet rocket tiger saddle story", "unk": 21},
    "pick up the bbq sauce and place it in the basket": {"pad": 34, "rnd": "dolphin vortex galaxy falcon cactus zebra saddle canyon pebble tundra willow journey piano horizon violin", "unk": 21},
    "pick up the black bowl between the plate and the ramekin and place it on the plate": {"pad": 34, "rnd": "willow poem opal orchid island horizon dolphin raven ember quartz velvet zenith glacier zebra season falcon thunder", "unk": 21},
    "pick up the black bowl from table center and place it on the plate": {"pad": 34, "rnd": "journey zebra piano zenith saddle willow melody ember galaxy sonnet bamboo orchid tundra kayak horizon", "unk": 21},
    "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate": {"pad": 34, "rnd": "galaxy falcon violin breeze gondola harbor horizon velvet anchor lagoon wisteria kayak saddle quiet sequoia", "unk": 21},
    "pick up the black bowl next to the cookie box and place it on the plate": {"pad": 34, "rnd": "sequoia vortex island pebble breeze orchid quiet sonnet saddle dolphin harbor thunder season velvet quartz piano story", "unk": 21},
    "pick up the black bowl next to the plate and place it on the plate": {"pad": 34, "rnd": "meadow anchor galaxy wisteria kayak quartz falcon dolphin opal zenith zebra quiet vortex breeze piano", "unk": 21},
    "pick up the black bowl next to the ramekin and place it on the plate": {"pad": 34, "rnd": "quiet cactus planet tulip thunder raven velvet orchid ember galaxy jasmine violin journey breeze kayak forest", "unk": 21},
    "pick up the black bowl on the cookie box and place it on the plate": {"pad": 34, "rnd": "canyon tundra gondola maple wisteria piano season story lagoon sonnet cactus galaxy velvet willow violin", "unk": 21},
    "pick up the black bowl on the ramekin and place it on the plate": {"pad": 34, "rnd": "lagoon meadow journey quiet lantern harbor galaxy velvet forest story piano willow sonnet orchid maple pebble rocket thunder", "unk": 21},
    "pick up the black bowl on the stove and place it on the plate": {"pad": 34, "rnd": "horizon vortex saddle planet falcon ember lagoon violin meadow sequoia story quiet bamboo melody velvet thunder piano", "unk": 21},
    "pick up the black bowl on the wooden cabinet and place it on the plate": {"pad": 34, "rnd": "gondola vortex comet tiger maple jasmine forest glacier opal lantern poem melody piano sequoia velvet rocket quiet", "unk": 21},
    "pick up the book and place it in the back compartment of the caddy": {"pad": 39, "rnd": "lagoon thunder tiger melody galaxy opal zebra sequoia story glacier falcon horizon lantern vortex canyon season quiet raven comet", "unk": 26},
    "pick up the butter and place it in the basket": {"pad": 31, "rnd": "wisteria opal velvet planet jasmine ember vortex dolphin zenith tiger glacier anchor season harbor horizon", "unk": 18},
    "pick up the chocolate pudding and place it in the basket": {"pad": 34, "rnd": "meadow breeze wisteria willow poem zebra island thunder story tulip lantern dolphin melody falcon anchor journey planet", "unk": 21},
    "pick up the cream cheese and place it in the basket": {"pad": 34, "rnd": "maple island zenith falcon pebble raven piano cactus harbor thunder planet violin tulip jasmine comet poem", "unk": 21},
    "pick up the ketchup and place it in the basket": {"pad": 31, "rnd": "anchor thunder sonnet violin vortex tulip lagoon orchid glacier story zenith piano dolphin willow season", "unk": 18},
    "pick up the milk and place it in the basket": {"pad": 31, "rnd": "meadow falcon orchid ember dolphin story piano lantern zenith cactus vortex forest harbor jasmine quiet", "unk": 18},
    "pick up the orange juice and place it in the basket": {"pad": 34, "rnd": "zebra sequoia lantern falcon planet horizon zenith tundra willow breeze poem glacier thunder orchid vortex island", "unk": 21},
    "pick up the salad dressing and place it in the basket": {"pad": 34, "rnd": "kayak falcon wisteria opal horizon season melody breeze canyon journey pebble meadow gondola violin quartz", "unk": 21},
    "pick up the tomato sauce and place it in the basket": {"pad": 34, "rnd": "pebble opal raven willow journey gondola meadow sonnet zebra falcon anchor piano galaxy forest canyon sequoia", "unk": 21},
    "push the plate to the front of the stove": {"pad": 37, "rnd": "bamboo wisteria pebble forest falcon thunder ember galaxy glacier piano cactus orchid saddle island opal melody quartz", "unk": 24},
    "put both moka pots on the stove": {"pad": 69, "rnd": "gondola poem bamboo canyon story horizon season tundra piano lantern dolphin comet rocket breeze kayak island planet galaxy glacier raven quiet orchid sequoia anchor falcon melody journey thunder velvet tulip saddle pebble meadow forest", "unk": 56},
    "put both the alphabet soup and the cream cheese box in the basket": {"pad": 55, "rnd": "dolphin lantern violin island vortex willow tiger season galaxy bamboo story kayak cactus tundra journey tulip sequoia horizon canyon forest glacier melody poem orchid breeze anchor", "unk": 42},
    "put both the alphabet soup and the tomato sauce in the basket": {"pad": 53, "rnd": "dolphin sequoia opal piano vortex lantern jasmine canyon quiet tundra maple tulip comet zebra wisteria season anchor orchid kayak island horizon bamboo saddle forest", "unk": 40},
    "put both the cream cheese box and the butter in the basket": {"pad": 51, "rnd": "opal melody zebra anchor tundra meadow glacier sequoia quiet zenith tulip harbor comet piano velvet planet willow falcon thunder vortex jasmine sonnet island quartz horizon", "unk": 38},
    "put the black bowl in the bottom drawer of the cabinet and close it": {"pad": 47, "rnd": "dolphin gondola thunder pebble vortex falcon journey melody glacier breeze velvet forest sequoia saddle tundra comet canyon ember violin piano orchid", "unk": 34},
    "put the bowl on the plate": {"pad": 34, "rnd": "horizon sequoia quiet island violin season glacier falcon zenith orchid saddle lantern tulip zebra kayak comet", "unk": 21},
    "put the bowl on the stove": {"pad": 34, "rnd": "thunder island journey orchid zenith canyon gondola tulip horizon forest rocket piano ember poem saddle opal breeze", "unk": 21},
    "put the bowl on top of the cabinet": {"pad": 40, "rnd": "story breeze cactus tulip gondola raven meadow wisteria piano kayak violin sonnet rocket dolphin lagoon harbor season", "unk": 27},
    "put the cream cheese in the bowl": {"pad": 36, "rnd": "willow kayak season jasmine saddle island raven lagoon glacier piano thunder melody bamboo vortex tiger cactus", "unk": 23},
    "put the white mug on the left plate and put the yellow and white mug on the right plate": {"pad": 63, "rnd": "canyon tiger glacier zenith cactus opal sonnet story thunder lantern wisteria falcon rocket gondola pebble dolphin violin breeze maple saddle melody poem harbor tundra orchid willow zebra", "unk": 50},
    "put the white mug on the plate and put the chocolate pudding to the right of the plate": {"pad": 58, "rnd": "pebble glacier opal comet breeze gondola zenith piano sonnet melody violin season meadow tiger velvet lagoon wisteria horizon sequoia island tulip bamboo anchor willow cactus forest", "unk": 45},
    "put the wine bottle on the rack": {"pad": 34, "rnd": "meadow raven tulip wisteria bamboo ember glacier zenith lagoon violin thunder pebble rocket", "unk": 21},
    "put the wine bottle on top of the cabinet": {"pad": 40, "rnd": "gondola tulip cactus orchid journey opal saddle pebble galaxy raven season island comet lantern rocket meadow kayak tundra", "unk": 27},
    "put the yellow and white mug in the microwave and close it": {"pad": 49, "rnd": "bamboo maple violin thunder velvet sonnet rocket meadow zenith journey galaxy comet forest dolphin breeze island story quiet piano sequoia wisteria planet tundra season", "unk": 36},
    "turn on the stove": {"pad": 26, "rnd": "melody orchid zenith journey breeze story tundra sonnet falcon raven saddle poem piano", "unk": 13},
    "turn on the stove and put the moka pot on it": {"pad": 47, "rnd": "zebra melody gondola horizon lagoon rocket opal raven sonnet piano season falcon dolphin pebble poem planet willow violin tundra glacier thunder wisteria", "unk": 34},
}
PADDING = {'H': PADDING_H, 'O': PADDING_O}
