#!/usr/bin/env python3
"""Template inventory for the rewriting LLM rewrites (2026-10-18; dev host).

Every template is a unit skeleton of a CURRENT text generator (exact formats), with its slots, test fills (observed
values first) and the contents / cells it serves. Units are what the generators join: '; ' items of the status, layout,
progress and memory lines, ', then ' steps of the RoboMME plan line, the whole line otherwise; the instruction is one
unit. RoboMME progress / memory (C5-C7) are NOT here: their L2 / L4 rewrites are E1's (running runs depend on them).

  python capapi_inventory.py build            # -> OUT/templates/inventory.json (+ coverage report on observed texts)

Sources (read only): RoboMME w1 episodes (instructions), W2 C texts (current step), w8 replay records and w8_text /
w8_motion (plan, state lines, motion); RoboCasa w1 episodes (instructions), the 10-11 progress / memory templates,
w8 RoboCasa replay records and w8rc_text (state lines); LIBERO ladder_text (instructions, goals, names, action hints,
unified progress) and w8_libero_text / w8_libero_motion (state lines, motion).
"""
import collections
import glob
import gzip
import itertools
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capapi_core as C  # noqa: E402

ROOT = C.ROOT
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'scripts/w8'))
sys.path.insert(0, str(ROOT / 'scripts/w8/robocasa'))
sys.path.insert(0, str(ROOT / 'scripts/w8/libero'))

COLORS = r'(red|green|blue|yellow|purple|orange|white|black)'
NUMW = r'(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)'
ORDW = r'(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)'


class Inv:
    def __init__(self):
        self.t = {}          # id -> template
        self.unmatched = collections.Counter()

    def add(self, env, contents, field, sk, values=(), weight=1, source='synth', line=None):
        tid = C.template_id(env, None, field, sk)
        canon = C.recover(sk, C.fill(sk, values))   # canonical parse of the values (the slot regexes)
        if canon is not None:
            values = canon
        t = self.t.get(tid)
        if t is None:
            t = self.t[tid] = {'id': tid, 'env': env, 'contents': list(contents), 'field': field, 'skeleton': sk,
                               'line': line, 'fills': collections.Counter(), 'source': source, 'observed': 0}
        for c in contents:
            if c not in t['contents']:
                t['contents'].append(c)
        if source == 'observed':
            t['source'] = 'observed'
            t['observed'] += weight
        t['fills'][tuple(values)] += weight
        if C.fill(sk, values) is None:
            raise ValueError(sk)
        return tid


def slotify(text, rules):
    """rules: [(regex with groups, [kind per group])], applied in order to the text; returns (skeleton, values)."""
    spans = []
    for rx, kinds in rules:
        for m in re.finditer(rx, text):
            for g, k in enumerate(kinds, start=1):
                s, e = m.span(g)
                if s < 0 or any(s < te and ts < e for ts, te, _ in spans):
                    continue
                spans.append((s, e, k))
    spans.sort()
    out, last, cnt, vals = [], 0, collections.Counter(), []
    for s, e, k in spans:
        cnt[k] += 1
        out.append(text[last:s])
        out.append('{%s%d}' % (k, cnt[k]))
        vals.append(text[s:e])
        last = e
    out.append(text[last:])
    return ''.join(out), tuple(vals)


# ================================================================================================ RoboMME
MME_INSTR_RULES = [
    (r'^put (.+) into the bin', ['items']),
    (r'\b' + COLORS + r'\b', ['color']),
    (r'repeating this (?:action|back-and-forth motion) ' + NUMW + ' times', ['num']),
    (r'for ' + NUMW + ' times', ['num']),
    (r'for the ' + ORDW + ' time', ['ord']),
    (r'on the ' + ORDW + ' target', ['ord']),
    (r'right (after|before) the button', ['when']),
]
MME_STEP_RULES = [
    (r'\b' + COLORS + r'\b', ['color']),
    (r'^(?:pick up|press) the ' + ORDW + r'\b', ['ord']),
    (r'for the ' + ORDW + ' time', ['ord']),
    (r'the nearest (left|right) target by circling around the stick (clockwise|counterclockwise)', ['side', 'turn']),
    (r'^insert the peg from the (left|right) side', ['side']),
    (r'grasping the (far|near) end', ['end']),
    (r'the top of the (left|right)-side target', ['side']),
]


def lc_first(s):
    return s[:1].lower() + s[1:]


def mme_instructions(inv):
    eps = json.load(open(ROOT / 'datasets/w1-robomme-20260929/episodes.json'))
    for e in eps:
        sk, vals = slotify(e['instruction'], MME_INSTR_RULES)
        inv.add('robomme', ['C0'], 'instruction', sk, vals, 1, 'observed', line='instruction')


def mme_steps(inv):
    """Current step (C1, W2 C text) and the remaining-plan steps (C2, the same task-list names, first letter lower)."""
    p = json.load(open(ROOT / 'datasets/w2-robomme-text-20260929/prompts-C.json'))
    import numpy as np
    idx = np.asarray(np.load(ROOT / 'datasets/w2-robomme-text-20260929/prompts-C.npy', mmap_mode='r'))
    fr = np.bincount(idx, minlength=len(p))
    for i, s in enumerate(p):
        for line in s.split('\n')[1:]:
            if line.startswith('subgoal: '):
                text = lc_first(line[len('subgoal: '):])
                sk, vals = slotify(text, MME_STEP_RULES)
                inv.add('robomme', ['C1', 'C2'], 'step', sk, vals, int(fr[i]), 'observed', line='subgoal')


def _motion_pairs_mme():
    import w8_motion as M
    src = open(M.__file__).read()
    body = src[src.index('def _rule('):src.index('\ndef ', src.index('def _rule(') + 10)]
    pairs = set()
    for line in body.split('\n'):
        line = line.strip()
        if not line.startswith('return'):
            continue
        expr = line[len('return'):].strip()
        lits = re.findall(r'\(\s*"([^"]+)"\s*,\s*"([^"]+)"\s*\)', expr)
        if lits:
            pairs.update(lits)
            continue
        m = re.fullmatch(r'"([^"]+)"\s*,\s*"([^"]+)"', expr)
        if m:
            pairs.add(m.groups())
            continue
        m = re.fullmatch(r'"([^"]+)"\s*,\s*\((.+)\)', expr)
        if m:
            pairs.update((m.group(1), n) for n in re.findall(r'"([^"]+)"', m.group(2)))
            continue
        m = re.match(r'tr\.move\([^,]+,[^,]+(?:\([^)]*\))?[^,]*,\s*(\w+)\),\s*(.+)$', expr)
        if m:
            held, rest = m.group(1), m.group(2)
            helds = [True, False] if held not in ('True', 'False') else [held == 'True']
            curs = [M.MOVE[(h, d)] for h in helds for d in ('horizontal', 'down', 'up')]
            nxts = re.findall(r'"([^"]+)"', rest)
            pairs.update((c, n) for c in curs for n in nxts)
            continue
        raise SystemExit('motion return not parsed: %r' % line)
    return pairs


def _motion_pairs_lib():
    pairs = {("open the gripper", "stay still"), ("lift", "carry it"), ("open the gripper", "move above it"),
             ("stay still", "stay still"), ("move above it", "lower the gripper"),
             ("lower the gripper", "move above it"), ("lower the gripper", "close the gripper"),
             ("close the gripper", "lift"), ("carry it", "lower it"), ("lower it", "open the gripper"),
             ("open the gripper", "lift the gripper")}
    for act in ("pull it", "push it", "turn the knob"):
        pairs.add(("move to it", act))
        pairs.add((act, "stay still"))
    import w8_libero_motion as LM
    src = open(LM.__file__).read()
    found = set(re.findall(r'return "([^"]+)", "([^"]+)"', src)) | set(
        re.findall(r'return "([^"]+)", \("([^"]+)"', src))
    missing = found - pairs
    if missing:
        raise SystemExit('LIBERO motion pairs not listed: %s' % missing)
    return pairs


MME_PRIMITIVES = ('move above it', 'carry it', 'move away', 'push it', 'slide the stick', 'lower the gripper',
                  'lower it', 'press down', 'lift the gripper', 'lift', 'close the gripper', 'open the gripper',
                  'stay still')
LIB_PRIMITIVES = ('move above it', 'carry it', 'lower the gripper', 'lower it', 'lift the gripper', 'lift',
                  'close the gripper', 'open the gripper', 'stay still', 'move to it', 'pull it', 'push it',
                  'turn the knob')


def motion_texts(inv, env, pairs):
    prim = MME_PRIMITIVES if env == 'robomme' else LIB_PRIMITIVES
    for cur, nxt in sorted(pairs):
        if cur not in prim or nxt not in prim:
            continue
        text = cur if cur == nxt else '%s, then %s' % (cur, nxt)
        inv.add(env, ['C3'], 'motion', text, (), 1, 'synth', line='motion')


def mme_disp(inv):
    fills = {1: [('12', 'forward'), ('5', 'down'), ('3', 'left'), ('20', 'back'), ('8', 'up'), ('4', 'right')],
             2: [('12', 'forward', '4', 'left'), ('6', 'back', '9', 'down'), ('3', 'right', '15', 'up')],
             3: [('12', 'forward', '4', 'left', '3', 'down'), ('5', 'back', '7', 'right', '10', 'up'),
                 ('20', 'forward', '2', 'right', '15', 'down')]}
    sks = {1: 'move {n1} cm {dir1}', 2: 'move {n1} cm {dir1} and {n2} cm {dir2}',
           3: 'move {n1} cm {dir1}, {n2} cm {dir2} and {n3} cm {dir3}'}
    for k, sk in sks.items():
        for j, v in enumerate(fills[k]):
            inv.add('robomme', ['C4'], 'disp', sk, v, 10 - j, 'synth', line='displacement')
    inv.add('robomme', ['C4'], 'disp', 'stay at the target', (), 1, 'synth', line='displacement')


MME_STATUS_FORMS = [
    'the button is pressed', 'the button is not pressed', 'both buttons are pressed', 'both buttons are not pressed',
    'the {num1} buttons are pressed', 'the {num1} buttons are not pressed',
    '{num1} button is pressed and {num2} is not', '{num1} button is pressed and {num2} are not',
    '{num1} buttons are pressed and {num2} is not', '{num1} buttons are pressed and {num2} are not',
    'the container is lifted', 'the container is on the table', 'the {num1} containers are on the table',
    'the {num1} containers are lifted', 'a container is lifted and {num1} is on the table',
    'a container is lifted and {num1} are on the table', '{num1} containers are lifted and {num2} is on the table',
    '{num1} containers are lifted and {num2} are on the table', '{objs1} is highlighted',
    '{num1} {color1} cubes are highlighted']
MME_STATUS_FILLS = {'num': ['three', 'two', 'one'], 'objs': ['the red cube', 'a blue cube', 'the green cube'],
                    'color': ['red', 'blue', 'green']}


def form_regex(sk):
    return C.recover_regex(sk)


def parse_units(forms, text):
    """The first form whose regex matches the unit -> (skeleton, values) or None. Forms with more literal text first."""
    for sk in sorted(forms, key=lambda s: -len(C.PH.sub('', s))):
        v = C.recover(sk, text)
        if v is not None:
            return sk, v
    return None


def mme_state(inv, sample_files):
    import w8_text as T
    layout_forms = ['{objs1} is at the {cell1}', '{objs1} are at the {cell1}', '{objs1} is outside the front view',
                    '{objs1} are outside the front view']
    robot_forms = ['the gripper is open', 'the gripper is closed', 'the gripper is closed, holding {objs1}',
                   'the stick is raised', 'the stick touches the table']
    # synthesized forms with typical fills
    for sk in MME_STATUS_FORMS:
        for j in range(3):
            vals = tuple(MME_STATUS_FILLS[C.slot_kind(n)][(j + i) % 3] for i, n in enumerate(C.placeholders(sk)))
            inv.add('robomme', ['C10'], 'status', sk, vals, 1, 'synth', line='status')
    lay_fills = [('the button and two blue cubes', 'top right'), ('the bin', 'bottom left'),
                 ('a red cube', 'top left'), ('the three containers', 'bottom right')]
    for sk in layout_forms:
        for v in lay_fills:
            vals = v[:1] if 'outside' in sk else v
            inv.add('robomme', ['C11'], 'layout', sk, vals, 1, 'synth', line='layout')
    for sk in robot_forms:
        for v in (('the red cube',), ('a blue cube',), ('the peg',)):
            inv.add('robomme', ['C12'], 'robot', sk, v[:len(C.placeholders(sk))], 1, 'synth', line='robot')
    # observed: render the w8 texts of sampled replay records and parse them into units
    import w8_motion as M
    status_forms = list(MME_STATUS_FORMS)
    plan_forms = [t['skeleton'] for t in inv.t.values() if t['env'] == 'robomme' and t['field'] == 'step']
    disp_forms = [t['skeleton'] for t in inv.t.values() if t['env'] == 'robomme' and t['field'] == 'disp']
    motion_forms = [t['skeleton'] for t in inv.t.values() if t['env'] == 'robomme' and t['field'] == 'motion']
    nfr = 0
    for f in sample_files:
        d = json.load(gzip.open(f))
        sc, recs = d.get('scene'), d.get('records') or []
        if not sc or not recs:
            continue
        tr = M.Tracker(sc)
        for k, fr in enumerate(recs):
            tr.update(fr)
            mot = M.motion_text(sc, fr, tr)
            if k % 3:
                continue
            nfr += 1
            lines = {'status': T.status(sc, fr, 'P0'), 'layout': T.layout(sc, fr, 'P1'), 'robot': T.robot(sc, fr, 'P0'),
                     'next': T.plan(sc, fr), 'displacement': T.displacement(sc, fr, 'P2'), 'motion': mot}
            for key, val in lines.items():
                if not val:
                    continue
                if key in ('status', 'layout'):
                    units = val.split('; ')
                elif key == 'next':
                    units = val.split(', then ')
                else:
                    units = [val]
                for u in units:
                    if key == 'status':
                        r, field, cont = parse_units(status_forms, u), 'status', 'C10'
                    elif key == 'layout':
                        r, field, cont = parse_units(layout_forms, u), 'layout', 'C11'
                    elif key == 'robot':
                        r, field, cont = parse_units(robot_forms, u), 'robot', 'C12'
                    elif key == 'next':
                        sk, vals = slotify(lc_first(u), MME_STEP_RULES)
                        r, field, cont = (sk, vals), 'step', 'C2'   # plan-only steps (w8_text v1.2) become templates
                    elif key == 'displacement':
                        r, field, cont = parse_units(disp_forms, u), 'disp', 'C4'
                    else:
                        r, field, cont = ((u, ()) if u in motion_forms else None), 'motion', 'C3'
                    if r is None:
                        inv.unmatched[('robomme', key, u)] += 1
                        continue
                    inv.add('robomme', [cont], field, r[0], r[1], 1, 'observed', line=key)
    return nfr


# ================================================================================================ RoboCasa
RC_INSTR_PATTERNS = {   # variable tasks: regex with groups -> kinds (checked against every observed instruction)
    'CuttingToolSelection': (r'Place the appropriate cutting tool for cutting the (.+) skin on the cutting board\.',
                             ['obj']),
    'PackIdenticalLunches': (r'Place one (.+?) and one (.+?) in each tupperware on the nearby counter, to pack two '
                             r'identical lunches\.', ['obj', 'obj']),
    'SearingMeat': (r'Grab the pan from the cabinet and place it on the (.+?) burner on the stove\. Then place the (.+?) '
                    r'on the stove and turn the burner on\.', ['burner', 'obj']),
    'SeparateFreezerRack': (r'Take the (\w+) container that has the (.+?) and place it on the (.+?) rack of the '
                            r'freezer\. Then take the (\w+) container that has the (.+?) and place it on the (.+?) rack '
                            r'of the freezer\.', ['kind', 'objs', 'level', 'kind', 'objs', 'level']),
    'SteamInMicrowave': (r'Pick the (.+?) from the sink and place it in the bowl\. Then pick the bowl and place it in the '
                         r'microwave\. Then close the microwave door and press the start button\.', ['obj']),
    'StirVegetables': (r'Put the (.+?) and (.+?) in the pot\. Retrieve the spatula and lightly stir the vegetables in '
                       r'the pot\.', ['obj', 'obj']),
    'StoreLeftoversInBowl': (r'Pick the (.+?) and (.+?) from their plates and place them in the bowl\. Then put the '
                             r'bowl in the fridge\.', ['obj', 'obj']),
    'WashFruitColander': (r'Put the colander in the sink, put the (.+?) in the colander, and turn on the sink faucet and '
                          r'pour water over the colander\.', ['objs']),
    'WeighIngredients': (r'Pick the (.+?) and place it on the digital scale for weighing, and close the cabinet\.',
                         ['obj']),
}
def rc_instr_kind_text(kind):
    return {'objs': ('one or more food items, e.g. "steak" or "eggplant and sweet potato" or "kiwi, pear"', r'.+?'),
            'level': ('a rack level: "highest" or "second highest"', r'.+?'),
            'kind': ('a container kind: "meat" or "vegetable"', r'\w+')}.get(kind)


def rc_instructions(inv):
    eps = json.load(open(ROOT / 'datasets/w1-robocasa-20260929/episodes.json'))
    for e in eps:
        task, ins = e['task'], e['instruction']
        pat = RC_INSTR_PATTERNS.get(task)
        if pat:
            m = re.fullmatch(pat[0], ins)
            if not m:
                inv.unmatched[('robocasa', 'instruction', ins)] += 1
                continue
            sk, last, cnt = [], 0, collections.Counter()
            for g, k in enumerate(pat[1], start=1):
                s, e2 = m.span(g)
                cnt[k] += 1
                sk.append(ins[last:s])
                sk.append('{%s%d}' % (k, cnt[k]))
                last = e2
            sk.append(ins[last:])
            inv.add('robocasa', ['C0'], 'instruction', ''.join(sk), m.groups(), 1, 'observed', line='instruction')
        else:
            inv.add('robocasa', ['C0'], 'instruction', ins, (), 1, 'observed', line='instruction')


def rc_progress_memory(inv):
    d = json.load(open(ROOT / 'runs/caption-gen-20261011/templates/robocasa.json'))
    for t in d['templates']:
        field = t['field']
        cont = 'C5' if field == 'progress' else 'C6'
        fills = [(tuple(v), n) for v, n in t['top_fills']] or [((), 1)]
        if not t['top_fills'] and C.placeholders(t['skeleton']):
            fills = [(('3',), 1)]
        for v, n in fills:
            inv.add('robocasa', [cont], field, t['skeleton'], v, max(1, n), 'observed' if t['observed'] else 'synth',
                    line=field)


RC_STATUS_FORMS = []
for pred in ('is open', 'is closed', 'is partly open'):
    RC_STATUS_FORMS += ['the {fixture1} door %s' % pred, 'the {fixture1} %s' % pred, 'a {fixture1} door %s' % pred,
                        'a {fixture1} %s' % pred, '{num1} {fixtures1} %s' % pred.replace('is ', 'are ')]
for pred in ('is on', 'is off'):
    RC_STATUS_FORMS += ['the {fixture1} %s' % pred, 'a {fixture1} %s' % pred,
                        '{num1} {fixtures1} %s' % pred.replace('is ', 'are ')]
RC_STATUS_FORMS += ['the {fixture1} faucet is running', 'the {fixture1} faucet is off', 'the {fixture1} burners are off',
                    'the {burner1} burner is on', 'the {burners1} burners are on']
for pred in ('up', 'down', 'partly down'):
    RC_STATUS_FORMS += ['the {fixture1} lever is %s' % pred, 'the {fixture1} levers are %s' % pred,
                        'the {fixture1} lever {lever1} is %s' % pred]
for pred in ('out', 'in', 'partly out'):
    RC_STATUS_FORMS += ['the {fixture1} {rack1} is %s' % pred]
RC_LAYOUT_FORMS = ['the {obj1} is {loc1}, at the {cell1}', 'the {obj1} is {loc1}, outside the left view',
                   'the {obj1} is at the {cell1}', 'the {obj1} is outside the left view']
RC_ROBOT_FORMS = ['the gripper is open', 'the gripper is closed', 'the gripper is closed, holding {objs1}']


def rc_state(inv, files):
    import w8rc_text as T
    synth = {'fixture': ['cabinet', 'microwave', 'fridge', 'toaster oven', 'dishwasher'],
             'fixtures': ['cabinet doors', 'drawers', 'microwave doors'], 'num': ['two', 'three', 'two'],
             'burner': ['front left', 'rear right', 'center'],
             'burners': ['front left and rear right', 'front right and rear left', 'center left and center right'],
             'lever': ['0', '1', '0'], 'rack': ['rack', 'top rack', 'bottom rack'],
             'obj': ['plate', 'sandwich bread', 'mug'], 'loc': ['on the counter', 'in the toaster', 'in a cabinet'],
             'cell': ['bottom right', 'top left', 'top right'],
             'objs': ['the mug', 'the sandwich bread', 'the kettle and the mug']}
    for forms, field, cont in ((RC_STATUS_FORMS, 'status', 'C10'), (RC_LAYOUT_FORMS, 'layout', 'C11'),
                               (RC_ROBOT_FORMS, 'robot', 'C12')):
        for sk in forms:
            fx = ('toaster' if 'lever' in sk else 'toaster oven' if '{rack1}' in sk else 'sink' if 'faucet' in sk
                  else 'stove' if 'burners are' in sk else 'drawer' if sk.startswith(('the {fixture1} is', 'a {fixture1} is'))
                  and 'open' in sk or 'closed' in sk and 'door' not in sk else None)
            for j in range(3):
                vals = tuple((fx if (fx and C.slot_kind(n) == 'fixture') else
                              synth[C.slot_kind(n)][(j + i) % len(synth[C.slot_kind(n)])])
                             for i, n in enumerate(C.placeholders(sk)))
                inv.add('robocasa', [cont], field, sk, vals, 1, 'synth', line=field)
    nfr = 0
    for f in files:
        try:
            d = json.load(gzip.open(f))
        except Exception:  # noqa: BLE001
            continue
        sc, recs = d.get('scene'), d.get('records') or []
        if not sc or not recs:
            continue
        for fr in recs[::5]:
            nfr += 1
            for key, items, forms, field, cont in (
                    ('status', T.status_items(sc, fr), RC_STATUS_FORMS, 'status', 'C10'),
                    ('layout', T.layout_items(sc, fr, 'P1'), RC_LAYOUT_FORMS, 'layout', 'C11'),
                    ('robot', [T.robot(sc, fr, 'P0')], RC_ROBOT_FORMS, 'robot', 'C12')):
                for u in items:
                    r = parse_units(forms, u)
                    if r is None:
                        inv.unmatched[('robocasa', key, u)] += 1
                        continue
                    inv.add('robocasa', [cont], field, r[0], r[1], 1, 'observed', line=key)
    return nfr


# ================================================================================================ LIBERO
def lib_all(inv):
    import ladder_text as lt
    import w8_libero_text as LT  # noqa: F401
    names = collections.Counter()
    goals2 = collections.Counter()   # (rel, a, b)
    unary = collections.Counter()    # (verb, ent)
    for ins, (_suite, _l1, _l2, goals) in lt.TASKS.items():
        inv.add('libero', ['C0'], 'instruction', ins, (), 1, 'observed', line='instruction')
        for g in goals:
            if len(g) == 3:
                a, b = lt.name(ins, g[1]), lt.name(ins, g[2])
                goals2[(('in' if g[0] == 'in' else 'on'), a, b)] += 1
                names[a] += 1
                names[b] += 1
            else:
                e = lt.name(ins, g[1])
                unary[(g[0], e)] += 1
                names[e] += 1
    # goal phrases (C1 current step / C2 remaining plan; ladder_text.goal_phrase)
    for (rel, a, b), n in goals2.items():
        inv.add('libero', ['C1', 'C2'], 'goal', '{np1} %s {np2}' % rel, (a, b), n, 'observed', line='goal')
        inv.add('libero', ['C5'], 'progress', 'put {np1} %s {np2}' % rel, (a, b), n, 'observed', line='progress')
    for (verb, e), n in unary.items():
        inv.add('libero', ['C1', 'C2'], 'goal', '%s {np1}' % lt.VERBS[verb], (e,), n, 'observed', line='goal')
        inv.add('libero', ['C5'], 'progress', '%s {np1}' % lt.PAST[verb], (e,), n, 'observed', line='progress')
    movable = [a for (rel, a, b) in goals2]
    for a in collections.Counter(movable):
        inv.add('libero', ['C5'], 'progress', 'picked up {np1}', (a,), 1, 'observed', line='progress')
        inv.add('libero', ['C12'], 'robot', 'the gripper is closed, holding {objs1}', (a,), 1, 'observed', line='robot')
    inv.add('libero', ['C5'], 'progress', 'none', (), 1, 'observed', line='progress')
    # status (C10): unary states of goal fixtures
    for (verb, e), n in unary.items():
        for st in ('open', 'closed', 'partly open', 'on', 'off'):
            if (verb in ('open', 'close')) == (st in ('open', 'closed', 'partly open')):
                inv.add('libero', ['C10'], 'status', '{np1} is %s' % st, (e,), n, 'observed', line='status')
    # layout (C11): relation of the two entities of a goal, or outside the view
    for (rel, a, b), n in goals2.items():
        for r in ('near', 'above', 'below', 'left of', 'right of'):
            inv.add('libero', ['C11'], 'layout', '{np1} is %s {np2}' % r, (a, b), n, 'observed', line='layout')
        inv.add('libero', ['C11'], 'layout', '{np1} is outside the front view', (a,), n, 'observed', line='layout')
    for sk in ('the gripper is open', 'the gripper is closed'):
        inv.add('libero', ['C12'], 'robot', sk, (), 1, 'observed', line='robot')
    two = [(a, b) for (rel, a, b) in list(goals2)[:3]]
    for a, b in two:
        inv.add('libero', ['C12'], 'robot', 'the gripper is closed, holding {objs1}', ('%s and %s' % (a, b),), 1,
                'synth', line='robot')
    # displacement (C4, A2): 'move to <target>: <n> cm <dir>, ...' / 'at the gripper' / 'none'
    targets = [a for a, _ in names.most_common(6)]
    dfill = {1: [('12', 'forward'), ('5', 'down'), ('8', 'left')],
             2: [('12', 'forward', '5', 'down'), ('3', 'left', '8', 'up'), ('15', 'back', '4', 'right')],
             3: [('12', 'forward', '4', 'left', '6', 'down'), ('5', 'back', '7', 'right', '10', 'up'),
                 ('20', 'forward', '2', 'right', '15', 'down')]}
    sks = {1: 'move to {np1}: {n1} cm {dir1}', 2: 'move to {np1}: {n1} cm {dir1}, {n2} cm {dir2}',
           3: 'move to {np1}: {n1} cm {dir1}, {n2} cm {dir2}, {n3} cm {dir3}'}
    for k, sk in sks.items():
        for j, v in enumerate(dfill[k]):
            inv.add('libero', ['C4'], 'disp', sk, (targets[j % len(targets)],) + v, 3 - j, 'synth', line='action')
    for j in range(3):
        inv.add('libero', ['C4'], 'disp', 'move to {np1}: at the gripper', (targets[j],), 1, 'synth', line='action')
    inv.add('libero', ['C4'], 'disp', 'none', (), 1, 'synth', line='action')
    return names


def mme_progress_memory(inv):
    """RoboMME progress / memory units (C5, C6 / C7) from the 10-11 template inventory (same slotting as E1). Their
    first-pass L2 / L4 stay E1's (running runs depend on them); this pass adds the in-sentence L2i / L4i and the
    paraphrase sets. Marked e1=True."""
    d = json.load(open(ROOT / 'runs/caption-gen-20261011/templates/robomme.json'))
    for t in d['templates']:
        field = t['field']
        cont = ['C5'] if field == 'progress' else ['C6', 'C7']
        fills = [(tuple(v), n) for v, n in t['top_fills']]
        if not fills:
            names = C.placeholders(t['skeleton'])
            if names:
                ex = {'n': '2', 'color': 'red', 'pos': '<95, 88>', 'move': 'forward-left', 'side': 'left',
                      'turn': 'clockwise', 'end': 'far'}
                fills = [(tuple(ex.get(C.slot_kind(n), 'x') for n in names), 1)]
            else:
                fills = [((), 1)]
        for v, n in fills:
            tid = inv.add('robomme', cont, field, t['skeleton'], v, max(1, n),
                          'observed' if t['observed'] else 'synth', line=field)
            inv.t[tid]['e1'] = True


def build():
    inv = Inv()
    # ---- RoboMME
    mme_instructions(inv)
    mme_steps(inv)
    motion_texts(inv, 'robomme', _motion_pairs_mme())
    mme_disp(inv)
    files = sorted(glob.glob(str(ROOT / 'logs/w8-20261017/replay-devhost/*/*.w8.json.gz')))
    per_task = collections.defaultdict(list)
    for f in sorted(glob.glob(str(ROOT / 'logs/w8-20261017/replay/*/*.w8.json.gz'))):
        per_task[f.split('/')[-2]].append(f)
    sample = files + [f for fs in per_task.values() for f in fs[::12]]
    n_mme = mme_state(inv, sample)
    mme_progress_memory(inv)
    # ---- RoboCasa
    rc_instructions(inv)
    rc_progress_memory(inv)
    rcf = sorted(glob.glob(str(ROOT / 'logs/w8-20261017/robocasa/replay/*/*.w8rc.json.gz')) +
                 glob.glob(str(ROOT / 'logs/w8-20261017/robocasa/pilot-devhost/*/*.w8rc.json.gz')))
    n_rc = rc_state(inv, rcf)
    # ---- LIBERO
    lib_all(inv)
    motion_texts(inv, 'libero', _motion_pairs_lib())
    # ---- finalize
    out = []
    for t in inv.t.values():
        fills = [[list(v), n] for v, n in t['fills'].most_common()]
        # keep the 6 most frequent fills plus the longest and shortest by characters (length extremes)
        keep = fills[:6]
        if len(fills) > 6:
            by_len = sorted(fills, key=lambda f: sum(len(x) for x in f[0]))
            for f in (by_len[0], by_len[-1]):
                if f not in keep:
                    keep.append(f)
        t2 = dict(t, fills=keep, n_fills=len(fills), slots=[[n, C.slot_kind(n)] for n in C.placeholders(t['skeleton'])])
        # slot descriptions for instruction-specific kinds
        sd = {}
        for n in C.placeholders(t['skeleton']):
            alt = rc_instr_kind_text(C.slot_kind(n)) if t['env'] == 'robocasa' and t['field'] == 'instruction' else None
            if alt:
                sd[n] = alt[0]
        t2['slot_desc'] = sd
        # every fill must round-trip through the slot regex
        for v, _ in keep:
            if C.recover(t['skeleton'], C.fill(t['skeleton'], v)) != tuple(v):
                t2.setdefault('recover_fail', []).append(v)
        out.append(t2)
    out.sort(key=lambda t: (t['env'], sorted(t['contents'])[0], t['field'], -t['observed'], t['skeleton']))
    summ = collections.Counter((t['env'], ','.join(t['contents'])) for t in out)
    doc = {'version': C.VERSION, 'n_templates': len(out), 'by_env_contents': {'%s %s' % k: v for k, v in sorted(summ.items())},
           'frames_sampled': {'robomme': n_mme, 'robocasa': n_rc},
           'unmatched': [[list(k), v] for k, v in inv.unmatched.most_common(200)], 'templates': out}
    (C.OUT / 'templates').mkdir(parents=True, exist_ok=True)
    json.dump(doc, open(C.OUT / 'templates/inventory.json', 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in doc.items() if k != 'templates' and k != 'unmatched'}, indent=1))
    print('unmatched units:', sum(v for _, v in inv.unmatched.items()), inv.unmatched.most_common(25))
    print('recover failures:', [(t['id'], t['skeleton'], t['recover_fail'][:2]) for t in out if t.get('recover_fail')][:20])


if __name__ == '__main__':
    build()
