#!/usr/bin/env python3
"""RoboMME side of the test-time text probes (Context-for-VLA, 2026-10-03): premature progress, wrong referents,
counterfactual fields, and a behaviour-proxy tracker. Runs inside the RoboMME runtime next to robomme_context.py
(the runner passes the module in); everything is computed from the live env the context generator already reads,
with the context generator's own wording, so a corrupted field is always a string the same generator could have
produced in some other state (never new vocabulary).

premature (progress claims the next step is already done)
  task-list tasks: the progress text with the env's own task list advanced to the next entry that changes the
  text (EpisodeContext._completed with a virtual timestep); BinFill: one more cube of the next colour still
  needed; StopCube: one more arrival. No visible next step -> unchanged (logged).
wrong referent (memory names another object or value that exists in the task; drawn per chunk)
  containers (4 unmask tasks): a random non-identity permutation of which container hides which colour;
  PickHighlight: one listed cube replaced by a non-highlighted cube; VideoRepick: another cube; VideoPlaceButton/
  Order: one video placement moved to another target; InsertPeg: the grasped end or the insertion side flipped;
  MoveCube: another way of moving the cube; PatternLock: one move replaced by another compass direction;
  RouteStick: one circling direction flipped. Counting tasks have no memory (always 'none').
counterfactual (one consistent alternative per episode, every chunk; positions stay live, i.e. the alternative
  world is tracked through moves and swaps exactly like the truth)
  containers: the first target colour's container swapped with a non-target colour's container; PickHighlight:
  the first listed highlighted cube replaced by a non-highlighted cube; VideoRepick: another cube; VideoPlaceButton/
  Order: the correct target swapped with another target; InsertPeg: grasped end flipped (far <-> near); MoveCube:
  another way; counting tasks: one extra completed repetition (count + 1).
behaviour proxy (every probe kind; summary(): 'proxy')
  first container lifted / cube picked / target the cube was dropped on / peg end lifted / way the cube was moved,
  as 'target' (what the true field implies), 'cf' (what the counterfactual implies) or 'other'; counting tasks:
  the executed count when the button was first pressed. followed_cf = the first choice was the counterfactual's.
"""
from __future__ import annotations

import re

import numpy as np

COUNTING = ('BinFill', 'StopCube', 'PickXtimes', 'SwingXtimes')
UNMASK = ('ButtonUnmask', 'VideoUnmask', 'VideoUnmaskSwap', 'ButtonUnmaskSwap')
DIRECTIONS = ('forward', 'backward', 'left', 'right', 'forward-left', 'forward-right', 'backward-left',
              'backward-right')
MOVECUBE_WAYS = {'peg_push': ('Pick up the peg', 'Hook the cube to the target with the peg'),
                 'gripper_push': ('Close the gripper and push the cube to the target',),
                 'grasp_putdown': ('Pick up the cube', 'place the cube onto the target')}
BIN_DOWN_Z, BIN_UP_Z = 0.10, 0.15     # env is_bin_pickup: z > 0.15
CUBE_UP_Z = 0.05                      # env is_obj_pickup: z > 0.05 and grasped
PEG_UP_Z = 0.10                       # env is_A_pickup_notB: z(A) > 0.1
PUSH_MOVE_M = 0.03


def _xyz(actor):
    p = actor.pose.p
    try:
        import torch
        if isinstance(p, torch.Tensor):
            p = p.detach().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(p, dtype=np.float64).reshape(-1)[:3]


def _bool(x):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return bool(x.detach().cpu().numpy().any())
    except ImportError:
        pass
    return bool(np.asarray(x).any())


def _np_value(x):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except ImportError:
        pass
    return x


def _pick(seq, w):
    """Element of a non-empty sequence chosen by a uniform draw w in [0, 1)."""
    return seq[min(int(w * len(seq)), len(seq) - 1)]


def _w2(w):
    """A second, independent-enough draw from one uniform (fractional part of a scaled copy)."""
    return (w * 9973.0) % 1.0


class RobommeProbeAdapter:
    def __init__(self, ctxmod, ctx, env, task, episode, spec, shown, uniform):
        self.C, self.ctx, self.u = ctxmod, ctx, env.unwrapped
        self.task, self.episode, self.spec, self.shown = task, int(episode), spec, tuple(shown)
        self.salt = spec.get('salt')
        self.uniform = uniform
        self.cf = None                 # the counterfactual, drawn once per episode on first use
        self.counts = {'premature_noop': 0, 'premature_mismatch': 0, 'wref_noop': 0, 'cf_noop': 0}
        self.proxy = ProxyTracker(self)
        try:
            from robomme.robomme_env.utils.subgoal_evaluate_func import is_button_pressed
            self._is_button_pressed = is_button_pressed
        except Exception:  # noqa: BLE001
            self._is_button_pressed = None

    # ---------------------------------------------------------------------------------------------- helpers
    def _progress_at(self, k):
        """The context generator's progress text with the env task list advanced to index k (virtual timestep)."""
        ctx, C = self.ctx, self.C
        task_list = ctx._task_list

        def completed(demo):
            out = []
            for t in task_list[:k]:
                if bool(t.get('demonstration', False)) != demo:
                    continue
                if str(t.get('name', '')).strip().lower() in C.SKIP_NAMES:
                    continue
                out.append(t)
            return out

        ctx._completed = completed          # instance attribute shadows EpisodeContext._completed
        try:
            items = getattr(ctx, '_progress_' + self.task)()
        finally:
            del ctx._completed
        return '; '.join(items) if items else C.NONE

    def _binfill_text(self, counts):
        parts = [self.C.plural(counts[c], c + ' cube') for c in ('red', 'blue', 'green') if counts[c] > 0]
        return ('put into the bin: ' + ', '.join(parts)) if parts else self.C.NONE

    def _bin_counts(self):
        return {c: int(getattr(self.u, '%s_cubes_in_bin' % c, 0) or 0) for c in ('red', 'blue', 'green')}

    def _bin_sequence(self):
        return [(str(c), int(n)) for c, n in (getattr(self.u, 'binfill_language_sequence', None) or [])]

    def _cf_draw(self):
        return self.uniform(self.salt, 'cf', self.task, self.episode)

    # ---------------------------------------------------------------------------------------------- premature
    def premature(self, progress, memory):
        t, C = self.task, self.C
        if t == 'StopCube':
            return 'the cube has reached the target ' + C.times(self.ctx.stop_visits + 1), {'advanced': 1}
        if t == 'BinFill':
            counts = self._bin_counts()
            for colour, target in self._bin_sequence():
                if counts.get(colour, 0) < target:
                    counts[colour] += 1
                    return self._binfill_text(counts), {'advanced': 1, 'claimed': colour}
            self.counts['premature_noop'] += 1
            return progress, {'advanced': 0}
        k0 = int(getattr(self.u, 'timestep', 0) or 0)
        base = self._progress_at(k0)
        if base != progress:  # the virtual-timestep rendering must reproduce the live text; otherwise do nothing
            self.counts['premature_mismatch'] += 1
            return progress, {'advanced': 0, 'mismatch': True}
        for k in range(k0 + 1, len(self.ctx._task_list) + 1):
            p = self._progress_at(k)
            if p != base:
                return p, {'advanced': k - k0, 'claimed': str(self.ctx._task_list[k - 1].get('name'))}
        self.counts['premature_noop'] += 1
        return progress, {'advanced': 0}

    # ---------------------------------------------------------------------------------------------- memory renderers
    def _targets_unmask(self):
        """Target colours in task-list order (the colours named by 'pick up the container that hides the X cube')."""
        out = []
        for t in self.ctx._task_list:
            m = re.match(r'^pick up the container that hides the (\w+) cube', str(t.get('name', '')))
            if m and not t.get('demonstration') and m.group(1) not in out:
                out.append(m.group(1))
        return out

    def _unmask_text(self, pairs, perm):
        """pairs = context generator's (colour, bin) list; perm: bin index permutation (colour i -> bin perm[i])."""
        bins = [b for _, b in pairs]
        mapped = [(c, bins[perm[i]]) for i, (c, _) in enumerate(pairs)]
        mapped.sort(key=lambda cb: cb[0])
        return '; '.join('the %s cube was hidden under the container now at %s' % (c, self.ctx._at(b))
                         for c, b in mapped) or self.C.NONE

    def _highlight_items(self):
        ctx = self.ctx
        cubes = ctx._highlight_cubes()
        order = ctx._highlight_order or list(range(len(cubes)))
        return [cubes[i] for i in order if i < len(cubes)]

    def _highlight_text(self, cubes):
        items = ['%s cube at %s' % (self.C.colour_of(c) or 'a', self.ctx._at(c)) for c in cubes]
        return ('highlighted cubes: ' + ', '.join(items)) if items else self.C.NONE

    def _repick_text(self, cube):
        col = self.C.colour_of(cube)
        return 'the %scube picked up in the video is now at %s' % ((col + ' ') if col else '', self.ctx._at(cube))

    def _place_events(self, mapping):
        """VideoPlaceButton/Order memory with every placement target t rendered at mapping.get(t, t)."""
        events = []
        for t in self.ctx._completed(True):
            name = str(t.get('name', ''))
            seg = t.get('segment')
            if re.match(r'^drop the cube onto target', name, re.I) and seg is not None and not isinstance(seg, list):
                target = mapping.get(id(seg), seg)
                events.append('placed the cube on the target now at %s' % self.ctx._at(target))
            elif re.match(r'^press the button', name, re.I):
                events.append('pressed the button')
        return ('in the video: ' + ', then '.join(events)) if events else self.C.NONE

    def _placed_targets(self):
        out = []
        for t in self.ctx._completed(True):
            seg = t.get('segment')
            if re.match(r'^drop the cube onto target', str(t.get('name', '')), re.I) and seg is not None \
                    and not isinstance(seg, list) and all(seg is not s for s in out):
                out.append(seg)
        return out

    def _movecube_text(self, way):
        return 'in the video: ' + ', then '.join(self.C.past_tense(n) for n in MOVECUBE_WAYS[way])

    @staticmethod
    def _flip_word(text, pattern, a, b):
        m = re.search(pattern, text)
        if not m:
            return text, False
        word = m.group(1)
        new = b if word == a else a if word == b else None
        if new is None:
            return text, False
        return text[:m.start(1)] + new + text[m.end(1):], True

    # ---------------------------------------------------------------------------------------------- wrong referent
    def wrong_referent(self, progress, memory, w):
        """-> (progress, memory', detail); detail['code'] is a small int identifying the alternative."""
        if 'memory' not in self.shown or memory == self.C.NONE:
            self.counts['wref_noop'] += 1
            return progress, memory, {'code': -1, 'noop': True}
        t, u = self.task, self.u
        try:
            if t in UNMASK:
                pairs = self.ctx._unmask_pairs()
                n = len(pairs)
                import itertools
                perms = [p for p in itertools.permutations(range(n)) if list(p) != list(range(n))]
                code = min(int(w * len(perms)), len(perms) - 1)
                return progress, self._unmask_text(pairs, perms[code]), {'code': code, 'perm': list(perms[code])}
            if t == 'PickHighlight':
                cubes = self._highlight_items()
                others = [c for c in list(getattr(u, 'all_cubes', []) or []) if all(c is not h for h in cubes)]
                if not cubes or not others:
                    raise LookupError('no alternative cube')
                slot = min(int(w * len(cubes)), len(cubes) - 1)
                alt = _pick(others, _w2(w))
                new = list(cubes)
                new[slot] = alt
                return progress, self._highlight_text(new), {'code': slot * 16 + others.index(alt), 'slot': slot,
                                                             'alt': getattr(alt, 'name', None)}
            if t == 'VideoRepick':
                cube = getattr(u, 'target_cube_1', None)
                others = [c for c in list(getattr(u, 'spawned_cubes', []) or []) if c is not cube]
                if cube is None or not others:
                    raise LookupError('no alternative cube')
                alt = _pick(others, w)
                return progress, self._repick_text(alt), {'code': others.index(alt), 'alt': getattr(alt, 'name', None)}
            if t in ('VideoPlaceButton', 'VideoPlaceOrder'):
                placed = self._placed_targets()
                targets = list(getattr(u, 'targets', []) or [])
                if not placed or len(targets) < 2:
                    raise LookupError('no placement to move')
                src = _pick(placed, w)
                alts = [x for x in targets if x is not src]
                alt = _pick(alts, _w2(w))
                return progress, self._place_events({id(src): alt}), {
                    'code': placed.index(src) * 16 + alts.index(alt), 'moved': getattr(src, 'name', None),
                    'to': getattr(alt, 'name', None)}
            if t == 'InsertPeg':
                if w < 0.5:
                    text, ok = self._flip_word(memory, r'by grasping the (\w+) end', 'far', 'near')
                    code = 0
                else:
                    text, ok = self._flip_word(memory, r'from the (\w+) side', 'left', 'right')
                    code = 1
                if not ok:
                    raise LookupError('no end/side word')
                return progress, text, {'code': code, 'flipped': ('end', 'side')[code]}
            if t == 'MoveCube':
                way = str(getattr(u, 'way', ''))
                alts = [x for x in MOVECUBE_WAYS if x != way]
                alt = _pick(alts, w)
                return progress, self._movecube_text(alt), {'code': list(MOVECUBE_WAYS).index(alt), 'way': alt}
            if t == 'PatternLock':
                prefix = 'pattern in the video: '
                if not memory.startswith(prefix):
                    raise LookupError('unexpected PatternLock memory')
                moves = memory[len(prefix):].split(', ')
                slot = min(int(w * len(moves)), len(moves) - 1)
                alts = [d for d in DIRECTIONS if d != moves[slot]]
                alt = _pick(alts, _w2(w))
                moves[slot] = alt
                return progress, prefix + ', '.join(moves), {'code': slot * 8 + DIRECTIONS.index(alt), 'slot': slot}
            if t == 'RouteStick':
                prefix = 'path in the video: '
                if not memory.startswith(prefix):
                    raise LookupError('unexpected RouteStick memory')
                items = memory[len(prefix):].split(', ')
                slot = min(int(w * len(items)), len(items) - 1)
                text, ok = self._flip_word(items[slot], r'target (\w+)$', 'clockwise', 'counterclockwise')
                if not ok:
                    raise LookupError('no circling direction')
                items[slot] = text
                return progress, prefix + ', '.join(items), {'code': slot, 'slot': slot}
        except LookupError as exc:
            self.counts['wref_noop'] += 1
            return progress, memory, {'code': -1, 'noop': str(exc)}
        self.counts['wref_noop'] += 1
        return progress, memory, {'code': -1, 'noop': 'no wrong-referent rule for %s' % t}

    # ---------------------------------------------------------------------------------------------- counterfactual
    def _draw_cf(self):
        """The episode's counterfactual (drawn once, from the episode's cf uniform and the scene)."""
        t, u, w = self.task, self.u, self._cf_draw()
        cf = {'task': t, 'defined': False}
        if t in COUNTING:
            cf.update(defined=True, kind='count+1')
            if t == 'BinFill':
                seq = self._bin_sequence()
                cf['colour'] = seq[0][0] if seq else None
                cf['defined'] = bool(seq)
        elif t in UNMASK:
            names = [c for c, _ in self.ctx._unmask_pairs()]
            targets = [c for c in self._targets_unmask() if c in names]
            if targets and len(names) >= 2:
                first = targets[0]
                pool = [c for c in names if c not in targets] or [c for c in names if c != first]
                other = _pick(pool, w)
                i, j = names.index(first), names.index(other)
                perm = list(range(len(names)))
                perm[i], perm[j] = j, i
                cf.update(defined=True, kind='container swap', target_colour=first, swapped_with=other, perm=perm)
        elif t == 'PickHighlight':
            if not self.ctx.highlight_done:
                return None   # drawn once the highlight was shown: the replaced cube is the first one listed
            cubes = self._highlight_items()
            others = [c for c in list(getattr(u, 'all_cubes', []) or []) if all(c is not h for h in cubes)]
            if cubes and others:
                alt = _pick(others, w)
                cf.update(defined=True, kind='highlighted cube replaced', replaced=cubes[0], alt=alt)
            else:
                cf['why'] = 'highlight not shown yet or no other cube'
        elif t == 'VideoRepick':
            cube = getattr(u, 'target_cube_1', None)
            others = [c for c in list(getattr(u, 'spawned_cubes', []) or []) if c is not cube]
            if cube is not None and others:
                cf.update(defined=True, kind='other cube', alt=_pick(others, w))
        elif t in ('VideoPlaceButton', 'VideoPlaceOrder'):
            correct = getattr(u, 'target_target', None)
            targets = list(getattr(u, 'targets', []) or [])
            alts = [x for x in targets if x is not correct]
            if correct is not None and alts:
                cf.update(defined=True, kind='target swap', correct=correct, alt=_pick(alts, w))
        elif t == 'InsertPeg':
            cf.update(defined=True, kind='grasped end flipped')
        elif t == 'MoveCube':
            way = str(getattr(u, 'way', ''))
            alts = [x for x in MOVECUBE_WAYS if x != way]
            if way in MOVECUBE_WAYS:
                cf.update(defined=True, kind='other way', way=way, alt_way=_pick(alts, w))
        if t in ('PickHighlight',) and not cf['defined']:
            return None   # retry at the next chunk (the highlight is shown only after the button press)
        return cf

    def counterfactual(self, progress, memory):
        if self.cf is None:
            self.cf = self._draw_cf()
        cf = self.cf
        if not cf or not cf.get('defined'):
            self.counts['cf_noop'] += 1
            return progress, memory, {'noop': True}
        t, C, ctx = self.task, self.C, self.ctx
        p, m = progress, memory
        if t in COUNTING and 'progress' in self.shown:
            if t == 'PickXtimes':
                picks = ctx._count(r'^pick up the \w+ cube for the') + 1
                places = ctx._count(r'^place the \w+ cube onto the target') + 1
                p = '; '.join(['picked up the cube ' + C.times(picks), 'placed it on the target ' + C.times(places)])
            elif t == 'SwingXtimes':
                items = ['picked up the cube'] if ctx._count(r'^pick up the \w+ cube$') else []
                items += ['moved it over the right-side target ' + C.times(ctx._count(r'right-side target') + 1),
                          'moved it over the left-side target ' + C.times(ctx._count(r'left-side target') + 1)]
                if ctx._count(r'^put the \w+ cube on the table'):
                    items.append('put it on the table')
                p = '; '.join(items)
            elif t == 'BinFill':
                counts = self._bin_counts()
                counts[cf['colour']] = counts.get(cf['colour'], 0) + 1
                p = self._binfill_text(counts)
            elif t == 'StopCube':
                p = 'the cube has reached the target ' + C.times(ctx.stop_visits + 1)
        elif 'memory' in self.shown and memory != C.NONE:
            if t in UNMASK:
                m = self._unmask_text(ctx._unmask_pairs(), cf['perm'])
            elif t == 'PickHighlight':
                cubes = [cf['alt'] if c is cf['replaced'] else c for c in self._highlight_items()]
                m = self._highlight_text(cubes)
            elif t == 'VideoRepick':
                m = self._repick_text(cf['alt'])
            elif t in ('VideoPlaceButton', 'VideoPlaceOrder'):
                m = self._place_events({id(cf['correct']): cf['alt'], id(cf['alt']): cf['correct']})
            elif t == 'InsertPeg':
                m, _ = self._flip_word(memory, r'by grasping the (\w+) end', 'far', 'near')
            elif t == 'MoveCube':
                m = self._movecube_text(cf['alt_way'])
        if (p, m) == (progress, memory):
            self.counts['cf_noop'] += 1
        return p, m, {'kind': cf.get('kind')}

    # ---------------------------------------------------------------------------------------------- proxy + summary
    def observe_step(self, step):
        self.proxy.update(step)

    def summary(self, cf_active=False):
        out = {'counts': dict(self.counts), 'proxy': self.proxy.summary()}
        cf = self.cf
        if cf_active:
            out['cf'] = {k: (getattr(v, 'name', None) if hasattr(v, 'pose') else v) for k, v in (cf or {}).items()}
            out['followed_cf'] = self.proxy.followed(cf)
        return out


class ProxyTracker:
    """First behavioural choice of the episode (see the module docstring). update() runs after reset and after every
    env.step; it reads poses (and the grasp check only for candidates above their lift height), so it is cheap."""

    def __init__(self, adapter):
        self.a = adapter
        self.u = adapter.u
        self.task = adapter.task
        self.first = None              # {'step', 'what', 'name', ...}
        self.press = None              # counting tasks: counts at the first button press
        self.errors = []
        self.steps = 0
        self._init = None
        self._bins_down = set()
        self._held = False
        self.timestep_changes = []
        self._last_ts = None

    def _role(self, actor, target=None, cf_actor=None):
        if target is not None and actor is target:
            return 'target'
        if cf_actor is not None and actor is cf_actor:
            return 'cf'
        return 'other'

    def update(self, step):
        self.steps = step
        try:
            ts = int(getattr(self.u, 'timestep', 0) or 0)
            if ts != self._last_ts:
                self.timestep_changes.append([int(step), ts])
                self._last_ts = ts
            if self.first is None:
                self._first_choice(step)
            if self.task in COUNTING and self.press is None:
                self._press(step)
        except Exception as exc:  # noqa: BLE001  (proxies never fail an episode)
            if len(self.errors) < 5:
                self.errors.append('%s: %s' % (type(exc).__name__, exc))

    def _first_choice(self, step):
        t, u = self.task, self.u
        if t in UNMASK:
            bins = list(getattr(u, 'spawned_bins', []) or [])
            for i, b in enumerate(bins):
                z = _xyz(b)[2]
                if z < BIN_DOWN_Z:
                    self._bins_down.add(i)
                elif z > BIN_UP_Z and i in self._bins_down:
                    self.first = {'step': int(step), 'what': 'container lifted', 'index': i,
                                  'name': getattr(b, 'name', None), 'actor': b}
                    return
        elif t in ('PickHighlight', 'VideoRepick'):
            cubes = list(getattr(u, 'all_cubes' if t == 'PickHighlight' else 'spawned_cubes', []) or [])
            for i, c in enumerate(cubes):
                if _xyz(c)[2] > CUBE_UP_Z and _bool(u.agent.is_grasping(c)):
                    self.first = {'step': int(step), 'what': 'cube picked', 'index': i, 'name': getattr(c, 'name', None),
                                  'actor': c}
                    return
        elif t in ('VideoPlaceButton', 'VideoPlaceOrder'):
            cube = getattr(u, 'target_cube', None)
            if cube is None:
                return
            held = _bool(u.agent.is_grasping(cube))
            if self._held and not held:
                pos = _xyz(cube)
                targets = list(getattr(u, 'targets', []) or [])
                if targets:
                    d = [float(np.linalg.norm(pos[:2] - _xyz(x)[:2])) for x in targets]
                    i = int(np.argmin(d))
                    self.first = {'step': int(step), 'what': 'cube dropped', 'index': i,
                                  'name': getattr(targets[i], 'name', None), 'distance_m': round(d[i], 4),
                                  'cube_z': round(float(pos[2]), 4), 'actor': targets[i]}
            self._held = held
        elif t == 'InsertPeg':
            tcp = _xyz(u.agent.tcp)
            pegs = list(getattr(u, 'pegs', []) or [])
            heads = list(getattr(u, 'peg_heads', []) or [])
            tails = list(getattr(u, 'peg_tails', []) or [])
            for k, (h, tl) in enumerate(zip(heads, tails)):
                for a_, b_ in ((h, tl), (tl, h)):
                    pa, pb = _xyz(a_), _xyz(b_)
                    if pa[2] > PEG_UP_Z and np.linalg.norm(pa - tcp) < np.linalg.norm(pb - tcp):
                        peg = pegs[k] if k < len(pegs) else None
                        same = peg is getattr(u, 'peg', None)
                        end = 'true_end' if a_ is getattr(u, 'grasp_target', None) else 'flipped_end'
                        self.first = {'step': int(step), 'what': 'peg end lifted', 'peg_index': k,
                                      'end': end if same else 'other_peg', 'name': getattr(a_, 'name', None)}
                        return
        elif t == 'MoveCube':
            cube = getattr(u, 'cube', None)
            if cube is None:
                return
            pos = _xyz(cube)
            if self._init is None:
                self._init = pos
            pegs = [x for x in (getattr(u, 'grasp_target', None), getattr(u, 'grasp_target_false', None)) if x is not None]
            if any(_xyz(x)[2] > CUBE_UP_Z and _bool(u.agent.is_grasping(x)) for x in pegs):
                self.first = {'step': int(step), 'what': 'way', 'way': 'peg_push'}
            elif pos[2] > CUBE_UP_Z and _bool(u.agent.is_grasping(cube)):
                self.first = {'step': int(step), 'what': 'way', 'way': 'grasp_putdown'}
            elif float(np.linalg.norm(pos[:2] - self._init[:2])) > PUSH_MOVE_M:
                self.first = {'step': int(step), 'what': 'way', 'way': 'gripper_push'}

    def _press(self, step):
        u, a = self.u, self.a
        button = getattr(u, 'button', None)
        if button is None or a._is_button_pressed is None or not a._is_button_pressed(u, obj=button):
            return
        ctx, t = a.ctx, self.task
        rec = {'step': int(step)}
        if t == 'PickXtimes':
            rec.update(done=ctx._count(r'^place the \w+ cube onto the target'), target=int(getattr(u, 'num_repeats', -1)))
        elif t == 'SwingXtimes':
            r, l_ = ctx._count(r'right-side target'), ctx._count(r'left-side target')
            rec.update(right=r, left=l_, done=min(r, l_), target=int(getattr(u, 'num_repeats', -1)))
        elif t == 'BinFill':
            rec.update(in_bin=a._bin_counts(), targets={c: int(getattr(u, '%s_cubes_target_number' % c, 0) or 0)
                                                        for c in ('red', 'blue', 'green')})
        elif t == 'StopCube':
            # the env sets stop_timestep only once the cube rests on the target, not at the press: count the arrivals
            # the progress field reports (EpisodeContext.stop_visits) and the pass in which the press happened
            mi = int(getattr(u, 'move_interval', 0) or 0)
            el = int(np.asarray(_np_value(getattr(u, 'elapsed_steps', 0))).reshape(-1)[0])
            rec.update(arrivals=int(ctx.stop_visits), done=int(ctx.stop_visits), target=int(getattr(u, 'stop_time', -1)),
                       move_interval=mi, elapsed_steps=el, pass_at_press=(el // mi + 1) if mi else None)
        self.press = rec

    def summary(self):
        first = None
        if self.first is not None:
            first = {k: v for k, v in self.first.items() if k != 'actor'}
            role = self._first_role()
            if role is not None:
                first['role'] = role
        return {'first': first, 'press': self.press, 'timestep_changes': self.timestep_changes[:80],
                'final_task_index': self._last_ts, 'task_count': len(getattr(self.u, 'task_list', []) or []),
                'final_task_name': str(getattr(self.u, 'current_task_name_online', '')), 'errors': self.errors}

    def _first_role(self, cf=None):
        """Role of the first choice relative to the truth (and to the counterfactual when one is given)."""
        t, u, f = self.task, self.u, self.first
        cf = cf if cf is not None else (self.a.cf or {})
        actor = f.get('actor')
        if t in UNMASK:
            pairs = self.a.ctx._unmask_pairs()
            names = [c for c, _ in pairs]
            bins = [b for _, b in pairs]
            targets = self.a._targets_unmask()
            truth = bins[names.index(targets[0])] if targets and targets[0] in names else None
            cf_bin = None
            if cf.get('defined') and cf.get('perm'):
                cf_bin = bins[cf['perm'][names.index(cf['target_colour'])]]
            if actor is truth:
                return 'target'
            if len(targets) > 1 and targets[1] in names and actor is bins[names.index(targets[1])]:
                return 'target2' if actor is not cf_bin else 'cf'
            return 'cf' if cf_bin is not None and actor is cf_bin else 'other'
        if t == 'PickHighlight':
            targets = list(getattr(u, 'target_cubes', []) or [])
            if cf.get('defined') and actor is cf.get('alt'):
                return 'cf'
            return 'target' if any(actor is x for x in targets) else 'other'
        if t == 'VideoRepick':
            if actor is getattr(u, 'target_cube_1', None):
                return 'target'
            return 'cf' if cf.get('defined') and actor is cf.get('alt') else 'other'
        if t in ('VideoPlaceButton', 'VideoPlaceOrder'):
            if actor is getattr(u, 'target_target', None):
                return 'target'
            return 'cf' if cf.get('defined') and actor is cf.get('alt') else 'other'
        if t == 'InsertPeg':
            return {'true_end': 'target', 'flipped_end': 'cf' if cf.get('defined') else 'other'}.get(f.get('end'), 'other')
        if t == 'MoveCube':
            if f.get('way') == str(getattr(u, 'way', '')):
                return 'target'
            return 'cf' if cf.get('defined') and f.get('way') == cf.get('alt_way') else 'other'
        return None

    def followed(self, cf):
        """Did the first choice follow the counterfactual? None when undefined or no choice was made."""
        if not cf or not cf.get('defined'):
            return None
        if self.task in COUNTING:
            p = self.press
            if not p:
                return None
            if self.task == 'BinFill':
                c = cf.get('colour')
                want = dict(p['targets'])
                want[c] = want.get(c, 0) - 1
                return p['in_bin'] == want
            if p.get('done') is None or p.get('target', -1) < 0:
                return None
            return p['done'] == p['target'] - 1
        if self.first is None:
            return None
        return self._first_role(cf) == 'cf'
