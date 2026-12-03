#!/usr/bin/env python3
"""Part 2 harness rules for RoboMME, the 7 tasks without a demonstration video: the perception of each chunk start -> the progress and memory
lines of C[0,5,6,7]_F[P2] (robomme_context.py, the W1 generator: "<instruction>\\nprogress: ...\\nmemory: ...").

The W1 generator reads the simulator's own subtask checker, event counters and actor poses every step. Here every fact
comes from what the perception reports at chunk starts (every 5th step), kept in one context memory:
  tracks     every visible instance gets a track; entries with the same label are matched to their label's tracks by
             the nearest last point (containers, buttons and targets share a label), and a track keeps its last point
             while unseen
  events     rising / falling edges of 'held' and 'pressed' per track; a held cube that is no longer seen counts as
             gone (BinFill drops binned cubes out of the scene)
  positions  '<row, col>' of a track's last front-image point, as the W1 text writes actor poses (the same reference
             point for cubes, containers, buttons' caps and targets; vlm_frames' rc)
Task rules (the W1 phrasing; thresholds in front-image pixels):
  BinFill          put into the bin: per colour, held cubes that then vanish
  StopCube         the cube has reached the target N times: the cube point within IN_PX of the target, out again
                   beyond OUT_PX
  PickXtimes       picked up the cube N times (held rising edges); placed it on the target M times (released within
                   PLACE_PX of the target)
  SwingXtimes      picked up the cube; moved it over the right- / left-side target N times (held and within IN_PX of
                   that target); put it on the table (released)
  ButtonUnmask(Swap)  pressed the button / N buttons (N distinct buttons: the checker takes the first press of any
                   button, then a press of another one); lifted / put down N containers (a held container LIFT_BIN_PX
                   above where the grasp began, the checker's centre above 15 cm, counted only once every button is
                   pressed, as the checker takes its steps in order; put down = released after a counted lift);
                   memory: each cube colour -> the container that covered it (the container nearest to where
                   the cube was last seen, once every cube is hidden), written at the container's current point
                   (counting every press edge, or any container lift of 5 px, would read a second press of one
                   button or a partial lift the checker never accepts as done in the closed loop)
  PickHighlight    pressed the button; picked up N highlighted cubes; put down N cubes; memory once the highlight is
                   over: the highlighted cubes, ordered by (col, row) when it ended, at their current points
Usage (any python3):
  harness_robomme.py check --split validation [--tasks T,T] [--out FILE]
      replays the demos' chunk starts (the frames rows, every 5th frame) through the rules with the simulator's own
      perception and compares progress and memory with the W1 text of the same frame
"""
import argparse
import collections
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import vlm_frames as vf  # noqa: E402
import vlm_schema as vs  # noqa: E402

VERSION = 'p2-harness-robomme-v4'
TASKS = ('BinFill', 'StopCube', 'PickXtimes', 'SwingXtimes', 'ButtonUnmask', 'ButtonUnmaskSwap', 'PickHighlight')
NONE = 'none'
LAYOUT = vf.LAYOUT_MME
COLOURS = ('red', 'blue', 'green')
IN_PX, OUT_PX, PLACE_PX, COVER_PX, MATCH_PX = 16.0, 21.0, 14.0, 20.0, 50.0   # StopCube: W1 3 / 4 half-sizes
ABOVE_PX = 12.0         # SwingXtimes: a cube held ~10 cm over a target appears this much higher in the image
BIN_CHUNKS = 3          # BinFill: a cube released over the bin falls through the hole within a few chunks
LIFT_PX = 5.0           # 'picked up' / 'lifted': held and >= 5 px above where it was grasped (W1: lifted ~5 cm)
LIFT_BIN_PX = 24.0      # a container: is_bin_pickup is centre z > 15 cm (rest 5.3 cm); train demos z 15-17 cm rise p10 21,
#                         p50 27 px; held frames rising >= 24 px are above 15 cm in 97.9%, and 92.6% of the frames
#                         above 15 cm rise that far (calibrated on the training demos)
OVER_COL_PX = 25.0      # SwingXtimes: over a target = the target hidden under the held cube, columns this close


def plural(n, word, suffix='s'):          # robomme_context.plural / times
    return '%d %s%s' % (n, word, '' if n == 1 else suffix)


def times(n):
    return '1 time' if n == 1 else '%d times' % n


def rc_of(point):
    if point is None:
        return None
    rc = vs.xy_to_rc(point, LAYOUT)
    return None if rc is None else (float(rc[0]), float(rc[1]))


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1]) if a is not None and b is not None else float('inf')


class Track:
    def __init__(self, tid, label, entry, chunk):
        self.id, self.label = tid, label
        self.rc = rc_of(entry.get('point'))
        self.held = bool(entry.get('held'))
        self.pressed = bool(entry.get('pressed'))
        self.highlighted = bool(entry.get('highlighted'))
        self.seen = chunk
        self.first_rc = self.rc
        self.grasp_rc = self.rc if self.held else None
        self.lifted = False
        self.last_held = chunk if self.held else None
        self.gone = False
        self.pointless = self.rc is None       # last seen without a front-image point (wrist camera only)

    def at(self):
        return '<%d, %d>' % (int(round(self.rc[0])), int(round(self.rc[1]))) if self.rc else '<0, 0>'


class Tracks:
    """Instances by label, matched across chunk starts by the nearest last front-image point."""

    def __init__(self, strict_wrist=False):
        self.by_label = collections.defaultdict(list)
        self.n = 0
        self.strict_wrist = strict_wrist     # BinFill only (see update)

    def update(self, entries, chunk):
        """-> {track: entry} for the tracks seen this chunk."""
        seen = {}
        groups = collections.defaultdict(list)
        for e in entries:
            groups[str(e['label']).strip().lower()].append(e)
        for lab, es in groups.items():
            tracks = self.by_label[lab]
            with_pt = [e for e in es if rc_of(e.get('point')) is not None]
            rest = [e for e in es if rc_of(e.get('point')) is None]
            pairs = []
            # a held entry continues the track that was held (it moves with the gripper, however fast)
            held_t = [i for i, tr in enumerate(tracks) if tr.held]
            held_e = [i for i, e in enumerate(with_pt) if e.get('held')]
            for t, e in zip(held_t, held_e):
                pairs.append((t, e))
            free_t = [i for i in range(len(tracks)) if i not in {t for t, _ in pairs}]
            free_e = [i for i in range(len(with_pt)) if i not in {e for _, e in pairs}]
            # nearest pairs first (greedy; the instances of one label sit apart); beyond the gate an entry is another
            # instance (BinFill drops a cube into the bin and brings in a new one of the same colour within one chunk)
            cand = sorted((dist(tracks[t].rc, rc_of(with_pt[e]['point'])) if tracks[t].rc is not None else 0.0, t, e)
                          for t in free_t for e in free_e)
            taken_t, taken_e = set(), set()
            for d, t, e in cand:
                if t in taken_t or e in taken_e or d >= MATCH_PX:
                    continue
                pairs.append((t, e))
                taken_t.add(t)
                taken_e.add(e)
            used_t, used_e = {t for t, _ in pairs}, {e for _, e in pairs}
            for t, e in pairs:
                seen[tracks[t]] = with_pt[e]
            for e_i, e in enumerate(with_pt):
                if e_i not in used_e:
                    tr = Track(self.n, lab, e, chunk)
                    self.n += 1
                    tracks.append(tr)
                    seen[tr] = e
            # point-less entries (wrist camera only): the most recently seen free tracks (an object the arm hides from
            # the front camera). BinFill (strict_wrist) only takes tracks that were held or point-less at their last
            # sighting: there a released cube falls into the bin while another one shows in the wrist camera
            free = [tr for i, tr in enumerate(tracks) if i not in used_t and tr not in seen
                    and (not self.strict_wrist or tr.held or tr.pointless)]
            free.sort(key=lambda tr: -(tr.seen if tr.seen is not None else -1))
            for tr, e in zip(free, rest):
                seen[tr] = e
            for e in rest[len(free):]:
                tr = Track(self.n, lab, e, chunk)
                self.n += 1
                tracks.append(tr)
                seen[tr] = e
        return seen

    def of(self, label):
        return self.by_label.get(label, [])


class RobommeRules:
    env = 'MME'

    def __init__(self, task, instruction, tables=None):
        if task not in TASKS:
            raise ValueError('no harness rules for RoboMME task %s yet' % task)
        self.task, self.instruction = task, instruction
        self.vocab = list(((tables or {}).get('vocab') or {}).get(task) or [])
        self.tracks = Tracks()
        self.chunk = 0
        self.c = collections.Counter()
        self.state = {}
        self.events = collections.Counter()
        self.target_colour = next((c for c in COLOURS if (' %s cube' % c) in ' ' + instruction), None)

    def prompt(self):
        """The VLM's perception prompt of this task (vlm_schema, the training prompt; perc-vlm writers)."""
        if not self.vocab:
            raise ValueError('no vocabulary for %s in the harness tables' % self.task)
        return vs.prompt_text({'env': 'MME', 'task': self.task, 'objects': []}, vocab=True,
                              table={self.task: self.vocab})

    # ------------------------------------------------------------------------------------------- update
    def update(self, entries):
        self.chunk += 1
        if entries is None:
            self.events['no_perception'] += 1
            return
        prev = {tr: (tr.held, tr.pressed, tr.highlighted, tr.rc) for labs in self.tracks.by_label.values()
                for tr in labs}
        was_visible = {tr: tr.seen == self.chunk - 1 for tr in prev}
        seen = self.tracks.update(entries, self.chunk)
        self.lifts, self.releases = [], []
        for tr, e in seen.items():
            rc = rc_of(e.get('point'))
            was_held = prev.get(tr, (False,))[0]
            held = bool(e.get('held'))
            if held and not was_held:
                tr.grasp_rc, tr.lifted = (tr.rc if tr.rc is not None else rc), False
            if rc is not None:
                tr.rc = rc
            tr.pointless = rc is None
            if held and not tr.lifted and tr.grasp_rc is not None and tr.rc is not None \
                    and tr.grasp_rc[0] - tr.rc[0] >= (LIFT_BIN_PX if tr.label == 'container' else LIFT_PX):
                tr.lifted = True
                self.lifts.append(tr)
            if was_held and not held:
                if tr.lifted:
                    self.releases.append(tr)
                tr.lifted = False
            if held:
                tr.last_held = self.chunk
            tr.held, tr.pressed = held, bool(e.get('pressed'))
            tr.highlighted = bool(e.get('highlighted'))
            tr.seen = self.chunk
        # 'vanished': seen at the previous chunk start, not at this one (a binned cube, or one hidden this chunk)
        vanished = [tr for tr in prev if tr not in seen and was_visible[tr]]
        getattr(self, '_update_' + self.task)(prev, seen, vanished)

    def _edges(self, prev, seen, kind):
        up, down = [], []
        for tr in seen:
            was = prev.get(tr, (False, False, False, None))[{'held': 0, 'pressed': 1, 'highlighted': 2}[kind]]
            now = getattr(tr, kind)
            if now and not was:
                up.append(tr)
            elif was and not now:
                down.append(tr)
        return up, down

    def _update_BinFill(self, prev, seen, unseen):
        # a cube held within the last BIN_CHUNKS chunk starts that is no longer held and no longer in the front image
        # (not seen at all, or only by the wrist camera looking into the bin) went through the hole: it is teleported out
        # of the scene. Once per cube; a cube released onto the table stays in the front image
        for tr in [t for labs in self.tracks.by_label.values() for t in labs if t.label.endswith(' cube')]:
            if tr.gone or tr.last_held is None or self.chunk - tr.last_held > BIN_CHUNKS:
                continue
            # an unseen track keeps its last 'held' (stale); a wrist-only sighting must not be held any more
            if tr not in seen or (tr.pointless and not tr.held):
                self.c['bin:' + tr.label.split()[0]] += 1
                tr.gone, tr.held = True, False

    def _target(self):
        ts = self.tracks.of('target')
        return ts[0] if ts else None

    def _cube(self):
        labs = (['%s cube' % self.target_colour] if self.target_colour else []) + ['cube']
        for lab in labs:
            if self.tracks.of(lab):
                return max(self.tracks.of(lab), key=lambda t: (t.held, t.seen or 0))
        cubes = [tr for lab, trs in self.tracks.by_label.items() if lab.endswith('cube') for tr in trs]
        return cubes[0] if cubes else None

    def _update_StopCube(self, prev, seen, unseen):
        cube, tgt = self._cube(), self._target()
        if cube is None or tgt is None or cube not in seen:
            return
        d = dist(cube.rc, tgt.rc)
        if not self.state.get('inside') and d <= IN_PX:
            self.state['inside'] = True
            self.c['stop'] += 1
        elif self.state.get('inside') and d > OUT_PX:
            self.state['inside'] = False

    def _update_PickXtimes(self, prev, seen, unseen):
        cube, tgt = self._cube(), self._target()
        for tr in self.lifts:
            if tr is cube:
                self.c['pick'] += 1
        for tr in self.releases:
            if tr is cube and dist(tr.rc, tgt.rc if tgt else None) <= PLACE_PX:
                self.c['place'] += 1

    def _update_SwingXtimes(self, prev, seen, unseen):
        cube = self._cube()
        if cube is None:
            return
        if cube in self.lifts and not self.c['pick']:
            self.c['pick'] += 1
        # the W1 'right-side' target is the left one in the front image; a target is passed over when it is hidden
        # under the held, lifted cube
        targets = sorted(self.tracks.of('target'), key=lambda t: t.first_rc[1] if t.first_rc else 0)
        if len(targets) >= 2:
            for side, tgt in (('right', targets[0]), ('left', targets[-1])):
                key = 'over:' + side
                near = cube.rc is not None and tgt.rc is not None and abs(cube.rc[1] - tgt.rc[1]) <= OVER_COL_PX \
                    and cube.rc[0] <= tgt.rc[0] - ABOVE_PX
                hidden = tgt not in seen
                if not self.state.get(key) and cube.held and cube.lifted and hidden and near:
                    self.state[key] = True
                    self.c[key] += 1
                elif self.state.get(key) and (not hidden or not near):
                    self.state[key] = False
        if cube in self.releases and self.c['pick']:
            self.c['putdown'] += 1

    def _update_ButtonUnmask(self, prev, seen, unseen):
        up, down = self._edges(prev, seen, 'pressed')
        for tr in up:
            if tr.label == 'button':
                self.c['press:%d' % tr.id] += 1
        # distinct buttons: pressing one button again (or a flickering press) does not advance the checker
        self.c['press'] = len([k for k in self.c if k.startswith('press:')])
        # the checker takes its steps in order: a container counts as lifted only once every button is pressed, and
        # put down only after a lift that counted (a lift before the presses, and its release, never advance it)
        counted = self.state.setdefault('lift_counted', set())
        if self.c['press'] >= (1 if self.task == 'ButtonUnmask' else 2):
            for tr in self.tracks.of('container'):
                if tr.held and tr.lifted and tr.id not in counted:
                    counted.add(tr.id)
                    self.c['lift'] += 1
        for tr in self.releases:
            if tr.label == 'container' and tr.id in counted:
                counted.discard(tr.id)
                self.c['down'] += 1
        # covering: a cube colour last seen at P is under the container that is nearest to P once the cube is hidden
        cover = self.state.setdefault('cover', {})
        for tr in [t for labs in self.tracks.by_label.values() for t in labs if t.label.endswith(' cube')]:
            colour = tr.label.split()[0]
            if tr in seen or colour in cover or tr.rc is None:      # once covered, the colour keeps its container
                continue
            conts = self.tracks.of('container')
            near = min(conts, key=lambda c: dist(c.rc, tr.rc), default=None)
            if near is not None and dist(near.rc, tr.rc) <= COVER_PX:
                cover[colour] = near

    _update_ButtonUnmaskSwap = _update_ButtonUnmask

    def _update_PickHighlight(self, prev, seen, unseen):
        up, _ = self._edges(prev, seen, 'pressed')
        if any(tr.label == 'button' for tr in up):
            self.c['press'] += 1
        hl = [tr for tr in seen if tr.highlighted]
        if hl:
            self.state['hl_seen'] = True
            self.state['hl_set'] = set(self.state.get('hl_set', set())) | set(hl)
        elif self.state.get('hl_seen') and not self.state.get('hl_done'):
            self.state['hl_done'] = True
            cubes = list(self.state.get('hl_set', ()))
            self.state['hl_order'] = sorted(cubes, key=lambda t: (t.rc[1], t.rc[0]) if t.rc else (0, 0))
        for tr in self.lifts:
            if tr in self.state.get('hl_set', ()):
                self.c['pick_hl'] += 1
        for tr in self.releases:
            if tr.label.endswith('cube'):
                self.c['putdown'] += 1

    # ------------------------------------------------------------------------------------------- render
    def progress(self):
        t, c = self.task, self.c
        out = []
        if t == 'BinFill':
            parts = [plural(c['bin:' + col], col + ' cube') for col in COLOURS if c['bin:' + col] > 0]
            out = ['put into the bin: ' + ', '.join(parts)] if parts else []
        elif t == 'StopCube':
            out = ['the cube has reached the target ' + times(c['stop'])] if c['stop'] else []
        elif t == 'PickXtimes':
            if c['pick']:
                out.append('picked up the cube ' + times(c['pick']))
            if c['place']:
                out.append('placed it on the target ' + times(c['place']))
        elif t == 'SwingXtimes':
            if c['pick']:
                out.append('picked up the cube')
            if c['over:right']:
                out.append('moved it over the right-side target ' + times(c['over:right']))
            if c['over:left']:
                out.append('moved it over the left-side target ' + times(c['over:left']))
            if c['putdown']:
                out.append('put it on the table')
        elif t in ('ButtonUnmask', 'ButtonUnmaskSwap'):
            buttons = 1 if t == 'ButtonUnmask' else 2
            pressed = min(c['press'], buttons)
            if pressed:
                out.append('pressed the button' if buttons == 1 else 'pressed ' + plural(pressed, 'button'))
            if c['lift']:
                out.append('lifted ' + plural(c['lift'], 'container'))
            if c['down']:
                out.append('put down ' + plural(c['down'], 'container'))
        elif t == 'PickHighlight':
            if c['press']:
                out.append('pressed the button')
            if c['pick_hl']:
                out.append('picked up ' + plural(c['pick_hl'], 'highlighted cube'))
            if c['putdown']:
                out.append('put down ' + plural(c['putdown'], 'cube'))
        return '; '.join(out) if out else NONE

    def memory(self):
        t = self.task
        if t in ('ButtonUnmask', 'ButtonUnmaskSwap'):
            cover = self.state.get('cover', {})
            colours = sorted({tr.label.split()[0] for labs in self.tracks.by_label.values() for tr in labs
                              if tr.label.endswith(' cube')})
            if not colours or any(col not in cover for col in colours):
                return NONE
            return '; '.join('the %s cube was hidden under the container now at %s' % (col, cover[col].at())
                             for col in colours)
        if t == 'PickHighlight':
            if not self.state.get('hl_done'):
                return NONE
            items = ['%s at %s' % (tr.label, tr.at()) for tr in self.state.get('hl_order', [])]
            return ('highlighted cubes: ' + ', '.join(items)) if items else NONE
        return NONE

    def text(self):
        return '%s\nprogress: %s\nmemory: %s' % (self.instruction, self.progress(), self.memory())

    def state_summary(self):
        return {'counts': dict(self.c), 'tracks': {lab: [(tr.id, tr.at(), tr.seen) for tr in trs]
                                                   for lab, trs in self.tracks.by_label.items()},
                'events': dict(self.events)}


# -------------------------------------------------------------------------------------------------- check
def cmd_check(a):
    frames = Path(a.frames) / ('frames-%s.jsonl' % a.split)
    want = set(a.tasks.split(',')) if a.tasks else set(TASKS)
    eps = collections.defaultdict(list)
    with frames.open() as f:
        for line in f:
            r = json.loads(line)
            if r['task'] in want:
                eps[(r['task'], r['episode_id'])].append(r)
    c = collections.defaultdict(collections.Counter)
    bad = collections.defaultdict(list)
    for (task, eid), rows in sorted(eps.items()):
        rows.sort(key=lambda r: r['frame'])
        rules = RobommeRules(task, rows[0]['instruction'])
        c[task]['episodes'] += 1
        for r in rows:
            rules.update(vs.target_entries(r))
            for field, got, want_ in (('progress', rules.progress(), r['sim']['progress']),
                                      ('memory', rules.memory(), r['sim']['memory'])):
                c[task][field + '_n'] += 1
                ok = got == want_
                c[task][field + '_equal'] += int(ok)
                if not ok and len(bad[task]) < a.keep:
                    bad[task].append({'episode': eid, 'frame': r['frame'], 'field': field, 'got': got, 'want': want_})
    report = {'split': a.split, 'version': VERSION,
              'per_task': {t: dict(v, progress_rate=round(v['progress_equal'] / max(1, v['progress_n']), 4),
                                   memory_rate=round(v['memory_equal'] / max(1, v['memory_n']), 4))
                           for t, v in sorted(c.items())}, 'examples': bad}
    text = json.dumps(report, indent=1)
    if a.out:
        Path(a.out).write_text(text + '\n')
    for t, v in report['per_task'].items():
        print('%-18s episodes %3d  progress %.3f  memory %.3f' % (t, v['episodes'], v['progress_rate'],
                                                                   v['memory_rate']))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('check')
    p.add_argument('--split', default='validation')
    p.add_argument('--tasks', default='')
    p.add_argument('--frames', default=str(vf.ROOT / 'datasets/p2-vlm-frames-20261027/robomme'))
    p.add_argument('--keep', type=int, default=6)
    p.add_argument('--out', default='')
    a = ap.parse_args()
    {'check': cmd_check}[a.cmd](a)


if __name__ == '__main__':
    main()
