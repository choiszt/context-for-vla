#!/usr/bin/env python3
"""Part 2 harness rules for LIBERO-Mem: the perception of each chunk start -> the C[0,5,6]_F[P2] text
(lmem_text level I+PM) the LIBERO-Mem policies trained with ground-truth text read.

lmem_text renders progress and memory from the frame record of every step: 3-D positions, the gripper, the segmentation
of both cameras and the benchmark's subgoal tracker. Here every fact comes from the chunk-start perception (LIBERO
entries: label, point, held, in), kept in one context memory:
  tracks    one per visible instance, matched across chunks by label and nearest last point (bowls, plates and baskets
            look alike; harness_robomme.Tracks); a track keeps its last front-image point while unseen
  position  '<row, col>' of a track's last front-image point (lmem_text: the last frame the object showed in either
            camera, so an object seen only by the wrist camera keeps an older position here)
  resting   an entry not held with in = 'plate' / 'basket' / CENTER rests on / in the nearest track of that label
  pick-up   the point >= LIFT_PX above where the object last stood still, held or not (lmem_text: 2 cm above its
            resting height near the gripper for 3 frames; LIBERO's grasp test misses rim lifts)
  subgoals  the tracker counts a subgoal once its predicate was false for > 15 ticks and then true for > 5 ticks; here a
            resting event counts after >= OFF_CHUNKS chunk starts away and ON_CHUNKS chunk starts resting:
              back    the subject rests on its start plate again           -> 'put it back on its plate N times'
              move    a bowl rests on another plate than before its pick-up -> 'completed N moves'
              basket  the cream cheese rests in a basket, then a basket rests at the center
Texts use lmem_text's own wording. Task keys 'libero_mem/<T>' (T = the paper's task number 1-10); the env is LIB (the same
cameras and perception format), harness_server dispatches the libero_mem tasks here.
Usage (a python with h5py, e.g. /tmp/context-vla-runtime-20260918/policy/bin/python):
  harness_lmem.py tables --out T.json [--per-task 100]   per-task vocabulary from the release's training demos
  harness_lmem.py check --tables T.json --role validation|train [--per-task 0] [--every 5] [--out FILE]
      replays the corpus demos through the rules with the simulator's own perception of every --every-th frame and
      compares progress and memory at every chunk start (every 5th frame) with lmem_text's texts of that frame
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import harness_robomme as hr  # noqa: E402  (Tracks, plural / times wording helpers)
import vlm_frames as vf  # noqa: E402
import vlm_schema as vs  # noqa: E402

VERSION = 'p2-harness-lmem-v1'
ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
RELEASE = ROOT / 'datasets/libero-mem-release-20261101-v1'
CORPUS = ROOT / 'datasets/libero-mem-corpus/20261101-v1'
LAYOUT = vf.LAYOUT_LIB
PANEL = vf.PANEL
NONE = 'none'
BOWL, BOTTLE, PLATE, CHEESE, BASKET = 'akita black bowl', 'wine bottle', 'plate', 'cream cheese', 'basket'
CENTER = 'kitchen table the center'          # vf.lib_label('kitchen_table_the_center'), the region of T9 / T10's goal
CENTER_ENTITY = 'kitchen_table_the_center'
FAMILY = {1: 'back', 2: 'back', 3: 'back', 4: 'back', 5: 'back', 6: 'back', 7: 'move', 8: 'move', 9: 'basket',
          10: 'basket'}
SUBJECT = {1: BOWL, 2: BOTTLE, 3: BOWL, 4: BOTTLE, 5: BOWL, 6: BOWL}
# LIFT_PX: this many front-image pixels above where it stood still is a pick-up (lmem_text's 2 cm ~ 5-7 px);
# ON_CHUNKS: chunk starts at a resting place before the arrival counts (the tracker's 'true > 5 ticks'); per family in
# LmemRules.PARAMS
STILL_PX = 1.5          # moved at most this much since the previous chunk start (and not held): standing still
OFF_CHUNKS = 3          # the tracker's 'false > 15 ticks' at 5 ticks a chunk
REST_PX = 40.0          # a resting object's plate / basket: the nearest track of that label within this distance


def rc_of(point):
    return hr.rc_of(point)


def at(rc):
    return '<%d, %d>' % (int(round(rc[0])), int(round(rc[1]))) if rc else hr.NONE


def task_no(task):
    if not task.startswith('libero_mem/'):
        raise ValueError('not a LIBERO-Mem task key: %r' % task)
    n = int(task.split('/', 1)[1])
    if n not in FAMILY:
        raise ValueError('LIBERO-Mem task %d' % n)
    return n


class LmemRules:
    env = 'LIB'
    # per task family (tuned on 20 training demos a task): the tracker's debounce shows up differently -- a bowl
    # set back on its plate is counted within the chunk, a bowl moved between plates and the cheese / basket (still
    # sliding or falling when their relation turns true) a chunk later
    PARAMS = {'back': {'LIFT_PX': 7.0, 'ON_CHUNKS': 1}, 'move': {'LIFT_PX': 5.0, 'ON_CHUNKS': 2},
              'basket': {'LIFT_PX': 6.0, 'ON_CHUNKS': 2}}
    STILL_PX, OFF_CHUNKS = STILL_PX, OFF_CHUNKS

    def __init__(self, task, instruction, tables):
        self.n = task_no(task)
        self.task, self.instruction, self.family = task, instruction, FAMILY[self.n]
        self.LIFT_PX = float(self.PARAMS[self.family]['LIFT_PX'])
        self.ON_CHUNKS = int(self.PARAMS[self.family]['ON_CHUNKS'])
        tables = tables or {}
        self.vocab = list((tables.get('vocab') or {}).get(task) or [])
        self.fields = (tables.get('fields') or {}).get(task) or {'in': True, 'state': {}}
        self.tracks = hr.Tracks()
        self.chunk = 0
        self.c = collections.Counter()
        self.events = collections.Counter()
        self.state = {}             # per track id: {'rest': (label, track id) | None, 'run': n, 'away': n, ...}
        self.origin = {}            # track id -> plate track (back / move: the start plate)
        self.order = []             # basket: progress items in order of first occurrence
        self.cheese_start = None
        self.cheese_in = None       # basket track holding the cheese (memory), cleared by a new pick-up of the cheese
        self.lifts = []
        self.inside = {}            # seen track -> the basket / plate track its entry says it is in (held or not)

    def prompt(self):
        if not self.vocab:
            raise ValueError('no vocabulary for %s in the harness tables' % self.task)
        return vs.prompt_text({'env': 'LIB', 'task': self.task, 'fields': self.fields, 'objects': []}, vocab=True,
                              table={self.task: self.vocab})

    # ------------------------------------------------------------------------------------------------ update
    def _nearest(self, label, rc, seen, gate=True):
        """The visible track of `label` nearest to rc (within REST_PX when gated), or None."""
        cands = [t for t in self.tracks.of(label) if t in seen and t.rc is not None]
        best = min(cands, key=lambda t: hr.dist(t.rc, rc), default=None)
        return best if best is not None and (not gate or hr.dist(best.rc, rc) <= REST_PX) else None

    def update(self, entries):
        """One chunk start. A pick-up is a rise in the front image, not the held flag: LIBERO's grasp test misses a bowl
        lifted by its rim (lmem_text's reason for geometry; T3 demo 1, the second lift). The baseline is the point at
        the last chunk start where the object stood still (moved <= STILL_PX since the previous one) and was not held,
        so a lift is measured from where it rested; it counts once, until the object stands still again."""
        self.chunk += 1
        if entries is None:
            self.events['no_perception'] += 1
            return
        seen = self.tracks.update(entries, self.chunk)
        self.lifts = []
        rests, inside = {}, {}
        for tr, e in seen.items():
            rc = rc_of(e.get('point'))
            held = bool(e.get('held'))
            prev = tr.rc if tr.seen == self.chunk - 1 else None
            if rc is not None:
                tr.rc = rc
            tr.pointless = rc is None
            base = getattr(tr, 'base_rc', None)
            if rc is not None and not held and prev is not None and hr.dist(prev, rc) <= self.STILL_PX:
                tr.base_rc, tr.lifted = rc, False
            elif rc is not None and base is None and not held:
                tr.base_rc = rc
            elif rc is not None and base is not None and not getattr(tr, 'lifted', False) \
                    and base[0] - rc[0] >= self.LIFT_PX:
                tr.lifted = True
                self.lifts.append(tr)
            tr.held = held
            tr.seen = self.chunk
            where = str(e.get('in') or '').strip().lower() or None
            rest = None
            if where in (PLATE, BASKET) and tr.rc is not None:
                # no front point now (the cheese inside a basket, seen by the wrist camera only): the entry still says
                # where it is, so the nearest visible track of that label to its last point, without the distance gate
                ref = self._nearest(where, tr.rc, seen, gate=rc is not None)
                if ref is not None:
                    inside[tr] = ref.id
                    rest = None if held else (where, ref.id)
            elif where == CENTER and not held:
                rest = (CENTER, None)
            rests[tr] = rest
        self.inside = inside
        getattr(self, '_update_' + self.family)(seen, rests)

    def _track(self, tid):
        return next((t for labs in self.tracks.by_label.values() for t in labs if t.id == tid), None)

    def _arrive(self, tr, rest, conf=None):
        """Debounced arrival of a seen track at a resting place: the place once ON_CHUNKS consecutive chunk starts show
        it there, if it is another place than the confirmed one or the track was away from that one for >= OFF_CHUNKS
        chunk starts before (held counts as away); else None. conf seeds a new track's confirmed place."""
        on, off = self.ON_CHUNKS, self.OFF_CHUNKS
        s = self.state.get(tr.id)
        if s is None:
            s = self.state[tr.id] = {'conf': conf, 'away': 0 if conf else off, 'cand': conf,
                                     'run': on if conf else 0, 'away0': 0}
            if conf:
                return None
        if rest is not None and rest == s['cand']:
            s['run'] += 1
        else:
            s['cand'], s['run'], s['away0'] = rest, (1 if rest is not None else 0), s['away']
        s['away'] = 0 if (rest is not None and rest == s['conf']) else s['away'] + 1
        if rest is not None and s['run'] == on and (rest != s['conf'] or s['away0'] >= off):
            s['conf'], s['away'] = rest, 0
            return rest
        return None

    def _conf(self, tr):
        return (self.state.get(tr.id) or {}).get('conf')

    def _update_back(self, seen, rests):
        subj = max(self.tracks.of(SUBJECT[self.n]), key=lambda t: t.seen or 0, default=None)
        if subj is None or subj not in seen:
            return
        rest = rests.get(subj)
        if subj in self.lifts:
            self.c['pick'] += 1
        if subj.id not in self.origin:
            if rest is not None and rest[0] == PLATE:       # the start plate: first seen resting on a plate
                self.origin[subj.id] = rest[1]
                self._arrive(subj, rest, conf=rest)
            return
        if self._arrive(subj, rest) == (PLATE, self.origin[subj.id]):
            self.c['sat'] += 1

    def _update_move(self, seen, rests):
        for tr in self.tracks.of(BOWL):
            if tr not in seen:
                continue
            rest = rests.get(tr)
            if tr in self.lifts:
                self.c['pick'] += 1
            if tr.id not in self.origin:
                if rest is not None and rest[0] == PLATE:
                    self.origin[tr.id] = rest[1]
                    self._arrive(tr, rest, conf=rest)
                continue
            before = self._conf(tr)
            place = self._arrive(tr, rest)
            if place is not None and place[0] == PLATE and place != before:
                self.c['sat'] += 1

    def _event(self, text):
        if text not in self.order:
            self.order.append(text)

    def _update_basket(self, seen, rests):
        cheese = max(self.tracks.of(CHEESE), key=lambda t: t.seen or 0, default=None)
        if cheese is not None and cheese in seen:
            if self.cheese_start is None and cheese.rc is not None:
                self.cheese_start = cheese.rc
            if cheese in self.lifts:
                self._event('picked up the cream cheese')
                self.cheese_in = None
            rest = rests.get(cheese)
            if cheese in self.inside:       # lmem_text: in a visible basket, held or not; until picked up again
                self.cheese_in = self.inside[cheese]
            place = self._arrive(cheese, rest)
            if place is not None and place[0] == BASKET and self.c['sat'] == 0:
                self.c['sat'] = 1
                self._event('put the cream cheese in a basket')
        for b in self.tracks.of(BASKET):
            if b not in seen:
                continue
            if b in self.lifts:
                self._event('picked up a basket')
            if self._arrive(b, rests.get(b)) == (CENTER, None) and self.c['sat'] == 1:
                self.c['sat'] = 2
                self._event('moved a basket to the center')

    # ------------------------------------------------------------------------------------------------ render
    def progress(self):
        c = self.c
        if self.family == 'back':
            parts = []
            if c['pick']:
                parts.append('picked up the %s %s' % ('bottle' if SUBJECT[self.n] == BOTTLE else 'bowl',
                                                      hr.times(c['pick'])))
            if c['sat']:
                parts.append('put it back on its plate %s' % hr.times(c['sat']))
        elif self.family == 'move':
            parts = []
            if c['pick']:
                parts.append('picked up a bowl %s' % hr.times(c['pick']))
            if c['sat']:
                parts.append('completed %d move%s' % (c['sat'], '' if c['sat'] == 1 else 's'))
        else:
            parts = list(self.order)
        return '; '.join(parts) if parts else NONE

    def memory(self):
        if self.family == 'back':
            subj = max(self.tracks.of(SUBJECT[self.n]), key=lambda t: t.seen or 0, default=None)
            plate = self._track(self.origin.get(subj.id)) if subj is not None and subj.id in self.origin else None
            if plate is None:
                return NONE
            return 'the %s came from the plate now at %s' % ('bottle' if SUBJECT[self.n] == BOTTLE else 'bowl',
                                                              at(plate.rc))
        if self.family == 'move':
            items = []
            for tr in self.tracks.of(BOWL):
                plate = self._track(self.origin.get(tr.id)) if tr.id in self.origin else None
                if plate is None or plate.rc is None or tr.rc is None:
                    continue
                items.append(((plate.rc[1], plate.rc[0]), 'the bowl now at %s came from the plate now at %s'
                              % (at(tr.rc), at(plate.rc))))
            return '; '.join(t for _, t in sorted(items)) if items else NONE
        items = []
        if self.cheese_start is not None:
            items.append('the cream cheese started at %s' % at(self.cheese_start))
        basket = self._track(self.cheese_in) if self.cheese_in is not None else None
        if basket is not None and basket.rc is not None:
            items.append('the cream cheese is in the basket now at %s' % at(basket.rc))
        return '; '.join(items) if items else NONE

    def text(self):
        return '%s\nprogress: %s\nmemory: %s' % (self.instruction, self.progress(), self.memory())

    def state_summary(self):
        return {'counts': dict(self.c), 'order': list(self.order), 'origin': dict(self.origin),
                'tracks': {lab: [(tr.id, at(tr.rc), tr.seen) for tr in trs] for lab, trs in self.tracks.by_label.items()},
                'events': dict(self.events)}


# -------------------------------------------------------------------------------------------------- truth
def frame_entries(scene, rec):
    """The simulator's perception of one LIBERO-Mem frame in the LIBERO VLM target form (vlm_schema.target_entries of
    vf.lib_frame_labels' row layout): every object visible in either camera (>= 20 px), its front-image point when
    the front camera sees it, held, and 'in' = the plate / basket / center region it rests on or in when that one is
    visible too (rec['rel'], the true relations)."""
    rel = [tuple(r) for r in rec['rel']]
    vis = {o: [int(rec['vis'][o][0] >= vf.VIS_MIN_PX), int(rec['vis'][o][1] >= vf.VIS_MIN_PX)] for o in scene['objects']}
    objs = []
    for o in scene['objects']:
        u, v = rec['uv'][o]
        row, col = int(round(v * (PANEL - 1))), int(round(u * (PANEL - 1)))
        on_image = 0 <= u <= 1 and 0 <= v <= 1
        where = None
        for r in rel:
            if r[0] == 'on' and r[1] == o and r[2] in vis and (vis[r[2]][0] or vis[r[2]][1]):
                where = vf.lib_label(r[2])
            elif r[0] == 'on' and r[1] == o and r[2] == CENTER_ENTITY:
                where = CENTER
            elif r[0] == 'in' and r[1] == o and r[2].endswith('_contain_region'):
                ref = r[2][:-len('_contain_region')]
                if ref in vis and (vis[ref][0] or vis[ref][1]):
                    where = vf.lib_label(ref)
        objs.append({'key': o, 'kind': 'object', 'label': vf.lib_label(o), 'vis': vis[o], 'grasped': int(o in rec['held']),
                     'rc': [row, col] if vis[o][0] and on_image else None, 'in': where, 'state': None})
    return vs.target_entries({'objects': objs, 'state': {'buttons': {}, 'highlighted': []}, 'layout': LAYOUT})


def episodes(role, per_task=0):
    eps = [e for e in json.loads((RELEASE / 'episodes.json').read_text()) if e['role'] == role]
    if per_task:
        by = collections.defaultdict(list)
        for e in eps:
            by[e['task_no']].append(e)
        eps = [e for n in sorted(by) for e in sorted(by[n], key=lambda x: x['episode_index'])[:per_task]]
    return eps


def load_episode(e):
    import h5py
    with h5py.File(CORPUS / e['h5'], 'r') as h:
        recs = [json.loads(x) for x in h['context_json'][()]]
        scene = json.loads(h.attrs['scene_json'])
        instruction = str(h.attrs['instruction'])
    # the release's start / end index its concatenated frame arrays; an episode is its whole corpus file
    if len(recs) != e['frames']:
        raise ValueError('%s: %d corpus frames, release says %d' % (e['h5'], len(recs), e['frames']))
    return scene, instruction, recs


def lmem_text():
    """scripts/liberomem/lmem_text.py (the B1 texts; standard library only)."""
    d = str(HERE.parent / 'liberomem')
    if d not in sys.path:
        sys.path.insert(0, d)
    import lmem_text as T
    return T


def cmd_tables(a):
    vocab = collections.defaultdict(set)
    for e in episodes('train', a.per_task):
        scene, _, recs = load_episode(e)
        key = 'libero_mem/%d' % e['task_no']
        for rec in recs:
            for x in frame_entries(scene, rec):
                vocab[key].add(x['label'])
        if FAMILY[e['task_no']] == 'basket':
            vocab[key].add(CENTER)
    out = {'version': VERSION, 'built_from': {'release': str(RELEASE), 'role': 'train', 'per_task': a.per_task},
           'envs': {'LIB': {'vocab': {k: sorted(v) for k, v in sorted(vocab.items())},
                            'fields': {k: {'in': True, 'state': {}} for k in sorted(vocab)}}}}
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + '\n')
    print(json.dumps(out['envs']['LIB']['vocab'], indent=1))


def cmd_check(a):
    T = lmem_text()
    tables = json.loads(Path(a.tables).read_text())['envs']['LIB']
    c = collections.defaultdict(collections.Counter)
    bad = collections.defaultdict(list)
    cache = {}
    if a.cache and Path(a.cache).is_file():
        import pickle
        cache = pickle.loads(Path(a.cache).read_bytes())
    eps = episodes(a.role, a.per_task)
    for e in eps:
        if e['h5'] not in cache:
            cache[e['h5']] = load_episode(e)
    if a.cache and not Path(a.cache).is_file():
        import pickle
        Path(a.cache).write_bytes(pickle.dumps(cache))
    for e in eps:
        scene, instruction, recs = cache[e['h5']]
        truth = T.episode_texts(e['task_no'], scene, recs)
        rules = LmemRules('libero_mem/%d' % e['task_no'], instruction, tables)
        key = 'T%d' % e['task_no']
        c[key]['episodes'] += 1
        for k, rec in enumerate(recs):
            if k % a.every == 0:
                rules.update(frame_entries(scene, rec))
            if k % 5:
                continue
            for field, got in (('progress', rules.progress()), ('memory', rules.memory())):
                want = truth[k][field]
                c[key][field + '_n'] += 1
                c[key][field + '_equal'] += int(got == want)
                if got != want and len(bad[key]) < a.keep:
                    bad[key].append({'episode': e['episode_index'], 'frame': k, 'field': field, 'got': got, 'want': want})
    report = {'role': a.role, 'every': a.every, 'version': VERSION,
              'params': {'families': LmemRules.PARAMS, 'STILL_PX': LmemRules.STILL_PX, 'OFF_CHUNKS': LmemRules.OFF_CHUNKS},
              'per_task': {t: dict(v, progress_rate=round(v['progress_equal'] / max(1, v['progress_n']), 4),
                                   memory_rate=round(v['memory_equal'] / max(1, v['memory_n']), 4))
                           for t, v in sorted(c.items(), key=lambda kv: int(kv[0][1:]))}, 'examples': bad}
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1) + '\n')
    for t, v in report['per_task'].items():
        print('%-4s episodes %3d  progress %.3f  memory %.3f' % (t, v['episodes'], v['progress_rate'], v['memory_rate']))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('tables')
    p.add_argument('--out', required=True)
    p.add_argument('--per-task', type=int, default=100)
    p = sub.add_parser('check')
    p.add_argument('--tables', required=True)
    p.add_argument('--role', default='validation', choices=('train', 'validation'))
    p.add_argument('--per-task', type=int, default=0)
    p.add_argument('--every', type=int, default=5)
    p.add_argument('--keep', type=int, default=8)
    p.add_argument('--out', default='')
    p.add_argument('--cache', default='', help='pickle of the loaded demos (tuning runs; reading the demos is slow)')
    p.add_argument('--param', action='append', default=[], help='NAME=VALUE: a rule parameter (LIFT_PX, ...) for tuning')
    a = ap.parse_args()
    for spec in getattr(a, 'param', []):
        k, _, v = spec.partition('=')
        fam, _, k = k.rpartition('.')
        if k in ('STILL_PX', 'OFF_CHUNKS') and not fam:
            setattr(LmemRules, k, type(getattr(LmemRules, k))(float(v)))
        elif k in ('LIFT_PX', 'ON_CHUNKS'):
            for f in ([fam] if fam else list(LmemRules.PARAMS)):
                LmemRules.PARAMS[f][k] = float(v)
        else:
            raise SystemExit('unknown parameter %s' % spec)
    {'tables': cmd_tables, 'check': cmd_check}[a.cmd](a)


if __name__ == '__main__':
    main()
