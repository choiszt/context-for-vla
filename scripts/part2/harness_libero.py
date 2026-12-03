#!/usr/bin/env python3
"""Part 2 harness rules for LIBERO: the perception of each chunk start -> the C[0,2,5,10,11,12] text (ladder_text level L5) the LIBERO policies trained with ground-truth text read.

ladder_text renders L5 from a current-oracle-v1 annotation of the simulator state. Here that annotation is rebuilt from
what the perception reports, with the harness's one memory rule (keep the most recent observation of each fact).
Every rule below was checked on the training and validation frames:
  entity    an entry belongs to the goal entity with its label (vlm_frames.lib_label). Two tasks have two entities
            with one label. At the first chunk where both show in the front image they are told apart by left-right
            order, as at the start of every demo: moka_pot_1 left of moka_pot_2 (25 of 25), plate_1 right of plate_2
            (38 of 38). Later chunks match them by the nearest last position.
  position  policy_uv comes from the entry's point (the inverse of vlm_frames' rc and vlm_schema.rc_to_xy). An entity
            seen in no camera, or only in the wrist camera, keeps its last front-image position. Never seen -> "outside
            the front image", ladder_text's own wording for a position it cannot place.
  in / on   goal (on|in, X, Y) holds iff X's entry says it is in Y's label (frames: holds <=> in = Y, 63,803 of 63,803).
            X not seen, or X seen with no 'in' while Y is not seen -> the last value. Two entities with Y's label (the
            plates): Y must also be the one nearest to X.
  state     open holds iff state == 'open', close iff 'closed', turnon iff 'on' (frames: 9,359 of 9,359). Not seen ->
            the last value. Never seen -> 'closed' / 'off', counted as the event state_unseen (no frame lacks it).
  held      the entities whose entries say held this chunk.
The policy reads L5 as the LIBERO evaluation renders it (ladder v5): from
w8_libero_obs.ObservedMemory, updated every env step (positions as last seen in either camera, never seen -> outside
the front image; fixture states, goal predicates and held objects from the simulator). The harness sees only chunk
starts and only front-image points, so 'check' reports both causes apart.
Usage (the simulator runtime python; w8 records):
  harness_libero.py check --split validation [--per-task 0] [--every 5] [--out FILE]
      replays the demos through the harness with the simulator's own perception (vlm_schema targets) at every
      --every-th frame and compares the text of every chunk start (every 5th frame) with L5 of that frame: v5 (the
      evaluation text) and v4 (the oracle annotation)
"""
import argparse
import collections
import itertools
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import ladder_text  # noqa: E402  (scripts/ladder_text.py; standard library only)
import vlm_frames as vf  # noqa: E402  (module level is standard library only)
import vlm_schema as vs  # noqa: E402

VERSION = 'p2-harness-libero-v1'
LEVEL = 'L5'                                    # C[0,2,5,10,11,12]
PANEL = vf.PANEL
LAYOUT = vf.LAYOUT_LIB
# Left-right order of the entities that share a label, at the start of every training and validation demo.
DUP_RIGHT_FIRST = {'moka pot': False, 'plate': True}
HOLDS = {'open': 'open', 'close': 'closed', 'turnon': 'on', 'turnoff': 'off'}


def normalized(entries):
    """vlm_schema.parse_output entries or target_entries -> one form (absent fields None / False)."""
    out = []
    for e in entries:
        out.append({'label': str(e['label']).strip().lower(), 'point': e.get('point'), 'held': bool(e.get('held')),
                    'in': (e.get('in') or None), 'state': (e.get('state') or None)})
    return out


class LiberoRules:
    env = 'LIB'

    def __init__(self, task, instruction, tables):
        if instruction not in ladder_text.TASKS:
            raise ValueError('unknown LIBERO instruction: %r' % instruction)
        suite = ladder_text.TASKS[instruction][0]
        if not task.startswith(suite + '/'):
            raise ValueError('task %s is not in suite %s' % (task, suite))
        # the frames tables number tasks their own way (the release's sorted instructions): look the task up by its
        # instruction, which is unique; the runner's own key is only checked for the suite
        key = (tables.get('by_instruction') or {}).get(instruction)
        if key is None or key.split('/')[0] != suite or key not in tables['vocab'] or key not in tables['fields']:
            raise ValueError('no vocabulary / fields for %r (suite %s)' % (instruction, suite))
        self.task, self.runner_task, self.instruction = key, task, instruction
        self.vocab, self.fields = list(tables['vocab'][key]), tables['fields'][key]
        self.goals = [tuple(g) for g in ladder_text.TASKS[instruction][3]]
        self.entities = sorted({x for g in self.goals for x in g[1:]})
        self.label = {e: vf.lib_label(e) for e in self.entities}
        self.by_label = collections.defaultdict(list)
        for e in self.entities:
            self.by_label[self.label[e]].append(e)
        self.identified = {lab: len(ents) == 1 for lab, ents in self.by_label.items()}
        self.mem = {e: {'uv': None, 'state': None, 'seen': None} for e in self.entities}
        self.holds = {i: None for i, g in enumerate(self.goals) if len(g) == 3}
        self.held = []
        self.chunk = 0
        self.events = collections.Counter()

    # ---------------------------------------------------------------------------------------------- prompt
    def prompt(self):
        row = {'env': 'LIB', 'task': self.task, 'fields': self.fields, 'objects': []}
        return vs.prompt_text(row, vocab=True, table={self.task: self.vocab})

    # ---------------------------------------------------------------------------------------------- update
    @staticmethod
    def uv(point):
        if point is None:
            return None
        rc = vs.xy_to_rc(point, LAYOUT)
        if rc is None:
            return None
        row, col = rc
        return (min(1.0, max(0.0, col / (PANEL - 1))), min(1.0, max(0.0, row / (PANEL - 1))))

    def _dist(self, ent, entry):
        a, b = self.mem[ent]['uv'], self.uv(entry['point'])
        return 0.0 if a is None or b is None else math.hypot(a[0] - b[0], a[1] - b[1])

    def _assign(self, lab, ents, entries):
        with_pt = [e for e in entries if self.uv(e['point']) is not None]
        rest = [e for e in entries if self.uv(e['point']) is None]
        if not self.identified[lab]:
            order = sorted(with_pt, key=lambda e: e['point'][0], reverse=DUP_RIGHT_FIRST.get(lab, False))
            if len(order) >= len(ents):
                self.identified[lab] = True
            else:
                self.events['duplicates_not_told_apart'] += 1
            return dict(zip(ents, order))
        k = min(len(ents), len(with_pt))
        best = None
        for ep in itertools.permutations(ents, k):
            for xp in itertools.permutations(with_pt, k):
                cost = sum(self._dist(a, b) for a, b in zip(ep, xp))
                if best is None or cost < best[0]:
                    best = (cost, ep, xp)
        out = dict(zip(best[1], best[2])) if best else {}
        left = [e for e in ents if e not in out]
        out.update(zip(left, rest))           # wrist-only entries: the entities left over
        return out

    def update(self, entries):
        """One chunk start. entries: normalized() perception, or None when the perception could not be read (memory
        unchanged)."""
        self.chunk += 1
        if entries is None:
            self.events['no_perception'] += 1
            return
        groups = collections.defaultdict(list)
        for e in entries:
            if e['label'] in self.by_label:
                groups[e['label']].append(e)
            else:
                self.events['label_outside_task'] += 1
        seen = {}
        for lab, es in groups.items():
            ents = self.by_label[lab]
            if len(ents) == 1:
                if len(es) > 1:
                    self.events['duplicate_entries'] += 1
                es = sorted(es, key=lambda e: e['point'] is None)     # prefer an entry with a front-image point
                seen[ents[0]] = es[0]
            else:
                seen.update(self._assign(lab, ents, es))
        self.held = sorted(e for e, en in seen.items() if en['held'])
        for ent, en in seen.items():
            m = self.mem[ent]
            uv = self.uv(en['point'])
            if uv is not None:
                m['uv'] = uv
            if en['state'] in ladder_text.UNARY_VALUES:
                m['state'] = en['state']
            m['seen'] = self.chunk
        for i, g in enumerate(self.goals):
            if len(g) != 3:
                continue
            subj, ref = g[1], g[2]
            if subj not in seen:
                continue
            inside = seen[subj]['in'] == self.label[ref]
            if inside and len(self.by_label[self.label[ref]]) > 1:
                near = [(self._dist_uv(seen[subj], other), other) for other in self.by_label[self.label[ref]]]
                if all(d is not None for d, _ in near):
                    inside = min(near)[1] == ref
            if inside or ref in seen or seen[subj]['in'] is not None:
                self.holds[i] = inside

    def _dist_uv(self, entry, ent):
        a, b = self.uv(entry['point']), self.mem[ent]['uv']
        return None if a is None or b is None else math.hypot(a[0] - b[0], a[1] - b[1])

    # ---------------------------------------------------------------------------------------------- render
    def annotation(self):
        facts, preds, unseen = [], [], 0
        for i, g in enumerate(self.goals):
            if len(g) == 3:
                preds.append(bool(self.holds[i]))
                continue
            st = self.mem[g[1]]['state']
            if st is None:
                st = 'off' if g[0] in ('turnon', 'turnoff') else 'closed'
                unseen += 1
            facts.append('%s is %s' % (ladder_text.producer_label(g[1]), st))
            preds.append(st == HOLDS[g[0]])
        if unseen:
            self.events['state_unseen'] += 1
        uv = {e: (self.mem[e]['uv'] if self.mem[e]['uv'] is not None else (-1.0, -1.0)) for e in self.entities}
        return {'producer': 'current-oracle-v1', 'source': VERSION, 'scene': '; '.join(dict.fromkeys(facts)) + '.',
                'current_predicates': preds, 'held': list(self.held), 'policy_uv': uv}

    def text(self):
        return ladder_text.render(LEVEL, self.instruction, self.annotation())

    def memory(self):
        return {'uv': {e: (None if m['uv'] is None else [round(m['uv'][0], 4), round(m['uv'][1], 4)])
                       for e, m in self.mem.items()},
                'state': {e: m['state'] for e, m in self.mem.items() if m['state']},
                'holds': {'%s %s %s' % self.goals[i]: v for i, v in self.holds.items()},
                'held': list(self.held), 'events': dict(self.events)}


# -------------------------------------------------------------------------------------------------- tables
def tables_from_frames(frames_dir):
    """{'vocab': {task: labels}, 'fields': {task: fields}, 'by_instruction': {instruction: task}} of a LIBERO frames
    build (vocab.json and the rows' fields and instructions)."""
    d = Path(frames_dir)
    vocab = json.loads((d / 'vocab.json').read_text())['tasks']
    fields, by_instruction = {}, {}
    for split in ('train', 'validation'):
        p = d / ('frames-%s.jsonl' % split)
        if not p.is_file():
            continue
        with p.open() as f:
            for line in f:
                r = json.loads(line)
                if by_instruction.setdefault(r['instruction'], r['task']) != r['task']:
                    raise ValueError('instruction %r under two task keys' % r['instruction'])
                if r['task'] in fields:
                    if fields[r['task']] != r['fields']:
                        raise ValueError('fields differ within task %s' % r['task'])
                    continue
                fields[r['task']] = r['fields']
    return {'vocab': vocab, 'fields': fields, 'by_instruction': by_instruction}


# -------------------------------------------------------------------------------------------------- check
def _kind(got, want):
    if got == want:
        return 'equal'
    if got.split(' Progress: ')[0] != want.split(' Progress: ')[0]:
        return 'differ_scene'
    return 'differ_holding' if got.split(' Holding: ')[0] == want.split(' Holding: ')[0] else 'differ_progress'


def cmd_check(a):
    sys.path.insert(0, str(HERE.parent / 'w8' / 'libero'))
    import w8_libero_obs as obs  # noqa: E402  (the v5 observed annotation used by the evaluation)
    import importlib.util
    spec = importlib.util.spec_from_file_location('ladder_text_dyn1', HERE.parent / 'dyn_eval' / 'ladder_text_dyn1.py')
    lt1 = importlib.util.module_from_spec(spec)      # the evaluation's ladder_text.py
    spec.loader.exec_module(lt1)
    rels = json.loads((vf.LIB_RELEASE / 'episodes.json').read_text())
    sel = [e for e in rels if e['role'] == a.split]
    if a.per_task:
        per, keep = collections.Counter(), []
        for e in sorted(sel, key=lambda e: (e['suite'], e['task_id'], e['episode_index'])):
            if per[(e['suite'], e['task_id'])] < a.per_task:
                per[(e['suite'], e['task_id'])] += 1
                keep.append(e)
        sel = keep
    tables = tables_from_frames(a.frames)
    c, bad, per_task = collections.Counter(), [], collections.defaultdict(collections.Counter)
    for e in sel:
        rec = vf.lib_record(e)
        if rec is None:
            c['episodes_without_record'] += 1
            continue
        task = '%s/%d' % (e['suite'], e['task_id'])
        goals = vf.lib_goals(e['instruction'])
        rules = LiberoRules(task, e['instruction'], tables)
        mem = obs.ObservedMemory(e['instruction'])
        c['episodes'] += 1
        for k, fr in enumerate(rec['records']):
            mem.update(fr)
            if k % a.every == 0:
                objs, state, _ = vf.lib_frame_labels(rec['entities'], rec['parents'], fr, goals)
                row = {'env': 'LIB', 'task': task, 'objects': objs, 'state': state, 'layout': LAYOUT}
                rules.update(normalized(vs.target_entries(row)))
            if k % 5:
                continue
            got = rules.text()
            v5 = ladder_text.render(LEVEL, e['instruction'], mem.annotation(fr, fr.get('eef_world') or [0, 0, 0]))
            v4 = ladder_text.render(LEVEL, e['instruction'], fr['ann'])
            c['chunks'] += 1
            per_task[task]['chunks'] += 1
            for ref, want in (('v5', v5), ('v4', v4)):
                kind = _kind(got, want)
                c['%s_%s' % (ref, kind)] += 1
                per_task[task]['%s_%s' % (ref, kind)] += 1
                if ref == 'v5' and kind != 'equal' and len(bad) < a.keep:
                    bad.append({'episode': e['episode_index'], 'task': task, 'frame': k, 'got': got, 'want_v5': v5,
                                'remembered': mem.last_sources['remembered'], 'never': mem.last_sources['never_seen']})
            c['v5_equals_v4'] += int(v5 == v4)
            c['dyn1_render_equal'] += int(lt1.render(LEVEL, e['instruction'], mem.annotation(fr, [0, 0, 0])) == v5
                                          and lt1.render(LEVEL, e['instruction'], rules.annotation()) == got)
        for ev, n in rules.events.items():
            c['event_' + ev] += n
    report = {'split': a.split, 'update_every': a.every, 'counts': dict(c),
              'v5_equal_rate': round(c['v5_equal'] / max(1, c['chunks']), 5),
              'v4_equal_rate': round(c['v4_equal'] / max(1, c['chunks']), 5),
              'per_task': {t: dict(v) for t, v in sorted(per_task.items()) if v['v5_equal'] != v['chunks']},
              'examples': bad, 'version': VERSION}
    text = json.dumps(report, indent=1)
    if a.out:
        Path(a.out).write_text(text + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'examples'}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('check')
    p.add_argument('--split', default='validation')
    p.add_argument('--per-task', type=int, default=0)
    p.add_argument('--every', type=int, default=5, help='perception update every N frames (5 = chunk starts only)')
    p.add_argument('--frames', default=str(vf.ROOT / 'datasets/p2-vlm-frames-20261027/libero'))
    p.add_argument('--keep', type=int, default=20)
    p.add_argument('--out', default='')
    a = ap.parse_args()
    {'check': cmd_check}[a.cmd](a)


if __name__ == '__main__':
    main()
