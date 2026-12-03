#!/usr/bin/env python3
"""Observability audit of the LIBERO past-observation text PAST = C[0,6]_F[P2] (ladder_text_past.PastMemory over the w8 replay
records with the objinfo replay's device states as frame['obj']; Context-for-VLA, 2026-11-16; project notes; the checks of audit_ladder_objinfo.py, written for a history text). System python3 (numpy only for
the release index); every record is checked to equal the corpus on every frame before it is used.

Per episode (all 1,642 by default):
  release      the release table holds exactly the texts the generator writes over the records
  facts        decode(text) (template, the task's names in task order, values valid for the object kind, canonical form) ==
               the memory's entries, on every frame
  format       every text is the instruction byte for byte (= C[0]) + ". Past: " + entries or "none" + "."
  history      an entry, once written, stays with the same value to the end of the episode (kept as history)
  T-rec        truncation: the texts of records[:t+1] equal the first t+1 texts of the whole episode (7 cut points: nothing
               from a later frame enters an earlier text)
  H-rec:hidden every value the cameras do not show at a frame replaced at random (policy_uv / world_xyz of every goal entity that
               is not observed at that frame, the state of every device that is not observed): every text unchanged
  H-rec:fewpx  the mask counts of every entity that is not observed at a frame replaced by random counts below 20 px: unchanged
  H-src        an independent re-derivation from the raw records (no memory object, its own visibility test, pixel rounding and
               threshold MOVE_PX_AUDIT = 8): for every tracked task object the first frame it is observed (its reference value
               read at that frame), the first LATER observed frame whose pixel is more than 8 px from the reference (d^2 > 64) or
               whose state differs, and from then on the entry "<name> was <reference>"; the text must list exactly these
               entries in task order. listed_before_observed counts entries whose reference or change frame is not an
               observed frame (must be 0 by construction of the text)
Self-test (--selftest N, default 40: per task the episode with the most changes, the N tasks with the most): wrong generators
must each be caught at least once by the checks above, the module's own generator never:
  past entry for an object not seen at the old place     the reference is the simulator's value of frame 0, observed or not
  change written before it is observed (look-ahead)      the text of frame k shows the entries of frame k + 3
  reading an occluded object's current position / state the change test reads hidden objects too (live simulator value)
  unlocking on a few pixels (visibility)                 an object counts as observed with >= 1 mask pixel instead of 20
  unlocking on a few pixels (movement)                   a move counts from > 1 px instead of > 8 px
  history not kept                                       an entry is dropped when the object is seen back at its reference
on three record variants per row besides the unmodified records (masks set to 0 or to 7 / 9 px, i.e. hidden, partly with a
few pixels): hidden from frame 0 until 2 frames after its change (the old place is never observed), hidden from 2 frames before
to 6 frames after its change (the change happens unobserved), and seen back at its reference value 5-8 frames after its change.
  audit_ladder_past.py --release datasets/ladder-20260926-v8-past --records DIR ... --objinfo DIR [--per-task 1000]
                       [--selftest 40] [--procs 6] --out R.json
"""
import argparse
import collections
import copy
import gzip
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SCRIPTS))
import numpy as np  # noqa: E402
import ladder_text as lt  # noqa: E402
import ladder_text_past as LP  # noqa: E402
import objinfo_tasks as OT  # noqa: E402

MOVE_PX_AUDIT = 8              # the documented threshold, kept here on its own (not read from the module)
VIS_PX_AUDIT = 20
LOOKAHEAD = 3
ZERO_KEYS = ('release:', 'facts:', 'format:', 'history:', 'T-rec:', 'H-rec:', 'H-src:', 'selftest:failed', 'no_exact_record')
G = {}                         # worker globals (fork): release tables, record dirs


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def obs(v):
    """The visibility rule, written here on its own: >= 20 mask pixels in the front or the wrist camera (a table region's
    row is [-1, -1]: always visible)."""
    return v[0] < 0 or max(v) >= VIS_PX_AUDIT


def tracked(ins):
    return [r for r in OT.TASK_REFS[ins] if OT.REFS[r][1] in ('object', 'state')]


def ref_entities(ins, ref):
    """Every goal entity of the task that belongs to the ref (they share one visibility row)."""
    ents = sorted({e for g in lt.TASKS[ins][3] for e in g[1:] if OT.ENTITY_REF.get(e) == ref})
    return ents or [OT.VIS_ENTITY[ins][ref]]


def expected(records, ins):
    """H-src: [[(ref, phrase)] per frame] and {ref: (reference frame, change frame, phrase)} from the raw records alone."""
    n = len(records)
    start = {}
    for ref in tracked(ins):
        ent = OT.VIS_ENTITY[ins][ref]
        seen = [k for k in range(n) if obs(records[k]['vis'][ent])]
        if not seen:
            continue
        k0 = seen[0]
        if OT.REFS[ref][1] == 'object':
            u0, v0 = (float(x) for x in records[k0]['ann']['policy_uv'][ent])
            p0 = (int(round(v0 * 255)), int(round(u0 * 255)))
            phrase = ('at <%d, %d>' % p0) if (0 <= u0 <= 1 and 0 <= v0 <= 1) else 'outside the front view'
            kc = None
            for k in seen[1:]:
                u, v = (float(x) for x in records[k]['ann']['policy_uv'][ent])
                p = (int(round(v * 255)), int(round(u * 255)))
                if (p[0] - p0[0]) ** 2 + (p[1] - p0[1]) ** 2 > MOVE_PX_AUDIT * MOVE_PX_AUDIT:
                    kc = k
                    break
        else:
            phrase = records[k0]['obj'][ref]
            kc = next((k for k in seen[1:] if records[k]['obj'][ref] != phrase), None)
        if kc is not None:
            start[ref] = (k0, kc, phrase)
    order = tracked(ins)
    per = [[(r, start[r][2]) for r in order if r in start and start[r][1] <= t] for t in range(n)]
    return per, start


def gen_texts(ins, records, memory_cls=None):
    mem = (memory_cls or LP.PastMemory)(ins)
    out = []
    for f in records:
        mem.update(f)
        out.append(LP.render('PAST', ins, mem.entries()))
    return out, mem


def perturb_hidden(records, ins, rng):
    """Copy with every value the cameras do not show replaced at random."""
    out = []
    for f in records:
        g = dict(f, ann=copy.deepcopy(f['ann']), obj=dict(f['obj']))
        for e, v in f['vis'].items():
            if obs(v):
                continue
            g['ann']['policy_uv'][e] = [rng.uniform(-0.2, 1.2), rng.uniform(-0.2, 1.2)]
            g['ann']['world_xyz'][e] = [float(x) + rng.uniform(-0.2, 0.2) for x in f['ann']['world_xyz'][e]]
        for ref in tracked(ins):
            if OT.REFS[ref][1] == 'state' and not obs(f['vis'][OT.VIS_ENTITY[ins][ref]]):
                g['obj'][ref] = rng.choice(OT.STATE_VALUES[OT.REFS[ref][2][1]])
        out.append(g)
    return out


def perturb_fewpx(records, rng):
    """Copy with the mask counts of every hidden entity replaced by random counts below 20 px (still hidden)."""
    out = []
    for f in records:
        vis = {e: (v if obs(v) else [rng.randrange(0, VIS_PX_AUDIT), rng.randrange(0, VIS_PX_AUDIT)])
               for e, v in f['vis'].items()}
        out.append(dict(f, vis=vis))
    return out


def history_violations(texts):
    bad, prev = 0, None
    for t in texts:
        cur = set(LP.decode('PAST', t)['entries'])
        if prev is not None and not prev <= cur:
            bad += 1
        prev = cur
    return bad


def checks(ins, records, texts_fn, rng, cuts=None):
    """Violation counts of one generator on one record list: H-src, facts-free (decode-based) checks, T-rec, H-rec."""
    texts = texts_fn(records)
    want, _ = expected(records, ins)
    out = collections.Counter()
    for k, t in enumerate(texts):
        try:
            d = LP.decode('PAST', t)
        except LP.DecodeError:
            out['facts'] += 1
            continue
        if list(d['entries']) != want[k]:
            out['H-src'] += 1
        if not t.startswith(ins + LP.PREFIX):
            out['format'] += 1
    out['history'] += history_violations(texts)
    for t_ in (cuts if cuts is not None else sorted({0, len(records) - 1} | {rng.randrange(0, len(records)) for _ in range(5)})):
        part = texts_fn(records[:t_ + 1])
        out['T-rec'] += sum(1 for k in range(t_ + 1) if part[k] != texts[k])
    out['H-rec:hidden'] += sum(1 for a, b in zip(texts_fn(perturb_hidden(records, ins, rng)), texts) if a != b)
    out['H-rec:fewpx'] += sum(1 for a, b in zip(texts_fn(perturb_fewpx(records, rng)), texts) if a != b)
    return out, texts


def load_episode(e):
    rec = None
    for d in G['records']:
        p = Path(d) / ('episode_%06d.w8.json.gz' % e['episode_index'])
        if p.is_file():
            r = json.loads(gzip.decompress(p.read_bytes()))
            if r.get('error') is None and r['frames'] == e['frames'] and all(
                    r.get(k, '0/1').split('/')[0] == r.get(k, '0/1').split('/')[1]
                    for k in ('ann_match', 'state_match', 'image_match')):
                rec = r
                break
    p = Path(G['objinfo']) / ('episode_%06d.obj.json.gz' % e['episode_index'])
    new = json.loads(gzip.decompress(p.read_bytes())) if p.is_file() else None
    if rec is None or new is None or new.get('error') or new['frames'] != rec['frames'] or not all(
            new.get(k, '0/1').split('/')[0] == new.get(k, '0/1').split('/')[1]
            for k in ('ann_match', 'state_match', 'state_vs_ann')):
        return None
    for k, f in enumerate(rec['records']):
        f['obj'] = new['obj'][k]
    return rec


def audit_one(e):
    rng = random.Random(G['seed'] * 100003 + e['episode_index'])
    rec = load_episode(e)
    if rec is None:
        return {'episode_index': e['episode_index'], 'no_exact_record': 1}
    ins = e['instruction']
    records = rec['records']
    n = len(records)
    tot = collections.Counter()
    ex = []
    texts, mem = gen_texts(ins, records)
    want, start = expected(records, ins)
    if G['strings'] is not None:
        rel = [G['strings'][int(G['index'][e['start'] + k])] for k in range(n)]
        d = [k for k in range(n) if rel[k] != texts[k]]
        tot['release:PAST'] += len(d)
        if d:
            ex.append({'check': 'release', 'episode': e['episode_index'], 'frame': d[0], 'text': texts[d[0]],
                       'release': rel[d[0]]})
    m2 = LP.PastMemory(ins)
    for k, f in enumerate(records):
        m2.update(f)
        mine = [(r, LP.phrase(r, v)) for r, v in m2.entries()]
        try:
            dd = LP.decode('PAST', texts[k])
        except LP.DecodeError as err:
            tot['facts:PAST'] += 1
            ex.append({'check': 'facts', 'episode': e['episode_index'], 'frame': k, 'error': str(err)})
            continue
        if list(dd['entries']) != mine or dd['instruction'] != ins:
            tot['facts:PAST'] += 1
        if list(dd['entries']) != want[k]:
            tot['H-src:PAST'] += 1
            if tot['H-src:PAST'] == 1:
                ex.append({'check': 'H-src', 'episode': e['episode_index'], 'frame': k, 'text': texts[k],
                           'expected': want[k]})
        if not texts[k].startswith(ins + LP.PREFIX) or not texts[k].endswith('.'):
            tot['format:PAST'] += 1
        for r, _ in dd['entries']:
            ent = OT.VIS_ENTITY[ins][r]
            k0, kc, _ = start.get(r, (None, None, None))
            if k0 is None or not obs(records[k0]['vis'][ent]) or not obs(records[kc]['vis'][ent]) or kc > k:
                tot['H-src:listed_before_observed:PAST'] += 1
    tot['history:PAST'] += history_violations(texts)
    fn = lambda rs: gen_texts(ins, rs)[0]  # noqa: E731
    cuts = sorted({0, n - 1} | {rng.randrange(0, n) for _ in range(5)})
    for t_ in cuts:
        part = fn(records[:t_ + 1])
        tot['T-rec:PAST'] += sum(1 for k in range(t_ + 1) if part[k] != texts[k])
    tot['info: T-rec cut points'] += len(cuts)
    ph = fn(perturb_hidden(records, ins, rng))
    tot['H-rec:hidden:PAST'] += sum(1 for a, b in zip(ph, texts) if a != b)
    pf = fn(perturb_fewpx(records, rng))
    tot['H-rec:fewpx:PAST'] += sum(1 for a, b in zip(pf, texts) if a != b)
    hidden_values = sum(1 for f in records for e2, v in f['vis'].items() if not obs(v))
    tot['info: hidden entity-frames perturbed in H-rec'] += hidden_values
    tot['info: frames with an entry'] += sum(1 for w in want if w)
    tot['info: changes written'] += len(start)
    tot['info: changes observed after a hidden stretch (object hidden at the frame before its change frame)'] += sum(
        1 for r, (k0, kc, _) in start.items() if kc > 0 and not obs(records[kc - 1]['vis'][OT.VIS_ENTITY[ins][r]]))
    tot['episodes'] += 1
    tot['frames'] += n
    return {'episode_index': e['episode_index'], 'instruction': ins, 'start': e['start'], 'totals': dict(tot),
            'examples': ex[:3], 'changes': len(start), 'prov': {r: list(v) for r, v in start.items()}}


# ---- self-test ------------------------------------------------------------------------------------------------------------
class Mut(LP.PastMemory):
    """A configurable wrong generator (FLAGS set by a subclass)."""
    FLAGS = {}

    def update(self, frame):
        F = self.FLAGS
        self.k += 1
        for ref in self.refs:
            ent = self.entity[ref]
            v = frame['vis'][ent]
            seen = v[0] < 0 or max(v) >= (1 if F.get('fewpx_vis') else 20)
            kind = OT.REFS[ref][1]
            if kind == 'object':
                uv = frame['ann']['policy_uv'][ent]
                r, c = LP.pixel(uv)
                now = (r, c, LP.in_image(uv))
            else:
                now = frame['obj'][ref]
            if ref not in self.ref_value:
                if seen or (F.get('ref_unobserved') and self.k == 0):
                    self.ref_value[ref] = (self.k, now)
                continue
            if not seen and not F.get('live'):
                continue
            old = self.ref_value[ref][1]
            thr = 1 if F.get('fewpx_move') else LP.MOVE_PX
            changed = ((now[0] - old[0]) ** 2 + (now[1] - old[1]) ** 2 > thr * thr) if kind == 'object' else now != old
            if ref in self.past:
                if F.get('forget') and seen and not changed:
                    del self.past[ref]
                continue
            if changed:
                self.past[ref] = self.k


def mutants():
    def cls(name, **flags):
        return type(name, (Mut,), {'FLAGS': flags})
    out = {'past entry for an object not seen at the old place': ('mem', cls('RefUnobserved', ref_unobserved=True)),
           'reading an occluded object\'s current position / state': ('mem', cls('Live', live=True)),
           'unlocking on a few pixels (visibility)': ('mem', cls('FewVis', fewpx_vis=True)),
           'unlocking on a few pixels (movement)': ('mem', cls('FewMove', fewpx_move=True)),
           'history not kept': ('mem', cls('Forget', forget=True)),
           'change written before it is observed (look-ahead)': ('shift', None)}
    return out


def texts_fn_for(ins, kind, cls):
    if kind == 'mem':
        return lambda rs: gen_texts(ins, rs, cls)[0]

    def shifted(rs):
        mem = LP.PastMemory(ins)
        ents = []
        for f in rs:
            mem.update(f)
            ents.append(mem.entries())
        n = len(rs)
        return [LP.render('PAST', ins, ents[min(k + LOOKAHEAD, n - 1)]) for k in range(n)]
    return shifted


def variants(ins, records, prov):
    """(name, records) record variants for the self-test (copies; the originals untouched)."""
    n = len(records)

    def vis_copy():
        return [dict(f, vis=dict(f['vis']), ann=dict(f['ann'], policy_uv=dict(f['ann']['policy_uv'])), obj=dict(f['obj']))
                for f in records]

    def hide(recs, ref, ks):
        for k in ks:
            if 0 <= k < n:
                for ent in ref_entities(ins, ref):
                    if ent in recs[k]['vis']:
                        recs[k]['vis'][ent] = [0, 0] if k % 2 == 0 else [7, 9]
    a = vis_copy()
    for ref in tracked(ins):
        kc = prov.get(ref, [None, None])[1]
        hide(a, ref, range(0, (kc + 3) if kc is not None else 13))
    b = vis_copy()
    for ref, (k0, kc, _) in prov.items():
        hide(b, ref, range(max(0, kc - 2), kc + 7))
    c = vis_copy()
    for ref, (k0, kc, _) in prov.items():
        for k in range(kc + 5, min(n, kc + 9)):
            for ent in ref_entities(ins, ref):
                if ent in c[k]['vis'] and not obs(c[k]['vis'][ent]):
                    c[k]['vis'][ent] = [100, 100]
            if OT.REFS[ref][1] == 'object':
                for ent in ref_entities(ins, ref):
                    c[k]['ann']['policy_uv'][ent] = list(records[k0]['ann']['policy_uv'][ent])
            else:
                c[k]['obj'][ref] = records[k0]['obj'][ref]
    return [('unmodified', records), ('hidden from the start until after the change', a),
            ('hidden around the change', b), ('seen back at the reference after the change', c)]


def selftest(rows, seed):
    rng = random.Random(seed)
    base = collections.Counter()
    caught = collections.Counter()
    by_variant = collections.Counter()
    used = collections.Counter()
    for e, prov in rows:
        rec = load_episode(e)
        ins = e['instruction']
        for vname, recs in variants(ins, rec['records'], {r: tuple(v) for r, v in prov.items()}):
            used['record lists'] += 1
            used['frames'] += len(recs)
            cuts = sorted({0, len(recs) - 1} | {rng.randrange(0, len(recs)) for _ in range(3)})
            out, _ = checks(ins, recs, texts_fn_for(ins, 'mem', LP.PastMemory), rng, cuts)
            base[vname] += sum(out.values())
            for name, (kind, cls) in sorted(mutants().items()):
                out, _ = checks(ins, recs, texts_fn_for(ins, kind, cls), rng, cuts)
                caught[name] += sum(out.values())
                by_variant['%s | %s' % (name, vname)] += sum(out.values())
    res = {'rows': len(rows), 'tasks': len({e['instruction'] for e, _ in rows}), 'used': dict(used),
           'correct generator violations': dict(base), 'caught': dict(caught), 'caught_by_variant': dict(by_variant)}
    res['ok'] = sum(base.values()) == 0 and bool(rows) and all(caught[n] > 0 for n in mutants())
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--release', type=Path, required=True)
    p.add_argument('--records', type=Path, nargs='+', required=True, help='w8 replay record directories (preference order)')
    p.add_argument('--objinfo', type=Path, required=True, help='objinfo replay record directory')
    p.add_argument('--per-task', type=int, default=1000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--procs', type=int, default=6)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--episodes', default='', help='comma list of corpus episode indices (tests)')
    p.add_argument('--selftest', type=int, default=40, metavar='N')
    p.add_argument('--skip-release', action='store_true', help='tests only: no release table (--release may be v5)')
    a = p.parse_args()
    rel = a.release
    m = json.loads((rel / 'manifest.json').read_text())
    episodes = sorted(json.loads((rel / 'episodes.json').read_text()), key=lambda e: e['start'])
    G.update(records=[str(d) for d in a.records], objinfo=str(a.objinfo), seed=a.seed, strings=None, index=None)
    if not a.skip_release:
        G['strings'] = json.loads((rel / 'prompts-PAST.json').read_text())
        G['index'] = np.load(rel / 'prompts-PAST.npy')
    want = {int(x) for x in a.episodes.split(',') if x}
    per, picked = collections.Counter(), []
    for e in episodes:
        if want and e['episode_index'] not in want:
            continue
        if per[e['instruction']] < a.per_task:
            per[e['instruction']] += 1
            picked.append(e)
    tot = collections.Counter()
    for k in ('release:PAST', 'facts:PAST', 'format:PAST', 'history:PAST', 'T-rec:PAST', 'H-rec:hidden:PAST',
              'H-rec:fewpx:PAST', 'H-src:PAST', 'H-src:listed_before_observed:PAST', 'no_exact_record'):
        tot[k] += 0
    examples = []
    table_bad = 0
    if G['strings'] is not None:
        for s in G['strings']:
            try:
                LP.decode('PAST', s)
            except LP.DecodeError:
                table_bad += 1
        tot['release:table strings that do not decode'] += table_bad
        tot['info: table strings decoded'] = len(G['strings'])
    with Pool(a.procs) as pool:
        results = pool.map(audit_one, picked, chunksize=4)
    cand = {}
    per_task = collections.defaultdict(collections.Counter)
    for r in results:
        if r.get('no_exact_record'):
            tot['no_exact_record'] += 1
            continue
        for k, v in r['totals'].items():
            tot[k] += v
            per_task[r['instruction']][k] += v
        examples += r['examples']
        best = cand.get(r['instruction'])
        if r['changes'] and (best is None or r['changes'] > best[0]):
            cand[r['instruction']] = (r['changes'], r['start'], r['episode_index'], r['prov'])
    self_res = None
    if a.selftest:
        eps = {e['episode_index']: e for e in episodes}
        rows = sorted(cand.values(), key=lambda c: (-c[0], c[1]))[:a.selftest]
        self_res = selftest([(eps[c[2]], c[3]) for c in rows], a.seed + 2)
        tot['selftest:failed'] = int(not self_res['ok'])
        print('LADDER_PAST_SELFTEST ' + json.dumps(self_res))
    zero = [k for k in tot if k.startswith(ZERO_KEYS)]
    ok = all(tot[k] == 0 for k in zero) and tot['episodes'] > 0
    out = {'release': str(rel), 'release_gate': m.get('release_gate'), 'ok': ok, 'totals': dict(tot),
           'zero_counters': sorted(zero), 'examples': examples[:30], 'selftest': self_res,
           'per_task': {k: dict(v) for k, v in sorted(per_task.items())},
           'move_px_audit': MOVE_PX_AUDIT, 'move_px_module': LP.MOVE_PX,
           'code_sha256': {'ladder_text_past.py': LP.module_sha256(), 'objinfo_tasks.py': OT.module_sha256(),
                           'audit_ladder_past.py': sha_file(__file__),
                           'w8_libero_text.py': sha_file(HERE / 'w8_libero_text.py'),
                           'ladder_text.py': sha_file(SCRIPTS / 'ladder_text.py')}}
    if MOVE_PX_AUDIT != LP.MOVE_PX:
        out['ok'] = ok = False
        out['problem'] = 'the module threshold differs from the documented one'
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + '\n')
    print(('LADDER_PAST_AUDIT_PASS ' if ok else 'LADDER_PAST_AUDIT_FAIL ') + json.dumps(dict(tot)))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
