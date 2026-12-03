#!/usr/bin/env python3
"""Observability audit of the LIBERO-Mem texts (Context-for-VLA). Same checks and result format as scripts/audit/observability_audit.py
(its Agg / write_result are imported), over the corpus records (lmem_state) and the text code (lmem_text); a release is
built only from a passing result.

Per task x field (progress, memory):
  T      truncation: the texts of frames 0..c computed from records[:c + 1] equal those computed from the full episode
         (cuts: 6 random frames per episode and the last frame).
  H-rec  indistinguishable histories: at every frame where an object is hidden (< 20 px in both cameras) its position,
         projection and relations are replaced by random values (2 trials per episode; the grasp flag is proprioceptive
         and kept); every text of the episode must stay byte-identical.
  H-src  provenance: every value a text uses was observed at or before the frame --
           pos      an object's position comes from a frame where it was visible;
           origin   a start plate was recorded at a frame with the object resting on it (On, not held), both visible;
           pick     a counted pick-up was visible on its PICK_ON frames;
           subgoal  a subgoal the benchmark tracker registered had its object visible at least once in the 6 frames
                    before (the placement was seen), and for a plate goal the plate too;
           cheese   'in the basket' was set at a frame with the cheese visible and inside;
           ident    identity of identical objects (the bowls of T7 / T8, the baskets, every plate): an object never moves
                    more than 2 cm between the last frame it was visible and the next (no unseen swap);
  info   rows with no verdict: frames whose memory is not 'none', frames whose memory fact is not visible in the current
         image (the bowl / bottle off its start plate; a moved bowl; the cheese inside a basket), unique texts.
Usage: python -I scripts/liberomem/lmem_audit.py --corpus <corpus-dir> \
  --out <result.json> [--limit N]
"""
import argparse
import copy
import glob
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'audit'))
import lmem_text as T  # noqa: E402
from observability_audit import Agg, write_result  # noqa: E402

ENV, GEN = 'liberomem', 'lmem_text'
COND = {'progress': 'C[0,5]', 'memory': 'C[0,6]_F[P2]'}
WINDOW = 6
IDENT_M = 0.02


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def vis(rec, o):
    return max(rec['vis'][o]) >= T.VIS_MIN_PX


def texts_of(task_no, scene, records):
    return T.episode_texts(task_no, scene, records)


def check_truncation(agg, task, eid, task_no, scene, recs, full, rng):
    cuts = sorted(set(rng.sample(range(len(recs)), min(6, len(recs))) + [len(recs) - 1]))
    for field in ('progress', 'memory'):
        bad, ex = 0, None
        for c in cuts:
            part = texts_of(task_no, scene, recs[:c + 1])
            for k in range(c + 1):
                if part[k][field] != full[k][field]:
                    bad += 1
                    ex = ex or {'episode': eid, 'cut': c, 'frame': k, 'full': full[k][field], 'cut_text': part[k][field]}
        agg.add(ENV, GEN, COND[field], field, task, 'T', eid, frames=len(recs), units=len(cuts), violations=bad, example=ex)


def perturb(recs, scene, rng):
    out = copy.deepcopy(recs)
    objs = scene['objects']
    rel_all = [tuple(r) for r in scene['rel']]
    for rec in out:
        rel = {tuple(r) for r in rec['rel']}
        for o in objs:
            if vis(rec, o):
                continue
            rec['xyz'][o] = [v + rng.uniform(-0.2, 0.2) for v in rec['xyz'][o]]
            rec['uv'][o] = [rng.uniform(0, 1), rng.uniform(0, 1)]
            for r in rel_all:
                if o in r[1:] and rng.random() < 0.5:
                    rel ^= {r}
        rec['rel'] = [list(r) for r in sorted(rel)]
        # the grasp flag is not perturbed: holding is sensed by the fingers (proprioception), visible or not
    return out


def check_hidden(agg, task, eid, task_no, scene, recs, full, rng):
    hidden_frames = sum(1 for r in recs for o in scene['objects'] if not vis(r, o))
    for trial in range(2):
        alt = texts_of(task_no, scene, perturb(recs, scene, rng))
        for field in ('progress', 'memory'):
            bad = [k for k in range(len(recs)) if alt[k][field] != full[k][field]]
            ex = None
            if bad:
                k = bad[0]
                ex = {'episode': eid, 'trial': trial, 'frame': k, 'orig': full[k][field], 'perturbed': alt[k][field]}
            agg.add(ENV, GEN, COND[field], field, task, 'H-rec', eid, frames=len(recs), units=hidden_frames,
                    violations=len(bad), example=ex)


def check_sources(agg, task, eid, task_no, scene, recs, rng):
    mem = T.Memory(task_no, scene)
    counts = {'pos': [0, 0, None], 'origin': [0, 0, None], 'pick': [0, 0, None], 'subgoal': [0, 0, None],
              'cheese': [0, 0, None]}

    def tally(kind, ok, ex):
        c = counts[kind]
        c[0] += 1
        if not ok:
            c[1] += 1
            c[2] = c[2] or ex

    seen_origin, seen_pick, seen_sat, seen_cheese = set(), set(), 0, None
    for k, rec in enumerate(recs):
        mem.update(rec)
        prov = mem.provenance()
        wrong = [(o, kk) for o, kk in prov['uv_seen'].items() if kk > k or not vis(recs[kk], o)]
        tally('pos', not wrong, {'episode': eid, 'frame': k, 'sources': wrong[:3]} if wrong else None)
        for o, (p, kk) in prov['origin'].items():
            if o in seen_origin:
                continue
            seen_origin.add(o)
            r0 = recs[kk]
            ok = kk <= k and vis(r0, o) and vis(r0, p) and ['on', o, p] in r0['rel'] and o not in r0['held']
            tally('origin', ok, {'episode': eid, 'object': o, 'plate': p, 'frame': kk})
        for o, ks in prov['picks'].items():
            for kk in ks:
                if (o, kk) in seen_pick:
                    continue
                seen_pick.add((o, kk))
                ok = kk <= k and all(vis(recs[j], o) for j in range(max(0, kk - T.PICK_ON + 1), kk + 1))
                tally('pick', ok, {'episode': eid, 'object': o, 'frame': kk})
        while seen_sat < len(prov['sat_k']):
            kk = prov['sat_k'][seen_sat]
            goal = mem.sat[seen_sat]
            subj, target = goal[1], goal[2]
            target_obj = next((x for x in scene['objects'] if target == x or target.startswith(x + '_')), None)
            win = range(max(0, kk - WINDOW), kk + 1)
            ok = any(vis(recs[j], subj) for j in win)
            if target_obj is not None:
                ok = ok and any(vis(recs[j], target_obj) for j in win)
            tally('subgoal', ok, {'episode': eid, 'subgoal': goal, 'frame': kk})
            seen_sat += 1
        if mem.family == 'basket' and prov.get('cheese_in') and prov['cheese_in'] != seen_cheese:
            seen_cheese = prov['cheese_in']
            b, kk = prov['cheese_in']
            r0 = recs[kk]
            ok = vis(r0, T.CHEESE) and ['in', T.CHEESE, b + '_contain_region'] in r0['rel']
            tally('cheese', ok, {'episode': eid, 'basket': b, 'frame': kk})
    for kind, (units, bad, ex) in counts.items():
        if units:
            for field in ('progress',) if kind in ('pick', 'subgoal') else ('memory',):
                agg.add(ENV, GEN, COND[field], field, task, 'H-src:' + kind, eid, frames=len(recs), units=units,
                        violations=bad, example=ex)
    # identity continuity of identical objects
    ident = [o for o in scene['objects'] if o.startswith('plate_') or o.startswith('basket_')
             or (mem.family == 'move' and o.startswith('akita_black_bowl_'))]
    units = bad = 0
    ex = None
    for o in ident:
        last = None
        for k, rec in enumerate(recs):
            if vis(rec, o):
                if last is not None and last[0] < k - 1:
                    units += 1
                    d = math.sqrt(sum((a - b) ** 2 for a, b in zip(rec['xyz'][o], last[1])))
                    if d > IDENT_M:
                        bad += 1
                        ex = ex or {'episode': eid, 'object': o, 'hidden_from': last[0] + 1, 'to': k - 1, 'moved_m': round(d, 3)}
                last = (k, rec['xyz'][o])
    agg.add(ENV, GEN, COND['memory'], 'memory', task, 'H-src:ident', eid, frames=len(recs), units=units, violations=bad,
            example=ex)


def info(agg, task, eid, task_no, scene, recs, full):
    fam = T.FAMILY[task_no]
    non_none = sum(1 for t in full if t['memory'] != 'none')
    agg.add(ENV, GEN, COND['memory'], 'memory', task, 'info:memory-not-none', eid, frames=len(recs), units=non_none,
            info=True)
    hidden_fact = 0
    mem = T.Memory(task_no, scene)
    for rec in recs:
        mem.update(rec)
        rel = {tuple(r) for r in rec['rel']}
        if fam == 'back':
            o = T.SUBJECT[task_no]
            if o in mem.origin and ('on', o, mem.origin[o][0]) not in rel:
                hidden_fact += 1
        elif fam == 'move':
            if any(o in mem.origin and ('on', o, mem.origin[o][0]) not in rel for o in mem.bowls):
                hidden_fact += 1
        elif mem.cheese_in is not None and not vis(rec, T.CHEESE):
            hidden_fact += 1
    agg.add(ENV, GEN, COND['memory'], 'memory', task, 'info:fact-not-in-current-image', eid, frames=len(recs),
            units=hidden_fact, info=True)
    agg.add(ENV, GEN, COND['progress'], 'progress', task, 'info:progress-states', eid, frames=len(recs),
            units=len({t['progress'] for t in full}), info=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--corpus', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=20261101)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--only-success', action='store_true', default=True)
    a = p.parse_args()
    import h5py
    rng = random.Random(a.seed)
    agg = Agg()
    paths = sorted(glob.glob(str(a.corpus / 'episodes' / 'episode_*.h5')))
    n = skipped = 0
    for path in paths:
        receipt = Path(path).with_suffix('.json')
        if not receipt.exists():
            skipped += 1
            continue
        r = json.loads(receipt.read_text())
        if a.only_success and not r['success']:
            skipped += 1
            continue
        with h5py.File(path, 'r') as h:
            recs = [json.loads(x) for x in h['context_json'][()]]
            scene = json.loads(h.attrs['scene_json'])
        task_no, eid = int(r['task_no']), int(r['episode_index'])
        task = 'T%d' % task_no
        full = texts_of(task_no, scene, recs)
        check_truncation(agg, task, eid, task_no, scene, recs, full, rng)
        check_hidden(agg, task, eid, task_no, scene, recs, full, rng)
        check_sources(agg, task, eid, task_no, scene, recs, rng)
        info(agg, task, eid, task_no, scene, recs, full)
        n += 1
        if n % 100 == 0:
            print('lmem-audit: %d episodes' % n, flush=True)
        if a.limit and n >= a.limit:
            break
    meta = {'version': 'lmem-audit-v1', 'corpus': str(a.corpus.resolve()), 'episodes': n, 'skipped': skipped,
            'corpus_identity_sha256': sha_file(a.corpus / 'identity.json'), 'lmem_text_sha256': T.module_sha256(),
            'lmem_text_version': T.VERSION, 'vis_min_px': T.VIS_MIN_PX, 'seed': a.seed,
            'audit_sha256': sha_file(__file__)}
    write_result(a.out, meta, agg)


if __name__ == '__main__':
    main()
