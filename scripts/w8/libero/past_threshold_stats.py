#!/usr/bin/env python3
"""Movement-threshold evidence for the LIBERO past-observation text PAST = C[0,6]_F[P2] (Context-for-VLA, 2026-11-16;
project notes). Read-only over the release's replay records; system python3 (numpy not needed).

For every corpus demo (the w8 replay record v5 was built from: front-image projections policy_uv and segmentation counts
'vis' per goal entity, every frame equal to the corpus) and every movable task object (objinfo_tasks kind 'object'), with the
PAST conventions (ladder_text_past: a position = the STXY pixel <row, col> = round(v * 255), round(u * 255) of the policy's
256 x 256 front image; an object is observed when its mask covers >= 20 px in the front or the wrist camera):
  anchor        the pixel of the first frame the object is observed (and whether it is inside the front image)
  untouched     the largest displacement from the anchor over the observed frames BEFORE the gripper first comes within
                NEAR_M of the object (world distance gripper - object centre): settling, nudges by other objects, the
                projection's own rounding -- displacements a movement threshold must NOT report
  moved         the displacement from the anchor at the last observed frame, for the objects the task moves (the subject of
                a goal whose predicate holds at the end) -- displacements a movement threshold MUST report
  destinations  the largest displacement over all observed frames of an object that is only a goal's destination (a plate,
                the basket, a bowl that receives the cheese): nudges while something is put on / in it
  scale         pixels per centimetre of horizontal travel on the table (moved objects: pixel / world-xy displacement)
  latency       per candidate threshold: frames from the first frame the object is >= 1 cm above its anchor height (lifted)
                to the first observed frame beyond the threshold (median, p90), and the share of moved objects never reported
Prints one JSON; --out writes it.
  /usr/bin/python3 scripts/w8/libero/past_threshold_stats.py --out logs/past-20261116/threshold-stats.json [--procs 6]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import gzip
import json
import math
from multiprocessing import Pool
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))
import ladder_text as lt  # noqa: E402
import objinfo_tasks as OT  # noqa: E402
import w8_libero_text as T  # noqa: E402

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
SOURCE = ROOT / 'datasets/ladder-20260926-v5'
NEAR_M = 0.08
LIFT_M = 0.01
CANDIDATES = (2, 3, 4, 5, 6, 8, 10, 12, 16, 20)


def pix(uv):
    return int(round(float(uv[1]) * 255)), int(round(float(uv[0]) * 255))


def exact(r):
    return r.get('error') is None and all(r.get(k, '0/1').split('/')[0] == r.get(k, '0/1').split('/')[1]
                                          for k in ('ann_match', 'state_match', 'image_match'))


def one(job):
    e, dirs = job
    rec = None
    for d in dirs:
        p = Path(d) / ('episode_%06d.w8.json.gz' % e['episode_index'])
        if p.is_file():
            r = json.loads(gzip.decompress(p.read_bytes()))
            if exact(r) and r['frames'] == e['frames']:
                rec = r
                break
    if rec is None:
        return {'episode_index': e['episode_index'], 'error': 'no exact record'}
    ins = e['instruction']
    goals = lt.TASKS[ins][3]
    subjects = {g[1] for g in goals if len(g) == 3}
    final_pred = rec['records'][-1]['ann']['current_predicates']
    moved_subjects = {g[1] for g, ok in zip(goals, final_pred) if len(g) == 3 and ok}
    out = {'episode_index': e['episode_index'], 'instruction': ins, 'objects': []}
    for ref in OT.TASK_REFS[ins]:
        if OT.REFS[ref][1] != 'object':
            continue
        ent = OT.VIS_ENTITY[ins][ref]
        recs = rec['records']
        k0 = next((k for k, f in enumerate(recs) if T.visible(f, ent)), None)
        row = {'ref': ref, 'entity': ent, 'role': 'subject' if ent in subjects else 'destination',
               'moved_by_task': ent in moved_subjects, 'anchor_k': k0}
        if k0 is None:
            out['objects'].append(row)
            continue
        a = pix(recs[k0]['ann']['policy_uv'][ent])
        row['anchor_in_image'] = T.in_image(recs[k0], ent)
        z0 = float(recs[k0]['ann']['world_xyz'][ent][2])
        xy0 = [float(v) for v in recs[k0]['ann']['world_xyz'][ent][:2]]
        touched = None
        lifted = None
        untouched_max = 0.0
        all_max = 0.0
        first_over = {}
        last = None
        for k in range(k0, len(recs)):
            f = recs[k]
            xyz = [float(v) for v in f['ann']['world_xyz'][ent]]
            if touched is None and math.dist(xyz, [float(v) for v in f['eef_world']]) < NEAR_M:
                touched = k
            if lifted is None and xyz[2] - z0 >= LIFT_M:
                lifted = k
            if not T.visible(f, ent):
                continue
            p = pix(f['ann']['policy_uv'][ent])
            d = math.hypot(p[0] - a[0], p[1] - a[1])
            all_max = max(all_max, d)
            if touched is None:
                untouched_max = max(untouched_max, d)
            for c in CANDIDATES:
                if c not in first_over and d > c:
                    first_over[c] = k
            last = (k, d, xyz)
        row.update(untouched_max=round(untouched_max, 3), all_max=round(all_max, 3), touched_k=touched, lifted_k=lifted,
                   first_over={str(c): v for c, v in first_over.items()})
        if last is not None:
            k, d, xyz = last
            row.update(final_k=k, final_d=round(d, 3),
                       final_world_cm=round(100 * math.hypot(xyz[0] - xy0[0], xyz[1] - xy0[1]), 2))
        out['objects'].append(row)
    return out


def q(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    return xs[min(len(xs) - 1, max(0, int(math.ceil(p * len(xs))) - 1))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--procs', type=int, default=6)
    a = ap.parse_args()
    m = json.loads((SOURCE / 'manifest.json').read_text())
    dirs = m['v5_replay']['dirs_in_preference_order']
    eps = sorted(json.loads((SOURCE / 'episodes.json').read_text()), key=lambda e: e['start'])
    with Pool(a.procs) as pool:
        rows = pool.map(one, [(e, dirs) for e in eps], chunksize=8)
    errors = [r for r in rows if r.get('error')]
    objs = [o for r in rows if not r.get('error') for o in r['objects']]
    seen = [o for o in objs if o['anchor_k'] is not None]
    untouched = [o['untouched_max'] for o in seen]
    dest = [o['all_max'] for o in seen if o['role'] == 'destination']
    moved = [o for o in seen if o['moved_by_task'] and 'final_d' in o]
    moved_d = [o['final_d'] for o in moved]
    scale = [o['final_d'] / o['final_world_cm'] for o in moved if o.get('final_world_cm', 0) >= 5]
    per_c = {}
    for c in CANDIDATES:
        lat = [o['first_over'][str(c)] - o['lifted_k'] for o in moved if o.get('lifted_k') is not None
               and str(c) in o['first_over'] and o['first_over'][str(c)] >= o['lifted_k']]
        early = sum(1 for o in moved if o.get('lifted_k') is not None and str(c) in o['first_over']
                    and o['first_over'][str(c)] < o['lifted_k'])
        per_c[str(c)] = {
            'untouched_objects_over': sum(1 for x in untouched if x > c),
            'destination_objects_over': sum(1 for x in dest if x > c),
            'moved_objects_final_not_over': sum(1 for x in moved_d if not x > c),
            'moved_objects_never_reported': sum(1 for o in moved if str(c) not in o['first_over']),
            'reported_before_lift': early,
            'latency_frames_from_lift_median': q(lat, 0.5), 'latency_frames_from_lift_p90': q(lat, 0.9)}
    by_task_dest = collections.defaultdict(list)
    for r in rows:
        for o in r.get('objects', []):
            if o.get('role') == 'destination' and o.get('anchor_k') is not None:
                by_task_dest[r['instruction'] + ' | ' + o['ref']].append(o['all_max'])
    res = {'episodes': len(rows), 'errors': len(errors), 'objects': len(objs), 'objects_observed': len(seen),
           'objects_never_observed': len(objs) - len(seen),
           'anchors_outside_front_image': sum(1 for o in seen if not o.get('anchor_in_image')),
           'anchor_frame_after_0': sum(1 for o in seen if o['anchor_k'] > 0),
           'near_m': NEAR_M, 'lift_m': LIFT_M,
           'untouched_max_px': {'n': len(untouched), 'p50': q(untouched, .5), 'p99': q(untouched, .99),
                                'p999': q(untouched, .999), 'max': max(untouched) if untouched else None},
           'destination_max_px': {'n': len(dest), 'p50': q(dest, .5), 'p90': q(dest, .9), 'p99': q(dest, .99),
                                  'max': max(dest) if dest else None},
           'moved_final_px': {'n': len(moved_d), 'min': min(moved_d) if moved_d else None, 'p01': q(moved_d, .01),
                              'p05': q(moved_d, .05), 'p50': q(moved_d, .5)},
           'px_per_cm_on_table': {'n': len(scale), 'p10': q(scale, .1), 'p50': q(scale, .5), 'p90': q(scale, .9)},
           'per_threshold': per_c,
           'destination_max_px_by_task_ref_top': sorted(((max(v), k, len(v)) for k, v in by_task_dest.items()),
                                                        reverse=True)[:12],
           'moved_smallest': sorted(((o['final_d'], o['ref']) for o in moved))[:8],
           'untouched_largest': sorted(((o['untouched_max'], o['ref']) for o in seen), reverse=True)[:8]}
    print(json.dumps(res, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({'summary': res, 'rows': rows}, indent=1) + '\n')


if __name__ == '__main__':
    main()
