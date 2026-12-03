#!/usr/bin/env python3
"""Score part-2 VLM perception outputs against the simulator labels (Context-for-VLA, 2026-10-26).

Inputs: one or more outputs.jsonl of scripts/part2/vlm_generate.py and the frames files they were made from
(scripts/part2/vlm_frames.py). Per frame, predictions are matched to the visible ground-truth objects of the same label
(vocabulary prompts: exact label; --novocab: a predicted name matches a label when it contains the label's colour and
type word or a synonym) by minimum-cost assignment on pixel distance in the main (front / agentview) image; objects visible
only in the wrist camera match point-less entries.
Readouts (overall and by env, task, category, object kind, visible-pixel bin of the main camera):
  point error   Euclidean distance (px of the 256 x 256 main image) between a matched prediction and the simulator's
                projection of the object's reference point: median, mean, p90, share within 2 / 5 / 10 / 20 / 40 px
  detection     recall of visible objects (any camera), precision of the entries, label-count errors
  covered       hidden objects (segmentation < 20 px in both cameras, e.g. a cube under a container) reported anyway
  held          per frame: the set of held labels equal to the simulator's (frames holding something / nothing apart)
  pressed       per visible button (matched): pressed / not pressed accuracy
  highlighted   PickHighlight frames: highlighted labels, precision / recall
  in, state     LIBERO rows with the v2 fields (vlm_frames.py libero-relabel), per matched object: the reported 'in'
                equal to the simulator's (null included), and for the objects with a state the reported state equal
  events       per episode, counted from the scored frames in time order like a harness would: button presses (rising
                edges of 'some button pressed'), pick-ups (rising edges of 'holding something'); counts equal to the
                simulator's on the same frames
RoboCasa365 rows (env CASA, 2026-11-03; vlm_sft_data.casa_row puts the target on the row) are scored from the answer
text (objects and fixtures; vlm_schema.parse_output keeps objects only): objects as above with points in the left
camera panel, 'held' per frame, 'in' and 'size' per matched object; fixtures by label (fx_recall, fx_precision) and
state per stated fixture (fx_state_acc). Objects whose label is one of the row's 'oov' words (a validation word the
training vocabulary never had, so the prompt never lists it) are left out of every closed-set count and counted as
oov_gt.
Usage: vlm_score.py --frames F1.jsonl[,F2.jsonl] --outputs O1.jsonl[,O2.jsonl] [--novocab] --out report.json
"""
import argparse
import collections
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vlm_schema as vs  # noqa: E402

PX_BINS = [(20, 50), (50, 100), (100, 200), (200, 500), (500, 10 ** 9)]
WITHIN = (2, 5, 10, 20, 40)
SYNONYMS = {'container': ('container', 'cup', 'bin', 'box', 'bucket', 'mug', 'can', 'canister', 'jar', 'lid'),
            'cube': ('cube', 'block', 'box'), 'button': ('button',), 'target': ('target', 'disk', 'disc', 'circle', 'pad',
                                                                                    'marker', 'plate', 'ring'),
            'peg': ('peg', 'stick', 'rod', 'bar'), 'stick': ('stick', 'pole', 'rod', 'cylinder'),
            'box with a hole': ('box', 'hole'), 'board with a hole': ('board', 'bin', 'hole', 'tray')}


def assign(cost):
    """Minimum-cost assignment of a rectangular cost matrix (list of lists) -> [(i, j)]; scipy when available."""
    if not cost or not cost[0]:
        return []
    try:
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(cost)
        return list(zip(r.tolist(), c.tolist()))
    except ImportError:
        pairs = sorted((cost[i][j], i, j) for i in range(len(cost)) for j in range(len(cost[0])))
        used_i, used_j, out = set(), set(), []
        for _, i, j in pairs:
            if i not in used_i and j not in used_j:
                used_i.add(i)
                used_j.add(j)
                out.append((i, j))
        return out


def label_match(pred, gt_label, novocab):
    if not novocab:
        return pred == gt_label
    words = pred.replace('-', ' ').split()
    colours = ('red', 'green', 'blue', 'yellow', 'white', 'black', 'purple', 'orange')
    gt_words = gt_label.split()
    gt_colour = next((w for w in gt_words if w in colours), None)
    head = gt_label if gt_label in SYNONYMS else gt_words[-1]
    syn = SYNONYMS.get(head, (head,))
    if gt_colour and gt_colour not in words:
        return False
    if not gt_colour and any(w in colours for w in words) and head == 'cube':
        return False
    return any(s in words for s in syn) or (not novocab and pred == gt_label)


class Acc:
    def __init__(self):
        self.err = []
        self.c = collections.Counter()

    def report(self):
        e = sorted(self.err)
        out = dict(self.c)
        if e:
            out.update(point_n=len(e), point_median=round(e[len(e) // 2], 2), point_mean=round(sum(e) / len(e), 2),
                       point_p90=round(e[min(len(e) - 1, int(0.9 * len(e)))], 2),
                       **{'within_%d' % w: round(100.0 * sum(x <= w for x in e) / len(e), 1) for w in WITHIN})
        if self.c['gt_visible']:
            out['recall'] = round(100.0 * self.c['matched'] / self.c['gt_visible'], 1)
        if self.c['pred_entries']:
            out['precision'] = round(100.0 * self.c['matched'] / self.c['pred_entries'], 1)
        if self.c['gt_hidden']:
            out['covered_reported_pct'] = round(100.0 * self.c['hidden_reported'] / self.c['gt_hidden'], 1)
        for k in ('held', 'pressed', 'highlight', 'in', 'state', 'size', 'fx_state'):
            if self.c[k + '_n']:
                out[k + '_acc'] = round(100.0 * self.c[k + '_ok'] / self.c[k + '_n'], 1)
        for k in ('held_some', 'held_none'):
            if self.c[k + '_n']:
                out[k + '_acc'] = round(100.0 * self.c[k + '_ok'] / self.c[k + '_n'], 1)
        if self.c['frames']:
            out['parse_fail_pct'] = round(100.0 * self.c['parse_fail'] / self.c['frames'], 1)
        if self.c['fx_gt']:
            out['fx_recall'] = round(100.0 * self.c['fx_matched'] / self.c['fx_gt'], 1)
        if self.c['fx_pred']:
            out['fx_precision'] = round(100.0 * self.c['fx_matched'] / self.c['fx_pred'], 1)
        return out


def px_bin(px):
    for lo, hi in PX_BINS:
        if lo <= px < hi:
            return '%d-%s' % (lo, hi if hi < 10 ** 9 else 'inf')
    return '<20'


def score_frame(row, rec, novocab, accs):
    """Updates the accumulators of every key this frame belongs to; returns the per-frame summary for the events."""
    keys = ['all', 'env:' + row['env'], 'task:' + row['task'], 'cat:%s/%s' % (row['env'], row['category'])]
    ents = rec.get('entries')
    for k in keys:
        accs[k].c['frames'] += 1
    if ents is None:
        for k in keys:
            accs[k].c['parse_fail'] += 1
        ents = []
    layout = row['layout']
    preds = []
    for e in ents:
        rc = vs.xy_to_rc(e['point'], layout) if e['point'] is not None else None
        preds.append(dict(e, rc=rc))
    used = set()
    gts = row['objects']
    labels = sorted({o['label'] for o in gts})
    frame_held_pred, frame_held_gt = set(), set(o['label'] for o in gts if o['grasped'] and (o['vis'][0] or o['vis'][1]))
    for lab in labels:
        g_vis = [o for o in gts if o['label'] == lab and (o['vis'][0] or o['vis'][1])]
        g_hid = [o for o in gts if o['label'] == lab and not (o['vis'][0] or o['vis'][1])]
        p_idx = [j for j, p in enumerate(preds) if j not in used and label_match(p['label'], lab, novocab)]
        # cost: distance when both have main-image points; a point-less GT (wrist only) prefers a point-less entry
        cost = []
        for o in g_vis:
            rowc = []
            for j in p_idx:
                p = preds[j]
                if o['rc'] is not None and p['rc'] is not None:
                    rowc.append(math.hypot(o['rc'][0] - p['rc'][0], o['rc'][1] - p['rc'][1]))
                elif o['rc'] is None and p['rc'] is None:
                    rowc.append(0.0)
                else:
                    rowc.append(300.0)
            cost.append(rowc)
        pairs = assign(cost) if p_idx and g_vis else []
        matched_p = set()
        for i, jj in pairs:
            o, j = g_vis[i], p_idx[jj]
            p = preds[j]
            matched_p.add(j)
            used.add(j)
            kinds = ['kind:%s/%s' % (row['env'], o['kind'])]
            if o['rc'] is not None:
                kinds.append('px:%s' % px_bin(o['px'][0]))
            for k in keys + kinds:
                a = accs[k]
                a.c['matched'] += 1
                if o['rc'] is not None and p['rc'] is not None:
                    a.err.append(math.hypot(o['rc'][0] - p['rc'][0], o['rc'][1] - p['rc'][1]))
                elif o['rc'] is not None:
                    a.c['matched_without_point'] += 1
                if o['kind'] == 'button':
                    a.c['pressed_n'] += 1
                    a.c['pressed_ok'] += int(bool(p.get('pressed')) == bool(row['state']['buttons'].get(o['key'], False)))
                if row['env'] == 'MME' and row['task'] == 'PickHighlight' and o['kind'] == 'cube':
                    a.c['highlight_n'] += 1
                    a.c['highlight_ok'] += int(bool(p.get('highlighted')) == (o['key'] in row['state']['highlighted']))
                if 'in' in o:
                    a.c['in_n'] += 1
                    a.c['in_ok'] += int((p.get('in') or None) == (o['in'] or None))
                if o.get('state'):
                    a.c['state_n'] += 1
                    a.c['state_ok'] += int(p.get('state') == o['state'])
            if p.get('held'):
                frame_held_pred.add(lab)
        for o in g_vis:
            for k in keys + ['kind:%s/%s' % (row['env'], o['kind'])] + (['px:%s' % px_bin(o['px'][0])] if o['rc'] else []):
                accs[k].c['gt_visible'] += 1
        extra = [j for j in p_idx if j not in matched_p]
        for j in extra:
            used.add(j)
            if preds[j].get('held'):
                frame_held_pred.add(lab)
        for k in keys:
            accs[k].c['pred_entries'] += len(matched_p) + len(extra)
            accs[k].c['label_count_err'] += abs(len(g_vis) - len(matched_p) - len(extra))
        if g_hid:
            for k in keys + ['kind:%s/%s' % (row['env'], g_hid[0]['kind'])]:
                accs[k].c['gt_hidden'] += len(g_hid)
                accs[k].c['hidden_reported'] += min(len(g_hid), len(extra))
    stray = [p for j, p in enumerate(preds) if j not in used]
    for k in keys:
        accs[k].c['pred_entries'] += len(stray)
        accs[k].c['stray_entries'] += len(stray)
        a = accs[k]
        a.c['held_n'] += 1
        a.c['held_ok'] += int(frame_held_pred == frame_held_gt)
        sub = 'held_some' if frame_held_gt else 'held_none'
        a.c[sub + '_n'] += 1
        a.c[sub + '_ok'] += int(frame_held_pred == frame_held_gt)
    gt_pressed = any(row['state']['buttons'].values()) if row['state']['buttons'] else None
    pred_pressed = any(bool(p.get('pressed')) for p in preds if p['label'] == 'button') if gt_pressed is not None else None
    return {'held_gt': bool(frame_held_gt), 'held_pred': bool(frame_held_pred), 'pressed_gt': gt_pressed,
            'pressed_pred': pred_pressed}


CASA_LAYOUT = {'size': [256, 768], 'panels': [{'camera': 'left', 'box': [0, 0, 256, 256]}]}


def _low(v):
    return v.strip().lower() if isinstance(v, str) and v.strip() else None


def parse_casa(text):
    """RoboCasa365 answer text -> {'objects': [...], 'fixtures': [...]}, or None when no such JSON object is in it."""
    if text is None:
        return None
    t = text.split('</think>')[-1]
    start = t.find('{')
    dec = json.JSONDecoder()
    for i in range(max(0, start), len(t)):
        if t[i] != '{':
            continue
        try:
            obj, _ = dec.raw_decode(t[i:])
        except ValueError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get('objects'), list):
            objs, fxs = [], []
            for e in obj['objects']:
                if isinstance(e, dict) and isinstance(e.get('label'), str):
                    pt = e.get('point')
                    ok = isinstance(pt, (list, tuple)) and len(pt) == 2 and all(isinstance(v, (int, float)) and
                                                                                math.isfinite(v) for v in pt)
                    objs.append({'label': e['label'].strip().lower(), 'point': pt if ok else None,
                                 'held': bool(e.get('held', False)), 'in': _low(e.get('in')), 'size': _low(e.get('size'))})
            for e in obj.get('fixtures') or []:
                if isinstance(e, dict) and isinstance(e.get('label'), str):
                    st = e.get('state')
                    fxs.append({'label': e['label'].strip().lower(),
                                'state': json.dumps(st, sort_keys=True) if isinstance(st, (dict, list)) else _low(st)})
            return {'objects': objs, 'fixtures': fxs}
    return None


def score_casa_frame(row, rec, accs):
    keys = ['all', 'env:CASA', 'task:' + row['task'], 'cat:CASA/%s' % (row.get('category') or row['task'])]
    for k in keys:
        accs[k].c['frames'] += 1
    out = parse_casa(rec.get('text'))
    if out is None:
        for k in keys:
            accs[k].c['parse_fail'] += 1
        out = {'objects': [], 'fixtures': []}
    layout = row.get('layout') or CASA_LAYOUT
    oov = set(row.get('oov') or [])
    gts = [dict(g, rc=vs.xy_to_rc(g['point'], layout) if g.get('point') else None) for g in row['target']['objects']]
    preds = [dict(p, rc=vs.xy_to_rc(p['point'], layout) if p['point'] is not None else None) for p in out['objects']]
    used, held_pred = set(), set()
    held_gt = {g['label'] for g in gts if g.get('held') and g['label'] not in oov}
    for lab in sorted({g['label'] for g in gts}):
        g_vis = [g for g in gts if g['label'] == lab]
        if lab in oov:
            for k in keys:
                accs[k].c['oov_gt'] += len(g_vis)
            continue
        p_idx = [j for j, p in enumerate(preds) if j not in used and p['label'] == lab]
        cost = [[math.hypot(g['rc'][0] - preds[j]['rc'][0], g['rc'][1] - preds[j]['rc'][1])
                 if g['rc'] is not None and preds[j]['rc'] is not None else
                 (0.0 if g['rc'] is None and preds[j]['rc'] is None else 300.0) for j in p_idx] for g in g_vis]
        pairs = assign(cost) if p_idx and g_vis else []
        matched = set()
        for i, jj in pairs:
            g, j = g_vis[i], p_idx[jj]
            p = preds[j]
            matched.add(j)
            used.add(j)
            for k in keys:
                a = accs[k]
                a.c['matched'] += 1
                if g['rc'] is not None and p['rc'] is not None:
                    a.err.append(math.hypot(g['rc'][0] - p['rc'][0], g['rc'][1] - p['rc'][1]))
                elif g['rc'] is not None:
                    a.c['matched_without_point'] += 1
                a.c['in_n'] += 1
                a.c['in_ok'] += int((p.get('in') or None) == (g.get('in') or None))
                if g.get('size'):
                    a.c['size_n'] += 1
                    a.c['size_ok'] += int(p.get('size') == g['size'])
        extra = [j for j in p_idx if j not in matched]
        used.update(extra)
        held_pred.update(lab for j in list(matched) + extra if preds[j]['held'])
        for k in keys:
            accs[k].c['gt_visible'] += len(g_vis)
            accs[k].c['pred_entries'] += len(matched) + len(extra)
            accs[k].c['label_count_err'] += abs(len(g_vis) - len(matched) - len(extra))
    stray = [p for j, p in enumerate(preds) if j not in used and p['label'] not in oov]
    held_pred.update(p['label'] for p in stray if p['held'])
    gfx = collections.Counter(f['label'] for f in row['target']['fixtures'])
    pfx = collections.Counter(f['label'] for f in out['fixtures'])
    pstate = collections.defaultdict(list)
    for f in out['fixtures']:
        pstate[f['label']].append(f['state'])
    for k in keys:
        a = accs[k]
        a.c['pred_entries'] += len(stray)
        a.c['stray_entries'] += len(stray)
        a.c['held_n'] += 1
        a.c['held_ok'] += int(held_pred == held_gt)
        sub = 'held_some' if held_gt else 'held_none'
        a.c[sub + '_n'] += 1
        a.c[sub + '_ok'] += int(held_pred == held_gt)
        a.c['fx_gt'] += sum(gfx.values())
        a.c['fx_pred'] += sum(pfx.values())
        a.c['fx_matched'] += sum((gfx & pfx).values())
    left = {lab: list(v) for lab, v in pstate.items()}
    for f in row['target']['fixtures']:
        if f.get('state') is None:
            continue
        want = json.dumps(f['state'], sort_keys=True) if isinstance(f['state'], (dict, list)) else _low(f['state'])
        got = want in left.get(f['label'], [])
        if got:
            left[f['label']].remove(want)
        for k in keys:
            accs[k].c['fx_state_n'] += 1
            accs[k].c['fx_state_ok'] += int(got)
    return {'held_gt': bool(held_gt), 'held_pred': bool(held_pred), 'pressed_gt': None, 'pressed_pred': None}


def rising(seq):
    n, prev = 0, False
    for v in seq:
        if v and not prev:
            n += 1
        prev = bool(v)
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--frames', required=True)
    ap.add_argument('--outputs', required=True)
    ap.add_argument('--novocab', action='store_true')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows = {}
    for f in a.frames.split(','):
        for line in open(f):
            r = json.loads(line)
            rows[r['id']] = r
    recs = {}
    for f in a.outputs.split(','):
        for line in open(f):
            r = json.loads(line)
            if 'text' in r:
                recs[r['id']] = r
    accs = collections.defaultdict(Acc)
    per_ep = collections.defaultdict(list)
    missing = 0
    for fid, rec in recs.items():
        row = rows.get(fid)
        if row is None:
            missing += 1
            continue
        s = score_casa_frame(row, rec, accs) if row['env'] == 'CASA' else score_frame(row, rec, a.novocab, accs)
        per_ep[(row['env'], row['task'], row['episode_id'])].append((row['frame'], s))
    ev = collections.defaultdict(collections.Counter)
    for (env, task, ep), lst in per_ep.items():
        lst.sort()
        for key in ('pressed', 'held'):
            g = [s[key + '_gt'] for _, s in lst]
            if any(x is None for x in g):
                continue
            p = [s[key + '_pred'] for _, s in lst]
            ng, np_ = rising(g), rising(p)
            for k in ('all', 'env:' + env, 'task:' + task):
                ev[k][key + '_episodes'] += 1
                ev[k][key + '_count_equal'] += int(ng == np_)
                ev[k][key + '_count_abs_err'] += abs(ng - np_)
                ev[k][key + '_gt_events'] += ng
    report = {'frames_scored': sum(len(v) for v in per_ep.values()), 'outputs_without_frame': missing,
              'novocab': a.novocab, 'schema': vs.VERSION,
              'groups': {k: v.report() for k, v in sorted(accs.items())},
              'events': {k: dict(v, **{kk[:-len('_episodes')] + '_count_equal_pct':
                                       round(100.0 * v[kk.replace('_episodes', '_count_equal')] / v[kk], 1)
                                       for kk in list(v) if kk.endswith('_episodes') and v[kk]})
                         for k, v in sorted(ev.items())}}
    Path(a.out).write_text(json.dumps(report, indent=1) + '\n')
    g = report['groups'].get('all', {})
    print(json.dumps({k: g.get(k) for k in ('frames', 'point_n', 'point_median', 'point_p90', 'within_5', 'within_10',
                                             'within_20', 'recall', 'precision', 'covered_reported_pct', 'held_acc',
                                             'pressed_acc', 'in_acc', 'state_acc', 'size_acc', 'fx_recall',
                                             'fx_state_acc', 'oov_gt', 'parse_fail_pct')}))


if __name__ == '__main__':
    main()
