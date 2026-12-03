#!/usr/bin/env python3
"""Predicted RoboCasa365 success gains of the corrected texts, from V_extra (2026-11-01). Dev host, CPU, seconds.

Written before any readout of the v24 contents (cpu_job.py set v24, ipc-cpu-55) and before the retrained pi0.5 / Hy-VLA
runs and the C9 / C10-C12 runs are evaluated, so the rule below is fixed ahead of the numbers it is applied to:
  - V_extra(C) = CE(B, R) - CE(B, R, T_C), R the family's RoboCasa C[0] features (100 % seed 0; the 25 % checkpoint
    for the 25 % arm), on two label sets: sum3 = target_delta + move + events_left (the I_feat labels) and
    td+move = target_delta + move (where to go next and how to move, without the count of grasps left);
  - calibration on RoboMME, per family and label set: success gain (feat-table d_success, 100 % seed 0) against the
    same V_extra beyond the family's RoboMME C[0] features, a slope through the origin over every single-content
    cell that has both (content-cpu-extra-s);
  - prediction: gain = slope x V_extra; call 'gain' at +4 points or more, 'within ±4' below (the RoboCasa365 bound
    of 'no difference'), 'loss' at -4 or less.
Known blind spots, stated before the numbers: memory decisions are not among the labels (on RoboMME the memory texts
have V_extra about 0 yet gain up to +29 points for pi0.5), and visible-state text has V_extra above zero on RoboMME
with no gain (C[0,10,11,12]_F[P2]); the RoboMME residuals are 14-21 points, so a single cell's number is coarse and the
test is the call and the order.

  python3 scripts/info_probe/casa_v24_predict.py            # writes runs/info-probe/casa-v24-predictions.json
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import csv
import json
import math
from pathlib import Path

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
IP = ROOT / 'runs/info-probe'
LABELS = {'sum3': ('target_delta', 'move', 'events_left'), 'td+move': ('target_delta', 'move')}
FAMS = ('pi05', 'groot', 'hy')
# RoboMME content set key -> its feat-table name where the table keeps the old run ID
FEAT = {'G-ord': 'Gord', 'I+Plan': 'Iplan', 'I+Mot': 'Imot', 'I+Disp': 'Idisp', 'I+Disp-st': 'Idispst',
        'I+St': 'Ist', 'I+St-xy': 'Istxy', 'I-fact1k': 'Ifact1k'}
# (family, set key, data) of the RoboCasa cells: blind = not evaluated when this was written; known = GR00T's corrected
# runs, already evaluated (reported beside the predictions, not counted as predictions)
CELLS = ([(f, k, 'd100', 'blind') for f in ('pi05', 'hy') for k in ('I+P', 'I+PM')] + [('pi05', 'I+M', 'd100', 'blind')]
         + [(f, 'I+PM', 'd025', 'blind') for f in ('pi05', 'hy')]
         + [(f, k, 'd100', 'blind') for f in FAMS for k in ('I+St', 'I+Prop')]
         + [('groot', k, 'd100', 'known') for k in ('I+P', 'I+M', 'I+PM')] + [('groot', 'I+PM', 'd025', 'known')])


def v_extra(d, key):
    return {lab: sum(d['targets'][t]['V_extra'][key]['value'] for t in ts) for lab, ts in LABELS.items()}


def calibrate():
    rows = list(csv.DictReader(open(IP / 'feat-table.tsv'), delimiter='\t'))
    out = {}
    for fam in FAMS:
        d = json.load(open(IP / ('content-cpu-extra-s/robomme-%s.json' % fam)))
        gain = {r['name']: float(r['d_success']) for r in rows
                if r['env'] == 'robomme' and r['family'] == fam and r['d_success'] not in ('', 'None')}
        pts = [(gain[FEAT.get(k, s['name'])], v_extra(d, k)) for k, s in d['sets'].items()
               if FEAT.get(k, s['name']) in gain]
        out[fam] = {}
        for lab in LABELS:
            xs, ys = [v[lab] for _, v in pts], [g for g, _ in pts]
            slope = sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)
            sd = math.sqrt(sum((y - slope * x) ** 2 for x, y in zip(xs, ys)) / (len(xs) - 1))
            out[fam][lab] = {'slope_pp_per_nat': round(slope, 2), 'resid_sd_pp': round(sd, 1), 'cells': len(xs)}
    return out


def call(g):
    return 'gain' if g >= 4 else 'loss' if g <= -4 else 'within ±4'


def main():
    cal = calibrate()
    names = json.load(open(IP / 'frames-v1/robocasa.contents-v24.json'))
    names = {s['key']: s['name'] for s in names['sets']}
    vtext = json.load(open(IP / 'content-cpu-v24-s/robocasa-all-v24.json'))
    cells = []
    for fam, key, data, kind in CELLS:
        f = IP / ('content-cpu-v24-s/robocasa-%s%s-v24.json' % (fam, '' if data == 'd100' else '-d025'))
        d = json.load(open(f))
        v = v_extra(d, key)
        per = {t: d['targets'][t]['V_extra'][key] for t in LABELS['sum3']}
        pred = {lab: round(cal[fam][lab]['slope_pp_per_nat'] * v[lab], 1) for lab in LABELS}
        cells.append({'family': fam, 'set': key, 'condition': names[key], 'data': data, 'kind': kind,
                      'V_text': {lab: round(sum(vtext['targets'][t]['V_text'][key]['value'] for t in ts), 4)
                                 for lab, ts in LABELS.items()},
                      'V_extra': {lab: round(x, 4) for lab, x in v.items()}, 'V_extra_per_label': per,
                      'predicted_gain_pp': pred, 'call': {lab: call(g) for lab, g in pred.items()}})
    rec = {'version': 'casa-v24-predictions-v1', 'rule': __doc__.split('\n\n')[1], 'calibration_robomme': cal,
           'cells': cells}
    (IP / 'casa-v24-predictions.json').write_text(json.dumps(rec, ensure_ascii=False, indent=1) + '\n')
    for c in cells:
        print('%-5s %-6s %-16s %-4s %-5s V_text %.3f/%.3f  V_extra %.3f/%.3f  pred %+5.1f/%+5.1f  %s / %s' % (
            c['family'], c['set'], c['condition'], c['data'], c['kind'], c['V_text']['sum3'], c['V_text']['td+move'],
            c['V_extra']['sum3'], c['V_extra']['td+move'], c['predicted_gain_pp']['sum3'],
            c['predicted_gain_pp']['td+move'], c['call']['sum3'], c['call']['td+move']))


if __name__ == '__main__':
    main()
