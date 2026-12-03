#!/usr/bin/env python3
"""RoboCasa365 action-level texts: what the 2026-11-01 rule would have predicted, after the fact (2026-11-04). Dev host,
CPU, seconds.

The current step C[0,1], the remaining plan C[0,2] and the displacement C[0,4]_F[P2·cm] were released on 2026-11-02 and
evaluated in all three families before their information was read out (cpu_job.py set act, ipc-cpu-56), so nothing here
is a prediction. The rule and the RoboMME calibration are those of casa_v24_predict.py, imported unchanged: gain =
slope x V_extra per family and label set, called 'gain' at +4 or more. Measured gains are the paired differences
against the C[0] of the same batch over all 640 episodes, recounted by the paper work from the per-episode records
(w1-rcng, w1-rcpn3 / w1-rcpn1, w1-rchn); the 13 pre-registered and 4 known cells are those of
a project note section 7. Besides the calls, the Spearman correlation of V_extra and
of the predicted gain with the measured gain over every RoboCasa365 cell.

  python3 scripts/info_probe/casa_act_posthoc.py          # writes runs/info-probe/casa-act-posthoc.json
"""
import json

import numpy as np

import casa_v24_predict as pre

IP = pre.IP
ACT = {'I+Step': 'C[0,1]', 'I+Plan': 'C[0,2]', 'I+Disp': 'C[0,4]_F[P2·cm]'}
MEASURED_ACT = {('groot', 'I+Step'): 6.72, ('groot', 'I+Plan'): 3.44, ('groot', 'I+Disp'): 11.25,
                ('pi05', 'I+Step'): 5.78, ('pi05', 'I+Plan'): 2.19, ('pi05', 'I+Disp'): 5.31,
                ('hy', 'I+Step'): 7.81, ('hy', 'I+Plan'): 2.34, ('hy', 'I+Disp'): 19.06}
# (family, set, data): measured gain of the cells of casa_v24_predict.CELLS
MEASURED_V24 = {('pi05', 'I+P', 'd100'): -0.5, ('pi05', 'I+M', 'd100'): 1.7, ('pi05', 'I+PM', 'd100'): 0.2,
                ('pi05', 'I+PM', 'd025'): -1.4, ('hy', 'I+P', 'd100'): 2.8, ('hy', 'I+PM', 'd100'): 0.6,
                ('hy', 'I+PM', 'd025'): 0.5, ('pi05', 'I+St', 'd100'): 2.66, ('groot', 'I+St', 'd100'): 3.28,
                ('hy', 'I+St', 'd100'): 2.97, ('pi05', 'I+Prop', 'd100'): 1.25, ('groot', 'I+Prop', 'd100'): -0.31,
                ('hy', 'I+Prop', 'd100'): 3.75, ('groot', 'I+P', 'd100'): -0.2, ('groot', 'I+M', 'd100'): 3.1,
                ('groot', 'I+PM', 'd100'): -0.5, ('groot', 'I+PM', 'd025'): -1.6}


def spearman(x, y):
    def ranks(v):
        v = np.asarray(v, float)
        r = np.empty(len(v))
        r[v.argsort(kind='mergesort')] = np.arange(len(v))
        for u in np.unique(v):
            r[v == u] = r[v == u].mean()
        return r
    rx, ry = ranks(x), ranks(y)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(0)
    perm = sum(abs(np.corrcoef(rx, rng.permutation(ry))[0, 1]) >= abs(rho) - 1e-12 for _ in range(20000))
    return round(rho, 3), round(perm / 20000, 4)


def main():
    cal = pre.calibrate()
    vtext = json.load(open(IP / 'content-cpu-act-s/robocasa-all-act.json'))
    cells = []
    for fam in pre.FAMS:
        d = json.load(open(IP / ('content-cpu-act-s/robocasa-%s-act.json' % fam)))
        for key, name in ACT.items():
            v = pre.v_extra(d, key)
            pred = {lab: round(cal[fam][lab]['slope_pp_per_nat'] * v[lab], 1) for lab in pre.LABELS}
            gain = MEASURED_ACT[(fam, key)]
            cells.append({'family': fam, 'set': key, 'condition': name, 'data': 'd100', 'kind': 'post-hoc',
                          'V_text': {lab: round(sum(vtext['targets'][t]['V_text'][key]['value'] for t in ts), 4)
                                     for lab, ts in pre.LABELS.items()},
                          'V_extra': {lab: round(x, 4) for lab, x in v.items()},
                          'V_extra_per_label': {t: d['targets'][t]['V_extra'][key] for t in pre.LABELS['sum3']},
                          'predicted_gain_pp': pred, 'call': {lab: pre.call(g) for lab, g in pred.items()},
                          'measured_gain_pp': gain, 'measured_call': pre.call(gain),
                          'right': {lab: pre.call(g) == pre.call(gain) for lab, g in pred.items()}})
    v24 = json.load(open(IP / 'casa-v24-predictions.json'))
    rows = [{'family': c['family'], 'set': c['set'], 'data': c['data'], 'kind': c['kind'], 'V_extra': c['V_extra'],
             'predicted_gain_pp': c['predicted_gain_pp'], 'measured_gain_pp': MEASURED_V24[(c['family'], c['set'],
                                                                                          c['data'])]}
            for c in v24['cells']] + [{k: c[k] for k in ('family', 'set', 'data', 'kind', 'V_extra',
                                                       'predicted_gain_pp', 'measured_gain_pp')} for c in cells]
    corr = {}
    for scope, sel in (('all', rows), ('100 % data', [r for r in rows if r['data'] == 'd100'])):
        g = [r['measured_gain_pp'] for r in sel]
        corr[scope] = {'cells': len(sel)}
        for lab in pre.LABELS:
            corr[scope]['V_extra ' + lab] = spearman([r['V_extra'][lab] for r in sel], g)
            corr[scope]['predicted ' + lab] = spearman([r['predicted_gain_pp'][lab] for r in sel], g)
    rec = {'version': 'casa-act-posthoc-v1', 'note': __doc__.split('\n\n')[1], 'calibration_robomme': cal,
           'cells': cells, 'spearman_with_measured_gain': corr,
           'calls_right': {lab: sum(c['right'][lab] for c in cells) for lab in pre.LABELS}}
    (IP / 'casa-act-posthoc.json').write_text(json.dumps(rec, ensure_ascii=False, indent=1) + '\n')
    for c in cells:
        print('%-5s %-6s %-16s V_text %.3f/%.3f  V_extra %.3f/%.3f  pred %+5.1f/%+5.1f  measured %+5.1f  %s/%s' % (
            c['family'], c['set'], c['condition'], c['V_text']['sum3'], c['V_text']['td+move'], c['V_extra']['sum3'],
            c['V_extra']['td+move'], c['predicted_gain_pp']['sum3'], c['predicted_gain_pp']['td+move'],
            c['measured_gain_pp'], 'right' if c['right']['sum3'] else 'wrong', 'right' if c['right']['td+move'] else 'wrong'))
    print(json.dumps({'calls_right (of 9)': rec['calls_right'], 'spearman': corr}, ensure_ascii=False))


if __name__ == '__main__':
    main()
