#!/usr/bin/env python3
"""CPU data check of the prepared p1q Hy RoboMME run from the job's point of view (Context-for-VLA, 2026-10-26;
the experiment record): scripts/core1/check_hy_data.py (imported, not edited) with the p1q entry's data module.

check_hy_data.check_run builds the job's data view (every stage-manifest entry under data/ symlinked at its staged
destination), imports the run's frozen code/, builds the data source exactly as the job does, and checks the stream
fingerprint (= the pi0.5 d100 stream eb272cc8), the prompts of 8,192 global samples against the cap (every prompt + the
assistant tag <= max_text_tokens Hy tokens, decoding verbatim: hyvla_model.tokenize's rule) and two complete samples. Its
module refresh knows the core1 entry only; here it is wrapped so that, when the run's code/ has p1q_hy_data.py (run.json
hyvla.entry = train_hyvla_p1q.py), p1q_hy_data.install() runs on the freshly imported modules -- what train_hyvla_p1q.py
does before train_hyvla_ctx.main(). Additionally: every prompt the source yields for the sampled rows equals the p1q
release's I+PM-g2 row (compose(W1 I+PM row, w7 I+M-g2 row)). Writes the group's data_check_pass into the core1 manifest
(check_hy_data.main).
Hy runtime python:
  /tmp/context-vla-hyvla-20261004/venv/bin/python scripts/p1q/check_p1q_hy_data.py hyp1q-robomme-IPMg2-d100-s0 --out FILE
"""
import importlib
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'core1'))
import check_hy_data as chd  # noqa: E402

_fresh = chd.fresh_modules
_check_run = chd.check_run


def fresh_modules(code_dir):
    _fresh(code_dir)
    sys.modules.pop('p1q_hy_data', None)
    if (Path(code_dir) / 'p1q_hy_data.py').is_file():
        if chd.HYREPO not in sys.path:
            sys.path.append(chd.HYREPO)
        importlib.import_module('p1q_hy_data').install()


def check_run(rid, tok, n_head=4096, n_spread=4096):
    rec = _check_run(rid, tok, n_head, n_spread)
    run = chd.cc.load(chd.cc.RUNS / rid / 'run.json')
    if run['hyvla']['entry'].endswith('train_hyvla_p1q.py'):
        # the source's prompts (as check_run sampled them) against the release definition, on the NAS release
        import numpy as np
        sys.path.insert(0, str(HERE.parent / 'w7'))
        sys.path.insert(0, str(HERE))
        import p1q_text
        rel = Path(run['text_release']['path'])
        w1 = chd.W1MME
        load = lambda d, c: (__import__('json').loads((d / ('prompts-%s.json' % c)).read_text()),  # noqa: E731
                             np.load(d / ('prompts-%s.npy' % c), mmap_mode='r'))
        new, pm, g2 = load(rel, run['condition']), load(w1, 'I+PM'), load(rel, 'I+M-g2')
        bad = sum(1 for row in range(0, len(new[1]), 97)
                  if new[0][int(new[1][row])] != p1q_text.compose(run['condition'], pm[0][int(pm[1][row])],
                                                                  g2[0][int(g2[1][row])]))
        rec['release_rows_checked_every_97'] = len(range(0, len(new[1]), 97))
        rec['release_rows_not_compose'] = bad
        if bad:
            rec['problems'].append('%d release rows differ from compose(I+PM, I+M-g2)' % bad)
            rec['pass'] = False
    return rec


chd.fresh_modules = fresh_modules
chd.check_run = check_run

if __name__ == '__main__':
    chd.main()
