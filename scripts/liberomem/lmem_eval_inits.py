#!/usr/bin/env python3
"""Evaluation initial states of LIBERO-Mem (Context-for-VLA, 2026-11-01; a project note 2.5).

The paper's unseen protocol: per task the last 20 of the 120 raw demos (demo_101 .. demo_120). Each initial state is the
authors' RECORDED settled state just before that demo's first moving action (states[lead]), the scene their own
evaluation reaches after its 20 settle steps in their physics; the horizon is the authors' max(task length,
len(actions without leading no-ops) + 20). Written once to scripts/liberomem/lmem_eval_inits.json (shipped inside the
evaluation code bundle; ~0.3 MB) with the raw files' sha256.
Usage (dev host): /tmp/context-vla-runtime-20260918/sim/bin/python -I scripts/liberomem/lmem_eval_inits.py
"""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lmem_common as C  # noqa: E402

OUT = HERE / 'lmem_eval_inits.json'


def main():
    import h5py
    import numpy as np
    tasks = []
    for t, task in enumerate(C.TASKS, 1):
        raw = C.raw_file(task)
        with h5py.File(raw, 'r') as f:
            d = f['data']
            keys = C.demo_keys(d)
            inits = []
            for pos in range(len(keys) - C.EVAL_HELDOUT, len(keys)):
                g = d[keys[pos]]
                acts = g['actions'][()]
                lead = next(i for i, a in enumerate(acts) if np.linalg.norm(a[:-1]) >= 1e-4)
                demo_len = len(acts) - lead + 20
                inits.append({'init': pos - (len(keys) - C.EVAL_HELDOUT), 'demo': keys[pos], 'lead': int(lead),
                              'demo_len': int(demo_len), 'horizon': int(max(C.HORIZON[C.instruction(task)], demo_len)),
                              'state': [float(x) for x in g['states'][lead]]})
        tasks.append({'task_no': t, 'task': task, 'instruction': C.instruction(task), 'inits': inits,
                      'raw_sha256': hashlib.sha256(raw.read_bytes()).hexdigest()})
    OUT.write_text(json.dumps({'version': 'lmem-eval-inits-v1', 'protocol': 'last 20 raw demos per task, recorded '
                               'states[lead], horizon max(task length, demo length)', 'tasks': tasks}) + '\n')
    print(json.dumps({'out': str(OUT), 'tasks': len(tasks), 'inits': sum(len(t['inits']) for t in tasks),
                      'horizon': {t['task_no']: [min(i['horizon'] for i in t['inits']), max(i['horizon'] for i in t['inits'])]
                                  for t in tasks}}))


if __name__ == '__main__':
    main()
