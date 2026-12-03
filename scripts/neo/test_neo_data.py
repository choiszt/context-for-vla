#!/usr/bin/env python3
"""Checks of scripts/neo/cvla_neo_data.py on a real run (2026-11-07, Context-for-VLA).

  NEO_VLAKIT=<VLAKit> NEO_WEIGHTS=<weights/NEO-VLA> NEO_GEOMETRY=<datasets/neo-geometry-20261107> \
  PYTHONPATH=scripts/neo:scripts/hyvla:scripts:scripts/w1 python test_neo_data.py RUN_JSON OUT_DIR [--samples N]

Builds the corpus, instantiates CvlaNeoDataset with the data-group arguments of config/data/robot_adaptation.yaml
(no co-training), and checks: VLAKit's own manifest and normaliser checks pass at construction; check_served_directories;
sample_fields for N stream indices gives exactly constants.batch_keys (train) with the documented shapes; the
trained summary (key_windows, realised frames, prompt heads); the dataset pickles; per-column statistics of the
normalised EE targets (the R14 fit band is p99 |y| in [0.5, 2.0])."""
import json
import os
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, os.environ['NEO_VLAKIT'])
import torch as _torch  # noqa: E402
_torch.set_num_threads(1)   # light on the shared dev host
import numpy as np  # noqa: E402
import torch  # noqa: E402

import cvla_neo_data as nd  # noqa: E402


def main():
    run = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    n = int(sys.argv[sys.argv.index('--samples') + 1]) if '--samples' in sys.argv else 16
    t0 = time.time()
    paths = nd.build(run, out, vlakit_root=os.environ['NEO_VLAKIT'], weights_dir=os.environ['NEO_WEIGHTS'],
                     geometry_dir=os.environ['NEO_GEOMETRY'])
    print('BUILD', round(time.time() - t0, 1), 's', json.dumps(paths))
    from neo_vla.constants import batch_keys
    from neo_vla.engine import runner
    ds = nd.CvlaNeoDataset(
        cvla_corpus=str(out), max_grid=(8, 11), pixels_per_token=32, n_views=3, n_slots=2, chunk=30, action_dim=26,
        gripper_dims=(13,), tokenizer_id='neo-2b', max_text_tokens=int(run.get('max_text_tokens', 256)),
        intrinsics_mode='tokens', pixel_convention='neo_native', epoch_samples=3840000, seed=0, history_dropout=0.1,
        state_noise={'sigma': 0.02, 'rot_sigma_rad': 0.02, 'prob': 0.8}, pin_keeps_other_poses=True)
    print('DATASET', len(ds), [(e.name, e.episodes, e.rows) for e in ds.manifest.entries])
    runner.check_served_directories(ds.embodiments, ds)
    print('check_served_directories ok')
    want = batch_keys(ds._geometry(), train=True)
    cols = {}
    times = []
    for i in range(n):
        t1 = time.time()
        s = ds[i * 7919]
        times.append(time.time() - t1)
        if set(s) != want:
            raise SystemExit('keys %s' % sorted(set(s) ^ want))
        a, m = s['actions'][0], s['action_loss_dims'][0]
        for c in range(a.shape[1]):
            if c != 13 and bool(m[:, c].any()):   # every trained column but the gripper (2g - 1)
                cols.setdefault(c, []).append(a[:, c][m[:, c]].numpy())
        if 'body_actions' in s and bool(s['body_loss_dims'].any()):
            ba, bm = s['body_actions'], s['body_loss_dims']
            for c in range(ba.shape[1]):
                if bool(bm[:, c].any()):
                    cols.setdefault('body%d' % c, []).append(ba[:, c][bm[:, c]].numpy())
        if i < 2:
            print('SAMPLE', i * 7919, {k: (tuple(v.shape), str(v.dtype)) if torch.is_tensor(v) else v[:60] + '...'
                                     for k, v in s.items()})
            print('   prompt tail:', repr(s['prompt'][-160:]))
            print('   frame_ref', s['frame_ref'].tolist(), 'history', bool(s['history_valid']), 'state code',
                  s['state_code'].tolist(), 'state[t,0]', [round(float(x), 3) for x in s['state'][1, 0][7:17]])
            print('   loss dims arm0', s['action_loss_dims'][0].any(0).nonzero().flatten().tolist(),
                  'dim_valid', s['dim_valid'][0].nonzero().flatten().tolist(),
                  'body dims', int(s['body_loss_dims'].sum()), 'steps valid', int(s['action_valid'][0].sum()))
            print('   extrinsics valid', s['camera_extrinsics_valid'].tolist(), 'intrinsics', s['intrinsics'][:2].tolist())
    print('p99 |y| per trained column (gripper excluded):', {
        c: round(float(np.quantile(np.abs(np.concatenate(v)), 0.99)), 3) for c, v in cols.items()})
    print('sample seconds: median %.3f max %.3f' % (float(np.median(times)), float(np.max(times))))
    summ = ds.trained_summary()
    print('SUMMARY', json.dumps({k: {kk: (vv if kk != 'prompt_heads' else [[h[-80:], t] for h, t in vv])
                                     for kk, vv in v.items()} for k, v in summ['keys'].items()})[:900])
    blob = pickle.dumps(ds)
    ds2 = pickle.loads(blob)
    s1, s2 = ds[12345], ds2[12345]
    same = all((torch.equal(torch.nan_to_num(s1[k].float(), nan=12345.0), torch.nan_to_num(s2[k].float(), nan=12345.0))
                if torch.is_tensor(s1[k]) else s1[k] == s2[k]) for k in s1)   # NaN marks unread state dims
    print('PICKLE', len(blob), 'bytes, same sample after unpickling:', same)


if __name__ == '__main__':
    main()
