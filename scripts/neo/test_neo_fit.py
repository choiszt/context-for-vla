#!/usr/bin/env python3
"""VLAKit's own R14 fit gate (runner.measure_fit) on a cvla corpus, before any GPU job (11-07).
usage: test_neo_fit.py CORPUS [MAX_TEXT_TOKENS]; raises what the trainer would raise at start-up."""
import os
import sys
import time

sys.path.insert(0, os.environ['NEO_VLAKIT'])
import torch as _torch  # noqa: E402
_torch.set_num_threads(1)   # light on the shared dev host
from omegaconf import OmegaConf  # noqa: E402

import cvla_neo_data as nd  # noqa: E402
from neo_vla.engine import runner  # noqa: E402

ds = nd.CvlaNeoDataset(
    cvla_corpus=sys.argv[1], max_grid=(8, 11), pixels_per_token=32, n_views=3, n_slots=2, chunk=30, action_dim=26,
    gripper_dims=(13,), tokenizer_id='neo-2b', max_text_tokens=int(sys.argv[2]) if len(sys.argv) > 2 else 256,
    intrinsics_mode='tokens', pixel_convention='neo_native', epoch_samples=3840000, seed=0, history_dropout=0.1,
    state_noise={'sigma': 0.02, 'rot_sigma_rad': 0.02, 'prob': 0.8}, pin_keeps_other_poses=True)
t0 = time.time()
cfg = OmegaConf.create({'trainer': {'init_from': None}, 'data': {'fit_check': True}, 'seed': 0})
runner.measure_fit(cfg, ds.embodiments, ds, step=None)
print('R14 measure_fit passed in %.1f s' % (time.time() - t0))
