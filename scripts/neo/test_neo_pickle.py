#!/usr/bin/env python3
"""Which sample fields change when a CvlaNeoDataset is pickled (11-07 debug). usage: test_neo_pickle.py CORPUS"""
import os
import pickle
import sys

sys.path.insert(0, os.environ['NEO_VLAKIT'])
import torch  # noqa: E402

import cvla_neo_data as nd  # noqa: E402

ds = nd.CvlaNeoDataset(
    cvla_corpus=sys.argv[1], max_grid=(8, 11), pixels_per_token=32, n_views=3, n_slots=2, chunk=30, action_dim=26,
    gripper_dims=(13,), tokenizer_id='neo-2b', max_text_tokens=256, intrinsics_mode='tokens',
    pixel_convention='neo_native', epoch_samples=3840000, seed=0, history_dropout=0.1,
    state_noise={'sigma': 0.02, 'rot_sigma_rad': 0.02, 'prob': 0.8}, pin_keeps_other_poses=True)


def diff(x, y):
    out = {}
    for k in x:
        if torch.is_tensor(x[k]):
            if x[k].shape != y[k].shape:
                out[k] = ('shape', tuple(x[k].shape), tuple(y[k].shape))
            elif not torch.equal(torch.nan_to_num(x[k].float(), nan=12345.0), torch.nan_to_num(y[k].float(), nan=12345.0)):
                out[k] = float((x[k].float() - y[k].float()).abs().nan_to_num().max())
        elif x[k] != y[k]:
            out[k] = 'text differs'
    return out


for idx in (12345, 999999):
    a, b = ds[idx], ds[idx]
    print('same object twice', idx, diff(a, b))
    ds2 = pickle.loads(pickle.dumps(ds))
    c = ds2[idx]
    print('after pickle', idx, diff(a, c))
    print('draw', ds.draw(idx), ds2.draw(idx))
