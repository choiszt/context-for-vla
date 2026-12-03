"""Nearest-neighbour check: LIBERO benchmark init states vs. training demo initial states (same task)."""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import json, sys
from pathlib import Path
import h5py, numpy as np, torch

R = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
INIT = R / 'third_party/openpi/third_party/libero/libero/libero/init_files'
RAW = Path('/tmp/context-vla-posttrain-20260920/assets/libero_raw')
index = json.loads((R / 'runs/preparation/posttrain-20260920/annotations-v1/episode-index.json').read_text())['episodes']
ladder = {e['episode_index']: e for e in json.load(open(R / 'datasets/ladder-20260926-v1/episodes.json'))}
role = {}  # (suite, bddl stem, demo) -> train/validation/excluded
for row in index:
    e = ladder.get(row['episode_index'])
    r = 'excluded' if e is None else e['role']
    role[(row['suite'], row['bddl'][:-5], row['raw_demo'])] = r

def nn(a, b, same=False):
    d = np.linalg.norm(a[:, None] - b[None], axis=-1)
    dinf = np.abs(a[:, None] - b[None]).max(-1)
    if same:
        np.fill_diagonal(d, np.inf); np.fill_diagonal(dinf, np.inf)
    return d.min(1), dinf.min(1), d.argmin(1)

tasks, out = [], {'tasks': []}
for suite in ['libero_spatial', 'libero_object', 'libero_goal', 'libero_10']:
    for f in sorted((INIT / suite).glob('*.pruned_init')):
        stem = f.stem
        inits = np.asarray(torch.load(f), dtype=np.float64)[:, 1:]  # drop sim time
        with h5py.File(RAW / suite / (stem + '_demo.hdf5'), 'r') as h:
            names = sorted(h['data'].keys(), key=lambda s: int(s.split('_')[1]))
            demos = np.stack([h['data'][n]['states'][0] for n in names]).astype(np.float64)[:, 1:]
        assert demos.shape[1] == inits.shape[1], (stem, demos.shape, inits.shape)
        roles = [role.get((suite, stem, n), 'not_in_openpi') for n in names]
        train = demos[[r == 'train' for r in roles]]
        d2t, dinf2t, _ = nn(inits[:20], train)          # evaluated inits 0-19 vs training demos
        d2all, dinf2all, _ = nn(inits, demos)           # all 50 inits vs all 50 raw demos
        dii, _, _ = nn(inits, inits, same=True)         # spacing among inits
        ddd, _, _ = nn(demos, demos, same=True)         # spacing among demos
        out['tasks'].append(dict(suite=suite, task=stem, dim=int(inits.shape[1]), n_train=int(len(train)),
            eval20_to_train_l2_min=float(d2t.min()), eval20_to_train_l2_median=float(np.median(d2t)),
            eval20_to_train_linf_min=float(dinf2t.min()),
            all50_to_rawdemo_l2_min=float(d2all.min()), all50_to_rawdemo_linf_min=float(dinf2all.min()),
            init_init_nn_l2_median=float(np.median(dii)), demo_demo_nn_l2_median=float(np.median(ddd)),
            n_eval20_linf_exact=int((dinf2t < 1e-6).sum()), n_eval20_linf_near1e3=int((dinf2t < 1e-3).sum())))
        t = out['tasks'][-1]
        print('%-15s %-6d cross_min=%.4f cross_med=%.4f ii_med=%.4f dd_med=%.4f exact=%d near=%d  %s' % (
            suite, t['n_train'], t['eval20_to_train_l2_min'], t['eval20_to_train_l2_median'],
            t['init_init_nn_l2_median'], t['demo_demo_nn_l2_median'], t['n_eval20_linf_exact'],
            t['n_eval20_linf_near1e3'], stem[:60]), flush=True)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
