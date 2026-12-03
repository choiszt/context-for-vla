"""Layout-level overlap: movable-object xy positions of LIBERO benchmark inits vs. training demo initial states.

Each state is loaded with set_init_state (no stepping) in a fresh CPU env; we read body xy of every movable object.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import json, os, sys
from pathlib import Path
import h5py, numpy as np, torch
os.environ.update(MUJOCO_GL='osmesa', PYOPENGL_PLATFORM='osmesa')
R = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
LIB = R / 'third_party/openpi/third_party/libero/libero/libero'
RAW = Path('/tmp/context-vla-posttrain-20260920/assets/libero_raw')
cfg = Path('/tmp/ctxvla-libero-config'); cfg.mkdir(exist_ok=True)
(cfg / 'config.yaml').write_text(json.dumps({'benchmark_root': str(LIB), 'bddl_files': str(LIB / 'bddl_files'),
    'init_states': str(LIB / 'init_files'), 'assets': str(LIB / 'assets'), 'datasets': str(cfg)}))
os.environ['LIBERO_CONFIG_PATH'] = str(cfg)
sys.path.insert(0, str(LIB.parent.parent))
from libero.libero.envs.env_wrapper import ControlEnv

index = json.loads((R / 'runs/preparation/posttrain-20260920/annotations-v1/episode-index.json').read_text())['episodes']
ladder = {e['episode_index']: e for e in json.load(open(R / 'datasets/ladder-20260926-v1/episodes.json'))}
role = {(r['suite'], r['bddl'][:-5], r['raw_demo']): (ladder[r['episode_index']]['role'] if r['episode_index'] in ladder else 'excluded') for r in index}

def xy(env, states):
    ids = [env.env.obj_body_id[n] for n in env.env.objects_dict]
    out = []
    for s in states:
        env.set_init_state(s)
        out.append(np.concatenate([env.sim.data.body_xpos[i][:2] for i in ids]))
    return np.array(out), list(env.env.objects_dict)

rows = []
for suite, stem in [(s, f.stem) for s in ['libero_spatial', 'libero_object', 'libero_goal', 'libero_10'] for f in sorted((LIB / 'init_files' / s).glob('*.pruned_init'))]:
    inits = np.asarray(torch.load(LIB / 'init_files' / suite / (stem + '.pruned_init')))
    with h5py.File(RAW / suite / (stem + '_demo.hdf5'), 'r') as h:
        names = sorted(h['data'], key=lambda s: int(s.split('_')[1]))
        demos = np.stack([h['data'][n]['states'][0] for n in names])
    train_mask = np.array([role.get((suite, stem, n)) == 'train' for n in names])
    env = ControlEnv(bddl_file_name=str(LIB / 'bddl_files' / suite / (stem + '.bddl')), use_camera_obs=False,
                     has_renderer=False, has_offscreen_renderer=False)
    env.seed(0); env.reset()
    I, objs = xy(env, inits); D, _ = xy(env, demos); env.close()
    k = len(objs)
    # per-object max xy displacement to nearest neighbour (in metres): layout is "same" only if every object is close
    def nn(A, B, same=False):
        d = np.linalg.norm((A[:, None] - B[None]).reshape(len(A), len(B), k, 2), axis=-1).max(-1)
        if same: np.fill_diagonal(d, np.inf)
        return d.min(1)
    e2t = nn(I[:20], D[train_mask]); ii = nn(I, I, True); dd = nn(D, D, True)
    r = dict(suite=suite, task=stem, objects=k, n_train=int(train_mask.sum()),
             eval20_to_train_min=float(e2t.min()), eval20_to_train_median=float(np.median(e2t)),
             init_init_median=float(np.median(ii)), demo_demo_median=float(np.median(dd)),
             n_eval20_within_5mm=int((e2t < 0.005).sum()), n_eval20_within_1cm=int((e2t < 0.01).sum()))
    rows.append(r)
    print('%-14s obj=%-2d eval->train min %.4f med %.4f | init-init %.4f demo-demo %.4f | <5mm %d <1cm %d  %s' % (
        suite, k, r['eval20_to_train_min'], r['eval20_to_train_median'], r['init_init_median'], r['demo_demo_median'],
        r['n_eval20_within_5mm'], r['n_eval20_within_1cm'], stem[:55]), flush=True)
json.dump({'metric': 'max over movable objects of xy distance (m) to nearest neighbour state', 'tasks': rows},
          open(sys.argv[1], 'w'), indent=1)
