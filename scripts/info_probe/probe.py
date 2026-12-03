#!/usr/bin/env python3
"""Probes for the information measures. CPU only (numpy + scikit-learn; BLAS pinned to one thread per worker, --jobs
workers). One checkpoint's features at a time.

Which quantity is which. B+C (the text alone, reduced by SVD) gives V_text = CE(B) - CE(B+C): this is I(C), the
information of the text itself, read out without any model. B+R (the checkpoint's features at the action-head input,
extracted by extract_<family>.py) gives V_VL = CE(B) - CE(B+R), the information those features carry. I_feat, the main
measure, is the extra information that the features of a checkpoint trained with the text carry over the features of the
instruction-only checkpoint C[0]: with B the same on both sides it is V_VL(C) - V_VL(C[0]) on the same frames and folds
(layer_table.py computes it per frame, with a paired bootstrap). V_extra = CE(B+R) - CE(B+R+C) is a diagnostic: what the
text still adds on top of the features of one checkpoint.

Inputs: the frame bundle <frames>/<env>.{npz,json} (split, episode, state, prompts), its labels <env>.labels.{npz,json}
(build_labels.py) and one shard's out/features.{npz,json} (extract_<family>.py).

Probe inputs (the same for every target):
  B      task one-hot + hashed bag of words of the C[0] prompt (instruction), reduced by SVD + z-scored state
  B+R    B + the checkpoint's features: every feature slice (per layer / camera / segment / quadrant) z-scored and
         reduced to --pca dims by PCA fit on the probe-training frames, concatenated, then reduced to --r-dims
  B+C    B + hashed bag of words of the condition's context (its prompt minus the C[0] prompt), reduced by SVD
  B+R+C  both (--mode main only; --mode vl computes B and B+R)
Each added block is multiplied by a scale chosen on held-out episodes from {0, 0.3, 1} (0 = the probe ignores it), so a
probe can always fall back to the smaller input set; the L2 strength is chosen from {0.1, 1} the same way.
Targets (default; --targets selects): every decision label (y_*) of the labels file and the action tokens (first --dct-k
DCT coefficients of every action dimension of the 10-step demo window, binned in --bins quantile bins of the
probe-training frames, one target each; their cross-entropies are summed into a factorized code length) plus the gripper
event. The two default action labels of the analysis, the displacement to the next grasp or place (target_delta) and the
displacement over the next 10 steps (move), are not computed here: they come from build_kin_labels.py and are read by
probe_content.py. The action tokens here code the demo action window itself (DCT), not those two labels.
Probe: multinomial logistic regression. --protocol crossfit (default, the main analysis): only the validation
episodes, which no checkpoint was trained on, are used; 5 folds by episode within task, each fold tested by probes
trained on three folds and selected on the fourth, so every frame is scored by a probe that, like the VLA, never saw its
episode (the 100 % checkpoints' features on their own training frames can carry memorized actions). --protocol seen:
probes trained on training-pool episodes (selected on a held-out fifth of them), tested on the validation episodes.
Cross-entropy in nats per decision point, frames weighted by build_frames' weight. Reported: CE per input set,
V_VL = CE(B) - CE(B+R), V_text = CE(B) - CE(B+C),
V_extra = CE(B+R) - CE(B+R+C), with task -> episode bootstrap intervals on the paired per-frame differences; negative
values are reported as they are. --shuffle permutes the training labels within each task (control: every V near 0).
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse
import datetime
import json
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
C0 = {'libero': 'L3', 'robomme': 'I', 'robocasa': 'I'}
SCALES = (0.0, 0.3, 1.0)
STRENGTHS = (0.1, 1.0)


def hashed_bow(texts, n=2 ** 12):
    from sklearn.feature_extraction.text import HashingVectorizer
    return HashingVectorizer(n_features=n, ngram_range=(1, 2), alternate_sign=False, binary=True,
                             token_pattern=r'(?u)\b\w+\b').transform(texts)


def zscore(z, rows):
    mu, sd = z[rows].mean(0), z[rows].std(0)
    return ((z - mu) / np.where(sd > 1e-6, sd, 1.0)).astype(np.float32)


def reduce(x, fit_rows, dims, seed=0):
    """z-score on fit_rows, then PCA (dense) or truncated SVD (sparse) to dims, fit on fit_rows; z-scored output."""
    from scipy import sparse
    from sklearn.decomposition import PCA, TruncatedSVD
    if sparse.issparse(x):
        k = max(1, min(dims, x.shape[1] - 1, len(fit_rows) - 1))
        z = TruncatedSVD(k, random_state=seed).fit(x[fit_rows]).transform(x)
    else:
        x = zscore(np.asarray(x, np.float32), fit_rows)
        k = max(1, min(dims, x.shape[1], len(fit_rows) - 1))
        z = PCA(k, svd_solver='randomized', random_state=seed).fit(x[fit_rows]).transform(x)
    return zscore(z, fit_rows)


def nll(model, x, y):
    p = model.predict_proba(x)
    col = {c: i for i, c in enumerate(model.classes_)}
    j = np.array([col.get(t, -1) for t in y])
    out = np.full(len(y), -np.log(1e-6))
    ok = j >= 0
    out[ok] = -np.log(np.maximum(p[np.where(ok)[0], j[ok]], 1e-6))
    return out


EPS = 0.02


def mix(ce, floor_ce):
    """-log((1 - EPS) p + EPS p_floor) from the two per-frame CEs; no floor: unchanged."""
    if floor_ce is None:
        return ce
    return -np.log((1 - EPS) * np.exp(-ce) + EPS * np.exp(-floor_ce))


def better(ce_new, ce_old, w, ep):
    """One-standard-error rule on held-out episodes: the weighted mean per-frame CE drop of the new model must exceed
    its episode-clustered standard error (ratio estimator over episodes)."""
    eps = np.unique(ep)
    d = np.array([np.sum(w[ep == e] * (ce_old[ep == e] - ce_new[ep == e])) for e in eps])
    W = np.array([np.sum(w[ep == e]) for e in eps])
    mean = d.sum() / W.sum()
    se = np.sqrt(np.sum((d - mean * W) ** 2)) / W.sum()
    return mean > se


def fit_one(blocks, y, w, train, val, test, grid, seed, ep, fallback=(), floor=None):
    """blocks: list of matrices (first = B, unscaled); grid: (scales for blocks[1:], C) candidates; fallback: (val CE
    per frame, test CE per frame, name) of the nested smaller input sets. The grid candidate with the lowest weighted val
    CE is taken over the best fallback only when it beats it by more than one episode-clustered standard error;
    otherwise the fallback is returned as is, so an input set never differs from a smaller one it does not clearly beat
    on held-out episodes. Every model's probability of the true label is mixed
    with the floor's (the best fallback, or the training-label prior for the first set) at weight EPS, which bounds a
    confidently wrong prediction at log(1/EPS) nats above the floor and costs at most -log(1 - EPS) when the model is
    right. Returns test CE, choice, val CE per frame."""
    from sklearn.linear_model import LogisticRegression

    def design(scales):
        return np.hstack([blocks[0]] + [b * s for b, s in zip(blocks[1:], scales)])

    def score(ce):
        return float(np.average(ce, weights=w[val])) if val.any() else 0.0
    fb = min(fallback, key=lambda f: score(f[0])) if fallback else None
    floor_val, floor_test = (fb[0], fb[1]) if fb is not None else (floor if floor is not None else (None, None))
    cand = None
    if len(np.unique(y[train])) >= 2:
        for scales, c in grid:
            x = design(scales)
            m = LogisticRegression(C=c, max_iter=500, tol=1e-4, random_state=seed).fit(x[train], y[train])
            ce_val = mix(nll(m, x[val], y[val]), floor_val)
            if cand is None or score(ce_val) < cand[0] - 1e-9:
                cand = (score(ce_val), scales, c, ce_val)
    if fb is not None and (cand is None or not better(cand[3], fb[0], w[val], ep[val])):
        return fb[1], {'fallback': fb[2]}, fb[0]
    if cand is None:   # a single class in training: constant prediction
        const = np.where(y[val] == y[train][0], 0.0, -np.log(1e-6))
        return np.where(y[test] == y[train][0], 0.0, -np.log(1e-6)), None, const
    _, scales, c, ce_val = cand
    x = design(scales)
    tv = train | val
    m = LogisticRegression(C=c, max_iter=500, tol=1e-4, random_state=seed).fit(x[tv], y[tv])
    return mix(nll(m, x[test], y[test]), floor_test), {'scales': list(scales), 'C': c}, ce_val


def bootstrap(diff, task, episode, w, reps, seed=0):
    """Task -> episode resampling of the weighted mean of per-frame differences; 95 % interval."""
    rng = np.random.default_rng(seed)
    eps = np.unique(episode)
    num = np.array([np.sum(diff[episode == e] * w[episode == e]) for e in eps])
    den = np.array([np.sum(w[episode == e]) for e in eps])
    ep_task = np.array([task[episode == e][0] for e in eps])
    tasks = np.unique(ep_task)
    members = [np.where(ep_task == t)[0] for t in tasks]
    stats = np.empty(reps)
    for r in range(reps):
        idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in (members[i] for i in
                                                                          rng.integers(0, len(tasks), len(tasks)))])
        stats[r] = num[idx].sum() / den[idx].sum()
    return [round(float(v), 4) for v in np.percentile(stats, [2.5, 97.5])]


def run_target(name, y, B, Rb, R, Cs, w, train, val, test, tasks, task, episode, shuffle, seed):
    """Every input set for one label vector, smaller sets first so larger ones can fall back to them."""
    rng = np.random.default_rng(seed)
    ok = y >= 0
    yy = y.copy()
    if shuffle:
        for t in tasks:
            m = (train | val) & (task == t) & ok
            yy[m] = rng.permutation(yy[m])
    tr, va, te = train & ok, val & ok, test & ok
    scaled = [0.3, 1.0]
    res = {}

    cls, cnt = np.unique(yy[tr], return_counts=True)
    prior = dict(zip(cls.tolist(), ((cnt + 1) / (cnt.sum() + len(cls))).tolist()))
    prior_ce = lambda rows: -np.log(np.array([prior.get(t, 1e-6) for t in yy[rows]]))

    def run(sname, blocks, grid, fallback=(), floor=None):
        per, pick, ce_val = fit_one(blocks, yy, w, tr, va, te, grid, seed, episode, fallback, floor)
        full = np.zeros(int(test.sum()))
        full[ok[test]] = per
        res[sname] = (full, pick, ce_val, per)

    def fb(*names):
        return [(res[n][2], res[n][3], n) for n in names]
    if Rb is None:
        run('B', [B], [((), c) for c in STRENGTHS], floor=(prior_ce(va), prior_ce(te)))
        Bd = B
    else:   # nested baseline: the blank-image block enters only if it clearly beats the plain baseline
        run('B0', [B], [((), c) for c in STRENGTHS], floor=(prior_ce(va), prior_ce(te)))
        run('B', [B, Rb], [((s,), c) for s in scaled for c in STRENGTHS], fb('B0'))
        pick = res['B'][1] or {}
        Bd = np.hstack([B, Rb * pick['scales'][0]]) if 'scales' in pick else B
    run('B+R', [Bd, R], [((s,), c) for s in scaled for c in STRENGTHS], fb('B'))
    for c_name, C in Cs.items():
        run('B+C|' + c_name, [Bd, C], [((s,), c) for s in scaled for c in STRENGTHS], fb('B'))
        run('B+R+C|' + c_name, [Bd, R, C], [((r, s), c) for r in scaled for s in scaled for c in STRENGTHS],
            fb('B+R', 'B+C|' + c_name))
    unseen = int(np.isin(y[te], y[(train | val) & ok], invert=True).sum())
    return name, {k: v[0] for k, v in res.items()}, {k: v[1] for k, v in res.items()}, unseen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--env', required=True, choices=sorted(C0))
    ap.add_argument('--frames', required=True, help='bundle directory (build_frames.py / build_labels.py)')
    ap.add_argument('--features', required=True, help='a shard out/features prefix (without .npz)')
    ap.add_argument('--out', required=True, help='result json')
    ap.add_argument('--mode', default='main', choices=('main', 'vl'))
    ap.add_argument('--conditions', default='', help='text conditions for V_text / V_extra (default: every prompt '
                                                     'table of the bundle except C[0])')
    ap.add_argument('--targets', default='', help='default: every y_* label plus actions')
    ap.add_argument('--pca', type=int, default=16, help='dims per feature slice')
    ap.add_argument('--r-dims', type=int, default=128, help='dims of the whole feature block R')
    ap.add_argument('--text-dims', type=int, default=32)
    ap.add_argument('--dct-k', type=int, default=2)
    ap.add_argument('--bins', type=int, default=16)
    ap.add_argument('--shuffle', action='store_true')
    ap.add_argument('--protocol', default='crossfit', choices=('crossfit', 'seen'),
                    help='crossfit (default): probes train and test on validation episodes only, --folds folds by '
                         'episode within task; seen: probes train on training-pool episodes the 100 %% checkpoints '
                         'were trained on (their features can carry memorized actions) and test on validation')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--baseline-features', default='',
                    help="another features prefix (the same checkpoint's blank-image shard) reduced like R and added to "
                         "B: the baseline then holds the model's own encoding of the prompt, so V_VL is what the images "
                         "add (instruction-specific extrapolation cancels between the two sides)")
    ap.add_argument('--boot', type=int, default=500)
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--seed', type=int, default=20261029)
    a = ap.parse_args()
    from joblib import Parallel, delayed
    prefix = Path(a.frames) / a.env
    arr = np.load(str(prefix) + '.npz')
    meta = json.loads(Path(str(prefix) + '.json').read_text())
    lab = np.load(str(prefix) + '.labels.npz')
    feats = np.load(a.features + '.npz')
    fmeta = json.loads(Path(a.features + '.json').read_text())
    if fmeta['identity'].get('arrays_sha256') not in (None, meta['arrays_sha256']):
        raise SystemExit('features were extracted from a different frame bundle')
    n = len(arr['split'])
    episode = arr['episode']
    task = np.asarray([meta['episodes'][e]['task'] for e in episode])
    w = arr['weight'].astype(np.float64)
    rng = np.random.default_rng(a.seed)
    split = arr['split']
    test = split == 1
    pool = split == 0
    prompts = {c: [fr['prompts'][c] for fr in meta['frames']] for c in meta['frames'][0]['prompts']}
    c0 = C0[a.env]
    tasks = sorted(set(task))
    onehot = np.zeros((n, len(tasks)), np.float32)
    onehot[np.arange(n), [tasks.index(t) for t in task]] = 1
    conds = [] if a.mode == 'vl' else [c for c in (a.conditions.split(',') if a.conditions else sorted(prompts))
                                       if c and c != c0]
    bow_c0 = hashed_bow(prompts[c0])
    bow_ctx = {c: hashed_bow([p.replace(q, ' ', 1) if p.startswith(q) else p for p, q in zip(prompts[c], prompts[c0])])
               for c in conds}
    slices = []
    for name in sorted(feats.files):
        x = feats[name].astype(np.float32).reshape(n, -1, feats[name].shape[-1])
        slices += [x[:, j] for j in range(x.shape[1]) if np.abs(x[:, j]).max() > 0]   # masked cameras: all zero
    base_slices = []
    if a.baseline_features:
        bfeats = np.load(a.baseline_features + '.npz')
        for name in sorted(bfeats.files):
            x = bfeats[name].astype(np.float32).reshape(n, -1, bfeats[name].shape[-1])
            base_slices += [x[:, j] for j in range(x.shape[1]) if np.abs(x[:, j]).max() > 0]
    targets = {k[2:]: [lab[k]] for k in lab.files if k.startswith('y_')}
    dct = lab['dct'][:, :, :a.dct_k]
    toks = []
    for d in range(dct.shape[1]):     # a fixed quantizer: edges from the training-pool frames, never from test
        for k in range(dct.shape[2]):
            edges = np.quantile(dct[pool, d, k], np.linspace(0, 1, a.bins + 1)[1:-1])
            toks.append(np.searchsorted(edges, dct[:, d, k]).astype(np.int32))
    targets['actions'] = toks + [lab['gripper_event'].astype(np.int32)]
    if a.targets:
        targets = {k: v for k, v in targets.items() if k in a.targets.split(',')}
    jobs = [(t, y) for t, ys in targets.items() if t != 'actions' for y in ys]
    jobs += [('actions#%d' % i, y) for i, y in enumerate(targets.get('actions', []))]
    if a.protocol == 'seen':
        val_eps = rng.choice(np.unique(episode[pool]), max(1, len(np.unique(episode[pool])) // 5), replace=False)
        val = np.isin(episode, val_eps) & pool
        folds = [(pool & ~val, val, test)]
    else:   # cross-fitting on the validation episodes only: no frame the probe sees was ever seen by the VLA
        fold = np.full(n, -1)
        for t in tasks:
            for i, e in enumerate(rng.permutation(np.unique(episode[test & (task == t)]))):
                fold[episode == e] = i % a.folds
        folds = [((fold >= 0) & (fold != f) & (fold != (f + 1) % a.folds), fold == (f + 1) % a.folds, fold == f)
                 for f in range(a.folds)]
    ce_all, choices, unseen_all = {}, {}, {}
    for tr, va, te in folds:
        fit = tr | va
        B = np.hstack([onehot, reduce(bow_c0, fit, a.text_dims, a.seed), zscore(arr['state'].astype(np.float32), fit)])
        Rb = (reduce(np.hstack([reduce(x, fit, a.pca, a.seed) for x in base_slices]), fit, a.r_dims, a.seed)
              if base_slices else None)
        R = reduce(np.hstack([reduce(x, fit, a.pca, a.seed) for x in slices]), fit, a.r_dims, a.seed)
        Cs = {c: reduce(bow_ctx[c], fit, a.text_dims, a.seed) for c in conds}
        results = Parallel(n_jobs=a.jobs)(delayed(run_target)(nm, y, B, Rb, R, Cs, w, tr, va, te, tasks, task, episode,
                                                              a.shuffle, a.seed) for nm, y in jobs)
        for nm, ce, choice, unseen in results:
            for sname, v in ce.items():
                ce_all.setdefault(nm, {}).setdefault(sname, np.zeros(n))[te] = v
            choices.setdefault(nm, []).append(choice)
            unseen_all[nm] = unseen_all.get(nm, 0) + unseen
    by = {}
    for nm, ces in ce_all.items():
        key = 'actions' if nm.startswith('actions#') else nm
        rec = by.setdefault(key, {'ce': {}, 'choice': {}, 'unseen_test_labels': 0, 'parts': 0})
        for sname, v in ces.items():
            rec['ce'][sname] = rec['ce'].get(sname, 0) + v[test]
        rec['choice'][nm] = choices[nm]
        rec['unseen_test_labels'] += unseen_all[nm]
        rec['parts'] += 1
    wt, tt, ee = w[test], task[test], episode[test]
    out = {'at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'env': a.env, 'features': a.features,
           'feature_identity': fmeta['identity'], 'settings': vars(a),
           'n': {'protocol': a.protocol, 'folds': len(folds), 'test': int(test.sum()),
                 'test_episodes': int(len(np.unique(ee))), 'train_first_fold': int(folds[0][0].sum())},
           'dims': {'B': B.shape[1], 'R': R.shape[1], 'C': a.text_dims}, 'targets': {}}
    for key, rec in by.items():
        ce = rec['ce']
        res = {'ce': {s: round(float(np.average(v, weights=wt)), 4) for s, v in ce.items()},
               'unseen_test_labels': rec['unseen_test_labels'], 'targets_in_code_length': rec['parts'],
               'choice': rec['choice']}
        d = ce['B'] - ce['B+R']
        res['V_VL'] = {'value': round(float(np.average(d, weights=wt)), 4), 'ci95': bootstrap(d, tt, ee, wt, a.boot)}
        res['by_condition'] = {}
        for c in conds:
            dt, de = ce['B'] - ce['B+C|' + c], ce['B+R'] - ce['B+R+C|' + c]
            res['by_condition'][c] = {
                'V_text': {'value': round(float(np.average(dt, weights=wt)), 4), 'ci95': bootstrap(dt, tt, ee, wt, a.boot)},
                'V_extra': {'value': round(float(np.average(de, weights=wt)), 4), 'ci95': bootstrap(de, tt, ee, wt, a.boot)}}
        out['targets'][key] = res
        print(json.dumps({'target': key, 'V_VL': res['V_VL'], 'ce_B': res['ce']['B']}), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
