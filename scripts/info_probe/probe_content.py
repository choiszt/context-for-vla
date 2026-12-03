#!/usr/bin/env python3
"""Per-content information (information probes, per-content table). CPU only.

What each content adds over the instruction, one content at a time, on decision labels that do not depend on how any
text is worded:
    V_text(k)  = CE(Y | B) - CE(Y | B, T_k)            the content's information, the text alone: this is I(C); C[0] is 0
                                                     by definition
  V_extra(k) = CE(Y | B, R) - CE(Y | B, R, T_k)      what is left of it beyond the C[0] checkpoint's features R (a
                                                     diagnostic of the text over fixed C[0] features; it is not I_feat,
                                                     which compares the features of the text-trained model with R)
B: task (categorical), the instruction (structured like the texts below), the state. T_k: the text content set k
adds to the C[0] prompt (build_contents.py), parsed into sections (subgoal / memory / layout / ...) and clauses:
  - each of the first 4 clauses of a section: a categorical template (numbers replaced by #) and its first 4 numbers
    (coordinates, centimetres, counts, ordinals); a clause without numbers that places something with image words gets
    them as coarse numbers (left -1 / right +1, top -1 / bottom +1), so a quadrant enters like a coordinate at one bit
    per axis;
  - a section with several clauses: two more slots, the clauses whose distinctive words (not shared by every clause
    of the section) appear in the instruction, in the order the instruction names them (the first and the second
    referent), so the readout can use the memory clause of the cube the instruction names without learning the lookup;
  - a section stating a displacement or a position along axes ("3 cm down", "dx -0.03", "x=0.57", or only "down"):
    signed x / y / z values;
  - RoboMME: every image coordinate <u, v> also as table coordinates (x, y) in the robot base frame, through a
    homography fit to the w8 state text's own facts (the image position of a held object and the gripper position in
    metres, gripper below 6 cm; no decision label involved), so reading a coordinate does not have to be learned
    separately for every clause from the frames that happen to have one;
  - word presence over the whole text (top 128 words).
So a coordinate enters as a number, and which object a clause is about stays tied to its position, instead of a bag of
words that loses both.

R enters through its linear readout (the main analysis's probe): the class log-probabilities of a logistic regression on
R (PCA to --r-dims), out-of-fold on the training rows, so the trees get what a linear readout reads from the features.
--segments (pi0.5 features only) keeps only the named pooled segments of head_k / head_v (base, left_wrist,
right_wrist, text, last); g_v_base, the base camera's grid, stays only with base. Used to see which part of the prefix
carries pi0.5's offset under any added text.
--arrays keeps only the named feature arrays, each optionally at one stored layer: 'h_img@2,h_txt@2' is the
third selected layer of each (an index into the json's layers.selected, or into all 18 layers for pi0.5); arrays
without a layer axis (head_act, head_patches, g_img, ...) are named bare. With --segments, one depth of pi0.5's
prefix: 'head_k@6,head_v@6,g_v_base@6' and the camera segments. Used for the read-out of every depth.
Readout: gradient-boosted trees (HistGradientBoostingClassifier), so the readout can do what the texts need, such as
using the memory clause of the cube the instruction names; boosting stops when the held-out selection fold's loss stops
improving, and the iteration with the lowest selection-fold CE (after the EPS mix) is used.
Protection as in probe.py, but decided per task: within each task, a larger input set replaces a smaller one only when
it beats it on that task's held-out selection episodes (at least 3; tasks with fewer are decided together as one group)
by more than one episode-clustered standard error,
and every prediction is mixed at EPS with the fallback (or the label prior), so V is never below about zero by
construction. Per task because most contents matter in a few tasks only (memory in the memory tasks), where a global
test would drown their gain in the frames they do not concern.

Labels (build_kin_labels.py; every environment): move, target_pos, target_delta (3 axes each, 8 quantile bins per axis
over all frames, cross-entropies summed), events_done, events_left (0..7, 7 = 7 or more); plus per environment
LIBERO subtask_idx (index of the current subtask phrase within the episode), phase, goal, satisfied, holding; RoboCasa
subtask (official segment index), stage; RoboMME completed.

Protocols: --protocol all (V_text only; every bundle episode, 5 folds by episode within task: the texts and labels
come from the simulator, no model is involved, so the episodes the VLAs trained on are as good as the validation
ones); --protocol test with --features (V_text and V_extra; validation episodes only, the same folds as probe.py's
crossfit, because the 100 % checkpoints' features on their own training frames can carry memorized actions).

Outputs: --out json (per target: CE per input set, V_text / V_extra per set with task -> episode bootstrap intervals,
how often each set fell back) and --out with .npz: per-frame test CE per (target, input set), for any later difference
(precision variants, leave-one-out) with the same bootstrap.

  python3 scripts/info_probe/probe_content.py --env robomme --frames runs/info-probe/frames-v1 --protocol all --out runs/info-probe/content/robomme-all.json
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse
import datetime
import json
import re
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import EPS, better, bootstrap, mix, reduce   # noqa: E402

warnings.filterwarnings('ignore')
NUM = re.compile(r'-?\d+(?:\.\d+)?')
WORD = re.compile(r'[a-z]+')
SLOTS, NUMS, VOCAB = 4, 4, 128
KIN = ('move', 'target_pos', 'target_delta', 'events_done', 'events_left')
ENV_LABELS = {'libero': ('subtask_idx', 'phase', 'goal', 'satisfied', 'holding'), 'robomme': ('completed',),
              'robocasa': ('subtask', 'stage')}
BINS, CAP = 8, 7
LAYERED = {'h_img', 'h_txt', 'head_k', 'head_v', 'g_v_base', 'head_k_img', 'head_v_img', 'head_k_txt', 'head_v_txt'}
GB = dict(learning_rate=0.12, max_iter=200, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0,
          early_stopping=True, scoring='loss', n_iter_no_change=10)


DIRS = {'forward': (0, 1), 'back': (0, -1), 'backward': (0, -1), 'left': (1, 1), 'right': (1, -1), 'up': (2, 1),
        'down': (2, -1)}
DIR_HEADS = ('displacement', 'action')


def axes(head, body):
    """Signed x / y / z stated in a section (0 for an axis it leaves out), or None. 'dx -0.03' and 'x=0.57' anywhere;
    direction words ('3 cm down', or 'down' alone = 1) only in displacement / action sections, after the last colon
    (so 'the back compartment' in 'move to the back compartment: 3 cm down' is not a direction)."""
    v = [0.0, 0.0, 0.0]
    found = False
    for ax, num in re.findall(r'\bd([xyz])\s*([+-]?\d+(?:\.\d+)?)', body) + re.findall(r'\b([xyz])=(-?\d+(?:\.\d+)?)', body):
        v['xyz'.index(ax)], found = float(num), True
    if head in DIR_HEADS:
        for num, unit, word in re.findall(r'(?:(\d+(?:\.\d+)?)\s*(cm|m)\s+)?\b(forward|backward|back|left|right|up|down)\b',
                                          body.split(':')[-1]):
            ax, sign = DIRS[word]
            mag = float(num) * (100.0 if unit == 'm' else 1.0) if num else 1.0
            v[ax], found = sign * mag, True
    return v if found else None


STOP = {'the', 'and', 'then', 'into', 'onto', 'with', 'from', 'that', 'this', 'was', 'were', 'are', 'now', 'its',
        'all', 'for', 'one', 'two', 'three', 'time', 'times', 'there', 'which', 'when', 'until'}


QUAD = {'left': (0, -1), 'right': (0, 1), 'top': (1, -1), 'upper': (1, -1), 'bottom': (1, 1), 'lower': (1, 1)}


def quadrant(clause):
    """Image words of a clause as (x, y) in {-1, 0, 1}, or None when it has none."""
    v, found = [0, 0], False
    for x in WORD.findall(clause.lower()):
        if x in QUAD:
            ax, sign = QUAD[x]
            v[ax], found = max(-1, min(1, v[ax] + sign)), True
    return v if found else None


PIXEL = re.compile(r'<(\d+), (\d+)>')


def fit_homography(strings):
    """RoboMME: image (u, v) -> table (x, y) from the w8 state text: 'holding the ... at <u, v>' with 'x=.., y=..,
    z=.. m', z < 0.06. Returns H (3 x 3) and the fit's rms residual in metres."""
    A, b = [], []
    for t in strings:
        m1 = re.search(r'holding the [^<;]*? at <(\d+), (\d+)>', t)
        m2 = re.search(r'x=(-?[\d.]+), y=(-?[\d.]+), z=(-?[\d.]+) m', t)
        if m1 and m2 and float(m2.group(3)) < 0.06:
            u, v = float(m1.group(1)), float(m1.group(2))
            x, y = float(m2.group(1)), float(m2.group(2))
            A += [[u, v, 1, 0, 0, 0, -u * x, -v * x], [0, 0, 0, u, v, 1, -u * y, -v * y]]
            b += [x, y]
    h = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]
    H = np.append(h, 1).reshape(3, 3)
    r = (np.array(A) @ h - np.array(b))
    return H, {'pairs': len(b) // 2, 'rms_m': round(float(np.sqrt(np.mean(r ** 2))), 4)}


def to_table(H, u, v):
    q = H @ np.array([u, v, 1.0])
    return [q[0] / q[2], q[1] / q[2]]


def instruction_words(instr):
    """Content words of the instruction in order (repeats kept; the first position counts)."""
    return [x for x in WORD.findall(NUM.sub(' ', instr.lower())) if len(x) >= 3 and x not in STOP]


def pointers(clauses, iw):
    """Up to two clauses whose distinctive words (not in every clause) occur in the instruction, ordered by where the
    instruction first names them: 'pick up the container hiding the red cube, then ... the green cube' -> the red
    clause, then the green one."""
    if len(clauses) < 2 or not iw:
        return []
    words = [set(WORD.findall(c.lower())) for c in clauses]
    common = set.intersection(*words)
    first = {}
    for i, x in enumerate(iw):
        first.setdefault(x, i)
    scored = sorted((min(first[x] for x in ws - common if x in first), j) for j, ws in enumerate(words)
                    if any(x in first for x in ws - common))
    return [clauses[j] for _, j in scored[:2]]


def parse(text):
    """Context text -> [(section header, [clauses])]; sections are lines, ' / ' parts or 'Header:' sentences."""
    out = []
    for sec in re.split(r'\n+|\s+/\s+|\.\s+(?=[A-Z][A-Za-z ]{0,30}:)', text.strip().lstrip('.;/ ').strip()):
        sec = sec.strip().strip('.').strip()
        if not sec:
            continue
        m = re.match(r'^([A-Za-z][A-Za-z ]{0,30}):\s*(.*)$', sec, re.S)
        head, body = (m.group(1).lower().strip(), m.group(2)) if m else ('', sec)
        clauses = [c.strip().strip('.').strip() for c in re.split(r';\s*|,\s*then\s+|\.\s+', body)]
        out.append((head, [c for c in clauses if c]))
    return out


class Structured:
    """Fitted on every string of the environment (all sets), so a template or word has one code in every set."""

    def __init__(self, strings, homography=None):
        self.H = homography
        parsed = [parse(s) for s in strings]
        tmpl, multi = {}, set()
        for p in parsed:
            for h, cl in p:
                for j, c in enumerate(cl[:SLOTS]):
                    tmpl.setdefault((h, j), Counter())[NUM.sub('#', c.lower())] += 1
                if len(cl) > 1:
                    multi.add(h)
                    for c in cl:
                        for q in (SLOTS, SLOTS + 1):
                            tmpl.setdefault((h, q), Counter())[NUM.sub('#', c.lower())] += 1
        self.slots = sorted(tmpl)   # (header, clause index); SLOTS, SLOTS + 1 = first and second instruction referent
        self.axis_heads = sorted({h for p in parsed for h, cl in p if axes(h, '; '.join(cl)) is not None})
        self.codes = {k: {t: i + 1 for i, (t, _) in enumerate(c.most_common(253))} for k, c in tmpl.items()}
        words = Counter(w for s in strings for w in set(WORD.findall(NUM.sub(' ', s.lower()))))
        self.vocab = {w: i for i, (w, _) in enumerate(words.most_common(VOCAB))}

    def transform(self, strings, instructions=None):
        """-> X (len x D float32; NaN = no number), categorical mask, column names; constant columns dropped.
        instructions (same length): enables the pointer slot."""
        pos = {k: i for i, k in enumerate(self.slots)}
        hpos = {h: i for i, h in enumerate(self.axis_heads)}
        S, A = len(self.slots), 3 * len(self.axis_heads)
        G = 2 * S if self.H is not None else 0          # table (x, y) of each slot's first image coordinate
        X = np.full((len(strings), S * (1 + NUMS) + A + G + len(self.vocab)), np.nan, np.float32)
        X[:, :S] = 0
        X[:, S * (1 + NUMS) + A + G:] = 0
        for r, s in enumerate(strings):
            iw = instruction_words(instructions[r]) if instructions is not None else []
            for h, cl in parse(s):
                v = axes(h, '; '.join(cl)) if h in hpos else None
                if v is not None:
                    X[r, S * (1 + NUMS) + 3 * hpos[h]:S * (1 + NUMS) + 3 * hpos[h] + 3] = v
                ptrs = [(SLOTS + i, c) for i, c in enumerate(pointers(cl, iw))]
                for j, c in list(enumerate(cl[:SLOTS])) + ptrs:
                    k = pos.get((h, j))
                    if k is None:
                        continue
                    X[r, k] = self.codes[(h, j)].get(NUM.sub('#', c.lower()), 254)
                    nums = [float(v) for v in NUM.findall(c)][:NUMS] or (quadrant(c) or [])
                    X[r, S + k * NUMS:S + k * NUMS + len(nums)] = nums
                    px = PIXEL.search(c) if G else None
                    if px:
                        X[r, S * (1 + NUMS) + A + 2 * k:S * (1 + NUMS) + A + 2 * k + 2] = to_table(
                            self.H, float(px.group(1)), float(px.group(2)))
            for w in set(WORD.findall(NUM.sub(' ', s.lower()))):
                if w in self.vocab:
                    X[r, S * (1 + NUMS) + A + G + self.vocab[w]] = 1
        names = (['cat:%s#%d' % k for k in self.slots] + ['num:%s#%d.%d' % (k[0], k[1], i) for k in self.slots
                                                          for i in range(NUMS)]
                 + ['axis:%s.%s' % (h, x) for h in self.axis_heads for x in 'xyz']
                 + ['table:%s#%d.%s' % (k[0], k[1], x) for k in self.slots for x in 'xy'][:G]
                 + ['w:' + w for w in self.vocab])
        cat = np.zeros(X.shape[1], bool)
        cat[:S] = True
        keep = np.array([len(np.unique(X[:, j][~np.isnan(X[:, j])])) > 1 or
                         (np.isnan(X[:, j]).any() and not np.isnan(X[:, j]).all()) for j in range(X.shape[1])])
        return X[:, keep], cat[keep], [n for n, k in zip(names, keep) if k]


def frame_matrix(st, keys, strings, instr=None):
    """Featurize each unique (string, instruction) pair once, then index per frame."""
    if instr is None:
        X, cat, names = st.transform(strings)
        return X[keys], cat, names
    pairs = sorted(set(zip(keys.tolist(), instr)))
    at = {p: i for i, p in enumerate(pairs)}
    X, cat, names = st.transform([strings[k] for k, _ in pairs], [q for _, q in pairs])
    return X[[at[p] for p in zip(keys.tolist(), instr)]], cat, names


def nll_proba(p, classes, y):
    col = {c: i for i, c in enumerate(classes)}
    j = np.array([col.get(t, -1) for t in y])
    out = np.full(len(y), -np.log(1e-6))
    ok = j >= 0
    out[ok] = -np.log(np.maximum(p[np.where(ok)[0], j[ok]], 1e-6))
    return out


def fit_gb(X, cat, y, w, tr, va, te, seed, ep, task, fallback=(), floor=None, gb=None):
    """Boosted trees on X (rows tr), iterations chosen on va; the nested fallback / 1-SE / EPS rules of probe.fit_one.
    Returns (test CE per frame, choice, val CE per frame)."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    def score(ce):
        return float(np.average(ce, weights=w[va])) if va.any() else 0.0
    fb = min(fallback, key=lambda f: score(f[0])) if fallback else None
    floor_val, floor_test = (fb[0], fb[1]) if fb is not None else (floor if floor is not None else (None, None))
    cand = None
    xt = X[tr]   # columns with fewer than two distinct values in the training rows carry nothing a tree can split on,
    seen = ~np.isnan(xt)   # and scikit-learn 1.9's binning fails on them (validation-only folds of ~700 frames)
    keep = np.where(seen, xt, np.inf).min(0) < np.where(seen, xt, -np.inf).max(0)
    X, cat = X[:, keep], cat[keep]
    if len(np.unique(y[tr])) >= 2 and keep.any():
        m = HistGradientBoostingClassifier(categorical_features=cat if cat.any() else None, random_state=seed,
                                           **(gb or GB))
        known = va & np.isin(y, np.unique(y[tr]))
        if known.sum() >= 10:   # stop when the selection fold's loss has not improved for 10 iterations
            m.fit(X[tr], y[tr], sample_weight=w[tr], X_val=X[known], y_val=y[known], sample_weight_val=w[known])
        else:
            m.set_params(early_stopping=False).fit(X[tr], y[tr], sample_weight=w[tr])
        best = None
        for it, (pv, pt) in enumerate(zip(m.staged_predict_proba(X[va]), m.staged_predict_proba(X[te]))):
            ce_val = mix(nll_proba(pv, m.classes_, y[va]), floor_val)
            s = score(ce_val)
            if best is None or s < best[0] - 1e-9:
                best = (s, it + 1, ce_val, mix(nll_proba(pt, m.classes_, y[te]), floor_test))
        cand = best
    if fb is not None:
        if cand is None:
            return fb[1], {'fallback': fb[2]}, fb[0]
        tv, tt, ev, wv = task[va], task[te], ep[va], w[va]
        use_t, use_v = np.zeros(len(tt), bool), np.zeros(len(tv), bool)
        small = [t for t in np.unique(tv) if len(np.unique(ev[tv == t])) < 3]
        groups = [[t] for t in np.unique(tv) if t not in small] + ([small] if small else [])
        for g in groups:
            m = np.isin(tv, g)
            if len(np.unique(ev[m])) >= 3 and better(cand[2][m], fb[0][m], wv[m], ev[m]):
                use_t[np.isin(tt, g)], use_v[m] = True, True
        if not use_t.any():
            return fb[1], {'fallback': fb[2]}, fb[0]
        return (np.where(use_t, cand[3], fb[1]), {'iters': cand[1], 'tasks': int(len(np.unique(tt[use_t])))},
                np.where(use_v, cand[2], fb[0]))
    if cand is None:
        const = lambda rows: np.where(y[rows] == y[tr][0], 0.0, -np.log(1e-6))
        return const(te), None, const(va)
    return cand[3], {'iters': cand[1]}, cand[2]


def stack_features(R, y, tr, rest, episode, seed, k=3, C=0.1, readout='lr'):
    """R through its linear readout, the main analysis's probe, as compact inputs for the trees: the class
    log-probabilities of a logistic regression on R, out-of-fold on the training rows (k folds by episode) and fit on
    all training rows for the other rows. Trees on the raw reduced features read far less of R than a linear readout
    does (LIBERO phase: I(R) 0.01-0.06 against 0.19-0.27 in the main analysis).
    readout 'mlp' (a capacity check): one hidden layer of 256 ReLU units, L2 3 (chosen on synthetic data: better than
    the logistic readout on a linear and an XOR label), 200 Adam epochs, in place of the logistic regression; used the
    same way (out-of-fold log-probabilities, floored at log 1e-6)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    classes = np.unique(y[tr])
    out = np.full((len(y), max(1, len(classes))), np.log(1e-3), np.float32)
    if len(classes) < 2:
        return out
    col = {c: i for i, c in enumerate(classes)}

    def fit_predict(fit_rows, pred_rows):
        if len(np.unique(y[fit_rows])) < 2 or not pred_rows.any():
            return
        block = np.full((int(pred_rows.sum()), len(classes)), np.log(1e-3), np.float32)
        if readout == 'mlp':
            m = MLPClassifier(hidden_layer_sizes=(256,), alpha=3.0, max_iter=200, random_state=seed)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                m.fit(R[fit_rows], y[fit_rows])
            block[:, [col[c] for c in m.classes_]] = np.maximum(m.predict_log_proba(R[pred_rows]), np.log(1e-6))
        else:
            m = LogisticRegression(C=C, max_iter=300, tol=1e-3).fit(R[fit_rows], y[fit_rows])
            block[:, [col[c] for c in m.classes_]] = m.predict_log_proba(R[pred_rows])
        out[pred_rows] = block
    perm = np.random.default_rng(seed).permutation(np.unique(episode[tr]))
    for i in range(k):
        hold = tr & np.isin(episode, perm[i::k])
        fit_predict(tr & ~hold, hold)
    fit_predict(tr, rest)
    return out


def run_target(name, ys, Xb, catb, R, Ts, w, tr, va, te, task, episode, seed, gb=None, shuffle=False, r_readout='lr'):
    """Label vectors (CEs summed) on one fold: B, B+T_k, and with R: B+R, B+R+T_k. shuffle: the labels of the
    training and selection frames are permuted within each task (control: every V near 0)."""
    ce, picks = {}, {}
    rng = np.random.default_rng(seed)
    for y in ys:
        if shuffle:
            y = y.copy()
            for t in np.unique(task):
                m = (tr | va) & (task == t) & (y >= 0)
                y[m] = rng.permutation(y[m])
        ok = y >= 0
        a_tr, a_va, a_te = tr & ok, va & ok, te & ok
        cls, cnt = np.unique(y[a_tr], return_counts=True)
        prior = dict(zip(cls.tolist(), ((cnt + 1) / (cnt.sum() + len(cls))).tolist()))
        prior_ce = lambda rows: -np.log(np.array([prior.get(t, 1e-6) for t in y[rows]]))
        res = {}

        def run(sname, X, cat, fallback=(), floor=None):
            per, pick, ce_val = fit_gb(X, cat, y, w, a_tr, a_va, a_te, seed, episode, task, fallback, floor, gb)
            full = np.zeros(int(te.sum()))
            full[ok[te]] = per
            res[sname] = (full, pick, ce_val, per)

        def fb(*names):
            return [(res[n][2], res[n][3], n) for n in names]
        run('B', Xb, catb, floor=(prior_ce(a_va), prior_ce(a_te)))
        Rs = stack_features(R, y, a_tr, a_va | a_te, episode, seed, readout=r_readout) if R is not None else None
        if Rs is not None:
            run('B+R', np.hstack([Xb, Rs]), np.concatenate([catb, np.zeros(Rs.shape[1], bool)]), fb('B'))
        for k, (Xt, catt) in Ts.items():
            run('B+T|' + k, np.hstack([Xb, Xt]), np.concatenate([catb, catt]), fb('B'))
            if Rs is not None:
                run('B+R+T|' + k, np.hstack([Xb, Rs, Xt]),
                    np.concatenate([catb, np.zeros(Rs.shape[1], bool), catt]), fb('B+R', 'B+T|' + k))
        for s, v in res.items():
            ce[s] = ce.get(s, 0) + v[0]
            picks.setdefault(s, []).append(v[1])
    return name, ce, picks


def fold_features(slices, fit, pca, r_dims, seed):
    """R of one fold: every feature slice reduced to pca dims, concatenated, reduced to r_dims (fit on fit rows)."""
    return reduce(np.hstack([reduce(x, fit, pca, seed) for x in slices]), fit, r_dims, seed)


def subtask_index(meta, episode, local, phrase):
    """LIBERO: index of the current subtask phrase within the episode (changes counted on the decision grid)."""
    out = np.full(len(episode), -1, np.int32)
    for e in np.unique(episode):
        rows = np.where(episode == e)[0]
        rows = rows[np.argsort(local[rows])]
        k, prev = 0, None
        for r in rows:
            if prev is not None and phrase[r] != prev:
                k += 1
            out[r], prev = min(k, CAP), phrase[r]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--env', required=True, choices=sorted(ENV_LABELS))
    ap.add_argument('--frames', required=True)
    ap.add_argument('--protocol', default='all', choices=('all', 'test'))
    ap.add_argument('--features', default='', help='a d100 C[0] shard out/features prefix (needs --protocol test)')
    ap.add_argument('--segments', default='', help='pi0.5 features: keep only these pooled segments, comma-separated '
                                                   '(default: every slice)')
    ap.add_argument('--arrays', default='', help='keep only these feature arrays, NAME or NAME@LAYER (index into the '
                                                 'stored layer axis), comma-separated (default: every array)')
    ap.add_argument('--sets', default='', help='content set keys (default: every set; with --features: every set '
                                               'except combos)')
    ap.add_argument('--targets', default='')
    ap.add_argument('--contents', default='', help='another set group of build_contents.py --group: reads '
                                                   '<env>.contents-<group>.{json,npz} (homography from the main one)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--pca', type=int, default=16)
    ap.add_argument('--r-dims', type=int, default=128, help='dims of R before its logistic readout (as probe.py)')
    ap.add_argument('--boot', type=int, default=500)
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--seed', type=int, default=20261029, help='folds and readout seed')
    ap.add_argument('--bins', type=int, default=BINS, help='quantile bins per axis of the continuous labels')
    ap.add_argument('--leaves', type=int, default=GB['max_leaf_nodes'], help='readout capacity: leaves per tree')
    ap.add_argument('--shuffle', action='store_true', help='control: labels permuted within task in training')
    ap.add_argument('--r-readout', choices=('lr', 'mlp'), default='lr',
                    help='readout of R before the trees: logistic regression (main) or a one-hidden-layer MLP (11-08)')
    a = ap.parse_args()
    if a.features and a.protocol != 'test':
        raise SystemExit('--features needs --protocol test')
    from joblib import Parallel, delayed
    t0 = time.time()
    prefix = Path(a.frames) / a.env
    arr = np.load(str(prefix) + '.npz')
    meta = json.loads(Path(str(prefix) + '.json').read_text())
    lab = np.load(str(prefix) + '.labels.npz')
    lab_meta = json.loads(Path(str(prefix) + '.labels.json').read_text())
    kin = np.load(str(prefix) + '.kin.npz')
    cpre = str(prefix) + '.contents' + ('-' + a.contents if a.contents else '')
    cmeta = json.loads(Path(cpre + '.json').read_text())
    cidx = np.load(cpre + '.npz')
    n = len(arr['split'])
    episode, local = arr['episode'], arr['local']
    task = np.asarray([meta['episodes'][e]['task'] for e in episode])
    w = arr['weight'].astype(np.float64)
    split = arr['split']
    c0 = meta['c0_condition']
    instr = [fr['prompts'][c0] for fr in meta['frames']]

    sets = [s for s in cmeta['sets'] if (not a.sets and (not a.features or s['kind'] != 'combo'))
            or s['key'] in a.sets.split(',')]
    H, hfit = None, None
    if a.env == 'robomme':
        main_sets = json.loads(Path(str(prefix) + '.contents.json').read_text())['sets'] if a.contents else cmeta['sets']
        H, hfit = fit_homography(next(s for s in main_sets if s['key'] == 'I+St-xy')['strings'])
    st = Structured(sorted({x for s in cmeta['sets'] for x in s['strings']}), H)
    Ts = {s['key']: frame_matrix(st, cidx[s['key']], s['strings'], instr)[:2] for s in sets}
    ist = Structured(sorted(set(instr)))
    u = sorted(set(instr))
    pos = {x: i for i, x in enumerate(u)}
    Xi, cati, _ = frame_matrix(ist, np.array([pos[x] for x in instr]), u)
    tasks = sorted(set(task))
    Xb = np.hstack([np.array([tasks.index(t) for t in task], np.float32)[:, None], Xi,
                    arr['state'].astype(np.float32)])
    catb = np.concatenate([[len(tasks) <= 254], cati, np.zeros(arr['state'].shape[1], bool)])
    if len(tasks) > 254:
        raise SystemExit('too many tasks for a categorical feature')

    targets = {}
    for k in ('move', 'target_pos', 'target_delta'):
        v = kin[k]
        targets[k] = [np.searchsorted(np.quantile(v[:, j], np.linspace(0, 1, a.bins + 1)[1:-1]), v[:, j]).astype(np.int32)
                      for j in range(3)]
    for k in ('events_done', 'events_left'):
        targets[k] = [np.minimum(kin[k], CAP).astype(np.int32)]
    for k in ENV_LABELS[a.env]:
        if k == 'subtask_idx':
            phrase = np.asarray(lab_meta['vocab']['subtask'], object)[lab['y_subtask']]
            targets[k] = [subtask_index(meta, episode, local, phrase)]
        else:
            targets[k] = [lab['y_' + k].astype(np.int32)]
    if a.targets:
        targets = {k: v for k, v in targets.items() if k in a.targets.split(',')}

    rng = np.random.default_rng(a.seed)
    fold = np.full(n, -1)
    if a.protocol == 'test':   # the folds of probe.py's crossfit: validation episodes only, same seed and order
        for t in tasks:
            for i, e in enumerate(rng.permutation(np.unique(episode[(split == 1) & (task == t)]))):
                fold[episode == e] = i % a.folds
    else:
        for t in tasks:
            for i, e in enumerate(rng.permutation(np.unique(episode[task == t]))):
                fold[episode == e] = i % a.folds
    used = fold >= 0
    folds = [((fold >= 0) & (fold != f) & (fold != (f + 1) % a.folds), fold == (f + 1) % a.folds, fold == f)
             for f in range(a.folds)]

    slices = []
    if a.features:
        feats = np.load(a.features + '.npz')
        fmeta = json.loads(Path(a.features + '.json').read_text())
        if fmeta['identity'].get('arrays_sha256') not in (None, meta['arrays_sha256']):
            raise SystemExit('features were extracted from a different frame bundle')
        keep = [s for s in a.segments.split(',') if s]
        seg_names = (fmeta.get('segments') or {}).get('names') or []
        if set(keep) - set(seg_names):
            raise SystemExit('--segments %s: the features have segments %s' % (keep, seg_names))
        pick = {}
        for s in (s for s in a.arrays.split(',') if s):
            name, _, d = s.partition('@')
            pick[name] = int(d) if d else None
        if set(pick) - set(feats.files):
            raise SystemExit('--arrays %s: the features have %s' % (sorted(pick), sorted(feats.files)))
        for name in sorted(feats.files):
            if pick and name not in pick:
                continue
            arr = feats[name]
            if pick.get(name) is not None:   # one stored layer, kept as a layer axis of 1
                d = pick[name]
                if name not in LAYERED or not 0 <= d < arr.shape[1]:
                    raise SystemExit('--arrays %s@%d: %s %s has no such layer' % (name, d, name, arr.shape))
                arr = arr[:, d:d + 1]
            if keep and name == 'g_v_base':
                if 'base' not in keep:
                    continue
            elif keep:
                if arr.ndim != 4 or arr.shape[2] != len(seg_names):
                    raise SystemExit('--segments: no segment axis in %s %s' % (name, arr.shape))
                arr = arr[:, :, [seg_names.index(s) for s in keep]]
            x = arr.astype(np.float32).reshape(n, -1, arr.shape[-1])
            slices += [x[:, j] for j in range(x.shape[1]) if np.abs(x[:, j]).max() > 0]

    gb = dict(GB, max_leaf_nodes=a.leaves)
    Rs = (Parallel(n_jobs=min(a.jobs, len(folds)))(delayed(fold_features)(slices, tr | va, a.pca, a.r_dims, a.seed)
                                                     for tr, va, te in folds) if slices else [None] * len(folds))
    jobs = []
    for fi, (tr, va, te) in enumerate(folds):
        jobs += [(fi, nm, [y], Rs[fi], tr, va, te) for nm, ys in targets.items() for y in ys]
    print(json.dumps({'env': a.env, 'protocol': a.protocol, 'frames_used': int(used.sum()), 'sets': len(Ts),
                      'targets': list(targets), 'B_dims': Xb.shape[1], 'jobs': len(jobs),
                      'T_dims': {k: v[0].shape[1] for k, v in Ts.items()}}), flush=True)
    results = Parallel(n_jobs=a.jobs, verbose=0)(
        delayed(run_target)(nm, ys, Xb, catb, R, Ts, w, tr, va, te, task, episode, a.seed + fi, gb, a.shuffle,
                            a.r_readout)
        for fi, nm, ys, R, tr, va, te in jobs)
    ce_all, picks_all = {}, {}
    for (fi, nm, ys, R, tr, va, te), (_, ce, picks) in zip(jobs, results):
        for s, v in ce.items():
            acc = ce_all.setdefault(nm, {}).setdefault(s, np.zeros(n))
            acc[te] += v
        for s, p in picks.items():
            picks_all.setdefault(nm, {}).setdefault(s, []).extend(p)
    wt, tt, ee = w[used], task[used], episode[used]
    out = {'at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'env': a.env, 'settings': vars(a),
           'readout': dict(gb, model='HistGradientBoostingClassifier', eps=EPS, bins=a.bins, shuffle=a.shuffle,
                           R_input=('class log-probabilities of a one-hidden-layer MLP on R (256 ReLU, L2 3)'
                                    if a.r_readout == 'mlp' else
                                    'class log-probabilities of a logistic regression on R (C 0.1)')
                                   + ', out-of-fold on the training rows, 3 folds by episode'),
           'homography': None if H is None else {'H': np.round(H, 8).tolist(), **hfit},
           'n': {'frames': int(used.sum()), 'episodes': int(len(np.unique(ee))), 'tasks': int(len(np.unique(tt)))},
           'sets': {s['key']: {k: s[k] for k in ('name', 'contents', 'kind', 'release', 'condition')} for s in sets},
           'dims': {'B': int(Xb.shape[1]), 'R': 0 if R is None else int(R.shape[1]), 'R_slices': len(slices),
                    'T': {k: int(v[0].shape[1]) for k, v in Ts.items()}},
           'targets': {}, 'minutes': None}
    save = {}
    for nm, ces in ce_all.items():
        rec = {'ce': {s: round(float(np.average(v[used], weights=wt)), 4) for s, v in ces.items()},
               'fallback_share': {s: round(float(np.mean([isinstance(p, dict) and 'fallback' in p for p in ps])), 3)
                                  for s, ps in picks_all[nm].items()},
               'iters_median': {s: float(np.median([p['iters'] for p in ps if isinstance(p, dict) and 'iters' in p]
                                                   or [0])) for s, ps in picks_all[nm].items()},
               'tasks_used_mean': {s: round(float(np.mean([p.get('tasks', 0) if isinstance(p, dict) else 0
                                                           for p in ps])), 2) for s, ps in picks_all[nm].items()},
               'V_text': {}, 'V_extra': {}}
        for k in Ts:
            d = ces['B'][used] - ces['B+T|' + k][used]
            rec['V_text'][k] = {'value': round(float(np.average(d, weights=wt)), 4),
                                'ci95': bootstrap(d, tt, ee, wt, a.boot)}
            if 'B+R' in ces:
                d = ces['B+R'][used] - ces['B+R+T|' + k][used]
                rec['V_extra'][k] = {'value': round(float(np.average(d, weights=wt)), 4),
                                     'ci95': bootstrap(d, tt, ee, wt, a.boot)}
        if 'B+R' in ces:
            d = ces['B'][used] - ces['B+R'][used]
            rec['V_VL'] = {'value': round(float(np.average(d, weights=wt)), 4), 'ci95': bootstrap(d, tt, ee, wt, a.boot)}
        out['targets'][nm] = rec
        for s, v in ces.items():
            save['%s|%s' % (nm, s)] = v[used].astype(np.float32)
    save['_task'], save['_episode'], save['_weight'] = tt, ee, wt
    out['minutes'] = round((time.time() - t0) / 60, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')
    np.savez(str(Path(a.out).with_suffix('.npz')), **save)
    print(json.dumps({'out': a.out, 'minutes': out['minutes']}), flush=True)


if __name__ == '__main__':
    main()
