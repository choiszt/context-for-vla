#!/usr/bin/env python3
"""Incremental-information metric v1 (Context-for-VLA, 2026-10-14).

v1 keeps the decision variables of v0 (info_metric_v0.py, a project note) and fixes what
section 12.1 of the results page lists as known problems:

 1 Unit = the episode. A task's information is what the whole episode needs, every decision of it: a two-pick
   container episode needs two container identities, a sequence episode every move. (v0 kept per-step averages as the
   primary unit; they stay only for the loss readout.)
 2 Min-entropy next to Shannon. 2^-H_inf is the success of the best guess, which is what a policy without the
   information can do. The @0% "withheld" pattern (the progress state is partly readable from how many items are
   withheld) is measured as a min-entropy reduction on the released text (mme_text_stats_v1.py).
 3 Partial reveal per episode. A dose shows a fixed set of item ranks for the whole episode
   (robomme_context.dose_eligible_ranks), so a needed item is known or unknown for the whole episode: the expected
   success factor is P(shown) + P(withheld) 2^-b, not 2^-(share x b) as in v0.
 4 Anchored guessing model; P and M are not additive. Per task, S* = success with the full information (I+PM; D100
   for the dose waves; L3 for LIBERO). Any condition c is predicted as s_c = S* E_episodes[prod_i f_i(c)]: each needed
   decision variable i contributes 1 when the text resolves it and 2^-(eta b_i) when it does not. Bits add in the
   exponent, so gains are super-additive when an episode needs both fields. Nothing is fitted at eta = 1; unlike
   v0, the prediction of a condition does not use that condition's own success.
 5 Predictive tests: leave-one-category-out (RoboMME) and leave-one-environment-out, comparing (a) no information
   effect, (b) has-information only, (c) bits with eta = 1, (d) bits with one eta per family, (e) bits with one eta per
   family x information type.
 6 Pre-registered predictions for the LIBERO unified-template wave (ladder-u1, 2026-10-14): UPM / UN / A1-A3 carry 0
   bits; the K dial leaves log2 K bits of the goal-suite task identity.

Inputs: as v0, plus a project note; results default to the 10-13 snapshot
(a project note) and the 10-12 LIBERO cross-model snapshot.
Outputs (a project note/): info-metric-v1.csv / .json, info-metric-v1-{anchor,dose,heldout}.png.
Needs numpy (+ matplotlib for the plots).
"""
import argparse
import collections
import csv
import hashlib
import itertools
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import info_metric_v0 as V0  # noqa: E402  (decision variables, results access, LIBERO helpers, scoring)

REPO = V0.REPO
L2 = math.log2
DOSES = ("D0", "D25", "D50")
MME_TASKS, RC_TASKS = V0.MME_TASKS, V0.RC_TASKS
CATEGORY = V0.ROBOMME_FAMILIES
NEEDED_ONE = {"VideoUnmask", "ButtonUnmask", "VideoUnmaskSwap", "ButtonUnmaskSwap", "VideoRepick",
              "VideoPlaceButton", "VideoPlaceOrder"}  # the decision needs one listed memory item (two for two picks)
NEEDED_ALL = {"PickHighlight", "MoveCube", "InsertPeg", "PatternLock", "RouteStick"}  # every listed item is needed
P_FULL = {"I+P", "I+PM", "D100", "I+PM-KV", "C+PM", "C", "I+PM-nc"}  # C: the subgoal names the next step (as v0)
P_NONE = {"N", "I", "I+M", "I+M-nc"}
M_FULL = {"I+M", "I+PM", "D100", "I+PM-KV", "C+PM"}
M_NONE = {"N", "I", "I+P"}
MAIN = ("pi05", "groot", "hy")


# ============================================================================ RoboMME: episodes and factors
def mme_episodes(stats, vis):
    """Per training episode: progress bits, the bits of each needed memory item (after the model's own visibility),
    the coordinate-free / subgoal shares, and the dose reveal (items shown at the last memory-active frame)."""
    keys = {k for r in stats["episodes"] for k, v in r.items() if isinstance(v, (int, float)) and k != "memory_onset"}
    out = collections.defaultdict(list)
    for r0 in stats["episodes"]:
        r = {**{k: 0 for k in keys}, **r0}
        b = V0.mme_episode_bits(r)
        task, diff, ins = r["task"], r["difficulty"], r["instruction"]
        live = vis == "hist6" and task in V0.LIVE_REVEAL and r["m_active"]
        keep = 1 - (r["m_active_hywin"] / r["m_active"] if live else 0.0)
        L = r.get("m_final_items") or 0
        if task in V0.N_BINS:
            n = V0.N_BINS[task][diff]
            items = [L2(n)] + ([L2(n - 1)] if "finally pick up another container" in ins else [])
        elif task in NEEDED_ONE:
            items = [b["bM"]]
        elif task in NEEDED_ALL:
            items = [b["bM_ep"] / max(L, 1)] * max(L, 1)
        else:
            items = []
        out[task].append(dict(task=task, BP=b["bP_ep"], items=[x * keep for x in items], nc_keep=b["nc_keep"],
                              c_keep=b["c_keep"], L=L, rev={c: r.get("m_final_rev_" + c, 0) for c in DOSES}))
    return out


def rho_tables(stats):
    """Residual share of the progress state left by each dose / subgoal text: min-entropy (guessing) and Shannon."""
    mi = stats["progress_mi"]
    rmin, rsh = {}, {}
    for t in MME_TASKS:
        rmin[t] = {c: 1 - (mi[t]["fracmin_counter_" + c] or 0.0) for c in DOSES}
        rsh[t] = {c: 1 - (mi[t]["frac_counter_" + c] or 0.0) for c in DOSES}
    return rmin, rsh


def prog_factor(ep, cond, eta, rho):
    if ep["BP"] == 0 or cond in P_FULL:
        return 1.0
    if cond in P_NONE:
        return 2 ** (-eta * ep["BP"])
    return 2 ** (-eta * ep["BP"] * rho[ep["task"]][cond])  # doses


def mem_factor(ep, cond, eta):
    items = ep["items"]
    B = sum(items)
    if not items or cond in M_FULL:
        return 1.0
    if cond in M_NONE:
        return 2 ** (-eta * B)
    if cond in ("I+M-nc", "I+PM-nc"):
        return 2 ** (-eta * B * (1 - ep["nc_keep"]))
    if cond == "C":
        return 2 ** (-eta * B * (1 - ep["c_keep"]))
    L, k = ep["L"], ep["rev"][cond]
    if L == 0:
        return 2 ** (-eta * B)
    if ep["task"] in NEEDED_ALL:
        return 2 ** (-eta * B * (1 - k / L))
    # the needed items are specific ranks among the L listed; the dose shows k of the L ranks at random
    j = min(len(items), L)
    tot = 0.0
    for size in range(j + 1):
        if not 0 <= k - size <= L - j:
            continue
        p = math.comb(L - j, k - size) / math.comb(L, k)
        for shown in itertools.combinations(range(j), size):
            tot += p * 2 ** (-eta * sum(items[i] for i in range(j) if i not in shown))
    return tot


def mme_task_info(eps, rmin, rsh):
    """Per task and condition: E[factor] at eta=1 (-> unrevealed min-entropy U), revealed min-entropy and Shannon bits
    per episode, and the v0-style per-step numbers for reference."""
    conds = ["N", "I", "I+P", "I+M", "I+PM", "D0", "D25", "D50", "D100", "I+PM-KV", "C", "C+PM", "I+M-nc", "I+PM-nc"]
    out = {}
    for t in MME_TASKS:
        E = eps[t]
        res = {"U": {}, "Lmin": {}, "Lsh": {}, "bits_total_mean": sum(e["BP"] + sum(e["items"]) for e in E) / len(E)}
        for c in conds:
            f = sum(prog_factor(e, c, 1.0, rmin) * mem_factor(e, c, 1.0) for e in E) / len(E)
            res["U"][c] = -L2(f)
            sh = 0.0
            for e in E:  # expected Shannon bits the text reveals in this episode
                if c in P_FULL:
                    sh += e["BP"]
                elif c in DOSES:
                    sh += e["BP"] * (1 - rsh[t][c])
                B = sum(e["items"])
                if c in M_FULL:
                    sh += B
                elif c in ("I+M-nc", "I+PM-nc"):
                    sh += B * e["nc_keep"]
                elif c == "C":
                    sh += B * e["c_keep"]
                elif c in DOSES and e["L"]:
                    sh += B * e["rev"][c] / e["L"]
            res["Lsh"][c] = sh / len(E)
        for c in conds:
            res["Lmin"][c] = res["U"]["N"] - res["U"][c]
        out[t] = res
    return out


# ============================================================================ RoboCasa and LIBERO
def rc_U(rc, task, cond):
    """unrevealed bits (strict, v0 per-step value; no per-episode structure in the RoboCasa statistics)."""
    b = rc[task]["strict"]["bits"]
    full = b["I+PM"]
    return full - b.get(cond, 0.0) if cond not in ("N", "I") else full


def libero_U(instruction, level):
    group = next((g for g in V0.LIBERO_GROUPS if instruction in g), [instruction])
    if level == "L3" or level not in ("L0", "L1", "L2"):
        return 0.0
    same = [t for t in group if V0.libero_text(level, t) == V0.libero_text(level, instruction)]
    return L2(len(same))


# ============================================================================ outcomes
def experiments_v1():
    """(family, env, subset, conditions, source, N source, anchor condition, anchor source, role, flags)."""
    S = V0.src
    E = []
    pi = S("pi05", ["w1", "w2s"], 29999, {5})
    pi012 = S("pi05", [("w1", {0, 1, 2})], 29999, {5})
    w2t = S("pi05", ["w2t"], 29999, {5})
    E += [("pi05", "robomme", "d100", ["N", "I", "I+P", "I+M"], pi, pi, "I+PM", pi, "field", [])]
    E += [("pi05", "robomme", "d100", list(DOSES), w2t, pi012, "D100", w2t, "dose", [])]
    E += [("pi05", "robomme", "d100", ["I+PM-KV", "C", "C+PM"], w2t, pi012, "I+PM", pi012, "form", [])]
    E += [("pi05", "robomme", "d100", ["I+M-nc", "I+PM-nc"], S("pi05", ["w4n"], 29999, {5}), pi012, "I+PM", pi012,
           "nocoord", [])]
    for sub, w in (("d010", "w3d10"), ("d025", "w2d"), ("d050", "w3d50")):
        s = S("pi05", [w], 29999, {5}, subset=sub)
        E += [("pi05", "robomme", sub, ["N", "I"], s, s, "I+PM", s, "data", [])]
    for st in (30000, 59999):
        js = S("pi05", ["w1"], st, {5}, mode="joint")
        E += [("pi05", "robomme", "d100", ["N", "I", "I+P", "I+M"], js, js, "I+PM", js, "joint", ["joint_%dk" % round(st / 1000)])]
    g = S("gr00t-n1.6", [("g16r", {0, 1, 2}), ("g16", {3, 4})], 20000, {16})
    g012 = S("gr00t-n1.6", [("g16r", {0, 1, 2})], 20000, {16})
    gt = S("gr00t-n1.6", ["g16"], 20000, {16})
    E += [("groot", "robomme", "d100", ["N", "I", "I+P", "I+M"], g, g, "I+PM", g, "field", [])]
    E += [("groot", "robomme", "d100", list(DOSES), gt, g012, "D100", gt, "dose", [])]
    E += [("groot", "robomme", "d100", ["I+PM-KV", "C", "C+PM"], gt, g012, "I+PM", g012, "form", [])]
    gf = S("gr00t-n1.6", ["g16f"], 20000, {16})
    E += [("groot_frozen", "robomme", "d100", ["N", "I"], gf, gf, "I+PM", gf, "field", ["variant"])]
    h = S("hy-vla", ["hy"], 30000, {10})
    h012 = S("hy-vla", [("hy", {0, 1, 2})], 30000, {10})
    ht = S("hy-vla", ["hyt"], 30000, {10})
    E += [("hy", "robomme", "d100", ["N", "I", "I+P", "I+M"], h, h, "I+PM", h, "field", [])]
    E += [("hy", "robomme", "d100", list(DOSES), ht, h012, "D100", ht, "dose", [])]
    E += [("hy", "robomme", "d100", ["I+PM-KV", "C", "C+PM"], ht, h012, "I+PM", h012, "form", [])]
    E += [("hy", "robomme", "d100", ["I+M-nc", "I+PM-nc"], ht, h012, "I+PM", h012, "nocoord", [])]
    hk = S("hy-vla", ["hyk1"], 30000, {10})
    E += [("hy_k1", "robomme", "d100", ["N", "I"], hk, hk, "I+PM", hk, "field", ["variant"])]
    h25 = S("hy-vla", ["hy"], 30000, {10}, subset="d025")
    E += [("hy", "robomme", "d025", ["N", "I"], h25, h25, "I+PM", h25, "data", [])]
    xv = S("x-vla", ["xvr"], 30000)  # whole 30-step chunk (the page's main matrix); xv 5-step units are diagnostic
    E += [("xvla", "robomme", "d100", ["N", "I", "I+P", "I+M"], xv, xv, "I+PM", xv, "field", ["low_execution"])]
    of = S("openvla-oft", ["oft"], 30000)
    E += [("oft", "robomme", "d100", ["N", "I", "I+P", "I+M"], of, of, "I+PM", of, "field", ["low_execution"])]
    # ---------------------------------------------------------------- RoboCasa (std setting)
    pr = S("pi05", ["w1", "w2s"], 29999, {5}, mode="robocasa")
    pr012 = S("pi05", [("w1", {0, 1, 2})], 29999, {5}, mode="robocasa")
    E += [("pi05", "robocasa", "d100", ["N", "I", "I+P", "I+M"], pr, pr, "I+PM", pr, "field", ["pi05_robocasa_d100_anomaly"])]
    E += [("pi05", "robocasa", "d100", list(DOSES), w2t, pr012, "D100", w2t, "dose", ["pi05_robocasa_d100_anomaly"])]
    s = S("pi05", ["w2d"], 29999, {5}, subset="d025")
    E += [("pi05", "robocasa", "d025", ["N", "I"], s, s, "I+PM", s, "data", [])]
    for sub in ("d100", "d025"):
        role = "field" if sub == "d100" else "data"
        g = S("gr00t-n1.6", ["g16"], 20000, {5}, subset=sub)
        E += [("groot", "robocasa", sub, ["N", "I"], g, g, "I+PM", g, role, [])]
        hh = S("hy-vla", ["hy"], 30000, {5}, subset=sub)
        E += [("hy", "robocasa", sub, ["N", "I"], hh, hh, "I+PM", hh, role, [])]
    return E


EXCLUDE = {"pi05_robocasa_d100_anomaly"}


def units(R, s, env, cond):
    return V0.get_units(R, s, env, cond)


def outcome_rows_v1(R, info, rc):
    rows = []
    for fam, env, sub, conds, src_c, src_n, acond, src_a, role, flags in experiments_v1():
        A = units(R, src_a, env, acond)
        N = units(R, src_n, env, "N")
        for cond in conds:
            C = units(R, src_c if cond != "N" else src_n, env, cond)
            common = sorted(set(C) & set(A) & set(N))
            if not common:
                continue
            tasks = sorted(C[common[0]]["tasks"])
            for task in tasks:
                vals = [(V0.task_rate(C[x], task), V0.task_rate(A[x], task), V0.task_rate(N[x], task)) for x in common]
                vals = [v for v in vals if None not in v]
                if not vals:
                    continue
                sc, sa, sn = (sum(v[i] for v in vals) / len(vals) for i in range(3))
                if env == "robomme":
                    mi = info[V0.VIS_OF.get(fam, "single")][task]
                    U, UN = mi["U"][cond], mi["U"]["N"]
                    cat = CATEGORY[task]
                else:
                    U, UN, cat = rc_U(rc, task, cond), rc_U(rc, task, "N"), "RoboCasa"
                rows.append(dict(family=fam, env=env, subset=sub, condition=cond, anchor=acond, task=task, category=cat,
                                 role=role, flags=";".join(flags), s_cond=sc, s_anchor=sa, s_N=sn, U=U, U_N=UN,
                                 n_seeds=len(vals), seeds=",".join(str(x) for x in common)))
    return rows


def libero_rows_v1(L, instr_of):
    """per family / subset / task: success of L0, L1, L2 against the L3 anchor (common seeds and inits), plus the
    zero-information pairs (L4, L5N, fillers against L3; L5 against L5N) with the base as the anchor."""
    rows = []
    for famkey in sorted({k[0] for k in L}):
        fam = V0.FAM_OF.get(famkey, famkey)
        st = V0.LIB_FINAL[fam]
        for sub in sorted({k[3] for k in L if k[0] == famkey}):
            groups = [("instruction", ["L0", "L1", "L2"], "L3", st, st), ("visible_state", ["L4"], "L3", st, st),
                      ("visible_state", ["L5"], "L5N", st, st), ("filler", ["L5N"], "L3", st, st),
                      ("filler", ["PS", "PL", "PR", "PI"], "L3", 19999, 20000)]
            for role, conds, anchor, st_c, st_a in groups:
                a = L.get((famkey, "x5", anchor, sub, st_a, "own"))
                if not a:
                    continue
                for cond in conds:
                    b = L.get((famkey, "x5", cond, sub, st_c, "own"))
                    if not b:
                        continue
                    common = sorted(set(a) & set(b))
                    keys = set.intersection(*[set(a[x]) & set(b[x]) for x in common])
                    per_task = collections.defaultdict(list)
                    for k in keys:
                        suite, tid, _ = k.split("|")
                        per_task[(suite, str(int(tid) - V0.SUITE_OFFSET[suite]))].append(k)
                    for tk, ks in sorted(per_task.items()):
                        ins = instr_of[tk]
                        sa = sum(100.0 * sum(a[x][k] for k in ks) / len(ks) for x in common) / len(common)
                        sc = sum(100.0 * sum(b[x][k] for k in ks) / len(ks) for x in common) / len(common)
                        U = libero_U(ins, cond) if role == "instruction" else 0.0
                        rows.append(dict(family=fam, env="libero", subset=sub, condition=cond, anchor=anchor, task=ins,
                                         category=tk[0], role=role,
                                         flags="filler_20k" if cond in ("PS", "PL", "PR", "PI") else "",
                                         s_cond=sc, s_anchor=sa, s_N=None, U=U, U_N=libero_U(ins, "L0"),
                                         n_seeds=len(common), seeds=",".join(str(x) for x in common)))
    return rows


# ============================================================================ prediction
GRID = np.round(np.linspace(0.0, 3.0, 61), 4)  # eta values (0.05 steps); eta = 1 is GRID[20]


def gi(eta):
    return int(round(float(eta) / 0.05))


def mme_tables(eps, rmin):
    """vis -> task -> condition -> 61 x 61 array: E_episodes[progress factor(eta_P) x memory factor(eta_M)]."""
    conds = ["N", "I", "I+P", "I+M", "I+PM", "D0", "D25", "D50", "D100", "I+PM-KV", "C", "C+PM", "I+M-nc", "I+PM-nc"]
    out = {}
    for vis, by_task in eps.items():
        out[vis] = {}
        for t, E in by_task.items():
            out[vis][t] = {}
            for c in conds:
                P = np.array([[prog_factor(e, c, float(x), rmin) for x in GRID] for e in E])
                M = np.array([[mem_factor(e, c, float(x)) for x in GRID] for e in E])
                out[vis][t][c] = P.T @ M / len(E)
    return out


def info_type(row):
    if row["env"] == "libero":
        return "identity"
    if row["env"] == "robocasa":
        return "stage"
    return None  # RoboMME: progress = count, memory = point / imitate by category


def mem_type(task):
    return "imitate" if CATEGORY[task] == "模仿" else "point"


def factor(row, tabs, eta):
    """expected success factor of the row's condition; eta: float, or dict type -> eta ('_' = fallback)."""
    def et(kind):
        return eta.get(kind, eta.get("_", 1.0)) if isinstance(eta, dict) else eta
    if row["env"] == "robomme":
        T = tabs[V0.VIS_OF.get(row["family"], "single")][row["task"]][row["condition"]]
        return float(T[gi(et("count")), gi(et(mem_type(row["task"])))])
    return 2 ** (-et(info_type(row)) * row["U"])


def as_N(row):
    return dict(row, condition="N", U=row["U_N"])


def has_info_gap(row):
    return row["U"] > 1e-6


class Model:
    """predict(row, params) -> success (pp); params fitted on success rates by grid least squares."""

    def __init__(self, name, tabs):
        self.name, self.tabs = name, tabs

    def predict(self, row, p):
        S = row["s_anchor"]
        if self.name == "none":
            return S
        if self.name == "binary":
            return S * (1 - p["kappa"].get(row["family"], 0.0)) if has_info_gap(row) else S
        if self.name == "bits_eta1":
            return S * factor(row, self.tabs, 1.0)
        if self.name == "bits_eta":
            return S * factor(row, self.tabs, p["eta"].get(row["family"], 1.0))
        if self.name == "bits_type":
            return S * factor(row, self.tabs, p["eta_type"].get(row["family"], {"_": 1.0}))
        raise ValueError(self.name)

    def _sse(self, pts, eta):
        return sum((r["s_cond"] - r["s_anchor"] * factor(r, self.tabs, eta)) ** 2 for r in pts)

    def fit(self, train):
        fams = sorted({r["family"] for r in train})
        if self.name in ("none", "bits_eta1"):
            return {}
        if self.name == "binary":
            kap = {}
            for fam in fams:
                pts = [r for r in train if r["family"] == fam and has_info_gap(r)]
                num = sum(r["s_anchor"] * (r["s_anchor"] - r["s_cond"]) for r in pts)
                den = sum(r["s_anchor"] ** 2 for r in pts)
                kap[fam] = min(1.0, max(0.0, num / den)) if den else 0.0
            return {"kappa": kap}
        if self.name == "bits_eta":
            return {"eta": {fam: float(min(GRID, key=lambda e: self._sse([r for r in train if r["family"] == fam], float(e))))
                            for fam in fams}}
        if self.name == "bits_type":
            base = Model("bits_eta", self.tabs).fit(train)["eta"]
            out = {}
            for fam in fams:
                pts = [r for r in train if r["family"] == fam]
                kinds = set()
                for r in pts:
                    kinds |= {"count", mem_type(r["task"])} if r["env"] == "robomme" else {info_type(r)}
                cur = {k: base[fam] for k in kinds}
                cur["_"] = base[fam]  # types unseen in training fall back to the family eta
                for _ in range(3):  # coordinate descent over the types
                    for k in sorted(kinds):
                        cur[k] = float(min(GRID, key=lambda e: self._sse(pts, dict(cur, **{k: float(e)}))))
                out[fam] = cur
            return {"eta_type": out}
        raise ValueError(self.name)


MODELS = ("none", "binary", "bits_eta1", "bits_eta", "bits_type")


def err(rows, preds):
    y = np.array([r["s_cond"] for r in rows], float)
    yh = np.array(preds, float)
    return {"n": len(rows), "mae": float(np.mean(np.abs(y - yh))), "bias": float(np.mean(yh - y)),
            "rmse": float(np.sqrt(np.mean((y - yh) ** 2)))}


def gain_err(rows, preds, model, params):
    """errors on gains against N (RoboMME / RoboCasa): predicted s_c - s_N, both predicted from the same anchor,
    against the observed difference. LIBERO rows have no N (their gain view is L3 - L0, i.e. the success of L0)."""
    obs, pr = [], []
    for r, p in zip(rows, preds):
        if r["env"] == "libero" or r["s_N"] is None or r["condition"] == "N":
            continue
        obs.append(r["s_cond"] - r["s_N"])
        pr.append(p - model.predict(as_N(r), params))
    if not obs:
        return None
    obs, pr = np.array(obs), np.array(pr)
    return {"n": int(len(obs)), "mae": float(np.mean(np.abs(obs - pr))), "bias": float(np.mean(pr - obs))}


def evaluate(train, test, tabs):
    out = {}
    for name in MODELS:
        m = Model(name, tabs)
        p = m.fit(train)
        preds = [m.predict(r, p) for r in test]
        out[name] = {"params": p, "success": err(test, preds) if test else None,
                     "gain": gain_err(test, preds, m, p) if test else None}
    return out


def main_rows(rows):
    return [r for r in rows if r["family"] in MAIN and r["subset"] == "d100" and not (set(r["flags"].split(";")) & EXCLUDE)
            and r["role"] in ("field", "dose", "nocoord", "form", "instruction", "visible_state", "filler")]


def heldout_tests(rows, tabs):
    """leave one RoboMME category out; leave one environment out (train on one environment, test on another)."""
    pts = [r for r in main_rows(rows) if r["condition"] != r["anchor"]]
    res = {"loco": {}, "loeo": {}}
    mme = [r for r in pts if r["env"] == "robomme"]
    for cat in sorted({r["category"] for r in mme}):
        res["loco"][cat] = evaluate([r for r in mme if r["category"] != cat], [r for r in mme if r["category"] == cat], tabs)
    pooled = collections.defaultdict(lambda: collections.defaultdict(list))
    for cat, ev in res["loco"].items():
        for name, v in ev.items():
            pooled[name]["abs"].append((v["success"]["mae"], v["success"]["n"]))
            if v["gain"]:
                pooled[name]["gabs"].append((v["gain"]["mae"], v["gain"]["n"]))
    res["loco_pooled"] = {name: {"success_mae": sum(x * n for x, n in d["abs"]) / sum(n for _, n in d["abs"]),
                                 "gain_mae": (sum(x * n for x, n in d["gabs"]) / sum(n for _, n in d["gabs"])) if d["gabs"] else None}
                          for name, d in pooled.items()}
    envs = {e: [r for r in pts if r["env"] == e] for e in ("robomme", "libero", "robocasa")}
    for tr_env, te_env in (("robomme", "libero"), ("robomme", "robocasa"), ("libero", "robomme")):
        res["loeo"]["%s->%s" % (tr_env, te_env)] = evaluate(envs[tr_env], envs[te_env], tabs)
    return res


def anchor_summary(rows, tabs, eta_fit):
    """condition level (mean over tasks), per family / env / subset / role: observed vs predicted success and gain."""
    m1, me = Model("bits_eta1", tabs), Model("bits_eta", tabs)
    pe_params = {"eta": eta_fit}
    by = collections.defaultdict(list)
    for r in rows:
        if r["condition"] != r["anchor"]:
            by[(r["family"], r["env"], r["subset"], r["role"], r["condition"], r["flags"])].append(r)
    out = []
    for key, rs in sorted(by.items()):
        p1 = [m1.predict(r, {}) for r in rs]
        pe = [me.predict(r, pe_params) for r in rs]
        obs = sum(r["s_cond"] for r in rs) / len(rs)
        d = dict(family=key[0], env=key[1], subset=key[2], role=key[3], condition=key[4], flags=key[5], tasks=len(rs),
                 seeds=rs[0]["seeds"], s_anchor=sum(r["s_anchor"] for r in rs) / len(rs), s_obs=obs,
                 s_pred_eta1=sum(p1) / len(p1), s_pred_eta=sum(pe) / len(pe),
                 task_mae_eta1=float(np.mean([abs(x - r["s_cond"]) for x, r in zip(p1, rs)])),
                 task_mae_eta=float(np.mean([abs(x - r["s_cond"]) for x, r in zip(pe, rs)])),
                 Umean=sum(r["U"] for r in rs) / len(rs))
        if rs[0]["s_N"] is not None and key[4] != "N":
            d["gain_obs"] = obs - sum(r["s_N"] for r in rs) / len(rs)
            d["gain_pred_eta1"] = d["s_pred_eta1"] - sum(m1.predict(as_N(r), {}) for r in rs) / len(rs)
            d["gain_pred_eta"] = d["s_pred_eta"] - sum(me.predict(as_N(r), pe_params) for r in rs) / len(rs)
        out.append(d)
    return out


def interaction(rows, tabs, eta_fit):
    """P x M interaction, condition level: (I+PM) - (I+P) - (I+M) + N over the same seeds and tasks, observed and from
    the anchored model (S* (1 - f_P - f_M + f_N) per task), plus the additive prediction 0."""
    out = {}
    for fam in ("pi05", "groot", "hy", "xvla", "oft"):
        fr = [r for r in rows if r["family"] == fam and r["env"] == "robomme" and r["subset"] == "d100" and r["role"] == "field"]
        by = {(r["condition"], r["task"]): r for r in fr}
        tasks = sorted({t for c, t in by if c == "I+P"})
        tasks = [t for t in tasks if ("I+M", t) in by and ("N", t) in by]
        if not tasks:
            continue
        obs = sum(by[("I+P", t)]["s_anchor"] - by[("I+P", t)]["s_cond"] - by[("I+M", t)]["s_cond"] + by[("N", t)]["s_cond"]
                  for t in tasks) / len(tasks)
        pred = {}
        for name, eta in (("eta1", 1.0), ("eta", eta_fit.get(fam, 1.0))):
            vals = []
            for t in tasks:
                r = by[("I+P", t)]
                f = {c: factor(dict(r, condition=c), tabs, eta) for c in ("I+P", "I+M", "N")}
                vals.append(r["s_anchor"] * (1 - f["I+P"] - f["I+M"] + f["N"]))
            pred[name] = sum(vals) / len(vals)
        out[fam] = {"observed": obs, "pred_eta1": pred["eta1"], "pred_eta": pred["eta"], "tasks": len(tasks),
                    "seeds": by[("I+P", tasks[0])]["seeds"]}
    return out


def deficit_table(rows):
    """per family x RoboMME task: the a-priori unrevealed min-entropy of N (U_N) against the empirical deficit
    log2(S* / s_N) (floor 0.5 pp); a ratio well below 1 for every family points at bits the a-priori count overstates
    (visible stages, non-uniform candidates), a ratio near 0 for one family only at information that family ignores."""
    out = {}
    for r in rows:
        if r["env"] != "robomme" or r["subset"] != "d100" or r["role"] != "field" or r["condition"] != "N" \
                or r["family"] not in MAIN + ("xvla", "oft"):
            continue
        out.setdefault(r["task"], {"U_N": r["U_N"], "category": r["category"]})[r["family"]] = {
            "S": r["s_anchor"], "s_N": r["s_cond"], "deficit": L2(max(r["s_anchor"], 0.5) / max(r["s_cond"], 0.5))}
    return out


def role_eta(rows, tabs):
    """eta fitted separately on each role (field / dose / nocoord) per main family: how efficiently each kind of
    text is used, on the same anchored model."""
    out = {}
    for fam in MAIN:
        out[fam] = {}
        for role in ("field", "dose", "nocoord"):
            tr = [r for r in rows if r["family"] == fam and r["env"] == "robomme" and r["subset"] == "d100"
                  and r["role"] == role and r["condition"] != r["anchor"]]
            if tr:
                m = Model("bits_eta", tabs)
                p = m.fit(tr)
                out[fam][role] = {"eta": p["eta"][fam], "n": len(tr),
                                  "mae": err(tr, [m.predict(r, p) for r in tr])["mae"],
                                  "mae_eta1": err(tr, [Model("bits_eta1", tabs).predict(r, {}) for r in tr])["mae"]}
    return out


# ============================================================================ pre-registered LIBERO u1 predictions
KDIAL_K = (10, 5, 2, 1)


def u1_predictions(lrows):
    """from the L3 anchors (100% data, final checkpoints): what the anchored model predicts for the u1 wave."""
    out = {}
    for fam in sorted({r["family"] for r in lrows}):
        rs = [r for r in lrows if r["family"] == fam and r["subset"] == "d100" and r["role"] == "instruction"
              and r["condition"] == "L0"]
        if not rs:
            continue
        S_all = sum(r["s_anchor"] for r in rs) / len(rs)
        goal = [r for r in rs if r["category"] == "libero_goal"]
        S_goal = sum(r["s_anchor"] for r in goal) / len(goal) if goal else None
        d = {"L3_success_all": S_all, "L3_success_goal": S_goal, "UPM_vs_UN_gain": 0.0, "UPM_vs_L3_gain": 0.0,
             "A_vs_L3_information_gain": 0.0}
        if S_goal is not None:
            d["kdial_goal_success"] = {"K%d" % k: S_goal / k for k in KDIAL_K}
            d["kdial_all40_success"] = {"K%d" % k: (S_all * 40 - S_goal * 10 + S_goal * 10 / k) / 40 for k in KDIAL_K}
        out[fam] = d
    return out


# ============================================================================ levels
def level_table(mme_info, rc, v0json):
    conds = ["I+P", "I+M", "I+PM", "D0", "D25", "D50", "D100", "C", "I+M-nc", "I+PM-nc"]
    t = {}
    for c in conds:
        t[c] = {"robomme_min_ep": sum(mme_info[x]["Lmin"][c] for x in MME_TASKS) / len(MME_TASKS),
                "robomme_shannon_ep": sum(mme_info[x]["Lsh"][c] for x in MME_TASKS) / len(MME_TASKS)}
    t["_robomme_total_min_ep"] = sum(mme_info[x]["U"]["N"] for x in MME_TASKS) / len(MME_TASKS)
    t["_robomme_total_shannon_ep"] = sum(mme_info[x]["bits_total_mean"] for x in MME_TASKS) / len(MME_TASKS)
    rcs = {c: sum(rc[x]["strict"]["bits"].get(c, 0.0) for x in RC_TASKS) / len(RC_TASKS) for c in ("I+P", "I+M", "I+PM")}
    t["_robocasa_strict_step"] = rcs
    return t


def per_task_levels(mme_info):
    return {t: {c: {"min": mme_info[t]["Lmin"][c], "shannon": mme_info[t]["Lsh"][c], "U": mme_info[t]["U"][c]}
                for c in ("N", "I+P", "I+M", "I+PM", "D0", "D25", "D50", "C", "I+M-nc", "I+PM-nc")}
            for t in MME_TASKS}


# ============================================================================ plots
def plots(rows, summary, held, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    V0.setup_mpl()
    # 1) anchored prediction (eta = 1) vs observed, condition level, main families
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    for d in summary:
        if d["family"] not in MAIN or d["subset"] != "d100" or d["role"] not in ("field", "dose", "nocoord", "form", "instruction") \
                or (set(d["flags"].split(";")) & EXCLUDE):
            continue
        ax.scatter(d["s_pred_eta1"], d["s_obs"], s=34, color=V0.ENV_COLOR[d["env"]], marker=V0.FAM_MARKER[d["family"]],
                   edgecolor="white", linewidth=0.6, zorder=3)
    ax.plot([0, 100], [0, 100], color="#888", lw=0.8, ls="--", zorder=1)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("预测成功率（%）：S* × E[2^(−未揭示比特)]，η = 1")
    ax.set_ylabel("实测成功率（%）")
    V0.style_ax(ax)
    handles = [plt.Line2D([], [], ls="", marker="o", color=V0.ENV_COLOR[e], label=V0.ENV_LABEL[e]) for e in ("libero", "robomme", "robocasa")]
    handles += [plt.Line2D([], [], ls="", marker=V0.FAM_MARKER[f], color="#555", label=V0.FAM_LABEL[f]) for f in MAIN]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "info-metric-v1-anchor.png"), dpi=160)
    plt.close(fig)
    # 2) dose curves: observed vs anchored prediction
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
    for ax, fam in zip(axes, MAIN):
        pts = {d["condition"]: d for d in summary if d["family"] == fam and d["env"] == "robomme" and d["role"] == "dose"}
        xs = [c for c in DOSES if c in pts]
        if not xs:
            continue
        S = sum(pts[c]["s_anchor"] for c in xs) / len(xs)
        ax.plot(range(len(xs) + 1), [pts[c]["s_obs"] for c in xs] + [S], "o-", color="#eb6834", label="实测")
        ax.plot(range(len(xs) + 1), [pts[c]["s_pred_eta1"] for c in xs] + [S], "s--", color="#2a78d6", label="v1 预测（η=1）")
        ax.plot(range(len(xs) + 1), [pts[c]["s_pred_eta"] for c in xs] + [S], "^:", color="#1baf7a", label="v1 预测（族 η）")
        ax.set_xticks(range(len(xs) + 1))
        ax.set_xticklabels(["0%", "25%", "50%", "100%"][:len(xs) + 1])
        ax.set_title(V0.FAM_LABEL[fam], fontsize=10)
        V0.style_ax(ax)
    axes[0].set_ylabel("成功率（%）")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "info-metric-v1-dose.png"), dpi=160)
    plt.close(fig)


# ============================================================================ main
def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = os.path.join(REPO, "docs", "research")
    inp = os.path.join(d, "info-metric", "inputs")
    ap.add_argument("--results", default=os.path.join(d, "report-phase2", "results.json"))
    ap.add_argument("--mme-stats", default=os.path.join(inp, "robomme-text-stats-v1.json"))
    ap.add_argument("--rc-stats", default=os.path.join(inp, "robocasa-text-stats.json"))
    ap.add_argument("--libero-pi05", default=os.path.join(d, "report-full", "data", "snapshot-20261008", "libero-pi05.json"))
    ap.add_argument("--libero-xmodel", default=os.path.join(d, "report-full", "data", "snapshot-20261012", "libero-xmodel.json"))
    ap.add_argument("--libero-oft", default=os.path.join(inp, "libero-oft-20261011.json"))
    ap.add_argument("--pertask", default=os.path.join(d, "report-full", "data", "libero-pertask.json"))
    ap.add_argument("--out", default=os.path.join(d, "info-metric"))
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()

    stats = json.load(open(a.mme_stats))
    rmin, rsh = rho_tables(stats)
    eps = {"single": mme_episodes(stats, "single"), "hist6": mme_episodes(stats, "hist6")}
    info = {vis: mme_task_info(eps[vis], rmin, rsh) for vis in eps}
    rc = V0.robocasa_info(json.load(open(a.rc_stats)))
    R = V0.MR.Results(json.load(open(a.results)))

    rows = outcome_rows_v1(R, info, rc)
    L = {}
    L.update(V0.MR.libero_cells(V0.MR.load_libero(a.libero_xmodel)))
    L = {k: v for k, v in L.items() if k[0] != "openvla-oft"}  # OFT: only the 30k aggregation (as v0)
    L.update(V0.MR.libero_cells(V0.MR.load_libero(a.libero_oft)))
    L.update(V0.MR.libero_cells(V0.MR.load_libero(a.libero_pi05, family_from_dir="pi05")))
    instr_of = {(r["suite"], str(r["task"])): r["instruction"] for r in json.load(open(a.pertask))["rows"]}
    lrows = libero_rows_v1(L, instr_of)
    rows += lrows

    tabs = mme_tables(eps, rmin)
    # efficiency per family, fitted on the RoboMME field factor only (as v0's eta)
    eta_fit = {}
    for fam in MAIN + ("groot_frozen", "hy_k1", "xvla", "oft"):
        tr = [r for r in rows if r["family"] == fam and r["env"] == "robomme" and r["subset"] == "d100"
              and r["role"] == "field" and r["condition"] != r["anchor"]]
        if tr:
            eta_fit[fam] = Model("bits_eta", tabs).fit(tr)["eta"][fam]
    summary = anchor_summary(rows, tabs, eta_fit)
    held = heldout_tests(rows, tabs)
    inter = interaction(rows, tabs, eta_fit)
    u1 = u1_predictions(lrows)
    levels = level_table(info["single"], rc, None)
    deficit = deficit_table(rows)
    eta_role = role_eta(rows, tabs)

    os.makedirs(a.out, exist_ok=True)
    m1 = Model("bits_eta1", tabs)
    for r in rows:
        r["pred_eta1"] = m1.predict(r, {}) if r["condition"] != r["anchor"] else None
    cols = ["family", "env", "subset", "role", "condition", "anchor", "task", "category", "s_cond", "s_anchor", "s_N",
            "U", "U_N", "pred_eta1", "n_seeds", "seeds", "flags"]

    def fmt(v):
        return ("%.4f" % v) if isinstance(v, float) else ("" if v is None else v)

    with open(os.path.join(a.out, "info-metric-v1.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([fmt(r.get(c)) for c in cols])
    meta = {"version": "info-metric-v1", "date": "2026-10-14",
            "inputs": {k: {"path": os.path.relpath(v, REPO), "sha256": sha(v)} for k, v in
                       (("results", a.results), ("robomme_text_stats_v1", a.mme_stats), ("robocasa_text_stats", a.rc_stats),
                        ("libero_pi05", a.libero_pi05), ("libero_xmodel", a.libero_xmodel), ("libero_oft", a.libero_oft))},
            "exclude_flags": sorted(EXCLUDE)}
    json.dump({"meta": meta, "levels": levels, "task_levels": {"single": per_task_levels(info["single"]),
                                                              "hist6": per_task_levels(info["hist6"])},
               "rho_min": rmin, "rho_shannon": rsh, "eta_field_fit": eta_fit, "summary": summary, "heldout": held,
               "interaction": inter, "u1_predictions": u1, "deficit": deficit, "eta_by_role": eta_role, "rows": rows},
              open(os.path.join(a.out, "info-metric-v1.json"), "w"), ensure_ascii=False, indent=1, default=float)
    if not a.no_plots:
        plots(rows, summary, held, a.out)
    print("rows", len(rows), "summary", len(summary))


if __name__ == "__main__":
    main()
