"""Paired comparisons for LIBERO-Plus/PRO: per cell, success averaged over the 3 seeds of a (fork, level, subset) condition;
difference between two conditions on the cells both have; 95% bootstrap CI over cells (10,000 resamples)."""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import collections, glob, json, os, random, re
R = ("$CVLA_ROOT/runs").replace("$CVLA_ROOT", CVLA_ROOT)
G = (["libplus-pro-eval-04a"] + ["libplus-pro-eval-03" + x for x in "bcde"] + ["libplus-plus-eval-04" + x for x in "abcde"]
     + ["libplus-pro-eval-r1a", "libplus-plus-eval-r1a", "libplus-plus-eval-r1b"])
best, cellcat = {}, {}
for g in G:
    for m in json.load(open("%s/%s/group.json" % (R, g)))["members"]:
        d = "%s/%s" % (R, m)
        env = json.load(open(d + "/run.json"))["env"]
        sub = re.search(r"-(d\d{3})-s\d+-k", env["LIBPLUS_MODEL_ID"])
        cond = (env["LIBPLUS_FORK"], env["LIBPLUS_TEXT_LEVEL"], sub.group(1) if sub else "official")
        for c in json.load(open(d + "/staged-src/perturbations.json")):
            cellcat[(env["LIBPLUS_FORK"], c["pairing_key"])] = c.get("category") or c.get("family")
        for f in glob.glob(d + "/eval-*/episodes.jsonl"):
            for l in open(f):
                try: r = json.loads(l)
                except ValueError: continue
                if str(r.get("status", "")).startswith("completed_"):
                    best[(env["LIBPLUS_MODEL_ID"], env["LIBPLUS_FORK"], r["pairing_key"])] = (cond, bool(r.get("success")))
per = collections.defaultdict(lambda: collections.defaultdict(list))  # cond -> cell -> [success per seed]
for (mid, fork, pk), (cond, s) in best.items():
    per[cond][(fork, pk)].append(s)
mean = {c: {k: sum(v) / len(v) for k, v in cells.items()} for c, cells in per.items()}
rng = random.Random(0)
def diff(a, b, cat=None):
    keys = [k for k in mean[a] if k in mean[b] and (cat is None or cellcat.get(k) == cat)]
    d = [mean[a][k] - mean[b][k] for k in keys]
    if not d: return None
    boots = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(10000))
    return len(d), 100 * sum(d) / len(d), 100 * boots[250], 100 * boots[9750]
for fork in ("pro", "plus"):
    for sub in ("d100", "d010"):
        for a, b in (("L4", "L3"), ("L5", "L3"), ("L5N", "L3"), ("L4", "L5N"), ("L5", "L5N")):
            A, B = (fork, a, sub), (fork, b, sub)
            r = diff(A, B)
            line = "%-4s %-4s %-3s - %-3s all: n=%d %+5.1f [%+5.1f, %+5.1f]" % ((fork, sub, a, b) + r)
            if fork == "plus":
                q = diff(A, B, "Language Instructions")
                line += " | LangInstr: n=%d %+5.1f [%+5.1f, %+5.1f]" % q
            print(line)
