#!/usr/bin/env python3
"""RoboCasa shard names (name contains 'robocasa' or a '-rc' segment) that are new, or have episode records written
after SINCE (unix time), relative to a previous scan's shards.jsonl.  Read-only (directory listing + stat only).

usage: changed_shards.py PREV_shards.jsonl SINCE_UNIX OUT.txt
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = ("$CVLA_ROOT/runs/w1-eval").replace("$CVLA_ROOT", CVLA_ROOT)


def newest(shard):
    d = os.path.join(ROOT, shard, "out", "episodes")
    if not os.path.isdir(d):
        return shard, None
    m = 0.0
    for t in os.listdir(d):
        td = os.path.join(d, t)
        if not os.path.isdir(td):
            continue
        for e in os.scandir(td):
            if e.name.endswith(".json"):
                m = max(m, e.stat().st_mtime)
    return shard, m


def main():
    prev_path, since, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    prev = {json.loads(line)["shard"] for line in open(prev_path)}
    rc = re.compile(r"robocasa|-rc-|-rc$")
    cands = sorted(s for s in os.listdir(ROOT) if rc.search(s))
    sel = []
    with ThreadPoolExecutor(16) as ex:
        for s, m in ex.map(newest, cands):
            if m is not None and (s not in prev or m > since):
                sel.append(s)
    with open(out, "w") as f:
        f.write("\n".join(sel) + "\n")
    print("candidates", len(cands), "selected", len(sel), "not in previous scan", sum(s not in prev for s in sel))


if __name__ == "__main__":
    main()
