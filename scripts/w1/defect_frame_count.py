#!/usr/bin/env python3
"""Exact frame count of the known RECEPTACLE_CATS substring defect (the project notes section 12.12:
"pot" also matches "potato"/"sweet potato") in each wave-2 condition's released text, by scanning
prompts-<cond>.json for the exact phrase patterns the defect produces and counting how many frames' per-frame
index points at one of those strings. Cross-checked against the W1 release's own I+PM count (39,559 frames /
146 demos) as a sanity bound: D100 and I+PM-KV never hide any item, so their counts must equal I+PM's; D0/D25/D50
can only be lower (masking can hide the affected item behind "unknown", never invent a new occurrence).
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import json
import re
import sys

import numpy as np

RELEASE = sys.argv[1] if len(sys.argv) > 1 else ("$CVLA_ROOT/datasets/w2-robocasa-text-20260929").replace("$CVLA_ROOT", CVLA_ROOT)
W1 = ("$CVLA_ROOT/datasets/w1-robocasa-20260929").replace("$CVLA_ROOT", CVLA_ROOT)

# The defect (the project notes 12.12) is specifically RECEPTACLE_CATS misclassifying potato/sweet
# potato as a valid LOCATION ("X in Y" from _where()'s "in"/"on" + lang[receptacle], or "X moved in Y"): "put
# bowl in sweet potato", "chicken drumstick moved in sweet potato".  A touch-counter line ("X touched potato
# 2.0 s") names a real ingredient object and does NOT go through _where()/RECEPTACLE_CATS at all -- touching a
# real potato is a correct fact, not the defect -- so "touched" must be excluded or every task with a genuine
# potato ingredient inflates the count. This mirrors the exact patterns the wave-1 manifest already documented.
PATTERN = re.compile(r"\b(in|moved in) (sweet )?potato\b")


def count(release, cond):
    strings = json.loads(open("%s/prompts-%s.json" % (release, cond)).read())
    idx = np.load("%s/prompts-%s.npy" % (release, cond), mmap_mode="r")
    hit = np.array([bool(PATTERN.search(s)) for s in strings])
    frames = int(hit[idx].sum())
    demos_note = sum(1 for s in strings if PATTERN.search(s))
    return frames, demos_note, len(strings)


print("=== W1 (reference) ===")
for cond in ("I+PM",):
    f, u, n = count(W1, cond)
    print(cond, "frames_with_defect=%d unique_strings_with_defect=%d total_unique=%d" % (f, u, n))

print("=== w2 new conditions ===")
for cond in ("D0", "D25", "D50", "D100", "I+PM-KV"):
    f, u, n = count(RELEASE, cond)
    print(cond, "frames_with_defect=%d unique_strings_with_defect=%d total_unique=%d" % (f, u, n))
# C / C+PM: C's offline text never derives from RECEPTACLE_CATS (annotation text); C+PM's progress/memory lines
# do, so check those the same way
for cond in ("C", "C+PM"):
    f, u, n = count(RELEASE, cond)
    print(cond, "frames_with_defect=%d unique_strings_with_defect=%d total_unique=%d" % (f, u, n))
