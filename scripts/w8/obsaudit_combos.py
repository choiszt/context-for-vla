#!/usr/bin/env python3
"""Run the observability harness (scripts/audit/observability_audit.py) with the batch-2 combined-content conditions
added to its w8 condition list (Context-for-VLA, 2026-10-18; the harness is not edited). The combined texts are rendered
by w8_labels.episode_labels like the single-content ones, so the harness's T-rec (truncation) and H-rec (hidden position /
grasp / state perturbation) checks run on them unchanged; their lines' sources are the single-content generators, whose
H-src rows the same run also reports.
  python3 scripts/w8/obsaudit_combos.py robomme-records --w8 DIR... --scripts scripts --pads ... --out OUT.json
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "audit"))
sys.path.insert(0, HERE)
import observability_audit as A  # noqa: E402
import w8_text  # noqa: E402

A.W8_CONDS = tuple(A.W8_CONDS) + tuple(c for c in w8_text.COMBOS if c not in A.W8_CONDS)

if __name__ == "__main__":
    sys.exit(A.main(sys.argv[1:]))
