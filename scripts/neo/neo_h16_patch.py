#!/usr/bin/env python3
"""The 16-step patch of a LIBERO ladder runner for NEO-VLA (2026-11-07, Context-for-VLA).

NEO-VLA executes 16 rows of each 30-row chunk (stage_libero eval.json benchmarks.libero.horizon 16; the authors' client;
our history gap: training never drew an earlier step closer than min_gap 8, so the frozen runners' 5 executed rows are
refused). The same change as scripts/groot/h16/run_ladder_eval.py.diff (GR00T's 16-step check, 10-04), applied by
exact anchors to whichever runner an evaluation bundle holds (the dyn1, ob2 and w8 runners all carry these lines):
  * EXEC_STEPS = int(LADDER_EXEC_STEPS) when that variable is set, else None (unset = the old behaviour exactly);
  * a chunk is accepted when it has at least EXEC_STEPS rows of 7 columns (else exactly 10 x 7, as before);
  * EXEC_STEPS rows are executed (else 5), and every episode row records exec_steps.
  neo_h16_patch.py IN OUT   (refuses a runner that is already patched or lacks an anchor)
"""
import hashlib
import sys
from pathlib import Path

MAX_STEPS = "MAX_STEPS = {'libero_spatial': 220, 'libero_object': 280, 'libero_goal': 300, 'libero_10': 520}\n"
EXEC_DEF = ("# NEO-VLA 16-step variant (scripts/neo/neo_h16_patch.py, 2026-11-07; as scripts/groot/h16): LADDER_EXEC_STEPS\n"
            "# rows of every chunk are executed and any chunk with at least that many rows (7 columns) is accepted; unset =\n"
            "# the old behaviour exactly (10-row chunks, first 5 executed).\n"
            "EXEC_STEPS = int(os.environ['LADDER_EXEC_STEPS']) if os.environ.get('LADDER_EXEC_STEPS') else None\n")
CHECK = ("                if action_chunk is None or action_chunk.shape != (10, 7) or not np.isfinite(action_chunk).all():\n")
CHECK_NEW = ("                bad_shape = (action_chunk.shape != (10, 7) if EXEC_STEPS is None else\n"
             "                             (action_chunk.ndim != 2 or action_chunk.shape[1] != 7\n"
             "                              or action_chunk.shape[0] < EXEC_STEPS)) if action_chunk is not None else True\n"
             "                if action_chunk is None or bad_shape or not np.isfinite(action_chunk).all():\n")
EXTEND = "                action_plan.extend(action_chunk[:5])\n"
EXTEND_NEW = ("                action_plan.extend(action_chunk[:EXEC_STEPS or 5])\n"
              "                row['exec_steps'] = EXEC_STEPS or 5\n")


def patch(text):
    if 'LADDER_EXEC_STEPS' in text:
        raise ValueError('runner already reads LADDER_EXEC_STEPS')
    if '\nimport os\n' not in text:
        raise ValueError('runner does not import os at module level')
    for anchor in (MAX_STEPS, CHECK, EXTEND):
        n = text.count(anchor)
        if n != 1:
            raise ValueError('anchor found %d times: %r' % (n, anchor[:90]))
    text = text.replace(MAX_STEPS, MAX_STEPS + EXEC_DEF)
    text = text.replace(CHECK, CHECK_NEW)
    return text.replace(EXTEND, EXTEND_NEW)


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    text = patch(src.read_text())
    out.write_text(text)
    print({'in': str(src), 'in_sha256': hashlib.sha256(src.read_bytes()).hexdigest(),
           'out': str(out), 'out_sha256': hashlib.sha256(out.read_bytes()).hexdigest()})


if __name__ == '__main__':
    main()
