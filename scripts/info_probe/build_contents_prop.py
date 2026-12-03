#!/usr/bin/env python3
"""Per-content context texts on the LIBERO frame bundle for the black-box information I(C) of C[0,9] (Context-for-VLA, 2026-11-16;
project notes). build_contents.py itself, unchanged and imported, with one more set group:

  prop  (LIBERO)  the 14 sets of the main LIBERO group (build_contents.SETS['libero'], unchanged, the texts of the existing
                  LIBERO cells) + PROP = C[0,9] of datasets/ladder-20260926-v8-prop (intrinsic properties of the task
                  objects observed so far)
  prop1 (LIBERO)  PROP and OB2 (C[0,8]_F[L2]) alone: the same reading with a vocabulary of these two texts only (sensitivity)

so that probe_content.py --contents prop reads PROP in the same run, the same folds and the same B as the existing cells
(probe_content.Structured is fitted on the strings of every set of the group, so the main sets ride along). Writes
<frames>/libero.contents-<group>.{json,npz}; the main <frames>/libero.contents.* are not touched.

  PYTHONNOUSERSITE=1 PYTHONPATH=runs/info-probe/cpu-env/site-packages /usr/bin/python3 \
      scripts/info_probe/build_contents_prop.py --frames runs/info-probe/frames-v1 --group prop
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_contents as BC  # noqa: E402

PROP = ('PROP', 'ladder-20260926-v8-prop', 'PROP', 'C[0,9]', [9], 'single')
OB2 = next(s for s in BC.SETS['libero'] if s[0] == 'OB2')
GROUPS = {'prop': {'libero': list(BC.SETS['libero']) + [PROP]},
          'prop1': {'libero': [PROP, OB2]}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--frames', required=True)
    ap.add_argument('--group', required=True, choices=sorted(GROUPS))
    a = ap.parse_args()
    if a.group in BC.GROUPS:
        raise SystemExit('build_contents.GROUPS already has a group %r' % a.group)
    BC.GROUPS[a.group] = GROUPS[a.group]
    sys.argv = [sys.argv[0], '--env', 'libero', '--frames', a.frames, '--group', a.group]
    BC.main()


if __name__ == '__main__':
    main()
