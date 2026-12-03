#!/usr/bin/env python3
"""Per-content context texts on the LIBERO frame bundle for the black-box information I(C) of C[0,6]_F[P2], the past-observation
text PAST (Context-for-VLA, 2026-11-16; project notes). build_contents.py itself, unchanged and
imported, with one more set group:

  past  (LIBERO)  the 14 sets of the main LIBERO group (build_contents.SETS['libero'], unchanged, the texts of the existing
                  LIBERO cells) + PAST = C[0,6]_F[P2] of datasets/ladder-20260926-v8-past (where a moved task object was, what a
                  switched drawer / microwave / stove was, observed earlier; "none" until a change is observed)

so that probe_content.py --contents past reads PAST in the same run, the same folds and the same B as the existing cells
(probe_content.Structured is fitted on the strings of every set of the group, so the main sets ride along). Writes
<frames>/libero.contents-past.{json,npz}; the main <frames>/libero.contents.* are not touched. (The same construction as
build_contents_prop.py for C[0,9].)

  PYTHONNOUSERSITE=1 PYTHONPATH=runs/info-probe/cpu-env/site-packages /usr/bin/python3 \
      scripts/info_probe/build_contents_past.py --frames runs/info-probe/frames-v1 --group past
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_contents as BC  # noqa: E402

PAST = ('PAST', 'ladder-20260926-v8-past', 'PAST', 'C[0,6]_F[P2]', [6], 'single')
GROUPS = {'past': {'libero': list(BC.SETS['libero']) + [PAST]}}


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
