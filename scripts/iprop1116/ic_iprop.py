#!/usr/bin/env python3
"""I(C) of the RoboMME C[0,9] text (I+Prop, release iprop-robomme-text-20261116), same method and settings as the
published RoboMME cells (Context-for-VLA, 2026-11-16; a project note section 13): the content
table of scripts/info_probe/build_contents.py and the readout of scripts/info_probe/probe_content.py --protocol all on the
frame bundle runs/info-probe/frames-v1 (defaults: --folds 5 --bins 8 --leaves 15 --boot 500 --seed 20261029 --pca 16
--r-dims 128). Neither shared script is edited: this wrapper adds the set group 'iprop' in memory (the pattern of
probe_content_lmem.py), with reference sets of the published runs read in the same group (I+P, I+PM from the variants run,
C from the variants run) so the group-dependent feature coding can be checked against the published values.

  python3 scripts/iprop1116/ic_iprop.py contents   -> runs/info-probe/frames-v1/robomme.contents-iprop.{json,npz}
  python3 scripts/iprop1116/ic_iprop.py probe --jobs 6 --out runs/info-probe/content-cpu-iprop-s/robomme-all-iprop.json
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import sys
from pathlib import Path

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
sys.path.insert(0, str(ROOT / 'scripts/info_probe'))
import build_contents  # noqa: E402

GROUP = 'iprop'
build_contents.GROUPS.setdefault(GROUP, {'robomme': [
    ('I+P', 'w1-robomme-20260929', 'I+P', 'C[0,5]', [5], 'single'),
    ('C', 'w7-robomme-spatial-20261016', 'C', 'C[0,1]_F[P0]', [1], 'single'),
    ('I+PM', 'w1-robomme-20260929', 'I+PM', 'C[0,5,6,7]_F[P2]', [5, 6, 7], 'combo'),
    ('I+Prop', 'iprop-robomme-text-20261116', 'I+Prop', 'C[0,9]', [9], 'single'),
]})
FRAMES = str(ROOT / 'runs/info-probe/frames-v1')

if __name__ == '__main__':
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == 'contents':
        sys.argv = [sys.argv[0], '--env', 'robomme', '--frames', FRAMES, '--group', GROUP] + rest
        build_contents.main()
    elif cmd == 'probe':
        import probe_content
        sys.argv = [sys.argv[0], '--env', 'robomme', '--frames', FRAMES, '--protocol', 'all', '--contents', GROUP] + rest
        probe_content.main()
    else:
        raise SystemExit('contents | probe')
