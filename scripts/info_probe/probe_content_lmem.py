#!/usr/bin/env python3
"""probe_content.py for LIBERO-Mem (request R1, 2026-11-11): the same code, with the environment 'liberomem' added to
its environment list (no environment-specific labels: the five kinematic labels only), so probe_content.py itself is
unchanged for every job that depends on it. Bundle from build_lmem_bundle.py.

  python3 scripts/info_probe/probe_content_lmem.py --env liberomem --frames runs/info-probe/frames-lmem-v1 \
    --protocol all --boot 1000 --out runs/info-probe/content-cpu-lmem-s/liberomem-all.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_content  # noqa: E402

probe_content.ENV_LABELS.setdefault('liberomem', ())

if __name__ == '__main__':
    probe_content.main()
