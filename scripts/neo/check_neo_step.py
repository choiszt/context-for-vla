#!/usr/bin/env python3
"""Check a staged NEO-VLA step directory before it is served (2026-11-07, Context-for-VLA).

  check_neo_step.py STEP_DIR [--hash]

A published evaluation step (scripts/neo/neo_publisher.py) carries transfer-manifest.json {step, files: {name: {bytes,
sha256}}}: every listed file must be present with its size (and, with --hash, its sha256). Every step needs state.pt,
meta.json and embodiments.json. Prints one JSON line; exit 1 on any problem. Python 3 standard library only."""
import hashlib
import json
import sys
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(16 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    step = Path(sys.argv[1])
    full = '--hash' in sys.argv[2:]
    problems, checked = [], 0
    for name in ('state.pt', 'meta.json', 'embodiments.json'):
        if not (step / name).is_file():
            problems.append('missing %s' % name)
    manifest = step / 'transfer-manifest.json'
    record = json.loads(manifest.read_text()) if manifest.is_file() else None
    if record is not None:
        for name, rec in sorted(record.get('files', {}).items()):
            path = step / name
            if not path.is_file():
                problems.append('missing %s' % name)
                continue
            if path.stat().st_size != int(rec['bytes']):
                problems.append('%s: %d bytes, manifest %d' % (name, path.stat().st_size, int(rec['bytes'])))
                continue
            if full and sha256(path) != rec['sha256']:
                problems.append('%s: sha256 differs from the manifest' % name)
            checked += 1
    meta = json.loads((step / 'meta.json').read_text()) if (step / 'meta.json').is_file() else {}
    print(json.dumps({'step_dir': str(step), 'manifest': record is not None, 'files_checked': checked, 'hashed': full,
                      'meta_step': meta.get('step'), 'history': meta.get('history'), 'problems': problems}))
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
