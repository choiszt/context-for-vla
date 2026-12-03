#!/usr/bin/env python3
"""Per-subset action statistics the appendix-ready X-VLA / OpenVLA-OFT / Hy runs need and that do not exist yet
(Context-for-VLA, 2026-10-17; project notes).

Runs the family's own unchanged script (scripts/xvla/make_xvla_stats.py, scripts/oft/make_oft_stats.py,
scripts/hyvla/make_hyvla_stats.py) with the family runtime python into a private directory, then hard-links the result
into the family's statistics directory under its standard name (<env>-<subset>-h<H>.json) only if that name is still
free (os.link fails on an existing name: another preparation may create the same file; the first one wins and is
reused after a check that it covers the same arrays and the same subset rows). Never rewrites an existing file.

  make_appx_stats.py --family x-vla robomme:d010:w3 robomme:d050:w3 libero:d025:v3
Run under flock /tmp/context-vla-heavy.lock (system python; the family python only runs the family script).
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import appx_common as ac  # noqa: E402

ROOT = ac.ROOT
FAMILY = {
    'x-vla': {'script': ROOT / 'scripts/xvla/make_xvla_stats.py', 'out': ROOT / 'datasets/xvla-stats-20261006', 'h': 30,
              'python': '/tmp/context-vla-xvla-20261006/venv/bin/python'},
    'openvla-oft': {'script': ROOT / 'scripts/oft/make_oft_stats.py', 'out': ROOT / 'datasets/oft-stats-20261006', 'h': 10,
                    'python': '/tmp/context-vla-oft-20261006/venv/bin/python'},
    'hy-vla': {'script': ROOT / 'scripts/hyvla/make_hyvla_stats.py', 'out': ROOT / 'datasets/hyvla-stats-20261004', 'h': 20,
               'python': '/tmp/context-vla-hyvla-20261004/venv/bin/python'},
}
RELEASES = {'w3': ROOT / 'datasets/w3-robomme-subsets-20261002', 'w1': ROOT / 'datasets/w1-robomme-20260929',
            'v3': ROOT / 'datasets/ladder-20260926-v3', 'axr': ROOT / 'datasets/axr-robomme-subsets-w2t-20261017',
            'axrc': ROOT / 'datasets/axr-robocasa-subsets-20261017'}


def same_rows(a, b, subset):
    sel = lambda r: sorted((e['start'], e['end']) for e in json.loads((Path(r) / 'episodes.json').read_text())  # noqa: E731
                           if e['role'] == 'train' and subset in e['subsets'])
    return sel(a) == sel(b)


def covers(path, release, subset):
    rec = ac.load(path) or {}
    for n in ('actions.npy', 'state.npy'):
        if (rec.get('release_sha256') or {}).get(n) != ac.sha(Path(release) / n):
            return False
    return rec.get('subset') == subset and same_rows(rec['release'], release, subset)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--family', choices=sorted(FAMILY), required=True)
    ap.add_argument('cells', nargs='+', help='env:subset:release (release in %s)' % sorted(RELEASES))
    a = ap.parse_args()
    f = FAMILY[a.family]
    private = ac.LOGDIR / 'appx-stats' / a.family
    private.mkdir(parents=True, exist_ok=True)
    out = {}
    for cell in a.cells:
        env, subset, rel = cell.split(':')
        release = RELEASES[rel]
        name = '%s-%s-h%d.json' % (env, subset, f['h'])
        target = f['out'] / name
        if target.exists():
            ok = covers(target, release, subset)
            out[cell] = {'target': str(target), 'created': False, 'reused_ok': ok, 'sha256': ac.sha(target)}
            if not ok:
                raise SystemExit('%s exists but does not cover %s %s' % (target, rel, subset))
            continue
        cmd = [f['python'], '-u', str(f['script']), '--env', env, '--subset', subset, '--release', str(release),
               '--out', str(private)]
        if a.family != 'openvla-oft':
            cmd += ['--horizon', str(f['h'])]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if r.returncode:
            raise SystemExit('%s failed: %s' % (cmd, (r.stdout + r.stderr)[-2000:]))
        made = private / name
        if not covers(made, release, subset):
            raise SystemExit('%s does not cover %s %s' % (made, rel, subset))
        try:
            os.link(made, target)
            created = True
        except FileExistsError:
            created = False
            if not covers(target, release, subset):
                raise SystemExit('%s appeared meanwhile and does not cover %s %s' % (target, rel, subset))
        out[cell] = {'target': str(target), 'created': created, 'sha256': ac.sha(target), 'private': str(made),
                     'log': r.stdout.strip()[-400:]}
        print(json.dumps({cell: out[cell]}), flush=True)
    ac.record(artifacts=[{'key': 'stats-%s-%s' % (a.family, c.replace(':', '-')), 'family': a.family, **v, 'at': ac.now()}
                         for c, v in out.items()])
    print(json.dumps({'family': a.family, 'cells': out}, indent=1))


if __name__ == '__main__':
    main()
