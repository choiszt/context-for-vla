#!/usr/bin/env python3
"""Verify a pinned Hugging Face download against the Hub and write MANIFEST.json (2026-11-07, Context-for-VLA; NEO-VLA sixth family, a project note section 4 step 1).

  verify_neo_weights.py --repo weepiess2383/NEO-VLA --revision 322e888c0a6c97daad92ef151504c420dc9843f5 \
      --prefix stage2/ --prefix stage2_backbone/ --prefix stage_libero/ --dir $ROOT/weights/NEO-VLA [--workers 4]

For every file the Hub lists under the prefixes at that revision: the local size must match; an LFS file's sha256 must
equal its LFS oid; any other file's git blob id (sha1 of "blob <size>\\0" + bytes) must equal the listed oid. Local files
that the Hub does not list (besides hf's .cache/) are reported. Files are read once, in parallel across files (NAS reads
are bound per stream). MANIFEST.json is written only when every file passes; exit status 0 = all good, 1 = mismatch."""
import argparse
import datetime
import hashlib
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

READ = 16 << 20


def hub(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def digest(path, size, lfs):
    h = hashlib.sha256()
    g = hashlib.sha1(b'blob %d\0' % size) if not lfs else None
    n = 0
    with open(path, 'rb') as f:
        while True:
            b = f.read(READ)
            if not b:
                break
            n += len(b)
            h.update(b)
            if g is not None:
                g.update(b)
    return n, h.hexdigest(), (g.hexdigest() if g is not None else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True)
    ap.add_argument('--repo-type', default='model', choices=('model', 'dataset'))
    ap.add_argument('--revision', required=True)
    ap.add_argument('--prefix', action='append', required=True)
    ap.add_argument('--dir', required=True)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    api = 'https://huggingface.co/api/%ss/%s' % (a.repo_type, a.repo)
    info = hub(api + '/revision/' + a.revision)
    listed = []
    for p in a.prefix:
        for it in hub('%s/tree/%s/%s?recursive=true' % (api, a.revision, p.rstrip('/'))):
            if it.get('type') == 'file':
                listed.append(it)
    t0 = time.time()

    def check(it):
        path = os.path.join(a.dir, it['path'])
        lfs = it.get('lfs') or {}
        size = int(lfs.get('size') or it.get('size') or 0)
        rec = {'size': size, 'lfs': bool(lfs)}
        if not os.path.isfile(path):
            return it['path'], dict(rec, ok=False, problem='missing')
        if os.path.getsize(path) != size:
            return it['path'], dict(rec, ok=False, problem='size %d != %d' % (os.path.getsize(path), size))
        n, sha256, blob = digest(path, size, bool(lfs))
        rec['sha256'] = sha256
        if lfs:
            rec['lfs_oid'] = lfs.get('oid')
            ok = sha256 == lfs.get('oid')
        else:
            rec['git_blob'] = it.get('oid')
            ok = blob == it.get('oid')
        return it['path'], dict(rec, ok=ok and n == size, problem=None if ok else 'digest mismatch')

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        files = dict(ex.map(check, sorted(listed, key=lambda it: -int((it.get('lfs') or {}).get('size') or it.get('size') or 0))))
    want = {os.path.normpath(p) for p in files}
    extra = []
    for p in a.prefix:
        base = os.path.join(a.dir, p)
        for dp, dn, fn in os.walk(base):
            dn[:] = [d for d in dn if d != '.cache']
            for f in fn:
                rel = os.path.normpath(os.path.relpath(os.path.join(dp, f), a.dir))
                if rel not in want:
                    extra.append(rel)
    bad = {p: r for p, r in files.items() if not r['ok']}
    out = {'repo_id': a.repo, 'repo_type': a.repo_type, 'revision': a.revision,
           'last_modified': info.get('lastModified'), 'license': (info.get('cardData') or {}).get('license'),
           'downloaded_with': 'hf download --revision (huggingface_hub, hf_xet; scripts/neo/fetch_neo_upstream.sh)',
           'verified_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'verified_by': 'scripts/neo/verify_neo_weights.py', 'seconds': round(time.time() - t0, 1),
           'prefixes': a.prefix, 'total_bytes': sum(r['size'] for r in files.values()), 'files': files,
           'extra_local_files': sorted(extra)}
    print(json.dumps({'files': len(files), 'bad': bad, 'extra': extra, 'total_gb': round(out['total_bytes'] / 1e9, 3),
                      'seconds': out['seconds']}, indent=1))
    if bad:
        sys.exit(1)
    tmp = os.path.join(a.dir, '.MANIFEST.json.tmp')
    with open(tmp, 'w') as f:
        json.dump(out, f, indent=1, sort_keys=True)
    os.replace(tmp, os.path.join(a.dir, 'MANIFEST.json'))
    print('MANIFEST written', os.path.join(a.dir, 'MANIFEST.json'))


if __name__ == '__main__':
    main()
