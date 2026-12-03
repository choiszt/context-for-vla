#!/usr/bin/env python3
"""Fast archive + archive verify of datasets/groot-robomme-20261116-iprop (Context-for-VLA, 2026-11-16).

Same bytes as the template stages `archive` / `verify-archive` of convert_robomme_groot_iprop.py (copied from
scripts/pc2x2/groot/convert_robomme_groot_pc.py, not edited), only the I/O path differs; the pc2x2 run of the template
took 4175 s to write and 4054 s to hash the 7.2 GB tar on NAS (one 2-7 MB/s stream) plus ~1 h 50 min to verify.

  mirror          node-local replica of the NAS tree (see mirror(); verified file by file before use)
  warm            read every regular file of the NAS tree once, 32 files in flight (fills the page cache: cold NAS
                  small-file latency, not bandwidth, is the limit; memory notes nas-small-file-tar / nas-parallel-block-reads)
  archive         the template's tar flags (--sort=name --format=gnu --owner=0 --group=0 --numeric-owner
                  --exclude=CONVERSION.md, top-level directory NAME) over the verified replica, written to node-local /tmp, hashed there, copied to
                  datasets/NAME.tar.partial with parallel 16 MiB pwrite blocks, fsync, the NAS copy re-hashed with
                  parallel pread blocks (page cache dropped first) and compared, then renamed into place; .tar.sha256 and
                  <work>/archive.json as the template writes them (+ 'method')
  verify-archive  the template's checks: NAS tar sha256 (parallel pread) == archive.json; the tar extracted into
                  /tmp/NAME.verify and every regular file compared with its expected sha256 (staging receipts, base video
                  shas); view entries hard links to the root entries. The extraction reads the node-local copy whose
                  sha256 was just shown equal to the NAS tar's (identical bytes). <work>/verify-archive.json as the template.

The training stage step reads only datasets/NAME.tar + its .sha256 sidecar (prepare_groot_runs.entry) and re-checks
the sha256 after staging, so a byte-identical tar is all it needs.
Usage: /tmp/groot-convert-venv/bin/python archive_iprop_fast.py warm|archive|verify-archive [...]
"""
import argparse
import concurrent.futures as cf
import hashlib
import importlib.util
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('conv_iprop', HERE / 'convert_robomme_groot_iprop.py')
cv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cv)

BLOCK = 16 << 20
LOCAL_TAR = pathlib.Path('/tmp') / (cv.NAME + '.fast.tar')
MIN_FREE = 60 << 30


def log(event, **kw):
    cv.log(event, **kw)


def free_tmp():
    st = os.statvfs('/tmp')
    return st.f_bavail * st.f_frsize


def drop_cache(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def par_sha(path, threads=32):
    """sha256 of one file read as parallel 16 MiB pread blocks, folded in order."""
    size = os.path.getsize(path)
    h = hashlib.sha256()
    fd = os.open(path, os.O_RDONLY)
    try:
        offs = list(range(0, size, BLOCK))
        with cf.ThreadPoolExecutor(threads) as pool:
            for i in range(0, len(offs), threads):
                for b in pool.map(lambda o: os.pread(fd, min(BLOCK, size - o), o), offs[i:i + threads]):
                    h.update(b)
    finally:
        os.close(fd)
    return h.hexdigest()


def par_copy(src, dst, threads=16):
    size = os.path.getsize(src)
    fi = os.open(src, os.O_RDONLY)
    fo = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.ftruncate(fo, size)

        def one(o):
            b = os.pread(fi, min(BLOCK, size - o), o)
            n = 0
            while n < len(b):
                n += os.pwrite(fo, b[n:], o + n)
            return len(b)
        done = 0
        t0 = time.monotonic()
        with cf.ThreadPoolExecutor(threads) as pool:
            for k, n in enumerate(pool.map(one, range(0, size, BLOCK))):
                done += n
                if k % 64 == 63:
                    log('copy_progress', bytes=done, mb_s=round(done / 1e6 / (time.monotonic() - t0), 1))
        os.fsync(fo)
    finally:
        os.close(fi)
        os.close(fo)


def warm(a):
    seen, files = set(), []
    for dp, dn, fn in os.walk(cv.NAS_DIR):
        for n in fn:
            p = os.path.join(dp, n)
            st = os.stat(p)
            if (st.st_dev, st.st_ino) not in seen:
                seen.add((st.st_dev, st.st_ino))
                files.append((p, st.st_size))
    total = sum(s for _, s in files)

    def rd(p):
        n = 0
        with open(p, 'rb', buffering=0) as f:
            while True:
                b = f.read(8 << 20)
                if not b:
                    return n
                n += len(b)
    t0 = time.monotonic()
    done = 0
    with cf.ThreadPoolExecutor(a.threads) as pool:
        for k, n in enumerate(pool.map(rd, [p for p, _ in files])):
            done += n
            if k % 1000 == 999:
                log('warm_progress', files=k + 1, bytes=done, mb_s=round(done / 1e6 / (time.monotonic() - t0), 1))
    log('warmed', files=len(files), bytes=done, expected_bytes=total, seconds=round(time.monotonic() - t0, 1))


MIRROR = pathlib.Path('/tmp') / (cv.NAME + '.mirror')


def mirror(a):
    """Node-local replica of the NAS tree: every inode copied once (32 files in flight), every further path of the same
    inode hard-linked to that copy (so the hard-link sets inside the tree are the NAS ones), file / directory modes and
    mtimes (ns) set from the NAS stat. A plain tar of the NAS tree read the videos at ~1 MB/s (one file at a time on the
    FUSE mount; no page cache), the same reads 32 at a time ran at ~190 MB/s. Then every file of the replica is compared
    (size, mode, mtime, sha256 against the NAS file read in parallel) before it is used."""
    if MIRROR.exists():
        shutil.rmtree(MIRROR)
    if free_tmp() < MIN_FREE:
        raise SystemExit('/tmp has %.0f GiB free (< 60)' % (free_tmp() / 2 ** 30))
    src_root = cv.NAS_DIR
    dst_root = MIRROR / cv.NAME
    first, paths, dirs = {}, [], []
    for dp, dn, fn in os.walk(src_root):
        dirs.append(dp)
        for n in fn:
            p = os.path.join(dp, n)
            if os.path.islink(p):
                raise SystemExit('symlink in the NAS tree: %s' % p)
            st = os.stat(p)
            key = (st.st_dev, st.st_ino)
            paths.append((p, key, st))
            first.setdefault(key, p)
    for d in dirs:
        os.makedirs(os.path.join(dst_root, os.path.relpath(d, src_root)), exist_ok=True)
    t0 = time.monotonic()

    def cp(p):
        dst = os.path.join(dst_root, os.path.relpath(p, src_root))
        with open(p, 'rb', buffering=0) as fi, open(dst, 'wb') as fo:
            shutil.copyfileobj(fi, fo, 8 << 20)
        return os.path.getsize(dst)
    done = 0
    with cf.ThreadPoolExecutor(a.threads) as pool:
        for k, n in enumerate(pool.map(cp, list(first.values()))):
            done += n
            if k % 1000 == 999:
                log('mirror_progress', files=k + 1, bytes=done, mb_s=round(done / 1e6 / (time.monotonic() - t0), 1))
    t_copy = time.monotonic() - t0
    for p, key, st in paths:
        dst = os.path.join(dst_root, os.path.relpath(p, src_root))
        if p != first[key]:
            os.link(os.path.join(dst_root, os.path.relpath(first[key], src_root)), dst)
    for p, key, st in paths:
        if p == first[key]:
            dst = os.path.join(dst_root, os.path.relpath(p, src_root))
            os.chmod(dst, st.st_mode & 0o7777)
            os.utime(dst, ns=(st.st_atime_ns, st.st_mtime_ns))
    for d in sorted(dirs, key=lambda x: -x.count(os.sep)):
        st = os.stat(d)
        dst = os.path.join(dst_root, os.path.relpath(d, src_root))
        os.chmod(dst, st.st_mode & 0o7777)
        os.utime(dst, ns=(st.st_atime_ns, st.st_mtime_ns))
    # compare: same path set, same link sets, size / mode / mtime, sha256 of every inode (NAS side read in parallel)
    bad = []
    mpaths = set()
    for dp, dn, fn in os.walk(dst_root):
        for n in fn:
            mpaths.add(os.path.relpath(os.path.join(dp, n), dst_root))
    if mpaths != {os.path.relpath(p, src_root) for p, _, _ in paths}:
        bad.append('path sets differ')
    for p, key, st in paths:
        m = os.stat(os.path.join(dst_root, os.path.relpath(p, src_root)))
        if (m.st_size, m.st_mode, m.st_mtime_ns) != (st.st_size, st.st_mode, st.st_mtime_ns):
            bad.append('stat %s' % p)
        if not os.path.samefile(os.path.join(dst_root, os.path.relpath(p, src_root)),
                                os.path.join(dst_root, os.path.relpath(first[key], src_root))):
            bad.append('link %s' % p)
    for d in dirs:
        st, m = os.stat(d), os.stat(os.path.join(dst_root, os.path.relpath(d, src_root)))
        if (m.st_mode, m.st_mtime_ns) != (st.st_mode, st.st_mtime_ns):
            bad.append('dir stat %s' % d)
    with cf.ThreadPoolExecutor(a.threads) as pool:
        src_sha = list(pool.map(cv.sha_file, list(first.values())))
    with cf.ThreadPoolExecutor(8) as pool:
        dst_sha = list(pool.map(lambda p: cv.sha_file(os.path.join(dst_root, os.path.relpath(p, src_root))),
                                list(first.values())))
    bad += ['sha %s' % p for p, x, y in zip(first.values(), src_sha, dst_sha) if x != y]
    rec = {'mirror': str(dst_root), 'paths': len(paths), 'inodes': len(first), 'dirs': len(dirs), 'bytes': done,
           'copy_seconds': round(t_copy, 1), 'seconds': round(time.monotonic() - t0, 1), 'problems': bad[:20],
           'n_problems': len(bad), 'ok': not bad, 'at': cv.utc_now()}
    cv.atomic_write(a.work / 'mirror.json', cv.dumps(rec, 1))
    log('mirrored', **{k: v for k, v in rec.items() if k != 'at'})
    if bad:
        raise SystemExit('mirror differs from the NAS tree: %s' % bad[:5])


def archive(a):
    if not cv.NAS_DIR.is_dir():
        raise SystemExit('publish first')
    if cv.NAS_TAR.exists():
        raise SystemExit('%s exists; refusing to overwrite' % cv.NAS_TAR)
    if any(cv.NAS_DIR.rglob('.*')):
        raise SystemExit('hidden paths in %s' % cv.NAS_DIR)
    if free_tmp() < MIN_FREE:
        raise SystemExit('/tmp has %.0f GiB free (< 60)' % (free_tmp() / 2 ** 30))
    mrec = json.loads((a.work / 'mirror.json').read_text())
    if not mrec.get('ok') or mrec.get('mirror') != str(MIRROR / cv.NAME):
        raise SystemExit('run the mirror stage first (mirror.json not ok)')
    partial_local = LOCAL_TAR.with_name(LOCAL_TAR.name + '.partial')
    cmd = ['tar', '--sort=name', '--format=gnu', '--owner=0', '--group=0', '--numeric-owner', '--exclude=CONVERSION.md',
           '-cf', str(partial_local), '-C', str(MIRROR), cv.NAME]
    t0 = time.monotonic()
    subprocess.run(cmd, check=True)
    os.replace(partial_local, LOCAL_TAR)
    t_tar = time.monotonic() - t0
    size = LOCAL_TAR.stat().st_size
    digest = cv.sha_file(LOCAL_TAR)
    t_hash = time.monotonic() - t0 - t_tar
    log('local_tar', bytes=size, sha256=digest, tar_seconds=round(t_tar, 1), hash_seconds=round(t_hash, 1))
    partial = cv.NAS_TAR.with_name(cv.NAS_TAR.name + '.partial')
    par_copy(LOCAL_TAR, partial)
    t_copy = time.monotonic() - t0 - t_tar - t_hash
    drop_cache(partial)
    back = par_sha(partial)
    t_back = time.monotonic() - t0 - t_tar - t_hash - t_copy
    if back != digest or partial.stat().st_size != size:
        raise SystemExit('NAS copy differs from the local tar: %s vs %s' % (back, digest))
    os.replace(partial, cv.NAS_TAR)
    cv.atomic_write(cv.NAS_TAR.with_name(cv.NAS_TAR.name + '.sha256'), '%s  %s\n' % (digest, cv.NAS_TAR.name))
    members = subprocess.run(['tar', '-tvf', str(LOCAL_TAR)], check=True, capture_output=True, text=True).stdout.splitlines()
    rec = {'path': str(cv.NAS_TAR), 'bytes': size, 'sha256': digest, 'members': len(members),
           'regular_files': sum(1 for m in members if m.startswith('-')),
           'hard_links': sum(1 for m in members if m.startswith('h')),
           'directories': sum(1 for m in members if m.startswith('d')),
           'write_seconds': round(t_tar + t_copy, 1), 'hash_seconds': round(t_hash + t_back, 1),
           'command': ' '.join(cmd),
           'method': ('scripts/iprop1116/groot/archive_iprop_fast.py: the template tar flags over the verified node-local '
                      'replica %s of the NAS tree (mirror.json: same paths, hard-link sets, modes, mtimes, sha256), written '
                      'to %s, sha256 there, parallel 16 MiB block copy to the NAS .partial, NAS copy re-hashed (parallel '
                      'pread, page cache dropped) == local, renamed; tar %.0f s, local hash %.0f s, copy %.0f s, NAS '
                      're-hash %.0f s' % (MIRROR / cv.NAME, partial_local, t_tar, t_hash, t_copy, t_back)),
           'mirror': mrec,
           'nas_rehash_sha256': back}
    cv.atomic_write(a.work / 'archive.json', cv.dumps(rec, 1))
    log('archived', **rec)


def verify_archive(a):
    P = cv.build_plan()
    rec = json.loads((a.work / 'archive.json').read_text())
    drop_cache(cv.NAS_TAR)
    nas = par_sha(cv.NAS_TAR)
    if nas != rec['sha256']:
        raise SystemExit('tar sha256 changed since archive')
    if cv.sha_file(LOCAL_TAR) != nas:
        raise SystemExit('local tar copy differs from the NAS tar')
    dest = pathlib.Path('/tmp') / (cv.NAME + '.verify')
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir()
    t0 = time.monotonic()
    subprocess.run(['tar', '-xf', str(LOCAL_TAR), '-C', str(dest)], check=True)
    t_extract = time.monotonic() - t0
    D = dest / cv.NAME
    conv = json.loads((cv.NAS_DIR / 'conversion.json').read_text())
    expected = {r: m['sha256'] for r, m in conv['files'].items()}
    expected.update({r: m['sha256'] for r, m in conv['videos'].items() if not r.startswith('views/')})
    for name in ('conversion.json', 'validation.json', 'groot_loader_check.json', 'eval_check.json'):
        if (cv.NAS_DIR / name).exists():
            expected[name] = cv.sha_file(cv.NAS_DIR / name)
    bad = []
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        for r, digest in zip(expected, pool.map(lambda r: cv.sha_file(D / r) if (D / r).is_file() else None, expected)):
            if digest != expected[r]:
                bad.append(r)
    present = set(cv.staging_files(D))
    extra = sorted(present - set(expected) - {r for r in present if r.startswith('views/')})
    view_links = all(os.path.samefile(D / 'views' / v / cv.video_rel(i, k), D / cv.video_rel(i, k)) and
                     os.path.samefile(D / 'views' / v / cv.data_rel(i), D / cv.data_rel(i))
                     for v in cv.VIEWS for i in P['views'][v] for k in cv.CAMERAS)
    out = dict(rec, verified_at=cv.utc_now(), extract_seconds=round(t_extract, 1), files_checked=len(expected),
               files_bad=bad[:20], n_bad=len(bad), unexpected_root_files=extra[:20], view_hard_links_ok=view_links,
               extracted_paths=len(present), nas_tar_sha256_reread=nas,
               verify_method='NAS tar sha256 re-read with parallel pread (page cache dropped); extracted from the '
                             'node-local copy %s whose sha256 equals it' % LOCAL_TAR)
    cv.atomic_write(a.work / 'verify-archive.json', cv.dumps(out, 1))
    shutil.rmtree(dest)
    ok = not bad and not extra and view_links
    log('archive_verified', ok=ok, n_bad=len(bad), files_checked=len(expected), extract_seconds=out['extract_seconds'])
    if not ok:
        raise SystemExit('archive verification failed')
    LOCAL_TAR.unlink()
    shutil.rmtree(MIRROR)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=('warm', 'mirror', 'archive', 'verify-archive'))
    p.add_argument('--work', type=pathlib.Path, default=cv.DEFAULT_WORK)
    p.add_argument('--threads', type=int, default=32)
    a = p.parse_args()
    t0 = time.monotonic()
    {'warm': warm, 'mirror': mirror, 'archive': archive, 'verify-archive': verify_archive}[a.stage](a)
    log('done', stage=a.stage, seconds=round(time.monotonic() - t0, 1))


if __name__ == '__main__':
    sys.exit(main())
