#!/usr/bin/env python3
"""Pack the official RoboCasa365 target videos into one uncompressed tar per task (CPU, NAS I/O only).

Input: the raw LeRobot v2.1 download (default datasets/robocasa365-target/v1.0/target/composite), untouched. Output
(default datasets/w1-robocasa-videotars-20260929/): <Task>.tar with every mp4 below <Task>/*/lerobot/videos, archive
paths relative to the pack root (so extracting into a job's data-robocasa/ reproduces the paths the W1 RoboCasa release
uses relative to its data_root), <Task>.members.json (path, bytes, sha256 of every mp4) and packs.json.

Each mp4 and the tar itself are hashed while the tar is written (one NAS read of the videos); the finished tar is then
read back once and re-hashed before it is renamed into place and marked verified. Resumable: verified tasks are
skipped, a leftover .partial is replaced. Standard library only (runs under the system python3).
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import threading
import time

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
PACK_ROOT = ROOT / 'datasets/robocasa365-target/v1.0/target/composite'
PACK_OUT = ROOT / 'datasets/w1-robocasa-videotars-20260929'
VERSION = 'w1-videopack-v1'
LOCK = threading.Lock()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def log(**record):
    with LOCK:
        print(json.dumps({'at': now(), **record}), flush=True)


class HashingReader:
    def __init__(self, handle):
        self.handle, self.digest, self.size = handle, hashlib.sha256(), 0

    def read(self, size=-1):
        block = self.handle.read(size)
        self.digest.update(block)
        self.size += len(block)
        return block


class HashingWriter:
    def __init__(self, handle):
        self.handle, self.digest, self.size = handle, hashlib.sha256(), 0

    def write(self, block):
        self.handle.write(block)
        self.digest.update(block)
        self.size += len(block)
        return len(block)

    def tell(self):
        return self.size

    def flush(self):
        self.handle.flush()


def sha_file(path, block=16 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(block), b''):
            digest.update(chunk)
    return digest.hexdigest()


VIDEO_GLOB = '*/lerobot/videos/**/*.mp4'


def task_videos(pack_root, task, pattern=VIDEO_GLOB):
    return sorted(str(p.relative_to(pack_root)) for p in (pack_root / task).glob(pattern))


def pack_task(pack_root, out_dir, task, verify=True, pattern=VIDEO_GLOB):
    tar_path, members_path = out_dir / ('%s.tar' % task), out_dir / ('%s.members.json' % task)
    if tar_path.exists() and members_path.exists():
        record = json.loads(members_path.read_text())
        if record.get('verified'):
            return {k: record[k] for k in ('task', 'tar', 'bytes', 'sha256', 'files', 'videos_bytes', 'verified')}
    started = time.monotonic()
    videos = task_videos(pack_root, task, pattern)
    if not videos:
        raise ValueError('No videos below %s' % (pack_root / task))
    log(event='task_start', task=task, files=len(videos))
    partial = tar_path.with_name(tar_path.name + '.partial')
    members = []
    with open(partial, 'wb') as raw:
        writer = HashingWriter(raw)
        with tarfile.open(fileobj=writer, mode='w', format=tarfile.GNU_FORMAT) as tar:
            for i, rel in enumerate(videos):
                src = Path(os.path.realpath(pack_root / rel))  # archive file contents, never symlinks
                info = tar.gettarinfo(str(src), arcname=rel)
                info.uid = info.gid = 0
                info.uname = info.gname = ''
                with open(src, 'rb') as handle:
                    reader = HashingReader(handle)
                    tar.addfile(info, fileobj=reader)
                if reader.size != info.size:
                    raise IOError('Short read of ' + rel)
                members.append({'path': rel, 'bytes': reader.size, 'sha256': reader.digest.hexdigest()})
                if i and i % 300 == 0:
                    log(event='task_progress', task=task, files_done=i, files=len(videos),
                        seconds=round(time.monotonic() - started, 1))
        writer.flush()
        os.fsync(raw.fileno())
    tar_sha, tar_bytes = writer.digest.hexdigest(), writer.size
    read_back = sha_file(partial) if verify else None
    if verify and read_back != tar_sha:
        raise IOError('Read-back hash of %s differs from the written stream' % partial)
    os.replace(partial, tar_path)
    record = {'version': VERSION, 'task': task, 'tar': tar_path.name, 'bytes': tar_bytes, 'sha256': tar_sha,
              'files': len(members), 'videos_bytes': sum(m['bytes'] for m in members), 'verified': bool(verify),
              'pack_root': str(pack_root), 'members': members, 'at': now(),
              'seconds': round(time.monotonic() - started, 1)}
    tmp = members_path.with_name(members_path.name + '.tmp')
    tmp.write_text(json.dumps(record) + '\n')
    os.replace(tmp, members_path)
    log(event='task_done', task=task, files=len(members), bytes=tar_bytes, seconds=record['seconds'],
        mb_per_s=round(tar_bytes / max(record['seconds'], 1e-6) / 1e6, 1))
    return {k: record[k] for k in ('task', 'tar', 'bytes', 'sha256', 'files', 'videos_bytes', 'verified')}


def pack_all(pack_root, out_dir, tasks=None, workers=6, verify=True, deadline_unix=None, pattern=VIDEO_GLOB):
    pack_root, out_dir = Path(pack_root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = sorted(tasks or [p.name for p in pack_root.iterdir() if p.is_dir()])
    results, errors = {}, {}

    def one(task):
        if deadline_unix is not None and time.time() > deadline_unix:
            return task, None, 'deadline reached before start'
        try:
            return task, pack_task(pack_root, out_dir, task, verify, pattern), None
        except Exception as error:  # noqa: BLE001 - recorded, other tasks continue
            return task, None, repr(error)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for task, result, error in pool.map(one, tasks):
            if error:
                errors[task] = error
                log(event='task_error', task=task, error=error)
            else:
                results[task] = result
            manifest = {'version': VERSION, 'pack_root': str(pack_root), 'updated': now(), 'tasks': results,
                        'errors': errors, 'complete': False}
            tmp = out_dir / 'packs.json.tmp'
            tmp.write_text(json.dumps(manifest, indent=1) + '\n')
            os.replace(tmp, out_dir / 'packs.json')
    manifest.update(complete=not errors and len(results) == len(tasks), tasks_expected=tasks)
    tmp = out_dir / 'packs.json.tmp'
    tmp.write_text(json.dumps(manifest, indent=1) + '\n')
    os.replace(tmp, out_dir / 'packs.json')
    return manifest


def load_packs(out_dir):
    """packs.json + member lists: {task: record with 'members' {path: {bytes, sha256}}}."""
    out_dir = Path(out_dir)
    manifest = json.loads((out_dir / 'packs.json').read_text())
    packs = {}
    for task, rec in manifest['tasks'].items():
        members = json.loads((out_dir / ('%s.members.json' % task)).read_text())
        packs[task] = {**rec, 'path': str(out_dir / rec['tar']),
                       'members': {m['path']: m for m in members['members']}}
    return manifest, packs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pack-root', type=Path, default=PACK_ROOT)
    p.add_argument('--out', type=Path, default=PACK_OUT)
    p.add_argument('--tasks', nargs='*', help='default: every task directory below --pack-root')
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--deadline-hours', type=float, default=5.0, help='no new task starts after this')
    p.add_argument('--no-verify', action='store_true')
    a = p.parse_args()
    started = time.time()
    log(event='start', pack_root=str(a.pack_root), out=str(a.out), workers=a.workers, pid=os.getpid())
    manifest = pack_all(a.pack_root, a.out, a.tasks, a.workers, not a.no_verify, started + 3600 * a.deadline_hours)
    log(event='finish', complete=manifest['complete'], tasks=len(manifest['tasks']), errors=manifest['errors'],
        bytes=sum(t['bytes'] for t in manifest['tasks'].values()), seconds=round(time.time() - started, 1))
    sys.exit(0 if manifest['complete'] else 1)


if __name__ == '__main__':
    main()
