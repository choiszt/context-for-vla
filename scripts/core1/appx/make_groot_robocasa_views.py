#!/usr/bin/env python3
"""GR00T RoboCasa365 merged views train-d010 / train-d050 for the appendix-ready clean data ladder (Context-for-VLA,
2026-10-17; project notes). CPU (numpy, pyarrow); dev host, under flock
/tmp/context-vla-heavy.lock, /tmp/groot-conv-venv/bin/python.

The GR00T RoboCasa dataset (datasets/groot-robocasa-20261003, scripts/groot/convert_robocasa.py) trains on one merged
view per subset: merged/<view>/{meta/, data -> ../store/data, videos -> ../store/videos}; GR00T trains on every episode
of meta/episodes.jsonl and normalises with meta/stats.json (gr00t/data/stats.py's formula over exactly that view's
episodes). The subsets d010 / d050 are those of datasets/axr-robocasa-subsets-20261017 (the release builder's rule; d010 c
d025 c d050 c d100). This builds their meta exactly as convert_robocasa.py cmd_merge builds every view:
  episodes.jsonl  the train-d100 lines of the view's episodes (global order), 'subsets' = the derived release's tags
  stats.json      observation.state / action from the release arrays (float32, parquet column order), next.reward /
                  timestamp from the merged parquet, stats_of() of convert_robocasa.py (imported) -- the code is first
                  run on train-d025 and must reproduce its shipped stats.json byte for byte
  info.json       the view template with total_episodes / total_frames / total_videos / total_chunks / splits {}
  tasks.jsonl, modality.json, embodiment.json   the train-d025 view's bytes (global tables)
  splits.json     as convert_robocasa.py (view, view_episodes, the global train / validation / d100 / d025 lists) + d050 / d010
Output (new, immutable once written): datasets/groot-robocasa-axr-views-20261017/{merged/<view>/..., views.json} and
the staging archive datasets/groot-robocasa-axr-views-20261017.tar.gz (+ .sha256): members merged/<view>/meta/* and the
two relative symlinks, extracted by scripts/core1/appx/stage_robocasa_rr_axr.py into the run's data/robocasa root after
the unchanged meta+parquet archive.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import numpy as np

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
sys.path.insert(0, str(ROOT / 'scripts/groot'))
import convert_robocasa as cr  # noqa: E402  (read-only use of its constants and stats_of)

G = ROOT / 'datasets/groot-robocasa-20261003'
GROOT_ROOT = G / 'root'
AXR = ROOT / 'datasets/axr-robocasa-subsets-20261017'
W1 = ROOT / 'datasets/w1-robocasa-20260929'
OUT = ROOT / 'datasets/groot-robocasa-axr-views-20261017'
ARCHIVE = ROOT / 'datasets/groot-robocasa-axr-views-20261017.tar.gz'
NEW_VIEWS = ('train-d010', 'train-d050')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(16 << 20), b''):
            h.update(b)
    return h.hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def view_items(subset_of):
    """train-d100 meta lines (global episode order) of the episodes that subset_of(episode_id) keeps."""
    return [e for e in lines(GROOT_ROOT / 'merged/train-d100/meta/episodes.jsonl') if subset_of(e['episode_id'])]


def view_stats(items, rel_eps):
    """convert_robocasa.cmd_merge's stats of one view (items in global order)."""
    import pyarrow.parquet as pq
    state = np.load(W1 / 'state.npy', mmap_mode='r')
    actions = np.load(W1 / 'actions.npy', mmap_mode='r')
    rows = np.concatenate([np.arange(rel_eps[e['episode_id']]['start'], rel_eps[e['episode_id']]['end'], dtype=np.int64)
                           for e in items])
    stats = {}
    for feature, source, slices, names in (('observation.state', state, cr.STATE_SLICES, cr.POLICY_STATE),
                                           ('action', actions, cr.ACTION_SLICES, cr.POLICY_ACTION)):
        policy = np.asarray(source[rows], dtype=np.float32)
        perm = np.concatenate([np.arange(*slices[n]) for n in names])
        raw = np.empty_like(policy)
        raw[:, perm] = policy
        del policy
        stats[feature] = cr.stats_of(np.ascontiguousarray(raw))
        del raw
    extra = {'next.reward': [], 'timestamp': []}
    store = GROOT_ROOT / 'merged/store/data'
    for e in items:
        g = int(e['episode_index'])
        t = pq.read_table(store / ('chunk-%03d' % (g // 1000)) / ('episode_%06d.parquet' % g), columns=['next.reward', 'timestamp'])
        if t.num_rows != int(e['length']):
            raise SystemExit('episode %d: %d parquet rows != length %d' % (g, t.num_rows, e['length']))
        for k in extra:
            extra[k].append(t.column(k).to_numpy().astype(np.float32).reshape(-1, 1))
    for k, v in extra.items():
        stats[k] = cr.stats_of(np.vstack(v))
    return stats


def build_view(view, items, tdir, subsets_of):
    """The meta files of one view (dict name -> bytes), convert_robocasa.cmd_merge's layout."""
    ref = GROOT_ROOT / 'merged/train-d025/meta'
    template = json.loads((ref / 'info.json').read_text())
    frames = sum(int(e['length']) for e in items)
    vinfo = json.loads(json.dumps(template))
    vinfo.update(total_episodes=len(items), total_frames=frames, total_videos=3 * len(items),
                 total_chunks=len({int(e['episode_index']) // 1000 for e in items}), splits={})
    eps = []
    for e in items:
        e = dict(e)
        e['subsets'] = subsets_of[e['episode_id']]
        eps.append(json.dumps(e) + '\n')
    splits = json.loads((ref / 'splits.json').read_text())
    sp = {k: splits[k] for k in ('version', 'release', 'view', 'note', 'view_episodes', 'train', 'validation', 'd100', 'd025')}
    sp.update(view=view, view_episodes=[int(e['episode_index']) for e in items], release=AXR.name, release_base=splits['release'])
    return {'info.json': cr.dumps(vinfo, 4).encode(), 'episodes.jsonl': ''.join(eps).encode(),
            'tasks.jsonl': (ref / 'tasks.jsonl').read_bytes(), 'modality.json': (ref / 'modality.json').read_bytes(),
            'stats.json': cr.dumps(tdir['stats'], 4).encode(), 'splits.json': cr.dumps(sp).encode(),
            'embodiment.json': (ref / 'embodiment.json').read_bytes()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--self-test-only', action='store_true', help='reproduce train-d025 stats.json and stop')
    a = ap.parse_args()
    rel_eps = {e['episode_id']: e for e in json.loads((W1 / 'episodes.json').read_text())}
    axr_eps = {e['episode_id']: e for e in json.loads((AXR / 'episodes.json').read_text())}
    for k, e in rel_eps.items():
        x = axr_eps[k]
        if (x['start'], x['end'], x['frames'], x['role']) != (e['start'], e['end'], e['frames'], e['role']):
            raise SystemExit('axr release rows differ from W1 at %s' % k)
    for n in ('state.npy', 'actions.npy'):
        if os.stat(AXR / n).st_ino != os.stat(W1 / n).st_ino and sha(AXR / n) != sha(W1 / n):
            raise SystemExit('axr %s differs from W1' % n)
    # 1. self-test: the code reproduces the shipped train-d025 view
    d025 = [e for e in lines(GROOT_ROOT / 'merged/train-d025/meta/episodes.jsonl')]
    items25 = view_items(lambda i: 'd025' in rel_eps[i]['subsets'] and rel_eps[i]['role'] == 'train')
    if [e['episode_index'] for e in items25] != [e['episode_index'] for e in d025]:
        raise SystemExit('train-d025 selection from train-d100 lines differs from the shipped view')
    st25 = view_stats(items25, rel_eps)
    shipped = (GROOT_ROOT / 'merged/train-d025/meta/stats.json').read_bytes()
    mine = cr.dumps(st25, 4).encode()
    self_test = {'stats_json_identical': mine == shipped, 'episodes': len(items25)}
    info25 = build_view('train-d025', items25, {'stats': st25}, {i: rel_eps[i]['subsets'] for i in rel_eps})['info.json']
    self_test['info_json_identical'] = info25 == (GROOT_ROOT / 'merged/train-d025/meta/info.json').read_bytes()
    print(json.dumps({'self_test': self_test}), flush=True)
    if not all(self_test[k] for k in ('stats_json_identical', 'info_json_identical')):
        raise SystemExit('self-test failed: %s' % self_test)
    if a.self_test_only:
        return
    if OUT.exists() or ARCHIVE.exists():
        raise SystemExit('%s or its archive exists; immutable' % OUT)
    partial = OUT.with_name(OUT.name + '.partial')
    if partial.exists():
        shutil.rmtree(partial)
    subsets_of = {i: e['subsets'] for i, e in axr_eps.items()}
    rec = {'name': OUT.name, 'created': now(), 'self_test': self_test, 'release': str(AXR),
           'release_manifest_sha256': sha(AXR / 'manifest.json'), 'groot_dataset': str(G), 'views': {}}
    for view in NEW_VIEWS:
        subset = view.split('-', 1)[1]
        items = view_items(lambda i: axr_eps[i]['role'] == 'train' and subset in axr_eps[i]['subsets'])
        want = json.loads((AXR / 'manifest.json').read_text())['subset_counts'][subset]
        if len(items) != want['episodes'] or sum(int(e['length']) for e in items) != want['frames']:
            raise SystemExit('%s: %d episodes / %d frames != release %s' % (view, len(items),
                                                                         sum(int(e['length']) for e in items), want))
        files = build_view(view, items, {'stats': view_stats(items, rel_eps)}, subsets_of)
        vdir = partial / 'merged' / view
        (vdir / 'meta').mkdir(parents=True)
        for name, data in files.items():
            (vdir / 'meta' / name).write_bytes(data)
        for link in ('data', 'videos'):
            os.symlink('../store/%s' % link, vdir / link)
        ds = {'version': 'groot-robocasa-v1', 'view': view, 'embodiment_tag': 'new_embodiment',
              'note': 'one GR00T LeRobot dataset with all 32 tasks (single --dataset-path; frame-proportional sampling); '
                      'appendix-ready subset of %s' % AXR.name, 'dataset': 'merged/%s' % view,
              'episodes': len(items), 'frames': sum(int(e['length']) for e in items)}
        (vdir / 'dataset.json').write_text(json.dumps(ds, indent=1) + '\n')
        rec['views'][view] = {'episodes': ds['episodes'], 'frames': ds['frames'],
                              'meta_sha256': {n: hashlib.sha256(d).hexdigest() for n, d in files.items()}}
    # staging archive: members merged/<view>/{meta/*, data, videos, dataset.json}
    tmp = ARCHIVE.with_name(ARCHIVE.name + '.partial')
    with tarfile.open(tmp, 'w:gz') as tf:
        for view in NEW_VIEWS:
            tf.add(partial / 'merged' / view, arcname='merged/%s' % view, recursive=True)
    digest = sha(tmp)
    members = []
    with tarfile.open(tmp) as tf:
        for m in tf.getmembers():
            members.append({'name': m.name, 'type': 'symlink' if m.issym() else ('dir' if m.isdir() else 'file'),
                            'target': m.linkname if m.issym() else None, 'size': m.size})
    rec['archive'] = {'name': ARCHIVE.name, 'kind': 'views', 'source': str(ARCHIVE), 'bytes': tmp.stat().st_size,
                      'sha256': digest, 'compression': 'gzip', 'members': members}
    (partial / 'views.json').write_text(json.dumps(rec, indent=1) + '\n')
    os.rename(tmp, ARCHIVE)
    ARCHIVE.with_name(ARCHIVE.name + '.sha256').write_text('%s  %s\n' % (digest, ARCHIVE.name))
    partial.rename(OUT)
    (ROOT / 'logs/core-wave1-20261017/groot-robocasa-axr-views.json').write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps({k: rec[k] for k in ('name', 'views', 'self_test')} | {'archive': {k: rec['archive'][k] for k in ('bytes', 'sha256')}}, indent=1))


if __name__ == '__main__':
    main()
