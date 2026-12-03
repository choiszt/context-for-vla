#!/usr/bin/env python3
"""Donor library of the L5W / L5FS / L5FP / L5FH probes (libero-long-training, Context-for-VLA, 2026-10-26).

From the per-frame L5 texts of the release the +dyn runs train on (datasets/ladder-20260926-v5: prompts-L5.json /
prompts-L5.npy, episodes.json; the observed-annotation L5 of every corpus frame), for every training demonstration
(role train, all 1,442 of the d100 split; the 200 held-out validation demonstrations stay out) and every frame: the
three L5 fields (Scene, Progress, Holding; libero_dyn_probes.split_l5) as indices into per-field string tables, plus
t_ref per task = the median training-demonstration length (frames; statistics.median_low). Deterministic: sorted
episodes, interned strings in first-seen order, gzip with mtime 0, JSON with sorted keys.

Statistics (written next to the library, --stats): every training frame k of demonstration d queried as the online
probe does (libero_dyn_probes.DonorLibrary.lookup) at normalized time k / T_d with d's own frames excluded ("another
demonstration of the same task"), and again at the online time k / t_ref: per task the fraction of frames with a valid
donor, the fraction whose nearest candidate already differs (no fallback), the distribution of the differing fields
(S / P / H combinations), |delta tau| quantiles and the distinct donor demonstrations per trajectory.
CPU only, standard library + numpy; run under the heavy lock on the dev host:
  flock -w 14400 /tmp/context-vla-heavy.lock /usr/bin/python3 scripts/dyn_eval/build_donor_library.py \
      --out scripts/dyn_eval/assets/donor-library-v1.json.gz --stats logs/dyneval-20261026/donor-library-v1-stats.json
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import datetime
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
RELEASE = ROOT / 'datasets/ladder-20260926-v5'
RELEASE_SHA = '49038cb274ae90e4861c56d7235a431c66ea60634a476b637f3f24b7bfa35f2c'  # gated v5 manifest


def load_modules():
    """ladder_text = the dyn1 copy (renders identical to the release's), then libero_dyn_probes."""
    spec = importlib.util.spec_from_file_location('ladder_text', str(HERE / 'ladder_text_dyn1.py'))
    lt = importlib.util.module_from_spec(spec)
    sys.modules['ladder_text'] = lt
    spec.loader.exec_module(lt)
    sys.path.insert(0, str(HERE))
    import libero_dyn_probes as probes
    return lt, probes


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def build(release, probes):
    manifest_sha = sha_file(release / 'manifest.json')
    episodes = sorted(json.loads((release / 'episodes.json').read_text()), key=lambda e: e['start'])
    strings = json.loads((release / 'prompts-L5.json').read_text())
    index = np.load(release / 'prompts-L5.npy', mmap_mode='r')
    tables = {f: [] for f in probes.FIELDS}
    lookup = {f: {} for f in probes.FIELDS}
    tasks = collections.OrderedDict()
    for e in episodes:
        if e['role'] != 'train':
            continue
        ins = e['instruction']
        rows = [int(i) for i in index[e['start']:e['end']]]
        if len(rows) != e['frames']:
            raise SystemExit('episode %d: %d rows for %d frames' % (e['episode_index'], len(rows), e['frames']))
        ids = []
        for r in rows:
            fields = probes.split_l5(strings[r], ins)
            if probes.join_l5(ins, *fields) != strings[r]:
                raise SystemExit('episode %d: L5 text does not round-trip through its fields' % e['episode_index'])
            row = []
            for f, value in zip(probes.FIELDS, fields):
                if value not in lookup[f]:
                    lookup[f][value] = len(tables[f])
                    tables[f].append(value)
                row.append(lookup[f][value])
            ids.append(row)
        tasks.setdefault(ins, []).append({'episode_index': int(e['episode_index']), 'frames': int(e['frames']),
                                          'suite': e['suite'], 'fields': ids})
    out = {'version': probes.LIBRARY_VERSION, 'release': release.name, 'release_manifest_sha256': manifest_sha,
           'prompts_L5_json_sha256': sha_file(release / 'prompts-L5.json'),
           'prompts_L5_npy_sha256': sha_file(release / 'prompts-L5.npy'),
           'episodes_json_sha256': sha_file(release / 'episodes.json'),
           'rule': ('per training demonstration (role train) and frame k: the L5 fields of frame k; normalized time '
                    'k / frames; t_ref = median_low of the task\'s training demonstration lengths'),
           'strings': tables,
           'tasks': {ins: {'t_ref': int(statistics.median_low([d['frames'] for d in demos])), 'demos': demos}
                     for ins, demos in sorted(tasks.items())}}
    return out, manifest_sha


def quantiles(values):
    if not values:
        return None
    v = sorted(values)
    pick = lambda q: round(v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))], 5)  # noqa: E731
    return {'p50': pick(0.5), 'p90': pick(0.9), 'p99': pick(0.99), 'max': round(v[-1], 5)}


def statistics_of(lib, probes):
    per_task = {}
    totals = collections.Counter()
    for ins, task in sorted(lib.tasks.items()):
        t_ref = int(task['t_ref'])
        rec = {'demos': len(task['demos']), 'frames': 0, 't_ref': t_ref}
        for mode in ('own_time', 'online_time'):
            valid = nearest = 0
            combos = collections.Counter()
            deltas = []
            donors_per_demo = []
            for demo in task['demos']:
                T = demo['frames']
                used = set()
                for k, ids in enumerate(demo['fields']):
                    tau = k / T if mode == 'own_time' else k / float(t_ref)
                    d = lib.lookup(ins, tau, lib.fields(ids), exclude_episode=demo['episode_index'])
                    if d is None:
                        continue
                    valid += 1
                    nearest += d['skipped'] == 0
                    combos['+'.join(x[0].upper() for x in d['differs'])] += 1
                    deltas.append(d['delta_tau'])
                    used.add(d['episode_index'])
                donors_per_demo.append(len(used))
            n = sum(len(d['fields']) for d in task['demos'])
            rec['frames'] = n
            rec[mode] = {'valid_fraction': valid / n, 'nearest_differs_fraction': nearest / n,
                         'fields_differ': {k: combos[k] / max(1, valid) for k in sorted(combos)},
                         'delta_tau': quantiles(deltas),
                         'distinct_donor_demos_per_trajectory': round(statistics.mean(donors_per_demo), 2)}
            if mode == 'own_time':
                totals['frames'] += n
                totals['valid'] += valid
                totals['nearest'] += nearest
                for k, c in combos.items():
                    totals['combo:' + k] += c
        per_task[ins] = rec
    overall = {'frames': totals['frames'], 'valid_fraction': totals['valid'] / totals['frames'],
               'nearest_differs_fraction': totals['nearest'] / totals['frames'],
               'fields_differ': {k[6:]: totals[k] / max(1, totals['valid']) for k in sorted(totals)
                                 if k.startswith('combo:')}}
    return {'overall_own_time': overall, 'per_task': per_task}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--release', type=Path, default=RELEASE)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--stats', type=Path, required=True)
    p.add_argument('--force', action='store_true', help='overwrite an existing --out (never used for a shipped library)')
    a = p.parse_args()
    if a.out.exists() and not a.force:
        raise SystemExit('refuses to overwrite %s' % a.out)
    t0 = time.time()
    _, probes = load_modules()
    data, manifest_sha = build(a.release, probes)
    if manifest_sha != RELEASE_SHA:
        raise SystemExit('release manifest sha256 %s is not the gated v5 manifest' % manifest_sha)
    payload = json.dumps(data, sort_keys=True, separators=(',', ':')).encode('utf-8')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_name(a.out.name + '.partial')
    with open(tmp, 'wb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0, compresslevel=9) as gz:
            gz.write(payload)
    tmp.replace(a.out)
    lib = probes.DonorLibrary(a.out)
    stats = statistics_of(lib, probes)
    report = {'at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'library': str(a.out),
              'library_sha256': lib.sha256, 'library_bytes': a.out.stat().st_size, 'release': str(a.release),
              'release_manifest_sha256': manifest_sha, 'tasks': len(lib.tasks),
              'demos': sum(len(t['demos']) for t in lib.tasks.values()),
              'strings': {f: len(v) for f, v in lib.strings.items()}, 'seconds': round(time.time() - t0, 1),
              'probe_module_sha256': sha_file(HERE / 'libero_dyn_probes.py'), **stats}
    a.stats.parent.mkdir(parents=True, exist_ok=True)
    a.stats.write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: report[k] for k in ('library', 'library_sha256', 'library_bytes', 'tasks', 'demos', 'strings',
                                             'overall_own_time', 'seconds')}, indent=1))


if __name__ == '__main__':
    main()
