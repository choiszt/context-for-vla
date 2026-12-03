#!/usr/bin/env python3
"""Byte check and provenance of a GR00T LIBERO ladder conversion against its text release (Context-for-VLA, 2026-10-26):
check_groot_libero_l5v5.py made generic (that file and its report for groot-libero-ladder-20261026-l5v5 stay as they are).
First use: datasets/groot-libero-ladder-20261026-fmt (the experiment record: L5J / L5B / L3J / L3B and L3 from
datasets/ladder-20260926-v6-formats; built by logs/libero-formats-20261026/run_groot.sh). Read only; independent of
scripts/groot/validate_libero_ladder.py (whose report it pins).

Text: for every view <L>-<subset> of --levels the text the GR00T loader feeds -- the view's own meta/tasks.jsonl at the
parquet column its modality.json maps human.action.task_description to -- is compared as UTF-8 bytes, frame by frame, with
prompts-<L>.json[prompts-<L>.npy[release row]] of the release (row from meta/splits.json release_rows); both sides are also
hashed as one stream per view. Also the root columns of every level over all frames, the default language column /
task_index = L3, and (when L3 is converted) L3 = the L3 column of --l3-equal-to (the 10-18 v5 build ax5).
Release identity: the conversion pins the manifest it was built from (conversion.json source.sha256). If the gate was
flipped after the build (manifest rewritten), --pre-gate-manifest names the kept pre-flip copy: it must have the pinned
sha256 and differ from the current manifest only in the gate fields (GATE_KEYS); the current (post-gate) sha256 is the
release identity recorded (release_manifest_sha256), the pinned one conversion_manifest_sha256.
Provenance: dataset tar sha256 (sidecar), checksums.sha256, conversion.json, the gate, record hosts, prompt tables,
build script / converter / validator / publisher, the validator report.

  /tmp/groot-conv-venv/bin/python check_groot_libero_text.py --name NAME --release DIR --levels L [L ...]
      --validate-report FILE --build-script FILE --out-dir DIR [--pre-gate-manifest FILE] [--l3-equal-to DATASET]
Writes <out-dir>/text-bytes.json (read by prepare_appx_groot.py text_release_checks) and <out-dir>/provenance.json; exit 1
unless every check passes.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import socket
import sys

import numpy as np

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
SUBSETS = ('d010', 'd025', 'd050', 'd100', 'val')
LANG_KEY = 'annotation.human.action.task_description'
GATE_KEYS = ('release_gate', 'release_gate_detail', 'w8_release_gate', 'observability_gate')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(16 << 20), b''):
            h.update(b)
    return h.hexdigest()


def jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]


def stream_digest(texts):
    h = hashlib.sha256()
    for t in texts:
        h.update(len(t).to_bytes(8, 'little'))
        h.update(t)
    return h.hexdigest()


def columns(dataset, info, i, cols):
    import pyarrow.parquet as pq
    t = pq.read_table(dataset / info['data_path'].format(episode_chunk=i // info['chunks_size'], episode_index=i),
                      columns=list(cols))
    return {c: t.column(c).to_numpy() for c in cols}


def release_hosts(release, man, man_sha):
    """(ok, record) of the release's record-host clearance: release-hosts.json (v5) or the manifest's own fields (v6)."""
    p = release / 'release-hosts.json'
    if p.is_file():
        h = json.loads(p.read_text())
        return (h.get('records_from_excluded_or_unknown_hosts') == 0 and h.get('manifest_sha256') == man_sha,
                {'file': str(p), 'record_hosts': h.get('record_hosts'),
                 'records_from_excluded_or_unknown_hosts': h.get('records_from_excluded_or_unknown_hosts')})
    f = man.get('record_hosts_file') or {}
    ok = (man.get('records_from_excluded_or_unknown_hosts') == 0 and f.get('path')
          and (release / f['path']).is_file() and sha(release / f['path']) == f.get('sha256'))
    return bool(ok), {'manifest_fields': True, 'record_hosts': man.get('record_hosts'), 'record_hosts_file': f,
                      'records_from_excluded_or_unknown_hosts': man.get('records_from_excluded_or_unknown_hosts')}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--name', required=True)
    ap.add_argument('--release', type=Path, required=True)
    ap.add_argument('--levels', nargs='+', required=True)
    ap.add_argument('--validate-report', type=Path, required=True)
    ap.add_argument('--build-script', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--pre-gate-manifest', type=Path)
    ap.add_argument('--l3-equal-to', type=Path, default=ROOT / 'datasets/groot-libero-ladder-20261018-ax5')
    a = ap.parse_args()
    dataset, release, levels = ROOT / 'datasets' / a.name, a.release, tuple(a.levels)
    fails = []
    man = json.loads((release / 'manifest.json').read_text())
    man_sha = sha(release / 'manifest.json')
    conv = json.loads((dataset / 'meta/conversion.json').read_text())
    pinned = conv['source']['sha256']['manifest.json']
    identity = {'release_manifest_sha256': man_sha, 'conversion_manifest_sha256': pinned, 'manifest_diff_keys': []}
    if pinned != man_sha:
        pre = a.pre_gate_manifest
        if not pre or not pre.is_file() or sha(pre) != pinned:
            fails.append('conversion pins manifest %s; the release has %s and no pre-gate copy with that sha256' % (pinned, man_sha))
        else:
            x = json.loads(pre.read_text())
            diff = sorted(k for k in set(x) | set(man) if x.get(k) != man.get(k))
            identity.update(pre_gate_manifest=str(pre), manifest_diff_keys=diff)
            if not diff or not set(diff) <= set(GATE_KEYS):
                fails.append('pre-gate and current manifests differ outside the gate fields: %s' % diff)
    prompts = {}
    for L in levels:
        strings = json.loads((release / ('prompts-%s.json' % L)).read_text(encoding='utf-8'))
        prompts[L] = ([s.encode('utf-8') for s in strings], np.load(release / ('prompts-%s.npy' % L)))
    info = json.loads((dataset / 'meta/info.json').read_text())
    splits = json.loads((dataset / 'meta/splits.json').read_text())
    tasks_rows = jsonl(dataset / 'meta/tasks.jsonl')
    root_tasks = [t['task'].encode('utf-8') for t in tasks_rows]
    if [t['task_index'] for t in tasks_rows] != list(range(len(root_tasks))):
        fails.append('root tasks.jsonl indices are not 0..N-1')
    smap = splits['episodes']
    cols = ['annotation.human.cond_%s' % L for L in levels] + ['task_index', LANG_KEY]
    data, rows = {}, {}
    for e in smap:
        i = e['episode_index']
        data[i] = columns(dataset, info, i, cols)
        rows[i] = np.arange(*e['release_rows'])
        if len(data[i][cols[0]]) != e['length']:
            fails.append('episode %d: parquet rows != length' % i)
    root = {}
    for L in levels:
        strings, idx = prompts[L]
        got, want = [], []
        for e in smap:
            for x, r in zip(data[e['episode_index']]['annotation.human.cond_%s' % L], rows[e['episode_index']]):
                got.append(root_tasks[int(x)])
                want.append(strings[int(idx[r])])
        mism = sum(g != w for g, w in zip(got, want))
        root[L] = {'frames': len(got), 'mismatched_frames': int(mism), 'digest_dataset': stream_digest(got),
                   'digest_release': stream_digest(want), 'unique_texts': len(set(got)),
                   'max_utf8_bytes': max(len(g) for g in got)}
        root[L]['byte_equal'] = mism == 0 and root[L]['digest_dataset'] == root[L]['digest_release']
        if not root[L]['byte_equal']:
            fails.append('root %s: %d frames differ' % (L, mism))
    default_bad = None
    if 'L3' in prompts or (release / 'prompts-L3.json').is_file():
        l3s = [s.encode('utf-8') for s in json.loads((release / 'prompts-L3.json').read_text(encoding='utf-8'))]
        l3i = np.load(release / 'prompts-L3.npy')
        default_bad = sum(int(root_tasks[int(p)] != l3s[int(l3i[r])] or root_tasks[int(q)] != l3s[int(l3i[r])])
                          for e in smap for p, q, r in zip(data[e['episode_index']]['task_index'],
                                                           data[e['episode_index']][LANG_KEY], rows[e['episode_index']]))
        if default_bad:
            fails.append('task_index / %s differ from L3 on %d frames' % (LANG_KEY, default_bad))
    views = {}
    for L in levels:
        strings, idx = prompts[L]
        for sub in SUBSETS:
            name = '%s-%s' % (L, sub)
            vd = dataset / 'views' / name
            vmod = json.loads((vd / 'meta/modality.json').read_text())
            col = vmod['annotation']['human.action.task_description'].get('original_key', LANG_KEY)
            vtasks = [t['task'].encode('utf-8') for t in jsonl(vd / 'meta/tasks.jsonl')]
            veps = [e['episode_index'] for e in jsonl(vd / 'meta/episodes.jsonl')]
            vj = json.loads((vd / 'meta/view.json').read_text())
            rng = splits['ranges_half_open']['validation' if sub == 'val' else sub]
            links = all((vd / k).resolve() == (dataset / k).resolve() for k in ('data', 'videos'))
            got, want = [], []
            for i in veps:
                for x, r in zip(data[i][col], rows[i]):
                    got.append(vtasks[int(x)])
                    want.append(strings[int(idx[r])])
            mism = sum(g != w for g, w in zip(got, want))
            rec = {'language_column': col, 'episodes': len(veps), 'frames': len(got), 'mismatched_frames': int(mism),
                   'digest_dataset': stream_digest(got), 'digest_release': stream_digest(want), 'unique_texts': len(set(got)),
                   'tasks_jsonl_equal_root': sha(vd / 'meta/tasks.jsonl') == sha(dataset / 'meta/tasks.jsonl'),
                   'episode_range_ok': veps == list(range(*rng)), 'symlinks_ok': links}
            rec['byte_equal'] = (mism == 0 and rec['digest_dataset'] == rec['digest_release']
                                 and col == 'annotation.human.cond_%s' % L and rec['tasks_jsonl_equal_root']
                                 and rec['episode_range_ok'] and links and vj.get('language_column') == col)
            views[name] = rec
            if not rec['byte_equal']:
                fails.append('view %s: %s' % (name, {k: rec[k] for k in ('mismatched_frames', 'language_column',
                                                                          'tasks_jsonl_equal_root', 'episode_range_ok')}))
    ax_bad = None
    if 'L3' in levels and a.l3_equal_to:
        ax = a.l3_equal_to
        ax_info = json.loads((ax / 'meta/info.json').read_text())
        ax_tasks = [t['task'].encode('utf-8') for t in jsonl(ax / 'meta/tasks.jsonl')]
        ax_eps = json.loads((ax / 'meta/splits.json').read_text())['episodes']
        ax_bad = int(len(ax_eps) != len(smap))
        for e, f in zip(smap, ax_eps):
            if e['release_rows'] != f['release_rows']:
                ax_bad += 1
                continue
            x = columns(ax, ax_info, f['episode_index'], ['annotation.human.cond_L3'])['annotation.human.cond_L3']
            ax_bad += sum(ax_tasks[int(p)] != root_tasks[int(q)] for p, q in
                          zip(x, data[e['episode_index']]['annotation.human.cond_L3']))
        if ax_bad:
            fails.append('L3 differs from %s on %d frames / episodes' % (ax.name, ax_bad))
    tar = ROOT / 'datasets' / (a.name + '.tar')
    tar_sha = tar.with_name(tar.name + '.sha256').read_text().split()[0]
    tables = {'prompts-%s.%s' % (L, x): sha(release / ('prompts-%s.%s' % (L, x))) for L in levels for x in ('json', 'npy')}
    if any(conv['source']['sha256'].get(k) != v for k, v in tables.items()):
        fails.append('conversion.json prompt-table sha256 differ from the release files')
    sys.path.insert(0, str(ROOT / 'scripts/core1/b2'))
    import b2_common as bc
    gate_ok, gate_key, gate_value = bc.release_gate(release)
    if not gate_ok:
        fails.append('release gate not passed')
    hosts_ok, hosts = release_hosts(release, man, man_sha)
    if not hosts_ok:
        fails.append('record hosts do not clear the release: %s' % hosts)
    val = json.loads(a.validate_report.read_text()) if a.validate_report.is_file() else {}
    if not val.get('passed'):
        fails.append('validator report missing or not passed')
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    report = {'passed': not fails, 'failures': fails, 'checked_at': now, 'host': socket.gethostname(),
              'checker': str(Path(__file__).resolve()), 'checker_sha256': sha(Path(__file__).resolve()),
              'dataset': str(dataset), 'dataset_tar': str(tar), 'dataset_tar_sha256': tar_sha, 'release': str(release),
              **identity, 'levels': list(levels), 'prompt_tables_sha256': tables, 'root': root,
              'default_language_and_task_index_equal_L3': default_bad == 0 if default_bad is not None else None,
              'views': views, 'l3_equal_to': {str(a.l3_equal_to): ax_bad == 0} if ax_bad is not None else None,
              'informative': {'tasks_jsonl_entries': len(root_tasks)}}
    prov = {'dataset': a.name, 'path': str(dataset), 'built': conv.get('created_utc'), 'built_on': conv.get('host'),
            'tar': {'path': str(tar), 'bytes': tar.stat().st_size, 'sha256': tar_sha},
            'checksums_sha256': sha(dataset / 'checksums.sha256'), 'conversion_json_sha256': sha(dataset / 'meta/conversion.json'),
            'converter_sha256_in_conversion_json': conv.get('converter_sha256'),
            'code_sha256': {'build': sha(a.build_script), 'converter': sha(ROOT / 'scripts/groot/convert_libero_ladder.py'),
                            'validator': sha(ROOT / 'scripts/groot/validate_libero_ladder.py'),
                            'publisher': sha(ROOT / 'scripts/groot/publish_libero_ladder.sh')},
            'source_release': dict(identity, dir=str(release), release=conv['source']['release'],
                                   text_version=conv['source'].get('text_version'), gate={gate_key: gate_value},
                                   hosts=hosts, source_sha256=conv['source']['sha256']),
            'views': {v: {k: r[k] for k in ('language_column', 'episodes', 'frames')} for v, r in views.items()},
            'validator': {'report': str(a.validate_report), 'sha256': sha(a.validate_report) if val else None,
                          'passed': val.get('passed'), 'parquet': val.get('parquet'),
                          'videos': {k: (val.get('videos') or {}).get(k) for k in ('files', 'frames_decoded', 'n_bad')},
                          'checksums': (val.get('checksums') or {}).get('n_mismatched')},
            'text_bytes': {'report': str(a.out_dir / 'text-bytes.json'), 'passed': not fails}, 'recorded_at': now}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for n, obj in (('text-bytes.json', report), ('provenance.json', prov)):
        tmp = a.out_dir / (n + '.tmp')
        tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + '\n')
        tmp.replace(a.out_dir / n)
    print(json.dumps({'passed': not fails, 'failures': fails[:5], 'identity': identity,
                      'root': {L: (r['frames'], r['mismatched_frames'], r['unique_texts'], r['max_utf8_bytes'])
                               for L, r in root.items()},
                      'views': {v: (r['frames'], r['mismatched_frames'], r['byte_equal']) for v, r in views.items()},
                      'l3_equal': ax_bad == 0 if ax_bad is not None else None, 'tar_sha256': tar_sha}))
    sys.exit(0 if not fails else 1)


if __name__ == '__main__':
    main()
