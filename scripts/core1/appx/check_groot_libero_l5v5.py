#!/usr/bin/env python3
"""Byte check and provenance of datasets/groot-libero-ladder-20261026-l5v5 (Context-for-VLA, 2026-10-26; +dyn runs of
the experiment record; built by scripts/core1/appx/make_groot_libero_l5v5.sh). Read only; independent of
scripts/groot/validate_libero_ladder.py (whose report it pins).

Text: for every view <L>-<subset> the text the GR00T loader feeds -- the view's own meta/tasks.jsonl at the parquet column
its modality.json maps human.action.task_description to -- is compared as UTF-8 bytes, frame by frame, with
prompts-<L>.json[prompts-<L>.npy[release row]] of the ladder v5 release (row from meta/splits.json release_rows), and both
sides are also hashed as one stream per view (sha256 of len + bytes per frame). Also: the root columns of every level over
all frames, the default language column / task_index = L3, the L3 text = the L3 column of groot-libero-ladder-20261018-ax5
(the 10-18 v5 build), and the v5-vs-v4 L5 rows that differ (the v5 re-rendering; informative).
Provenance: dataset tar sha256 (sidecar), checksums.sha256, conversion.json, the release manifest / gate / record hosts, the
prompt tables, the build script, converter, validator and publisher, the validator report.

  /tmp/groot-conv-venv/bin/python check_groot_libero_l5v5.py [--out-dir logs/g16dyn-20261026/groot-libero-l5v5]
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
NAME = 'groot-libero-ladder-20261026-l5v5'
DATASET = ROOT / 'datasets' / NAME
RELEASE = ROOT / 'datasets/ladder-20260926-v5'
RELEASE_V4 = ROOT / 'datasets/ladder-20260926-v4'
AX5 = ROOT / 'datasets/groot-libero-ladder-20261018-ax5'
LEVELS = ('L3', 'L5')
SUBSETS = ('d010', 'd025', 'd050', 'd100', 'val')
LANG_KEY = 'annotation.human.action.task_description'
EXPECT_MANIFEST = '49038cb274ae90e4861c56d7235a431c66ea60634a476b637f3f24b7bfa35f2c'
LOG = ROOT / 'logs/g16dyn-20261026/groot-libero-l5v5'
CODE = {'build': ROOT / 'scripts/core1/appx/make_groot_libero_l5v5.sh',
        'converter': ROOT / 'scripts/groot/convert_libero_ladder.py',
        'validator': ROOT / 'scripts/groot/validate_libero_ladder.py',
        'publisher': ROOT / 'scripts/groot/publish_libero_ladder.sh'}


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


def episode_columns(dataset, info, i, columns):
    import pyarrow.parquet as pq
    path = dataset / info['data_path'].format(episode_chunk=i // info['chunks_size'], episode_index=i)
    t = pq.read_table(path, columns=list(columns))
    return {c: t.column(c).to_numpy() for c in columns}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out-dir', type=Path, default=LOG)
    a = ap.parse_args()
    fails = []
    man_sha = sha(RELEASE / 'manifest.json')
    if man_sha != EXPECT_MANIFEST:
        fails.append('release manifest sha256 %s != %s' % (man_sha, EXPECT_MANIFEST))
    prompts = {}
    for L in LEVELS:
        strings = json.loads((RELEASE / ('prompts-%s.json' % L)).read_text(encoding='utf-8'))
        prompts[L] = ([s.encode('utf-8') for s in strings], np.load(RELEASE / ('prompts-%s.npy' % L)))
    info = json.loads((DATASET / 'meta/info.json').read_text())
    splits = json.loads((DATASET / 'meta/splits.json').read_text())
    root_tasks = [t['task'].encode('utf-8') for t in jsonl(DATASET / 'meta/tasks.jsonl')]
    if [t['task_index'] for t in jsonl(DATASET / 'meta/tasks.jsonl')] != list(range(len(root_tasks))):
        fails.append('root tasks.jsonl indices are not 0..N-1')
    smap = splits['episodes']
    cols = ['annotation.human.cond_%s' % L for L in LEVELS] + ['task_index', LANG_KEY]
    data = {}  # episode -> columns (read once; views reuse them)
    for e in smap:
        data[e['episode_index']] = episode_columns(DATASET, info, e['episode_index'], cols)
        if len(data[e['episode_index']][cols[0]]) != e['length']:
            fails.append('episode %d: parquet rows != length' % e['episode_index'])
    rows = {e['episode_index']: np.arange(*e['release_rows']) for e in smap}

    # root columns, all frames
    root = {}
    for L in LEVELS:
        strings, idx = prompts[L]
        mism, got, want = 0, [], []
        for e in smap:
            col = data[e['episode_index']]['annotation.human.cond_%s' % L]
            for x, r in zip(col, rows[e['episode_index']]):
                g, w = root_tasks[int(x)], strings[int(idx[r])]
                mism += g != w
                got.append(g)
                want.append(w)
        root[L] = {'frames': len(got), 'mismatched_frames': int(mism), 'digest_dataset': stream_digest(got),
                   'digest_release': stream_digest(want), 'unique_texts': len(set(got))}
        root[L]['byte_equal'] = mism == 0 and root[L]['digest_dataset'] == root[L]['digest_release']
        if not root[L]['byte_equal']:
            fails.append('root %s: %d frames differ' % (L, mism))
    l3s, l3idx = prompts['L3']
    default_bad = sum(int((root_tasks[int(a_)] != l3s[int(l3idx[r])]) or (root_tasks[int(b_)] != l3s[int(l3idx[r])]))
                      for e in smap for a_, b_, r in zip(data[e['episode_index']]['task_index'],
                                                         data[e['episode_index']][LANG_KEY], rows[e['episode_index']]))
    if default_bad:
        fails.append('task_index / %s differ from L3 on %d frames' % (LANG_KEY, default_bad))

    # views: the loader's own resolution (view tasks.jsonl, modality original_key, view episodes)
    views = {}
    for L in LEVELS:
        strings, idx = prompts[L]
        for sub in SUBSETS:
            name = '%s-%s' % (L, sub)
            vd = DATASET / 'views' / name
            vmod = json.loads((vd / 'meta/modality.json').read_text())
            col = vmod['annotation']['human.action.task_description'].get('original_key', LANG_KEY)
            vtasks = [t['task'].encode('utf-8') for t in jsonl(vd / 'meta/tasks.jsonl')]
            veps = [e['episode_index'] for e in jsonl(vd / 'meta/episodes.jsonl')]
            vj = json.loads((vd / 'meta/view.json').read_text())
            rng = splits['ranges_half_open']['validation' if sub == 'val' else sub]
            links = all((vd / k).resolve() == (DATASET / k).resolve() for k in ('data', 'videos'))
            mism, got, want = 0, [], []
            for i in veps:
                for x, r in zip(data[i][col], rows[i]):
                    g, w = vtasks[int(x)], strings[int(idx[r])]
                    mism += g != w
                    got.append(g)
                    want.append(w)
            rec = {'language_column': col, 'episodes': len(veps), 'frames': len(got), 'mismatched_frames': int(mism),
                   'digest_dataset': stream_digest(got), 'digest_release': stream_digest(want),
                   'unique_texts': len(set(got)), 'view_json': {k: vj.get(k) for k in ('condition', 'language_column',
                                                                                         'episodes', 'frames')},
                   'tasks_jsonl_equal_root': sha(vd / 'meta/tasks.jsonl') == sha(DATASET / 'meta/tasks.jsonl'),
                   'episode_range_ok': veps == list(range(*rng)), 'symlinks_ok': links}
            rec['byte_equal'] = (mism == 0 and rec['digest_dataset'] == rec['digest_release']
                                 and col == 'annotation.human.cond_%s' % L and rec['tasks_jsonl_equal_root']
                                 and rec['episode_range_ok'] and links and vj.get('language_column') == col)
            views[name] = rec
            if not rec['byte_equal']:
                fails.append('view %s: %s' % (name, {k: rec[k] for k in ('mismatched_frames', 'language_column',
                                                                          'tasks_jsonl_equal_root', 'episode_range_ok')}))

    # the L3 text of the 10-18 v5 build (ax5), frame by frame
    ax_info = json.loads((AX5 / 'meta/info.json').read_text())
    ax_tasks = [t['task'].encode('utf-8') for t in jsonl(AX5 / 'meta/tasks.jsonl')]
    ax_eps = json.loads((AX5 / 'meta/splits.json').read_text())['episodes']
    ax_bad = int(len(ax_eps) != len(smap))
    for e, f in zip(smap, ax_eps):
        if e['release_rows'] != f['release_rows']:
            ax_bad += 1
            continue
        x = episode_columns(AX5, ax_info, f['episode_index'], ['annotation.human.cond_L3'])['annotation.human.cond_L3']
        y = data[e['episode_index']]['annotation.human.cond_L3']
        ax_bad += sum(ax_tasks[int(p)] != root_tasks[int(q)] for p, q in zip(x, y))
    if ax_bad:
        fails.append('L3 differs from %s on %d frames / episodes' % (AX5.name, ax_bad))

    # informative: v5 L5 rows that differ from v4 (the observed-annotation re-rendering)
    s4, i4 = json.loads((RELEASE_V4 / 'prompts-L5.json').read_text(encoding='utf-8')), np.load(RELEASE_V4 / 'prompts-L5.npy')
    s5, i5 = prompts['L5']
    v4_changed = int(sum(s4[int(p)].encode('utf-8') != s5[int(q)] for p, q in zip(i4, i5)))

    tar = ROOT / 'datasets' / (NAME + '.tar')
    tar_sha = tar.with_name(tar.name + '.sha256').read_text().split()[0]
    conv = json.loads((DATASET / 'meta/conversion.json').read_text())
    tables = {'prompts-%s.%s' % (L, x): sha(RELEASE / ('prompts-%s.%s' % (L, x))) for L in LEVELS for x in ('json', 'npy')}
    if any(conv['source']['sha256'].get(k) != v for k, v in tables.items()):
        fails.append('conversion.json prompt-table sha256 differ from the release files')
    sys.path.insert(0, str(ROOT / 'scripts/core1/b2'))
    import b2_common as bc
    gate_ok, gate_key, gate_value = bc.release_gate(RELEASE)
    if not gate_ok:
        fails.append('release gate not passed')
    hosts = json.loads((RELEASE / 'release-hosts.json').read_text())
    if hosts.get('records_from_excluded_or_unknown_hosts') != 0 or hosts.get('manifest_sha256') != man_sha:
        fails.append('release-hosts.json does not clear the release')
    val = json.loads((LOG / 'validate.json').read_text()) if (LOG / 'validate.json').is_file() else {}
    if not val.get('passed'):
        fails.append('validator report missing or not passed')
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    report = {'passed': not fails, 'failures': fails, 'checked_at': now, 'host': socket.gethostname(),
              'checker': str(Path(__file__).resolve()), 'checker_sha256': sha(Path(__file__).resolve()),
              'dataset': str(DATASET), 'dataset_tar': str(tar), 'dataset_tar_sha256': tar_sha,
              'release': str(RELEASE), 'release_manifest_sha256': man_sha, 'levels': list(LEVELS),
              'prompt_tables_sha256': tables, 'root': root, 'default_language_and_task_index_equal_L3': default_bad == 0,
              'views': views, 'l3_equal_to': {AX5.name: ax_bad == 0},
              'informative': {'v5_vs_v4_L5_rows_changed': v4_changed, 'tasks_jsonl_entries': len(root_tasks)}}
    prov = {'dataset': NAME, 'path': str(DATASET), 'built': conv.get('created_utc'), 'built_on': conv.get('host'),
            'tar': {'path': str(tar), 'bytes': tar.stat().st_size, 'sha256': tar_sha},
            'checksums_sha256': sha(DATASET / 'checksums.sha256'), 'conversion_json_sha256': sha(DATASET / 'meta/conversion.json'),
            'converter_sha256_in_conversion_json': conv.get('converter_sha256'),
            'code_sha256': {k: sha(p) for k, p in CODE.items()},
            'source_release': {'dir': str(RELEASE), 'release': conv['source']['release'], 'manifest_sha256': man_sha,
                               'text_version': conv['source'].get('text_version'), 'gate': {gate_key: gate_value},
                               'record_hosts': hosts.get('record_hosts'),
                               'records_from_excluded_or_unknown_hosts': hosts.get('records_from_excluded_or_unknown_hosts'),
                               'source_sha256': conv['source']['sha256']},
            'videos': 'hard links of the groot-libero-ladder-20261014 build (identical encoding; decode-back receipts '
                      'reused, every file re-decoded by the validator)',
            'views': {v: {k: r[k] for k in ('language_column', 'episodes', 'frames')} for v, r in views.items()},
            'validator': {'report': str(LOG / 'validate.json'), 'sha256': sha(LOG / 'validate.json') if val else None,
                          'passed': val.get('passed'), 'parquet': val.get('parquet'),
                          'videos': {k: (val.get('videos') or {}).get(k) for k in ('files', 'frames_decoded', 'n_bad')},
                          'pixels_psnr_db': {c: (val.get('pixels') or {}).get(c, {}).get('psnr_db') for c in ('image', 'wrist_image')},
                          'checksums': val.get('checksums', {}).get('n_mismatched')},
            'text_bytes': {'report': str(a.out_dir / 'text-bytes.json'), 'passed': not fails},
            'logs': {n: str(LOG / n) for n in ('run.log', 'convert.log', 'validate.log', 'publish.log')},
            'recorded_at': now}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for n, obj in (('text-bytes.json', report), ('provenance.json', prov)):
        tmp = a.out_dir / (n + '.tmp')
        tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + '\n')
        tmp.replace(a.out_dir / n)
    print(json.dumps({'passed': not fails, 'failures': fails[:5], 'root': {L: (r['frames'], r['mismatched_frames'], r['unique_texts'])
                                                                      for L, r in root.items()},
                      'views': {v: (r['frames'], r['mismatched_frames'], r['byte_equal']) for v, r in views.items()},
                      'l3_equal_ax5': ax_bad == 0, 'v5_vs_v4_L5_rows_changed': v4_changed, 'tar_sha256': tar_sha}))
    sys.exit(0 if not fails else 1)


if __name__ == '__main__':
    main()
