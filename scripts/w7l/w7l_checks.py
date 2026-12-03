"""W7L fail-fast checks (Context-for-VLA, 2026-10-16, experiment E1), run in every E1 training job before model init
(train_w7l.py, from the job's staged code), by the release builder (build_w7l_release.py check) and the staging check.

check_w7l_release(release, condition, sp, max_tokens): the staged text-extension release is the one E1 was prepared from
and its table of `condition` is, row for row, w7l_text.transform of the same row's base string (I+PM or N table of the
same release = byte-identical copies of the W1 tables), recomputed here with the release's own lookup tables and pad
blocks (sha256 re-verified) and the pi0.5 PaliGemma tokenizer:
  * Dense: dense_prompt(base) == the table text for every distinct (base, new) row pair, and the per-frame source
    array equals the recomputed source; no unchecked last resort ('rule.s0!', 'rule-generic') in training text;
  * padded: text == base + lead + the task's block, the block identical for N and I+PM of a task;
  * every string fits max_tokens (whole-prompt PaliGemma count); base progress 'none' at every episode start (I+PM
    based); N-based texts constant within every episode.
Every failure raises w1_checks.CheckError.
"""
from __future__ import annotations

import json

import numpy as np

import w1_checks as wc
import w1_data as wd
import w7l_text as wt

UNCHECKED = ('rule.s0!', 'rule-generic')


def _sha(path):
    return wt.sha256_file(path)


def check_tables_dir(release):
    m = release.manifest
    d = release.dir / wt.TABLES_DIR
    wc.require((d / 'TABLES.json').is_file(), 'release %s has no %s/TABLES.json' % (release.dir, wt.TABLES_DIR))
    rec = json.loads((d / 'TABLES.json').read_text())
    bad = [n for n, f in rec['files'].items() if _sha(d / n) != f['sha256']]
    wc.require(not bad, 'lookup tables differ from TABLES.json: %s' % bad)
    pads = (m.get('w7l') or {}).get('pads') or {}
    wc.require(pads.get('sha256') == _sha(d / wt.PAD_FILE), 'pad-1k.json differs from the manifest record')
    return {'tables': len(rec['files']), 'pad_sha256': pads.get('sha256')}


def check_w7l_release(release, condition, sp, max_tokens, base_manifest_sha256=None, family='paligemma'):
    wc.require(condition in wt.CONDITIONS, 'not a W7L condition: %s' % condition)
    spec = wt.CONDITIONS[condition]
    m = release.manifest
    ext = m.get('extends') or {}
    wc.require(isinstance(ext, dict) and ext.get('manifest_sha256'), 'W7L release has no extends.manifest_sha256')
    if base_manifest_sha256:
        wc.require(ext['manifest_sha256'] == base_manifest_sha256, 'W7L release extends %s, expected %s'
                   % (ext['manifest_sha256'][:16], base_manifest_sha256[:16]))
    wc.require(condition in (m.get('conditions') or []), 'manifest does not declare %s' % condition)
    wc.require((m.get('w7l') or {}).get('version') == wt.VERSION, 'release w7l version %r != %r'
               % ((m.get('w7l') or {}).get('version'), wt.VERSION))
    out = {'condition': condition, 'tables_dir': check_tables_dir(release)}
    new_strings, new_index = release.prompts(condition)
    base_strings, base_index = release.prompts(spec['base'])
    new_index, base_index = np.asarray(new_index, np.int64), np.asarray(base_index, np.int64)
    wc.require(len(new_index) == len(base_index) == release.frames, '%s / %s tables do not cover the %d frames'
               % (condition, spec['base'], release.frames))
    pairs = np.unique(np.stack([base_index, new_index], 1), axis=0)
    base_of = {}
    for b, n in pairs:
        base_of.setdefault(int(n), set()).add(int(b))
    wc.require(len(base_of) == len(new_strings), '%s table has unused strings' % condition)
    count = wt.PaliFragments(sp)
    sources = {}
    if spec['kind'] == 'dense':
        tables = wt.DenseTables(release.dir / wt.TABLES_DIR, family)
        for b, n in pairs:
            text, source, _ = wt.dense_prompt(base_strings[int(b)], spec['length'], tables, count)
            wc.require(text == new_strings[int(n)], '%s row text differs from dense_prompt(I+PM): %r vs %r'
                       % (condition, new_strings[int(n)][:160], text[:160]))
            wc.require(source not in UNCHECKED, '%s training text uses the unchecked source %s' % (condition, source))
            sources[int(b)] = source
        codes = np.load(release.dir / ('sources-%s.npy' % condition), mmap_mode='r')
        legend = m.get('source_codes') or []
        want = np.asarray([legend.index(sources[int(b)]) for b in base_index], dtype=np.uint8)
        wc.require(np.array_equal(np.asarray(codes), want), '%s sources-%s.npy differs from the recomputed sources'
                   % (condition, condition))
        out['source_frames'] = {legend[k]: int(v) for k, v in enumerate(np.bincount(want, minlength=len(legend))) if v}
    else:
        pads = wt.load_pads(release.dir / wt.TABLES_DIR / wt.PAD_FILE)
        typ = spec['pad']
        task_rows = {}
        for e in release.episodes:
            task_rows.setdefault(e['task'], []).append((e['start'], e['end']))
        checked = 0
        for task, spans in task_rows.items():
            block = pads[typ][task]['text']
            rows = np.concatenate([np.arange(s, t) for s, t in spans])
            for b, n in np.unique(np.stack([base_index[rows], new_index[rows]], 1), axis=0):
                want = wt.padded_prompt(base_strings[int(b)], typ, block)
                wc.require(new_strings[int(n)] == want, '%s %s row text is not base + block' % (condition, task))
                checked += 1
        out['pairs_checked'] = checked
        out['pad_amounts'] = {t: pads[typ][t]['amount'] for t in sorted(pads[typ])}
    counts = [count.whole(s) for s in new_strings]
    wc.require(max(counts) <= int(max_tokens), '%s has a %d-token prompt > max_token_len %d'
               % (condition, max(counts), int(max_tokens)))
    starts = 0
    for e in release.episodes:
        if spec['base'] == 'I+PM':
            p = wd.split_prompt(base_strings[int(base_index[e['start']])])['progress']
            wc.require(p == 'none', '%s base progress at the first frame of %s is %r' % (condition, e['episode_id'], p))
        else:
            wc.require(len(np.unique(new_index[e['start']:e['end']])) == 1, '%s varies within episode %s'
                       % (condition, e['episode_id']))
        starts += 1
    out.update(rows=int(len(new_index)), unique_strings=len(new_strings), distinct_row_pairs=int(len(pairs)),
               max_tokens=int(max(counts)), min_tokens=int(min(counts)), episode_starts_checked=starts,
               extends_manifest_sha256=ext['manifest_sha256'])
    return out
