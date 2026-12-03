#!/usr/bin/env python3
"""LIBERO-Mem length release (Context-for-VLA, 2026-11-11; lmem_text_len.py): the base release plus the levels I+PM-L4 /
I+PM-Lpad and their slug aliases IPML4 / IPMLpad, over the same rows. CPU only; the output directory is immutable.

Every file of the base release is copied byte for byte except manifest.json (re-written: levels, names, aliases, token
audit, the release's cap MAX_TOKENS 1032 for its two new levels, text code). The new tables, per row (episode e, frame t):
  I+PM-L4    lmem_text_len.l4_prompt(the I+PM row, e, t); decode_l4 must give the I+PM row back (every row).
  I+PM-Lpad  lmem_text_len.lpad_prompt(the I+PM row, Padder facts of frame t, task, e, t); must start with the I+PM row.
The I+PM rows come from the base release (its decision facts byte for byte); the frame records for the Padder from the
corpus HDF5 (context_json), checked against the episode's frame count.
Gate: --audit <lmem_audit_len.py result JSON> whose checks all pass -> release_gate pass; else pending (nothing trains).
Usage (dev host): /tmp/context-vla-runtime-20260918/policy/bin/python -I scripts/liberomem/lmem_release_len.py \
  --base datasets/libero-mem-release-20261101-v1 --tokenizer cache/big_vision/paligemma_tokenizer.model \
  --output datasets/libero-mem-release-20261111-len-v1 [--audit A.json]
"""
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lmem_text_len as X  # noqa: E402

NEW = {'I+PM-L4': 'IPML4', 'I+PM-Lpad': 'IPMLpad'}
# pi0.5 max_token_len of each new level (2026-11-11): L4 the smallest round cap over its longest prompt (278 in the
# audit's sample) with room for online pixel strings; Lpad the RoboMME w7l long-text cap
CAPS = {'I+PM-L4': 448, 'I+PM-Lpad': X.MAX_TOKENS}   # L4: table b's upper bound 408 (longest rewrite per item) + margin


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def gate(audit_path, wait_minutes=0):
    if audit_path is None:
        return {'observability_audit': 'pending'}
    deadline = time.monotonic() + 60 * wait_minutes   # the audit may still be running beside this build
    while not Path(audit_path).is_file() and time.monotonic() < deadline:
        time.sleep(30)
    res = json.loads(Path(audit_path).read_text())
    bad = [k for k, v in res.get('checks', {}).items() if v.get('status') not in ('pass', 'info')]
    if bad or not res.get('checks'):
        raise SystemExit('audit has failing checks: %s' % bad)
    return {'observability_audit': 'pass', 'audit': str(audit_path), 'audit_sha256': sha_file(audit_path),
            'text_len_sha256': res.get('text_len_sha256')}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--tokenizer', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--audit', type=Path)
    p.add_argument('--wait-audit-minutes', type=int, default=0, help='wait for --audit to appear (built beside it)')
    p.add_argument('--limit', type=int, help='first N episodes only (dry runs; refuses --output then)')
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit('immutable release exists: %s' % a.output)
    import h5py
    import numpy as np
    import sentencepiece
    tok = sentencepiece.SentencePieceProcessor(model_file=str(a.tokenizer))

    def count(text):    # OpenPI PaligemmaTokenizer path (pi05, discrete_state_input False): BOS + cleaned + '\n'
        cleaned = text.strip().replace('_', ' ').replace('\n', ' ')
        return len(tok.encode(cleaned, add_bos=True)) + len(tok.encode('\n'))

    started = time.monotonic()
    base_man = json.loads((a.base / 'manifest.json').read_text())
    if (base_man.get('release_gate') or {}).get('observability_audit') != 'pass':
        raise SystemExit('base release gate not passed')
    episodes = json.loads((a.base / 'episodes.json').read_text())
    strings = json.loads((a.base / 'prompts-I+PM.json').read_text())
    idx = np.load(a.base / 'prompts-I+PM.npy')
    corpus = Path(base_man['corpus'])
    table = X.load_table(HERE / X.TABLE_FILE)
    texts = {L: [None] * len(idx) for L in NEW}
    stats = {'decoded_equal': 0, 'lpad_prefix_equal': 0, 'rows': 0}
    for n, e in enumerate(episodes[:a.limit] if a.limit else episodes):
        with h5py.File(corpus / e['h5'], 'r') as f:
            recs = [json.loads(x) for x in f['context_json'][()]]
            scene = json.loads(f.attrs['scene_json'])
        if len(recs) != e['end'] - e['start']:
            raise SystemExit('frame count mismatch: episode %d' % e['episode_index'])
        pad = X.Padder(e['task_no'], scene)
        for t, rec in enumerate(recs):
            row = e['start'] + t
            ipm = strings[int(idx[row])]
            l4 = X.l4_prompt(ipm, e['episode_index'], t, table)
            if X.decode_l4(l4, table) != ipm:
                raise SystemExit('L4 does not decode to the I+PM row %d' % row)
            pad.update(rec)
            lp = X.lpad_prompt(ipm, pad.facts(), e['task_no'], e['episode_index'], t, count)
            if not lp.startswith(ipm + '\n'):
                raise SystemExit('Lpad does not start with the I+PM row %d' % row)
            texts['I+PM-L4'][row], texts['I+PM-Lpad'][row] = l4, lp
            stats['rows'] += 1
            stats['decoded_equal'] += 1
            stats['lpad_prefix_equal'] += 1
        if n % 100 == 0:
            print(json.dumps({'phase': 'rows', 'episodes': n, 'rows': stats['rows'],
                              'elapsed_s': round(time.monotonic() - started, 1)}), flush=True)
    if a.limit:
        sample = {L: texts[L][episodes[0]['start']:episodes[0]['start'] + 3] for L in NEW}
        print(json.dumps({'dry': True, 'stats': stats, 'sample': sample}, indent=1))
        return
    if any(v is None for L in NEW for v in texts[L]):
        raise SystemExit('rows without text')
    audit = {}
    ipm_tokens = {}
    tmp = a.output.with_name(a.output.name + '.tmp')
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(a.base, tmp)
    (tmp / 'manifest.json').unlink()
    for L, slug in NEW.items():
        uniq = list(dict.fromkeys(texts[L]))
        lookup = {s: i for i, s in enumerate(uniq)}
        ids = np.asarray([lookup[s] for s in texts[L]], dtype=np.int32)
        lengths = np.asarray([count(s) for s in uniq])
        per = lengths[ids]
        if per.max() > CAPS[L]:
            raise SystemExit('token overflow at %s: %d > %d' % (L, per.max(), CAPS[L]))
        for name in (L, slug):
            np.save(tmp / ('prompts-%s.npy' % name), ids)
            (tmp / ('prompts-%s.json' % name)).write_text(json.dumps(uniq) + '\n')
        audit[L] = audit[slug] = {'unique_strings': len(uniq), 'min_tokens': int(per.min()), 'max_tokens': int(per.max()),
                                  'mean_tokens': round(float(per.mean()), 2), 'p99_tokens': int(np.percentile(per, 99)),
                                  'name': X.NAMES[L]}
    ipm_len = np.asarray([count(s) for s in strings])[idx]
    l4_uniq = json.loads((tmp / 'prompts-I+PM-L4.json').read_text())
    l4_len = np.asarray([count(s) for s in l4_uniq])[np.load(tmp / 'prompts-I+PM-L4.npy')]
    instr_len = {e['episode_index']: count(e['instruction']) for e in episodes}
    ins = np.zeros(len(idx), dtype=np.int64)
    for e in episodes:
        ins[e['start']:e['end']] = instr_len[e['episode_index']]
    manifest = dict(base_man)
    manifest.update({
        'release': a.output.name, 'status': 'packed_requires_review', 'base_release': str(a.base.resolve()),
        'base_manifest_sha256': sha_file(a.base / 'manifest.json'),
        'text_version': X.VERSION, 'levels': list(base_man['levels']) + list(NEW) + list(NEW.values()),
        'level_names': dict(base_man.get('level_names') or {}, **{L: X.NAMES[L] for L in NEW},
                            **{s: X.NAMES[L] for L, s in NEW.items()}),
        'level_aliases': dict(base_man.get('level_aliases') or {}, **{s: L for L, s in NEW.items()}),
        'token_audit': dict(base_man['token_audit'], **audit),
        'max_token_len': X.MAX_TOKENS, 'max_token_len_by_level': dict(
            {L: base_man['max_token_len'] for L in base_man['levels']}, **{L: CAPS[L] for L in NEW},
            **{s: CAPS[L] for L, s in NEW.items()}),
        'length_checks': {'rows': stats['rows'], 'l4_decodes_to_ipm': stats['decoded_equal'] / max(1, stats['rows']),
                          'lpad_starts_with_ipm': stats['lpad_prefix_equal'] / max(1, stats['rows']),
                          'l4_minus_ipm_tokens_mean': round(float((l4_len - ipm_len).mean()), 2),
                          'context_ratio_l4_over_ipm_mean': round(float(((l4_len - ins) / np.maximum(1, ipm_len - ins)).mean()), 2),
                          'ipm_tokens_mean': round(float(ipm_len.mean()), 2),
                          'l4_tokens_mean': round(float(l4_len.mean()), 2)},
        'l4_table': {'file': X.TABLE_FILE, 'sha256': sha_file(HERE / X.TABLE_FILE), 'writer': table['writer']},
        'code_len': {n: sha_file(HERE / n) for n in ('lmem_text_len.py', 'lmem_release_len.py', 'lmem_text.py')},
        'tokenizer_sha256': sha_file(a.tokenizer), 'release_gate': gate(a.audit, a.wait_audit_minutes),
        'elapsed_s': round(time.monotonic() - started, 1)})
    (tmp / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    tmp.rename(a.output)
    print(json.dumps({k: manifest[k] for k in ('release', 'length_checks', 'release_gate')} | {'audit': audit}, indent=1))


if __name__ == '__main__':
    main()
