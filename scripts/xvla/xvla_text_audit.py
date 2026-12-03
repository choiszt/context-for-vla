#!/usr/bin/env python3
"""X-VLA text-length audit (Context-for-VLA 2026-10-06; project notes).

Counts every published prompt string of the pi0.5 releases with X-VLA's own tokenizer (the BartTokenizerFast shipped with
2toINF/X-VLA-Pt: tokenizer.json + vocab.json, as XVLAProcessor.encode_language uses it, special tokens <s> ... </s>
included) and checks that each string survives a verbatim encode/decode round trip and never hits one of Florence-2's
added special tokens (<loc_*>, <od>, ...). Also counts the same strings with pi0.5's PaliGemma tokenizer (the protocol
text budget of the runners), so the X-VLA cap can be set above the longest prompt a runner may legally send.
Upstream: XVLAProcessor pads/truncates to language_max_length = 50 (class attribute; X-VLA-Pt's pretraining layout,
confirmed by the trained rows of transformer.pos_emb); LeRobot uses tokenizer_max_length = 64.
Usage: <python with transformers + sentencepiece> xvla_text_audit.py --out <json>
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
import pathlib
import time

import numpy as np

ROOT = pathlib.Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
WEIGHTS = ROOT / 'weights/X-VLA-Pt'
PALI = ROOT / 'cache/big_vision/paligemma_tokenizer.model'
SOURCES = {
    'libero': (ROOT / 'datasets/ladder-20260926-v3', ['L0', 'L1', 'L2', 'L3', 'L4', 'L5', 'L5N', 'PI', 'PL', 'PR', 'PS']),
    'robomme': (ROOT / 'datasets/w1-robomme-20260929', ['I', 'I+P', 'I+M', 'I+PM', 'N']),
    'robocasa': (ROOT / 'datasets/w1-robocasa-20260929', ['I', 'I+P', 'I+M', 'I+PM', 'N']),
    'robomme-w2': (ROOT / 'datasets/w2-robomme-text-20260929', ['D0', 'D25', 'D50', 'D100', 'C', 'C+PM', 'I+PM-KV']),
    'robocasa-w2': (ROOT / 'datasets/w2-robocasa-text-20260929-v2', ['D0', 'D25', 'D50', 'D100', 'C', 'C+PM', 'I+PM-KV']),
}
MATRIX = {'libero': ['L0', 'L3', 'L5', 'L5N'], 'robomme': ['I', 'I+P', 'I+M', 'I+PM', 'N'],
          'robocasa': ['I', 'I+PM', 'N']}


def pali_counter():
    import sentencepiece
    sp = sentencepiece.SentencePieceProcessor(model_file=str(PALI))

    def count(text):  # = w1_data.token_count / hyvla_policy.PaligemmaCounter (pi0.5 prompt budget unit)
        cleaned = text.strip().replace('_', ' ').replace('\n', ' ')
        return len(sp.encode(cleaned, add_bos=True)) + len(sp.encode('\n'))
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=pathlib.Path, required=True)
    ap.add_argument('--weights', type=pathlib.Path, default=WEIGHTS)
    a = ap.parse_args()
    from transformers import BartTokenizerFast
    tok = BartTokenizerFast.from_pretrained(str(a.weights))
    added = {i for i in tok.added_tokens_decoder}
    specials = {tok.bos_token_id, tok.eos_token_id, tok.pad_token_id}
    pali = pali_counter()
    report = {'at_unix': time.time(), 'tokenizer': {'class': type(tok).__name__, 'vocab': len(tok),
                                                     'bos': tok.bos_token_id, 'eos': tok.eos_token_id,
                                                     'pad': tok.pad_token_id, 'n_added_tokens': len(added),
                                                     'model_max_length': tok.model_max_length},
              'unit': 'X-VLA tokens incl. <s> and </s> (XVLAProcessor.encode_language, add_special_tokens default)',
              'tables': {}}
    worst = []
    for env, (rel, conds) in SOURCES.items():
        for c in conds:
            p = rel / ('prompts-%s.json' % c)
            if not p.is_file():
                report['tables']['%s/%s' % (env, c)] = {'missing': str(p)}
                continue
            strings = json.loads(p.read_text())
            if isinstance(strings, dict):
                strings = strings.get('strings') or list(strings.values())
            rows = np.load(rel / ('prompts-%s.npy' % c), mmap_mode='r')
            used = np.unique(np.asarray(rows))
            lens, palis, bad, hit_added = [], [], [], 0
            for i in used:
                s = strings[int(i)]
                ids = tok(s)['input_ids']
                body = ids[1:-1]
                if ids[0] != tok.bos_token_id or ids[-1] != tok.eos_token_id:
                    bad.append(('no <s>...</s>', s[:80]))
                if any(t in added or t in specials for t in body):
                    hit_added += 1
                if tok.decode(body) != s:
                    bad.append(('round trip', s[:80]))
                lens.append(len(ids))
                palis.append(pali(s))
            lens, palis = np.asarray(lens), np.asarray(palis)
            k = int(np.argmax(lens))
            rec = {'strings_used': int(len(used)), 'rows': int(len(rows)), 'max': int(lens.max()),
                   'p50': float(np.percentile(lens, 50)), 'p99': float(np.percentile(lens, 99)),
                   'pali_max': int(palis.max()), 'ratio_max': float((lens / palis).max()),
                   'ratio_mean': float((lens / palis).mean()), 'round_trip_failures': len(bad),
                   'strings_hitting_special_tokens': hit_added, 'examples_bad': bad[:3],
                   'longest': strings[int(used[k])]}
            report['tables']['%s/%s' % (env, c)] = rec
            worst.append((env, c, rec['max'], rec['pali_max'], rec['ratio_max']))
            print(json.dumps({'table': '%s/%s' % (env, c), **{x: rec[x] for x in ('strings_used', 'max', 'p99', 'pali_max',
                                                                                   'ratio_max', 'round_trip_failures',
                                                                                   'strings_hitting_special_tokens')}}),
                  flush=True)
    report['matrix_max'] = {env: max(report['tables']['%s/%s' % (env, c)]['max'] for c in conds)
                            for env, conds in MATRIX.items()}
    report['all_tables_max'] = {env: max(r['max'] for k, r in report['tables'].items()
                                         if k.split('/')[0].split('-')[0] == env and 'max' in r)
                                for env in ('libero', 'robomme', 'robocasa')}
    report['ratio_max'] = {env: max(r['ratio_max'] for k, r in report['tables'].items()
                                    if k.split('/')[0].split('-')[0] == env and 'ratio_max' in r)
                           for env in ('libero', 'robomme', 'robocasa')}
    a.out.write_text(json.dumps(report, indent=1, default=str) + '\n')
    print(json.dumps({k: report[k] for k in ('tokenizer', 'matrix_max', 'all_tables_max', 'ratio_max')}, indent=1))


if __name__ == '__main__':
    main()
