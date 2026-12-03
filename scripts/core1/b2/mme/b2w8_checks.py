"""In-job checks of a batch-2 pi0.5 RoboMME w8 run (Context-for-VLA, 2026-10-18; project notes).

Run by train_b2w8.py after train_w1's own prechecks (which already check the staged text-extension release for the run's
condition: manifest sha256 = run.json text_release_manifest_sha256, every prompt <= max_token_len, alignment sample,
norm, stream fingerprint, condition invariance against 'I'). Added here, for the w8 table of the run's condition:
  * the release extends the W1 RoboMME release the bundle staged (extends.manifest_sha256), declares the condition, and
    its observability gate (manifest release_gate) says passed;
  * the job's max_token_len is the release's run_max_token_len for the condition (the W1 rule the generator applied);
  * every distinct (I row, w8 row) pair: the w8 text parses with w8_text.split_lines (the condition's keyed lines, in
    order, none empty; I-fact1k: one line) and its instruction is the W1 'I' text of the same row;
  * the longest w8 text in PaliGemma tokens (w1_data.token_count) fits max_token_len.
"""
from __future__ import annotations

import json
import re

import numpy as np

import w1_checks as wc
import w1_data as wd
import w8_text


def gate_passed(manifest):
    for key in ('release_gate', 'w8_release_gate', 'observability_gate'):
        if key in manifest:
            v = manifest[key]
            text = (v if isinstance(v, str) else json.dumps(v)).lower()
            bad = any(w in text for w in ('pending', 'fail', 'not for training', 'blocked', 'refused', 'withdrawn'))
            good = bool(re.search(r'\bpass(ed)?\b', text)) or (isinstance(v, dict) and v.get('passed') is True)
            return good and not bad, key, v
    return False, None, None


def check_w8_release(release, condition, sp, max_tokens, base_manifest_sha256=None):
    wc.require(condition in w8_text.W8_CONDITIONS, 'not a w8 condition: %s' % condition)
    m = release.manifest
    ext = m.get('extends') or {}
    wc.require(isinstance(ext, dict) and ext.get('manifest_sha256'), 'w8 release has no extends.manifest_sha256')
    if base_manifest_sha256:
        wc.require(ext['manifest_sha256'] == base_manifest_sha256, 'w8 release extends %s, expected %s'
                   % (ext['manifest_sha256'][:16], base_manifest_sha256[:16]))
    wc.require(condition in (m.get('conditions') or []), 'manifest does not declare %s' % condition)
    ok, key, value = gate_passed(m)
    wc.require(ok, 'w8 release observability gate not passed (%s = %r)' % (key, str(value)[:160]))
    want = (m.get('run_max_token_len') or {}).get(condition)
    wc.require(want is not None and int(want) == int(max_tokens),
               'max_token_len %s != the release run_max_token_len %s for %s' % (max_tokens, want, condition))
    w_strings, w_index = release.prompts(condition)
    i_strings, i_index = release.prompts('I')
    wc.require(len(w_index) == len(i_index), 'w8 table rows %d != I rows %d' % (len(w_index), len(i_index)))
    pairs = np.unique(np.stack([np.asarray(i_index, np.int64), np.asarray(w_index, np.int64)], 1), axis=0)
    longest, keys = 0, {}
    for i_i, w_i in pairs:
        text = w_strings[int(w_i)]
        try:
            instr, fields = w8_text.split_lines(condition, text)
        except ValueError as error:
            wc.require(False, '%s row text does not parse: %s (%r)' % (condition, error, text[:120]))
            raise
        wc.require(instr == i_strings[int(i_i)], '%s instruction %r differs from the I row %r'
                   % (condition, instr[:80], i_strings[int(i_i)][:80]))
        for k in fields:
            keys[k] = keys.get(k, 0) + 1
    for s in set(int(x) for x in pairs[:, 1]):
        longest = max(longest, wd.token_count(sp, w_strings[s]))
    wc.require(longest <= int(max_tokens), '%s longest text %d tokens > max_token_len %s' % (condition, longest, max_tokens))
    return {'condition': condition, 'release': m.get('release'), 'gate_key': key, 'pairs': int(len(pairs)),
            'distinct_texts': int(len(set(int(x) for x in pairs[:, 1]))), 'longest_tokens': int(longest),
            'max_token_len': int(max_tokens), 'line_counts': keys, 'text_version': m.get('text_version'),
            'extends': ext.get('release')}
