"""In-job checks of the S1j pi0.5 RoboMME run (Context-for-VLA, 2026-10-26; the experiment record): the pattern of
scripts/core1/b2/mme/b2w8_checks.py.

Run by train_s1j.py after train_w1's own prechecks (which already check the staged text-extension release for the run's
condition: manifest sha256 = run.json text_release_manifest_sha256, every prompt <= max_token_len, alignment sample,
norm, stream fingerprint, condition invariance against 'I'). Added here, for the S1j table:
  * the release extends the W1 RoboMME release the bundle staged (extends.manifest_sha256) and declares I+PM-J; its
    observability gate is recorded (the staged manifest is the one pinned at preparation, written before the gate flip:
    the gate itself is enforced at queue / submission time by the dry run on the live manifest);
  * the job's max_token_len is the release's run_max_token_len for the condition;
  * every distinct (I+PM row, S1j row) pair: robomme_s1j.decode(S1j) == the W1 fields of the I+PM row, and the S1j
    text is robomme_s1j.render of them (canonical);
  * the longest S1j text in PaliGemma tokens (w1_data.token_count) fits max_token_len.
"""
from __future__ import annotations

import re

import numpy as np

import w1_checks as wc
import w1_data as wd
import robomme_s1j as S

PM_RE = re.compile(r'^(.*)\nprogress: (.*)\nmemory: (.*)$', re.S)


def check_s1j_release(release, condition, sp, max_tokens, base_manifest_sha256=None):
    wc.require(condition == S.CONDITION, 'not the S1j condition: %s' % condition)
    m = release.manifest
    ext = m.get('extends') or {}
    wc.require(isinstance(ext, dict) and ext.get('manifest_sha256'), 'S1j release has no extends.manifest_sha256')
    if base_manifest_sha256:
        wc.require(ext['manifest_sha256'] == base_manifest_sha256, 'S1j release extends %s, expected %s'
                   % (ext['manifest_sha256'][:16], base_manifest_sha256[:16]))
    wc.require(condition in (m.get('conditions') or []), 'manifest does not declare %s' % condition)
    wc.require((m.get('code') or {}).get('robomme_s1j.py') == S.module_sha256(),
               'staged robomme_s1j.py %s is not the renderer the release was built with %s'
               % (S.module_sha256()[:16], str((m.get('code') or {}).get('robomme_s1j.py'))[:16]))
    want = (m.get('run_max_token_len') or {}).get(condition)
    wc.require(want is not None and int(want) == int(max_tokens),
               'max_token_len %s != the release run_max_token_len %s for %s' % (max_tokens, want, condition))
    j_strings, j_index = release.prompts(condition)
    p_strings, p_index = release.prompts('I+PM')
    wc.require(len(j_index) == len(p_index), 'S1j rows %d != I+PM rows %d' % (len(j_index), len(p_index)))
    pairs = np.unique(np.stack([np.asarray(p_index, np.int64), np.asarray(j_index, np.int64)], 1), axis=0)
    for p_i, j_i in pairs:
        text = j_strings[int(j_i)]
        fields = PM_RE.match(p_strings[int(p_i)]).groups()
        try:
            got = S.decode(text)
        except S.DecodeError as error:
            wc.require(False, 'S1j row text does not decode: %s (%r)' % (error, text[:120]))
            raise
        wc.require(got == fields and S.render(*fields) == text,
                   'S1j row %r is not the S1j text of the I+PM row %r' % (text[:120], p_strings[int(p_i)][:120]))
    longest = max(wd.token_count(sp, j_strings[s]) for s in set(int(x) for x in pairs[:, 1]))
    wc.require(longest <= int(max_tokens), 'S1j longest text %d tokens > max_token_len %s' % (longest, max_tokens))
    return {'condition': condition, 'release': m.get('release'), 'gate_staged': str(m.get('release_gate'))[:80],
            'pairs': int(len(pairs)), 'distinct_texts': int(len(set(int(x) for x in pairs[:, 1]))),
            'longest_tokens': int(longest), 'max_token_len': int(max_tokens), 's1j_text_version': m.get('s1j_text_version'),
            'robomme_s1j_sha256': S.module_sha256(), 'release_robomme_s1j_sha256': (m.get('code') or {}).get('robomme_s1j.py'),
            'extends': ext.get('release')}
