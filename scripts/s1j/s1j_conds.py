"""S1j condition registry for the X-VLA / OpenVLA-OFT / Hy RoboMME preparations (Context-for-VLA, 2026-10-26;
the experiment record). The interface of scripts/core1/b2/mme/b2_conds.py (itself that of scripts/core1/xvoft/core1_conds.py),
so the core-wave-1 / batch-2 libraries lay the runs out unchanged; copied into each run's code/ (standard library only).

The prompt table is the S1j text-extension release's (scripts/s1j/build_s1j_release.py: extends
datasets/w1-robomme-20260929 -- episodes.json, state.npy, actions.npy byte-identical, checked at preparation -- and adds
prompts-I+PM-J.json/.npy). register(w1_data) adds the slug to w1_data.SLUGS (additive, idempotent; the entry the S1j
eval overlay's w1_data.py carries), so w1_data.canonical_condition and EnvRelease.prompt_paths resolve it; the sample
stream of W1Dataset never depends on the condition.
"""
from __future__ import annotations

import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
ROOT = ('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT)
VERSION = 's1j-conds-v1'
PREVIOUS_SHA256 = {}      # earlier versions still copied in prepared runs' code/ (none)
BASE_RELEASE = ROOT + '/datasets/w1-robomme-20260929'
RELEASES = {'s1j': ROOT + '/datasets/s1j-robomme-text-20261026'}
# condition -> slug (= scripts/s1j/robomme_s1j.SLUG), release set, eval text family ('s1j': the S1j eval overlay renders
# it online from the W1 fields), documentation name, plan finding (6 = ⑥ format), the pi0.5 run of the same text
CONDITIONS = {
    'I+PM-J': {'slug': 'IPMJ', 'release': 's1j', 'family': 's1j', 'finding': 6, 'paper': 'C[0,5,6,7]_F[P2,S1j]',
               'pi05': 's1j-robomme-IPMJ-d100-s0'},
}
EXTRA_SLUGS = {c: v['slug'] for c, v in CONDITIONS.items()}
FINDING_RANK = {1: 1, 2: 2, 5: 3, 4: 4, 3: 5, 7: 6, 6: 7}
ORDER = ('I+PM-J',)
SEQ = {'I+PM-J': 3}       # finding ⑥, RoboMME structure: S1k was seq 1-2 of the appendix; JSON next
PREFIX = {('x-vla', 's1j'): 'xvs1j', ('openvla-oft', 's1j'): 'ofts1j'}
MODEL_TAG = {'x-vla': 'Xvla', 'openvla-oft': 'Oft', 'hy-vla': 'Hy', 'gr00t-n1.6': 'Gr00t', 'pi05': 'Pi05'}
# the paired runs of the structure group (the experiment record): S0 (default) and S1k, seed 0, same family recipe
PAIRED = {'pi05': ('w1-robomme-IPM-s0', 'w2t-robomme-IPMKV-d100-s0'),
          'gr00t-n1.6': ('g16-robomme-IPM-d100-s0', 'g16-robomme-IPMKV-d100-s0'),
          'hy-vla': ('hy-robomme-IPM-d100-s0', 'hy-robomme-IPMKV-d100-s0'),
          'x-vla': ('xv-robomme-IPM-d100-s0', 'xvax-robomme-IPMKV-d100-s0'),
          'openvla-oft': ('oft-robomme-IPM-d100-s0', 'oftax-robomme-IPMKV-d100-s0')}


def doc_name(cond, family):
    return '%s_MME_100_%s' % (CONDITIONS[cond]['paper'], MODEL_TAG[family])


def register(w1_data):
    for cond, slug in EXTRA_SLUGS.items():
        if w1_data.SLUGS.get(cond, slug) != slug:
            raise RuntimeError('w1_data.SLUGS maps %s to %s, expected %s' % (cond, w1_data.SLUGS[cond], slug))
        if slug in w1_data.SLUGS.values() and w1_data.SLUGS.get(cond) != slug:
            raise RuntimeError('slug %s is already used by another condition' % slug)
        w1_data.SLUGS[cond] = slug
    return w1_data
