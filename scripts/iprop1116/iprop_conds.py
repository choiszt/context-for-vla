"""RoboMME C[0,9] (I+Prop) condition registry for the training preparations (Context-for-VLA, 2026-11-16; a copy of
scripts/pc2x2/pc_conds.py, the interface of scripts/core1/b2/mme/b2_conds.py, so the core-wave-1 / batch-2 libraries lay
the runs out unchanged; copied into each run's code/; standard library only).

The prompt table is the iprop text-extension release's (scripts/iprop1116/build_iprop_release.py: extends
datasets/w1-robomme-20260929 -- episodes.json, state.npy, actions.npy, files.json, prompts-I byte-identical -- and adds
prompts-I+Prop.json/.npy). register(w1_data) adds the slug to w1_data.SLUGS (additive, idempotent), so
w1_data.canonical_condition and EnvRelease.prompt_paths resolve it; the sample stream of W1Dataset never depends on the
condition.
"""
from __future__ import annotations

import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
ROOT = ('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT)
VERSION = 'iprop-conds-v1'
PREVIOUS_SHA256 = {}
BASE_RELEASE = ROOT + '/datasets/w1-robomme-20260929'
RELEASES = {'iprop': ROOT + '/datasets/iprop-robomme-text-20261116'}
# condition -> slug (= scripts/iprop1116/robomme_iprop.SLUG), release set, eval text family ('iprop': rendered online
# by robomme_iprop.Tracker from the w8 frame records), documentation name, plan finding (2 = ②), the pi0.5 run
CONDITIONS = {
    'I+Prop': {'slug': 'Iprop', 'release': 'iprop', 'family': 'iprop', 'finding': 2, 'paper': 'C[0,9]',
               'pi05': 'prop-robomme-Iprop-d100-s0'},
}
TRAIN_CONDITIONS = ('I+Prop',)
EXTRA_SLUGS = {c: v['slug'] for c, v in CONDITIONS.items()}
FINDING_RANK = {1: 1, 2: 2, 5: 3, 4: 4, 3: 5, 7: 6, 6: 7}
ORDER = ('I+Prop',)
SEQ = {'I+Prop': 9}
PREFIX = {('x-vla', 'iprop'): 'xvprop', ('openvla-oft', 'iprop'): 'oftprop'}
MODEL_TAG = {'x-vla': 'Xvla', 'openvla-oft': 'Oft', 'hy-vla': 'Hy', 'gr00t-n1.6': 'Gr00t', 'pi05': 'Pi05', 'neo-vla': 'Neo'}
# run names of the six families (seed 0, 100 % data); the C[0] reference of each family is its main-result C[0] run
RUNS = {'pi05': 'prop-robomme-Iprop-d100-s0', 'gr00t-n1.6': 'g16prop-robomme-Iprop-d100-s0',
        'hy-vla': 'hyprop-robomme-Iprop-d100-s0', 'x-vla': 'xvprop-robomme-Iprop-d100-s0',
        'openvla-oft': 'oftprop-robomme-Iprop-d100-s0', 'neo-vla': 'neo-robomme-Iprop-d100-s0'}
PAIRED = {}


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
