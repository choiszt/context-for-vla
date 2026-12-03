"""Wave w8 training-side registration (Context-for-VLA, 2026-10-17; project notes).

Extends scripts/w1/w1_data.py without editing it (shared training code): registers the w8 condition names / slugs with
w1_data.canonical_condition (additive w1_data.SLUGS entries, made in every process that imports this module), so that
w1_data.EnvRelease.prompts / w1_checks.check_release read the w8 text-extension releases
(datasets/w8-robomme-*-20261017). The texts are plain tables: no loader change, a w8 run is a W1 run whose condition is a
w8 name (its sample stream, fingerprint and batches are W1's).
"""
from __future__ import annotations

import w1_data as wd
import w8_text

for _c, _slug in w8_text.SLUGS.items():
    if wd.SLUGS.get(_c, _slug) != _slug:
        raise ValueError('w8 condition %s collides with w1_data.SLUGS[%r] = %r' % (_c, _c, wd.SLUGS[_c]))
    if _slug in wd.SLUGS.values() and wd.SLUGS.get(_c) != _slug:
        raise ValueError('w8 slug %s is already used by another condition' % _slug)
wd.SLUGS.update(w8_text.SLUGS)
W8_CONDITIONS = tuple(w8_text.W8_CONDITIONS)
