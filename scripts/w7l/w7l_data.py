"""W7L training-data additions (Context-for-VLA, 2026-10-16, experiment E1): registers the six E1 condition names.

Extends scripts/w1/w1_data.py without editing it (shared training code): importing this module adds the E1 conditions
(scripts/w7l/w7l_text.CONDITIONS: I+PM-x2 / I+PM-x4 / N-none1k / I+PM-none1k / N-fact1k / I+PM-fact1k) to
w1_data.SLUGS, so w1_data.canonical_condition and EnvRelease.prompt_paths resolve them in every process that imports it
(the job, its spawn loader workers -- they import this module when they unpickle the dataset class from it -- the
checks and the preparation). Their prompt tables live in the text-extension release datasets/w7l-robomme-text-20261016;
the samples are W1Dataset's (identity, arrays, images and the stream are W1's; only the prompt string differs).
"""
from __future__ import annotations

import w1_data as wd
import w7l_text

for _cond, _slug in w7l_text.SLUGS.items():  # additive, idempotent
    if wd.SLUGS.get(_cond, _slug) != _slug:
        raise RuntimeError('w1_data.SLUGS already maps %s to %s' % (_cond, wd.SLUGS[_cond]))
    wd.SLUGS[_cond] = _slug
W7L_CONDITIONS = w7l_text.W7L_CONDITIONS


class W7LDataset(wd.W1Dataset):
    """W1Dataset defined in this module, so a spawn loader worker that unpickles it imports w7l_data (and with it the
    slug registration) before it resolves the run's condition. Behaviour is W1Dataset's, unchanged."""
