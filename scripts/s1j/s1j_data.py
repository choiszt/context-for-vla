"""S1j pi0.5 RoboMME training data (Context-for-VLA, 2026-10-26; the experiment record): the pattern of
scripts/core1/b2/mme/b2w8_data.py.

Extends scripts/w1/w1_data.py without editing it (shared training code): importing this module registers the S1j
condition (I+PM-J -> IPMJ, s1j_conds.register: additive, idempotent) with w1_data.canonical_condition. S1jDataset is
W1Dataset itself, defined here so the spawn loader workers -- which import the dataset's module when they unpickle it --
import the registration too. An S1j run is a W1 run whose condition is I+PM-J: its sample stream, fingerprint, batches,
images and arrays are W1's; only the prompt table differs (prompts-I+PM-J of the S1j text-extension release staged in
place of the W1 release).
"""
from __future__ import annotations

import w1_data as wd
import s1j_conds

s1j_conds.register(wd)
VERSION = 's1j-data-v1'
S1J_CONDITIONS = tuple(s1j_conds.CONDITIONS)


class S1jDataset(wd.W1Dataset):
    """W1Dataset, unchanged; lives here so unpickling it in a spawn worker registers the S1j condition name."""
