"""RoboMME C[0,9] (I+Prop) pi0.5 training data (Context-for-VLA, 2026-11-16): the pattern of scripts/fmt1112/s1c_data.py
(a single text-extension table, no text mix).

Extends scripts/w1/w1_data.py without editing it (shared training code): importing this module registers I+Prop -> Iprop
(iprop_conds.register: additive, idempotent) with w1_data.canonical_condition. IpropDataset is W1Dataset itself, defined
here so the spawn loader workers -- which import the dataset's module when they unpickle it -- import the registration
too. An iprop run is a W1 run whose condition is I+Prop: its sample stream, fingerprint, batches, images and arrays are
W1's; only the prompt table differs (prompts-I+Prop of the iprop text-extension release, staged in place of the W1
release).
"""
from __future__ import annotations

import w1_data as wd
import iprop_conds

iprop_conds.register(wd)
VERSION = 'iprop-pi05-data-v1'
IPROP_CONDITIONS = tuple(iprop_conds.TRAIN_CONDITIONS)


class IpropDataset(wd.W1Dataset):
    """W1Dataset, unchanged; lives here so unpickling it in a spawn worker registers the I+Prop condition name."""
