"""Batch-2 pi0.5 RoboMME training data for the w8 text conditions (Context-for-VLA, 2026-10-18;
project notes).

Extends scripts/w1/w1_data.py without editing it (shared training code), the pattern of scripts/w7/w7_data.py and
scripts/w7l/w7l_data.py: importing this module imports scripts/w8/w8_data.py, which registers the w8 condition names /
slugs with w1_data.canonical_condition (I+St -> Ist, I+Plan -> Iplan, ...). W8Dataset is W1Dataset itself, defined here
so the spawn loader workers -- which import the dataset's module when they unpickle it -- import the registration too.
A w8 run is a W1 run whose condition is a w8 name: its sample stream, fingerprint, batches, images and arrays are W1's;
only the prompt table differs (prompts-<slug> of the w8 text-extension release staged in place of the W1 release).
"""
from __future__ import annotations

import w1_data as wd
import w8_data  # noqa: F401  (registers the w8 conditions: w1_data.SLUGS)
import w8_text

VERSION = 'b2w8-data-v1'
W8_CONDITIONS = tuple(w8_text.W8_CONDITIONS)


class W8Dataset(wd.W1Dataset):
    """W1Dataset, unchanged; lives here so unpickling it in a spawn worker registers the w8 condition names."""
