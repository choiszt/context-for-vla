"""Batch-2 additions to the Hy-Embodied-0.5-VLA training data path (Context-for-VLA, 2026-10-18;
project notes): scripts/core1/core1_hy_data.py's pattern for the w8 RoboMME conditions.
Frozen into the run's code/ next to the unchanged Hy files (cvla_hyvla_data.py, train_hyvla_ctx.py, w1_data.py, ...)
together with b2_conds.py, and activated only by train_hyvla_b2.py (run.json hyvla.entry); no other Hy run imports it.

Condition names: the w8 text-extension releases' tables (prompts-<cond>.json/.npy, staged next to the W1 arrays) are
read by w1_data.EnvRelease like any condition once w1_data.SLUGS knows the name: register() adds the w8 slugs
(b2_conds.register: additive, idempotent; the slugs scripts/w8/w8_data.py adds for pi0.5). Done in the main process
before the loader starts (forked workers inherit it) and again when a pickled source is restored (spawn). Nothing
else changes: the source is cvla_hyvla_data.W1Source itself (sample stream = pi0.5's, condition-independent).
"""
from __future__ import annotations

import cvla_hyvla_data as cd

VERSION = 'b2-hy-data-v1'


def register():
    import w1_data as wd
    import b2_conds
    b2_conds.register(wd)
    return wd


class B2Source(cd.W1Source):
    """cd.W1Source, unchanged, that re-registers the w8 names when unpickled in a spawned worker."""

    def __init__(self, *args, **kwargs):
        register()
        super().__init__(*args, **kwargs)

    def __setstate__(self, state):
        register()
        self.__dict__.update(state)


def make_source(env, run, local_root, sample_count, start_sample=0):
    if env == 'libero':
        return cd.LiberoSource(run['hyvla']['data']['release'], run['hyvla']['data']['episodes_root'], run['condition'],
                               run['subset'], run['seed'], sample_count, start_sample)
    data = run['hyvla']['data']
    return B2Source(env, data['release'], data['data_root'], run['condition'], run['subset'], run['seed'], sample_count,
                    start_sample, batch_size=int(run['recipe']['global_batch_size']))


def install():
    """Route train_hyvla_ctx's data construction through this module (module attribute, this process)."""
    register()
    cd.make_source = make_source
    return VERSION
