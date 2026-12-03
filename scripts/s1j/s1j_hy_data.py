"""S1j additions to the Hy-Embodied-0.5-VLA training data path (Context-for-VLA, 2026-10-26; the experiment record):
scripts/core1/b2/mme/b2_hy_data.py's pattern for the S1j condition. Frozen into the run's code/ next to the unchanged Hy
files (cvla_hyvla_data.py, train_hyvla_ctx.py, w1_data.py, ...) together with s1j_conds.py, and activated only by
train_hyvla_s1j.py (run.json hyvla.entry); no other Hy run imports it.

Condition name: the S1j text-extension release's table (prompts-I+PM-J.json/.npy, staged next to the W1 arrays) is read
by w1_data.EnvRelease like any condition once w1_data.SLUGS knows the name: register() adds I+PM-J -> IPMJ
(s1j_conds.register: additive, idempotent). Done in the main process before the loader starts (forked workers inherit
it) and again when a pickled source is restored (spawn). Nothing else changes: the source is cvla_hyvla_data.W1Source
itself (sample stream = pi0.5's, condition-independent).
"""
from __future__ import annotations

import cvla_hyvla_data as cd

VERSION = 's1j-hy-data-v1'


def register():
    import w1_data as wd
    import s1j_conds
    s1j_conds.register(wd)
    return wd


class S1jSource(cd.W1Source):
    """cd.W1Source, unchanged, that re-registers the S1j name when unpickled in a spawned worker."""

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
    return S1jSource(env, data['release'], data['data_root'], run['condition'], run['subset'], run['seed'], sample_count,
                     start_sample, batch_size=int(run['recipe']['global_batch_size']))


def install():
    """Route train_hyvla_ctx's data construction through this module (module attribute, this process)."""
    register()
    cd.make_source = make_source
    return VERSION
