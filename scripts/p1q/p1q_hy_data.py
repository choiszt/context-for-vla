"""p1q addition to the Hy-Embodied-0.5-VLA training data path (Context-for-VLA, 2026-10-26; the experiment record):
the pattern of scripts/core1/b2/mme/b2_hy_data.py for the C[0,5,6,7]_F[P1·2x2] table. Frozen into the run's code/ next to
the unchanged Hy files (cvla_hyvla_data.py, train_hyvla_ctx.py, w1_data.py, ...) and activated only by train_hyvla_p1q.py
(run.json hyvla.entry); no other Hy run imports it.

Condition name: the p1q release's table prompts-I+PM-g2.json/.npy (staged next to the W1 arrays as data/robomme/) is read
by w1_data.EnvRelease like any condition once w1_data.SLUGS knows the name: register() adds EXTRA_SLUGS (= the slugs of
scripts/p1q/p1q_text.SLUGS; the preparation checks the two agree), additive and idempotent, in the main process before
the loader starts (forked workers inherit it) and again when a pickled source is restored (spawn). Nothing else changes:
the source is cvla_hyvla_data.W1Source itself (sample stream = pi0.5's, condition-independent).
"""
from __future__ import annotations

import cvla_hyvla_data as cd

VERSION = 'p1q-hy-data-v1'
EXTRA_SLUGS = {'I+PM-g2': 'IPMg2'}


def register():
    import w1_data as wd
    for cond, slug in EXTRA_SLUGS.items():
        if wd.SLUGS.get(cond, slug) != slug:
            raise RuntimeError('w1_data.SLUGS maps %s to %s, expected %s' % (cond, wd.SLUGS[cond], slug))
        wd.SLUGS[cond] = slug
    return wd


class P1QSource(cd.W1Source):
    """cd.W1Source, unchanged, that re-registers the p1q name when unpickled in a spawned worker."""

    def __init__(self, *args, **kwargs):
        register()
        super().__init__(*args, **kwargs)

    def __setstate__(self, state):
        register()
        self.__dict__.update(state)


def make_source(env, run, local_root, sample_count, start_sample=0):
    if env != 'robomme':
        raise ValueError('the p1q condition is a RoboMME text (env %r)' % (env,))
    data = run['hyvla']['data']
    return P1QSource(env, data['release'], data['data_root'], run['condition'], run['subset'], run['seed'], sample_count,
                     start_sample, batch_size=int(run['recipe']['global_batch_size']))


def install():
    """Route train_hyvla_ctx's data construction through this module (module attribute, this process)."""
    register()
    cd.make_source = make_source
    return VERSION
