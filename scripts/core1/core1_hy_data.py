"""Core wave 1 additions to the Hy-Embodied-0.5-VLA training data path (Context-for-VLA, 2026-10-17;
project notes). Frozen into the run's code/ next to the unchanged Hy files
(cvla_hyvla_data.py, train_hyvla_ctx.py, w1_data.py, ...) and activated only by train_hyvla_core1.py (run.json
hyvla.entry); every other Hy run never imports it.

1. Condition names. The text-extension releases' tables (prompts-<cond>.json/.npy, staged next to the W1 arrays) of
   SP-1 (I+M-ord / I+M-met / I+M-g2), PL-1 (G2), E4a's marker (I+PM-unk) and E1 (I+PM-x2 / I+PM-x4 / I+PM-fact1k) are
   read by w1_data.EnvRelease like any condition once w1_data.SLUGS knows the name: register() adds them, additive and
   idempotent, with the slugs of scripts/w7/w7_text.SLUGS / scripts/w7l/w7l_text.SLUGS (the pi0.5 / GR00T runs' names).
   Done in the main process before the loader starts (forked workers inherit it) and again on unpickling (spawn).
2. Per-sample text mix (E4a unk / E4b wrong / E6 mix4), run.json 'text_mix' = the pi0.5 w7 block. Hy's sample stream is
   pi0.5's (cvla_hyvla_data.StreamDataset: dataset index i = pi0.5 global sample i, StreamBatchSampler), so the source
   wraps scripts/w7/w7_data.W7Dataset (= W1Dataset + the w7 text rule, start_sample 0) and Core1StreamDataset replaces
   the sample's prompt by W7Dataset.prompt_for(i, row): exactly the pi0.5 run's per-sample decisions (same seed,
   same i, same release rows -> same prompt string). Images, actions, augmentation and the sample order are unchanged.
"""
from __future__ import annotations

import cvla_hyvla_data as cd

VERSION = 'core1-hy-data-v1'
EXTRA_SLUGS = {'I+M-ord': 'IMord', 'I+M-met': 'IMmet', 'I+M-g2': 'IMg2', 'G2': 'G2', 'I+PM-unk': 'IPMunk',
               'I+PM-x2': 'IPMx2', 'I+PM-x4': 'IPMx4', 'I+PM-fact1k': 'IPMfact1k'}


def register():
    import w1_data as wd
    for cond, slug in EXTRA_SLUGS.items():
        if wd.SLUGS.get(cond, slug) != slug:
            raise RuntimeError('w1_data.SLUGS maps %s to %s, expected %s' % (cond, wd.SLUGS[cond], slug))
        wd.SLUGS[cond] = slug
    return wd


class Core1Source(cd.W1Source):
    """cd.W1Source for the core-wave-1 conditions; with text_mix its dataset is a w7_data.W7Dataset (same identity)."""

    def __init__(self, env, release_dir, data_root, condition, subset, seed, sample_count, start_sample=0,
                 batch_size=256, text_mix=None):
        wd = register()
        self.text_mix = text_mix
        if not text_mix:
            super().__init__(env, release_dir, data_root, condition, subset, seed, sample_count, start_sample, batch_size)
            return
        if start_sample:
            raise ValueError('text_mix sources index the global stream (start_sample 0); got %s' % start_sample)
        import w7_data
        self.env = env
        self.release = wd.EnvRelease(release_dir, env, data_root)
        self.condition = wd.canonical_condition(condition)
        self.dataset = w7_data.W7Dataset({env: self.release}, env, self.condition, subset, seed, sample_count,
                                         batch_size, start_sample=0, text_mix=text_mix)

    def __setstate__(self, state):
        register()
        if state.get('text_mix'):
            import w7_data  # noqa: F401 -- the W7Dataset class and its w7 slug registration
        self.__dict__.update(state)

    def prompt_at(self, index, row):
        """(prompt, kind) of global sample `index` at release row `row`."""
        return self.dataset.prompt_for(int(index), int(row))


class Core1StreamDataset(cd.StreamDataset):
    def __getitem__(self, index):
        sample = super().__getitem__(index)
        if getattr(self.source, 'text_mix', None):
            sample['task'], _ = self.source.prompt_at(index, sample['row'])
        return sample


def make_source(env, run, local_root, sample_count, start_sample=0):
    if env == 'libero':
        return cd.LiberoSource(run['hyvla']['data']['release'], run['hyvla']['data']['episodes_root'], run['condition'],
                               run['subset'], run['seed'], sample_count, start_sample)
    data = run['hyvla']['data']
    return Core1Source(env, data['release'], data['data_root'], run['condition'], run['subset'], run['seed'],
                       sample_count, start_sample, batch_size=int(run['recipe']['global_batch_size']),
                       text_mix=run.get('text_mix'))


def install():
    """Route train_hyvla_ctx's data construction through this module (module attributes, this process)."""
    register()
    cd.make_source = make_source
    cd.StreamDataset = Core1StreamDataset
    return VERSION
