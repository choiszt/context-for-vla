"""R4 training data (Context-for-VLA, 2026-11-08, Context-for-VLA): the W1 RoboMME I+PM sample stream with the
training text noised as the Part 2 writer errs (r4_noise.py applying the frozen plan scripts/r4/data/r4-plan.json).

Extends scripts/w1/w1_data.py without editing it (shared training code). An R4 run keeps the W1 sample stream of its
(mode, subset, seed): the (env, row) of every sample, the stream fingerprint and the batch identities are W1's; only the
prompt string of a sample changes, by a pure function of (plan, run seed, global sample index i = start_sample +
dataset index, row), so a resumed attempt makes exactly the uninterrupted run's choices. run.json 'text_mix' (mode
'r4-writer') names the plan by member path and sha256; the dataset refuses a plan whose bytes differ.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import w1_data as wd
import r4_noise

MIX_VERSION = 'r4-text-mix-v1'
MODE = 'r4-writer'
HERE = Path(__file__).resolve().parent
PLAN_PATH = HERE / 'data' / 'r4-plan.json'
PARAMS_PATH = HERE / 'data' / 'r4-params.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_mix_record(seed, sample_count, plan_path=PLAN_PATH, params_path=PARAMS_PATH):
    """The run.json text_mix block (computed at preparation; the job compares the staged files with it)."""
    plan = json.loads(Path(plan_path).read_text())
    if int(plan['seed']) != int(seed):
        raise ValueError('plan seed %s != run seed %s' % (plan['seed'], seed))
    return {'version': MIX_VERSION, 'mode': MODE, 'seed': int(seed), 'sample_count': int(sample_count),
            'noise_version': r4_noise.VERSION, 'plan_member': r4_noise.PLAN_MEMBER, 'plan_sha256': sha(plan_path),
            'params_member': 'scripts/r4/data/r4-params.json', 'params_sha256': sha(params_path),
            'release_manifest_sha256': plan['release']['manifest_sha256'],
            'params_source': plan['params'], 'tasks': sorted(plan['tasks']),
            'rule': ('the W1 I+PM text; in the plan\'s 7 tasks the Part 2 writer\'s measured errors (p2v-sft04): '
                     'persistent per-episode segments fixed by the plan (lag one behind / lead / missing / spurious / '
                     'other progress, PickHighlight extra highlighted cube), per-sample sporadic progress errors at the '
                     'measured short-run rates and coordinate jitter at the measured share and offsets (r4_noise.py, '
                     'sha256 of (salt, seed, global sample index)); the 9 other tasks keep the truth text')}


def validate_text_mix(tm, seed=None):
    if tm is None:
        return None
    for key in ('version', 'mode', 'seed', 'sample_count', 'plan_sha256', 'params_sha256', 'noise_version'):
        if key not in tm:
            raise ValueError('text_mix lacks %r' % key)
    if tm['version'] != MIX_VERSION or tm['mode'] != MODE or tm['noise_version'] != r4_noise.VERSION:
        raise ValueError('unknown text_mix %s / %s / %s' % (tm['version'], tm['mode'], tm['noise_version']))
    if seed is not None and int(tm['seed']) != int(seed):
        raise ValueError('text_mix seed %s != run seed %s' % (tm['seed'], seed))
    return dict(tm)


class R4Dataset(wd.W1Dataset):
    """W1Dataset with the R4 text noise on the run's own-condition dataset (every other dataset, e.g. the condition-
    invariance peers, has none). Identity, arrays and images are W1Dataset's (inherited unchanged)."""

    def __init__(self, releases, mode, condition, subset, seed, sample_count, batch_size=256, start_sample=0,
                 role='train', text_mix=None):
        super().__init__(releases, mode, condition, subset, seed, sample_count, batch_size, start_sample, role)
        self.text_mix = validate_text_mix(text_mix, seed)
        if self.text_mix and (tuple(self.envs) != ('robomme',) or self.condition != 'I+PM'):
            raise ValueError('the R4 text noise is defined for single-environment RoboMME runs of condition I+PM')
        self._noise = None

    def __getstate__(self):
        state = super().__getstate__() if hasattr(super(), '__getstate__') else dict(self.__dict__)
        state = dict(state)
        state['_noise'] = None
        return state

    def noise(self):
        if self._noise is None:
            got = sha(PLAN_PATH)
            if got != self.text_mix['plan_sha256']:
                raise ValueError('R4 plan %s has sha256 %s, run.json names %s' % (PLAN_PATH, got, self.text_mix['plan_sha256']))
            self._noise = r4_noise.Noise.load(PLAN_PATH)
            if int(self._noise.seed) != self.seed:
                raise ValueError('R4 plan seed %s != dataset seed %s' % (self._noise.seed, self.seed))
        return self._noise

    def global_index(self, index):
        return self.start_sample + int(index)

    def prompt_for(self, index, row, own_prompt=None):
        """(prompt, info) of dataset index `index` at release row `row` (own_prompt: the run condition's entry)."""
        release = self.releases[self.envs[0]]
        if own_prompt is None:
            own_prompt = release.prompt(self.condition, row)
        if not self.text_mix:
            return own_prompt, {'planned': False}
        episode = release.episodes[release.episode_index_of_row(row)]
        return self.noise().apply(self.global_index(index), row, own_prompt, episode['episode_id'], episode['start'])

    def __getitem__(self, index):
        item = super().__getitem__(index)
        if self.text_mix:
            env, row = self.identity(index)
            item['prompt'] = self.prompt_for(index, row, item['prompt'])[0]
        return item
