"""Wave w7 training-data additions (Context-for-VLA, 2026-10-16; project notes).

Extends scripts/w1/w1_data.py without editing it (shared training code). A w7 run keeps the W1 sample stream of its
(mode, subset, seed) -- the (env, row) of every sample, the stream fingerprint and the batch identities are W1's; only
the prompt string of a sample changes, by a pure function of (run seed, global sample index i = start_sample + dataset
index), so a resumed attempt makes exactly the uninterrupted run's choices. run.json 'text_mix' selects one mode:

  unk    (E4a, wave w7u) condition I+PM; a sample is affected iff  w4_data.is_dropped(seed, i, int(p * 2**63))  -- the
         w4f field-dropout decision itself (salt 'w4-field-dropout-v1'), so at p = 0.3 and seed 0 the affected samples
         are exactly the samples w4f-robomme-IPMdrop30-d100-s0 dropped (same mask sha256). An affected sample keeps
         the I+PM line structure with both values replaced by the marker:
             "<instruction>\\nprogress: unknown\\nmemory: unknown"   (w7_text.unk_prompt)
         where w4f trained the bare instruction (the release 'I' entry). Marker vs deletion is the only difference.
  wrong  (E4b, wave w7w) condition I+PM; affected iff  w4_data.is_dropped(seed, i, int(p * 2**63))  (same decision
         function; at p = 0.2 a subset of the p = 0.3 samples). An affected sample gets the field lines of another
         training demo of the same task at the corresponding time -- the construction of the evaluation 'wrong' probe
         (w1_policy.Donor: own instruction line, then 'progress: ..' / 'memory: ..' of the donor's I+PM row at
         frame min(t, donor frames - 1)). Donor = the training demos of the task in the run's subset (sorted by
         release row) without the sample's own demo, index stable_int('w7-wrong-donor-v1', seed, i) % (n - 1)
         (positions >= the own demo's shifted by one). Both fields come from the same donor frame (as the probe);
         a donor text can equal the own text (e.g. 'none' early in a demo): kept, as the probe keeps it.
  mix4   (E6, wave w7x) nominal condition I+PM; the prompt of sample i is the release table entry of the same row of
         condition  MIX_CONDITIONS[stable_int('w7-mix4-v1', seed, i) % 4]  (I, I+M, I+P, I+PM): uniform per sample.
         (The none-filled length-matched control N is not a formal condition, so it is not
         mixed in.)

SP-1 (wave w7s: I+M-ord / I+M-met / I+M-g2) and PL-1 (wave w7g: G2) need no loader change: their texts are tables of the
text-extension release datasets/w7-robomme-spatial-20261016 (w7_replay.py + build_w7_release.py); this module registers
their names (and I+PM-unk) with w1_data.canonical_condition (additive w1_data.SLUGS entries, made in every process that imports it: the job, its spawn
loader workers -- which import it when they unpickle a W7Dataset --, the checks and the preparation).
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

import w1_data as wd
import w4_data
import w7_text

MIX_VERSION = 'w7-text-mix-v1'
MODES = ('unk', 'wrong', 'mix4')
DONOR_SALT = 'w7-wrong-donor-v1'
MIX_SALT = 'w7-mix4-v1'
MIX_CONDITIONS = tuple(c for c in wd.CONDITIONS if c != 'N')  # ('I', 'I+M', 'I+P', 'I+PM')
RULES = {
    'unk': ("affected(seed, i) = w4_data.is_dropped(seed, i, int(p * 2**63)) (the w4f decision, salt %r); an affected "
            "sample's prompt is w7_text.unk_prompt(instruction) = '<instruction>\\nprogress: unknown\\nmemory: unknown', "
            "any other sample keeps the I+PM prompt" % w4_data.DROPOUT_VERSION),
    'wrong': ("affected(seed, i) = w4_data.is_dropped(seed, i, int(p * 2**63)) (salt %r); an affected sample's prompt is "
              "its own instruction line + the 'progress:'/'memory:' lines of the I+PM row of donor demo D at frame "
              "min(t, frames(D) - 1), D = the task's training demos of the run subset (release order) without the own "
              "demo, index stable_int(%r, seed, i) %% (n - 1) (>= own position shifted by one): the evaluation 'wrong' "
              "probe's construction (w1_policy.Donor)" % (w4_data.DROPOUT_VERSION, DONOR_SALT)),
    'mix4': ("prompt(seed, i) = the release table entry of the same row of condition CONDITIONS[stable_int(%r, seed, i) "
             "%% 4], CONDITIONS = %s" % (MIX_SALT, list(MIX_CONDITIONS))),
}

for _cond, _slug in w7_text.SLUGS.items():  # additive, idempotent
    if wd.SLUGS.get(_cond, _slug) != _slug:
        raise RuntimeError('w1_data.SLUGS already maps %s to %s' % (_cond, wd.SLUGS[_cond]))
    wd.SLUGS[_cond] = _slug
W7_CONDITIONS = w7_text.W7_CONDITIONS
TABLE_CONDITIONS = w7_text.FRAME_CONDITIONS  # trained from the w7 release tables


# ------------------------------------------------------------------------------------------------------- decisions
def mix_values(seed, start, count):
    """stable_int(MIX_SALT, seed, i) for i in [start, start + count) as uint64 (equal to w1_data.stable_int)."""
    copy = hashlib.sha256(('%s|%d|' % (MIX_SALT, int(seed))).encode()).copy
    buf = bytearray()
    for i in range(int(start), int(start) + int(count)):
        h = copy()
        h.update(b'%d' % i)
        buf += h.digest()[:8]
    return np.frombuffer(bytes(buf), dtype='<u8') >> np.uint64(1)


def mix_index(seed, start, count):
    return (mix_values(seed, start, count) % np.uint64(len(MIX_CONDITIONS))).astype(np.uint8)


def mix_condition(seed, index):
    return MIX_CONDITIONS[wd.stable_int(MIX_SALT, int(seed), int(index)) % len(MIX_CONDITIONS)]


def mix_sha256(seed, sample_count, chunk=1 << 20):
    """sha256 of the per-sample condition index sequence over [0, sample_count) (+ a header) and per-condition counts."""
    digest = hashlib.sha256(('%s|%s|%d|%d|' % (MIX_VERSION, MIX_SALT, int(seed), int(sample_count))).encode())
    counts = np.zeros(len(MIX_CONDITIONS), dtype=np.int64)
    for begin in range(0, int(sample_count), chunk):
        n = min(chunk, int(sample_count) - begin)
        idx = mix_index(seed, begin, n)
        counts += np.bincount(idx, minlength=len(MIX_CONDITIONS))
        digest.update(idx.tobytes())
    return digest.hexdigest(), {c: int(n) for c, n in zip(MIX_CONDITIONS, counts)}


def text_mix_record(mode, seed, sample_count, p=None):
    """The run.json text_mix block (computed at preparation; the job recomputes the whole-run sha256 and compares)."""
    if mode not in MODES:
        raise ValueError('text_mix mode must be one of %s' % (MODES,))
    rec = {'version': MIX_VERSION, 'mode': mode, 'rule': RULES[mode], 'seed': int(seed), 'sample_count': int(sample_count)}
    if mode in ('unk', 'wrong'):
        t = w4_data.threshold_63(p)
        sha, n = w4_data.mask_sha256(seed, sample_count, t)
        rec.update(p=float(p), threshold_63=t, decision_salt=w4_data.DROPOUT_VERSION, mask_sha256=sha, affected=n,
                   fraction=round(n / float(sample_count), 6))
        if mode == 'unk':
            rec['marker'] = w7_text.unk_prompt('<instruction>')
        else:
            rec['donor_salt'] = DONOR_SALT
    else:
        sha, counts = mix_sha256(seed, sample_count)
        rec.update(conditions=list(MIX_CONDITIONS), mix_salt=MIX_SALT, sequence_sha256=sha, counts=counts,
                   fractions={c: round(n / float(sample_count), 6) for c, n in counts.items()})
    return rec


def validate_text_mix(tm, seed=None):
    if tm is None:
        return None
    for key in ('version', 'mode', 'seed', 'sample_count'):
        if key not in tm:
            raise ValueError('text_mix lacks %r' % key)
    if tm['version'] != MIX_VERSION or tm['mode'] not in MODES:
        raise ValueError('unknown text_mix %s / %s' % (tm['version'], tm['mode']))
    if seed is not None and int(tm['seed']) != int(seed):
        raise ValueError('text_mix seed %s != run seed %s' % (tm['seed'], seed))
    if tm['mode'] in ('unk', 'wrong'):
        if int(tm['threshold_63']) != w4_data.threshold_63(tm['p']) or tm.get('decision_salt') != w4_data.DROPOUT_VERSION:
            raise ValueError('text_mix threshold/salt do not match p=%s' % tm['p'])
        if tm['mode'] == 'wrong' and tm.get('donor_salt') != DONOR_SALT:
            raise ValueError('text_mix donor salt %r' % tm.get('donor_salt'))
    elif list(tm.get('conditions') or []) != list(MIX_CONDITIONS) or tm.get('mix_salt') != MIX_SALT:
        raise ValueError('text_mix mix4 conditions/salt differ from %s' % (MIX_CONDITIONS,))
    return dict(tm)


# ------------------------------------------------------------------------------------------------------- donors
class DonorPool:
    """Training demos of each task in the run subset, release order; donor of (seed, i, row) as RULES['wrong']."""

    def __init__(self, release, subset, seed):
        self.release, self.seed = release, int(seed)
        self.by_task = {}
        for e in sorted(release.selection('train', subset), key=lambda e: e['start']):
            self.by_task.setdefault(e['task'], []).append(e)
        self.position = {}
        for task, eps in self.by_task.items():
            if len(eps) < 2:
                raise ValueError('task %s has %d training demos; the wrong mode needs >= 2' % (task, len(eps)))
            for k, e in enumerate(eps):
                self.position[e['start']] = (task, k)

    def donor(self, index, row):
        """(own episode, donor episode, donor frame) of global sample index `index` at release row `row`."""
        own = self.release.episodes[self.release.episode_index_of_row(row)]
        task, k = self.position[own['start']]
        eps = self.by_task[task]
        j = wd.stable_int(DONOR_SALT, self.seed, int(index)) % (len(eps) - 1)
        if j >= k:
            j += 1
        d = eps[j]
        frame = min(max(int(row - own['start']), 0), int(d['frames']) - 1)
        return own, d, frame

    def prompt(self, index, row, own_prompt):
        own, d, frame = self.donor(index, row)
        theirs = wd.split_prompt(self.release.prompt('I+PM', int(d['start']) + frame))
        mine = wd.split_prompt(own_prompt)
        text = '\n'.join([mine['instruction']] + ['%s: %s' % (f, theirs[f]) for f in ('progress', 'memory')])
        return text, {'donor_episode': d['episode_id'], 'donor_frame': frame, 'own_episode': own['episode_id']}


# ------------------------------------------------------------------------------------------------------- dataset
class W7Dataset(wd.W1Dataset):
    """W1Dataset with an optional run.json text_mix (applied only to the run's own-condition dataset). Identity,
    arrays and images are W1Dataset's (inherited unchanged); only the prompt string of an affected sample changes."""

    def __init__(self, releases, mode, condition, subset, seed, sample_count, batch_size=256, start_sample=0,
                 role='train', text_mix=None):
        super().__init__(releases, mode, condition, subset, seed, sample_count, batch_size, start_sample, role)
        self.text_mix = validate_text_mix(text_mix, seed)
        self.mix_mode = self.text_mix['mode'] if self.text_mix else None
        if self.mix_mode and (len(self.envs) != 1 or self.envs[0] != 'robomme' or self.condition != 'I+PM'):
            raise ValueError('text_mix is defined for single-environment RoboMME runs of nominal condition I+PM')
        self._threshold = int(self.text_mix['threshold_63']) if self.mix_mode in ('unk', 'wrong') else None
        self._pool = None

    def __getstate__(self):
        state = super().__getstate__()
        state['_pool'] = None
        return state

    def pool(self):
        if self._pool is None:
            self._pool = DonorPool(self.releases['robomme'], self.subset, self.seed)
        return self._pool

    def global_index(self, index):
        return self.start_sample + int(index)

    def affected(self, index):
        return self._threshold is not None and w4_data.is_dropped(self.seed, self.global_index(index), self._threshold)

    def prompt_condition(self, index):
        """Which text a sample trains on: the run condition, 'unk', 'wrong' or (mix4) one of the four conditions."""
        if self.mix_mode == 'mix4':
            return mix_condition(self.seed, self.global_index(index))
        if self.affected(index):
            return self.mix_mode
        return self.condition

    def prompt_for(self, index, row, own_prompt=None):
        """(prompt, kind) of dataset index `index` at release row `row` (own_prompt: the run condition's entry)."""
        kind = self.prompt_condition(index)
        release = self.releases[self.envs[0]]
        if own_prompt is None:
            own_prompt = release.prompt(self.condition, row)
        if kind == 'unk':
            return w7_text.unk_prompt(release.prompt('I', row)), kind
        if kind == 'wrong':
            return self.pool().prompt(self.global_index(index), row, own_prompt)[0], kind
        if self.mix_mode == 'mix4':
            return release.prompt(kind, row), kind
        return own_prompt, kind

    def __getitem__(self, index):
        item = super().__getitem__(index)
        if self.mix_mode:
            env, row = self.identity(index)
            item['prompt'] = self.prompt_for(index, row, item['prompt'])[0]
        return item


def load_run(path):
    return json.loads(open(path).read())
