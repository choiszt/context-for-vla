"""W4 training-data additions (Context-for-VLA, 2026-10-03): field dropout and the RoboMME nocoord conditions.

Extends scripts/w1/w1_data.py without editing it (that file is shared training code):

1. Field dropout (wave w4f). A run trains condition I+PM, but each training sample is, with probability p,
   served the instruction-only prompt instead: exactly the release's I table entry of the same row, which is the
   prompt the evaluation 'drop' probe sends (the runner's condition-I rendering = the bare instruction). The
   decision is a pure function of (run seed, global sample index):

       dropped(seed, i) = stable_int('w4-field-dropout-v1', seed, i) < threshold_63,  threshold_63 = int(p * 2**63)

   where stable_int is w1_data.stable_int (sha256 of 'w4-field-dropout-v1|<seed>|<i>', first 8 bytes little
   endian, >> 1) and i = start_sample + dataset index is the sample's position in the run's whole stream. So
   * the (env, row) stream, its fingerprint and the batch identities are exactly W1's (the condition only chooses
     the prompt string, as in every W1 run);
   * a resumed attempt (start_sample = (S + 1) * 256) makes the same decisions as an uninterrupted run;
   * masks of different p for one seed are nested (every sample dropped at p = 0.3 is dropped at p = 0.5).
   run.json carries field_dropout = {p, threshold_63, drop_to 'I', sample_count, dropped, mask_sha256}; the job
   recomputes the mask over the whole run and requires the same sha256 (w4_checks.check_field_dropout).

2. Nocoord conditions (wave w4n). Registers I+PM-nc / I+M-nc (w4_nocoord) as condition names of
   w1_data.canonical_condition (additive entries in w1_data.SLUGS, made in every process that imports this
   module: the job, its spawn loader workers -- which import it when they unpickle a W4Dataset -- the checks and
   the preparation). Their prompt tables come from the text-extension release datasets/w4-robomme-nocoord-20261003.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

import w1_data as wd
import w4_nocoord

DROPOUT_VERSION = 'w4-field-dropout-v1'
DROP_TO = 'I'
DROPOUT_RULE = ("dropped(seed, i) = w1_data.stable_int('%s', seed, i) < int(p * 2**63); i = the sample's index in the "
                "run's whole stream (start_sample + dataset index); a dropped sample's prompt is the release's '%s' "
                "table entry of the same row (the instruction only), any other sample keeps the run condition's prompt"
                % (DROPOUT_VERSION, DROP_TO))

for _cond, _slug in w4_nocoord.SLUGS.items():  # additive, idempotent
    if wd.SLUGS.get(_cond, _slug) != _slug:
        raise RuntimeError('w1_data.SLUGS already maps %s to %s' % (_cond, wd.SLUGS[_cond]))
    wd.SLUGS[_cond] = _slug
NOCOORD_CONDITIONS = w4_nocoord.NOCOORD_CONDITIONS


def threshold_63(p):
    p = float(p)
    if not 0.0 < p < 1.0:
        raise ValueError('field dropout p must be in (0, 1), got %r' % p)
    return int(p * (1 << 63))


def drop_values(seed, start, count):
    """stable_int(DROPOUT_VERSION, seed, i) for i in [start, start + count) as uint64 (equal to w1_data.stable_int,
    computed from a pre-hashed prefix)."""
    copy = hashlib.sha256(('%s|%d|' % (DROPOUT_VERSION, int(seed))).encode()).copy
    buf = bytearray()
    for i in range(int(start), int(start) + int(count)):
        h = copy()
        h.update(b'%d' % i)
        buf += h.digest()[:8]
    return np.frombuffer(bytes(buf), dtype='<u8') >> np.uint64(1)


def drop_mask(seed, start, count, threshold):
    return drop_values(seed, start, count) < np.uint64(int(threshold))


def is_dropped(seed, index, threshold):
    return wd.stable_int(DROPOUT_VERSION, int(seed), int(index)) < int(threshold)


def mask_sha256(seed, sample_count, threshold, chunk=1 << 20):
    """sha256 of the packed drop mask over the run's whole stream [0, sample_count) (+ a header), and the count."""
    digest = hashlib.sha256(('%s|%d|%d|%d|' % (DROPOUT_VERSION, int(seed), int(sample_count), int(threshold))).encode())
    dropped = 0
    for begin in range(0, int(sample_count), chunk):
        n = min(chunk, int(sample_count) - begin)
        m = drop_mask(seed, begin, n, threshold)
        dropped += int(m.sum())
        digest.update(np.packbits(m).tobytes())
    return digest.hexdigest(), dropped


def dropout_record(p, seed, sample_count):
    """The run.json field_dropout block (computed at preparation; the job recomputes and compares)."""
    t = threshold_63(p)
    sha, dropped = mask_sha256(seed, sample_count, t)
    return {'version': DROPOUT_VERSION, 'p': float(p), 'threshold_63': t, 'drop_to': DROP_TO, 'rule': DROPOUT_RULE,
            'seed': int(seed), 'sample_count': int(sample_count), 'dropped': dropped,
            'fraction': round(dropped / float(sample_count), 6), 'mask_sha256': sha}


def validate_dropout(fd, seed=None):
    if fd is None:
        return None
    for key in ('version', 'p', 'threshold_63', 'drop_to'):
        if key not in fd:
            raise ValueError('field_dropout lacks %r' % key)
    if fd['version'] != DROPOUT_VERSION or fd['drop_to'] != DROP_TO:
        raise ValueError('unknown field_dropout %s / drop_to %s' % (fd['version'], fd['drop_to']))
    if int(fd['threshold_63']) != threshold_63(fd['p']):
        raise ValueError('field_dropout threshold %s != int(p * 2**63) for p=%s' % (fd['threshold_63'], fd['p']))
    if seed is not None and 'seed' in fd and int(fd['seed']) != int(seed):
        raise ValueError('field_dropout seed %s != run seed %s' % (fd['seed'], seed))
    return dict(fd)


class W4Dataset(wd.W1Dataset):
    """W1Dataset with optional field dropout. Identity, arrays and images are W1Dataset's (inherited unchanged);
    only the prompt string of a dropped sample changes, to the release's 'I' entry of the same row."""

    def __init__(self, releases, mode, condition, subset, seed, sample_count, batch_size=256, start_sample=0,
                 role='train', field_dropout=None):
        super().__init__(releases, mode, condition, subset, seed, sample_count, batch_size, start_sample, role)
        self.field_dropout = validate_dropout(field_dropout, seed)
        self._threshold = int(self.field_dropout['threshold_63']) if self.field_dropout else None

    def global_index(self, index):
        return self.start_sample + int(index)

    def dropped(self, index):
        return self._threshold is not None and is_dropped(self.seed, self.global_index(index), self._threshold)

    def prompt_condition(self, index):
        return DROP_TO if self.dropped(index) else self.condition

    def __getitem__(self, index):
        item = super().__getitem__(index)
        if self.dropped(index):
            env, row = self.identity(index)
            item['prompt'] = self.releases[env].prompt(DROP_TO, row)
        return item


def load_run(path):
    return json.loads(open(path).read())
