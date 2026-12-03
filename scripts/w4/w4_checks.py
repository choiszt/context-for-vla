"""W4 fail-fast checks (Context-for-VLA, 2026-10-03): field dropout (w4f) and the nocoord release (w4n).

Run inside every W4 training job before model initialization (train_w4.py, from the job's staged code), and by the
dev-host dry run / staging check. Every check raises w1_checks.CheckError with a specific message.
"""
from __future__ import annotations

import math

import numpy as np

import w1_checks as wc
import w1_data as wd
import w4_data
import w4_nocoord


def _instruction_line(text):
    return text.split('\n', 1)[0]


def check_field_dropout(dataset, fd, sp, max_tokens, batches=64, items=4):
    """The run's dropout mask is the prepared one, its rate matches p, and a dropped sample's prompt is exactly the
    instruction-only 'I' prompt (what the evaluation 'drop' probe sends) while every other sample keeps the run
    condition's prompt."""
    fd = w4_data.validate_dropout(fd, dataset.seed)
    wc.require(isinstance(dataset, w4_data.W4Dataset) and dataset.field_dropout == fd,
               'the training dataset does not apply the run\'s field_dropout')
    wc.require(dataset.start_sample == 0, 'check_field_dropout needs the full-run dataset')
    out = {'p': fd['p'], 'threshold_63': fd['threshold_63'], 'drop_to': fd['drop_to']}
    # 1. the whole-run mask equals the one frozen at preparation (sha256 of the packed mask over every sample)
    count = len(dataset)
    wc.require(int(fd['sample_count']) == count, 'field_dropout sample_count %s != run stream length %d'
               % (fd['sample_count'], count))
    sha, dropped = w4_data.mask_sha256(dataset.seed, count, fd['threshold_63'])
    wc.require(sha == fd['mask_sha256'] and dropped == int(fd['dropped']),
               'field dropout mask %s/%d != prepared %s/%s' % (sha[:16], dropped, fd['mask_sha256'][:16], fd['dropped']))
    out.update(mask_sha256=sha, run_samples=count, run_dropped=dropped, run_fraction=round(dropped / count, 6))
    # 2. the rate on the first batches (5 sigma) and over the whole run (5 sigma)
    n = min(len(dataset), batches * dataset.batch_size)
    head = w4_data.drop_mask(dataset.seed, 0, n, fd['threshold_63'])
    p = float(fd['p'])
    for name, k, total in (('first_batches', int(head.sum()), n), ('run', dropped, count)):
        tol = 5 * math.sqrt(p * (1 - p) / total)
        wc.require(abs(k / total - p) <= tol, 'dropped fraction %.4f over %s (%d samples) is not p=%.2f +- %.4f'
                   % (k / total, name, total, p, tol))
    out['first_batches'] = {'samples': n, 'dropped': int(head.sum()), 'fraction': round(float(head.mean()), 5)}
    per_batch = head[: (n // dataset.batch_size) * dataset.batch_size].reshape(-1, dataset.batch_size).mean(1)
    out['first_batches']['per_batch_fraction_min_max'] = [round(float(per_batch.min()), 4), round(float(per_batch.max()), 4)]
    # 3. the dataset's own per-sample decision equals the mask; prompts of dropped / kept samples (no image decode)
    checked = {'dropped': 0, 'kept': 0}
    tokens = {'dropped_max': 0, 'kept_max': 0}
    for i in range(n):
        wc.require(dataset.dropped(i) == bool(head[i]), 'dataset decision differs from the mask at sample %d' % i)
        env, row = dataset.identity(i)
        release = dataset.releases[env]
        own = release.prompt(dataset.condition, row)
        if head[i]:
            text = release.prompt(w4_data.DROP_TO, row)
            episode = release.episodes[release.episode_index_of_row(row)]
            wc.require(text == episode['instruction'] == _instruction_line(own) and '\n' not in text,
                       'sample %d row %d: dropped prompt %r is not the bare instruction %r' % (i, row, text[:80],
                                                                                          episode['instruction'][:80]))
            checked['dropped'] += 1
            key = 'dropped_max'
        else:
            text = own
            checked['kept'] += 1
            key = 'kept_max'
        if i < 4 * dataset.batch_size:  # token counts on the first 4 batches (every string is counted by check_release)
            tokens[key] = max(tokens[key], wd.token_count(sp, text))
    wc.require(max(tokens.values()) <= max_tokens, 'a training prompt exceeds max_token_len %d: %s' % (max_tokens, tokens))
    out['prompts_checked'] = checked
    out['tokens_first_4_batches'] = tokens
    # 4. full items through __getitem__ (images decoded): a few dropped and a few kept samples
    picks = {'dropped': [], 'kept': []}
    for i in range(n):
        kind = 'dropped' if head[i] else 'kept'
        if len(picks[kind]) < items:
            picks[kind].append(i)
        if all(len(v) >= items for v in picks.values()):
            break
    for kind, idx in picks.items():
        for i in idx:
            item = dataset[i]
            env, row = dataset.identity(i)
            want = dataset.releases[env].prompt(w4_data.DROP_TO if kind == 'dropped' else dataset.condition, row)
            wc.require(item['prompt'] == want, '__getitem__(%d) prompt differs from the %s prompt' % (i, kind))
    out['items_loaded'] = picks
    return out


def check_dropout_resume(resumed, full, probes=64):
    """A resumed attempt makes exactly the uninterrupted run's dropout decisions (decisions depend only on the global
    sample index, which check_stream_resume already ties to the saved train state)."""
    wc.require(resumed.field_dropout == full.field_dropout, 'resumed and full-run datasets differ in field_dropout')
    step = max(1, (len(resumed) - 1) // probes)
    idx = list(range(min(len(resumed), 2 * resumed.batch_size))) + list(range(0, len(resumed), step))
    for i in idx:
        wc.require(resumed.dropped(i) == full.dropped(resumed.start_sample + i),
                   'resumed sample %d (global %d) has another dropout decision' % (i, resumed.start_sample + i))
    return {'start_sample': resumed.start_sample, 'probes': len(idx),
            'dropped_in_first_resumed_batch': sum(resumed.dropped(i) for i in range(min(len(resumed), resumed.batch_size)))}


def check_nocoord_release(release, condition, sp, max_tokens, base_manifest_sha256=None):
    """Every row of the nc table is w4_nocoord.nocoord_prompt of the same row's I+PM fields (the release's own
    byte-identical copy of the W1 table), carries no coordinate, starts episodes with 'progress: none' (I+PM-nc),
    and fits max_token_len."""
    wc.require(condition in w4_nocoord.NOCOORD, 'not a nocoord condition: %s' % condition)
    m = release.manifest
    ext = m.get('extends') or {}
    wc.require(isinstance(ext, dict) and ext.get('manifest_sha256'), 'nocoord release has no extends.manifest_sha256')
    if base_manifest_sha256:
        wc.require(ext['manifest_sha256'] == base_manifest_sha256, 'nocoord release extends %s, expected %s'
                   % (ext['manifest_sha256'][:16], base_manifest_sha256[:16]))
    wc.require(condition in (m.get('conditions') or []), 'manifest does not declare %s' % condition)
    nc_strings, nc_index = release.prompts(condition)
    pm_strings, pm_index = release.prompts('I+PM')
    pairs = np.unique(np.stack([np.asarray(pm_index, np.int64), np.asarray(nc_index, np.int64)], 1), axis=0)
    seen_nc = set()
    for pm_i, nc_i in pairs:
        instr, progress, memory = w4_nocoord.split_pm(pm_strings[int(pm_i)])
        want = w4_nocoord.nocoord_prompt(condition, instr, progress, memory)
        wc.require(nc_strings[int(nc_i)] == want, '%s row table differs from nocoord(I+PM): %r vs %r'
                   % (condition, nc_strings[int(nc_i)][:120], want[:120]))
        seen_nc.add(int(nc_i))
    wc.require(len(seen_nc) == len(nc_strings), '%s table has unused strings' % condition)
    counts = [wd.token_count(sp, s) for s in nc_strings]
    wc.require(max(counts) <= max_tokens, '%s has a %d-token prompt > %d' % (condition, max(counts), max_tokens))
    coord = [s for s in nc_strings if w4_nocoord.ANY_COORD.search(s)]
    wc.require(not coord, '%s strings carry coordinates, e.g. %r' % (condition, coord[:1]))
    starts = 0
    if condition == 'I+PM-nc':
        for e in release.episodes:
            p = w4_nocoord.fields_of(condition, nc_strings[int(nc_index[e['start']])])['progress']
            wc.require(p == 'none', '%s progress at the first frame of %s is %r' % (condition, e['episode_id'], p))
            starts += 1
    return {'condition': condition, 'rows': int(len(nc_index)), 'unique_strings': len(nc_strings),
            'distinct_row_pairs': int(len(pairs)), 'max_tokens': int(max(counts)), 'min_tokens': int(min(counts)),
            'episode_starts_checked': starts, 'extends_manifest_sha256': ext['manifest_sha256']}
