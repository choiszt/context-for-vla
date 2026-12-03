"""Wave w7 fail-fast checks (Context-for-VLA, 2026-10-16): text_mix (E4 unk / wrong, E6 mix4) and the w7 text release
(SP-1 spatial representation, PL-1 grounded subgoal). Run inside every w7 training job before model initialization (train_w7.py, from the job's
staged code), and by the dev-host preparation / stage-view checks. Every check raises w1_checks.CheckError.
"""
from __future__ import annotations

import collections
import math

import numpy as np

import w1_checks as wc
import w1_data as wd
import w4_data
import w7_data
import w7_text


def _instruction(text):
    return text.split('\n', 1)[0]


def wrong_token_bound(release, subset, sp):
    """Exact maximum token count of every prompt the wrong mode can produce: per task, every instruction of its training
    demos x every field part ('progress: ..\\nmemory: ..') of its training demos' I+PM rows."""
    strings, index = release.prompts('I+PM')
    by_task_instr, by_task_rows = collections.defaultdict(set), collections.defaultdict(set)
    for e in release.selection('train', subset):
        by_task_instr[e['task']].add(e['instruction'])
        by_task_rows[e['task']].update(int(i) for i in np.unique(np.asarray(index[e['start']:e['end']])))
    worst = {}
    for task, rows in by_task_rows.items():
        fields = {strings[i].split('\n', 1)[1] for i in rows}
        worst[task] = max(wd.token_count(sp, ins + '\n' + f) for ins in by_task_instr[task] for f in fields)
    return worst


def check_text_mix(dataset, tm, sp, max_tokens, batches=64, items=4):
    """The run's text_mix decisions are the prepared ones (whole-run sha256), their rates match, and every prompt of the
    first `batches` batches is exactly the expected text for its decision."""
    tm = w7_data.validate_text_mix(tm, dataset.seed)
    wc.require(isinstance(dataset, w7_data.W7Dataset) and dataset.text_mix == tm,
               'the training dataset does not apply the run\'s text_mix')
    wc.require(dataset.start_sample == 0, 'check_text_mix needs the full-run dataset')
    mode, count = tm['mode'], len(dataset)
    wc.require(int(tm['sample_count']) == count, 'text_mix sample_count %s != run stream length %d' % (tm['sample_count'], count))
    out = {'mode': mode}
    n = min(count, batches * dataset.batch_size)
    if mode in ('unk', 'wrong'):
        sha, affected = w4_data.mask_sha256(dataset.seed, count, tm['threshold_63'])
        wc.require(sha == tm['mask_sha256'] and affected == int(tm['affected']),
                   'text_mix mask %s/%d != prepared %s/%s' % (sha[:16], affected, tm['mask_sha256'][:16], tm['affected']))
        head = w4_data.drop_mask(dataset.seed, 0, n, tm['threshold_63'])
        p = float(tm['p'])
        for name, k, total in (('first_batches', int(head.sum()), n), ('run', affected, count)):
            tol = 5 * math.sqrt(p * (1 - p) / total)
            wc.require(abs(k / total - p) <= tol, 'affected fraction %.4f over %s is not p=%.2f +- %.4f'
                       % (k / total, name, p, tol))
        out.update(mask_sha256=sha, run_affected=affected, run_fraction=round(affected / count, 6),
                   first_batches_fraction=round(float(head.mean()), 5))
        decisions = [mode if h else dataset.condition for h in head]
    else:
        sha, counts = w7_data.mix_sha256(dataset.seed, count)
        wc.require(sha == tm['sequence_sha256'] and counts == tm['counts'],
                   'mix4 sequence %s != prepared %s' % (sha[:16], tm['sequence_sha256'][:16]))
        head = w7_data.mix_index(dataset.seed, 0, n)
        q = 1.0 / len(w7_data.MIX_CONDITIONS)
        for c, k in counts.items():
            tol = 5 * math.sqrt(q * (1 - q) / count)
            wc.require(abs(k / count - q) <= tol, 'mix4 fraction of %s is %.5f' % (c, k / count))
        out.update(sequence_sha256=sha, run_counts=counts,
                   first_batches_counts={c: int((head == j).sum()) for j, c in enumerate(w7_data.MIX_CONDITIONS)})
        decisions = [w7_data.MIX_CONDITIONS[j] for j in head]
    release = dataset.releases['robomme']
    checked = collections.Counter()
    tokens = collections.Counter()
    changed = 0
    for i in range(n):
        kind = dataset.prompt_condition(i)
        wc.require(kind == decisions[i], 'dataset decision %s differs from the recomputed %s at sample %d'
                   % (kind, decisions[i], i))
        env, row = dataset.identity(i)
        own = release.prompt(dataset.condition, row)
        episode = release.episodes[release.episode_index_of_row(row)]
        text, _ = dataset.prompt_for(i, row, own)
        if kind == 'unk':
            instr = release.prompt('I', row)
            wc.require(instr == episode['instruction'] == _instruction(own) and '\n' not in instr,
                       'sample %d: the I entry is not the bare instruction' % i)
            wc.require(text == w7_text.unk_prompt(instr) and wd.split_prompt(text)['order'] == ['progress', 'memory']
                       and wd.split_prompt(text)['progress'] == wd.split_prompt(text)['memory'] == w7_text.UNKNOWN,
                       'sample %d: marker prompt %r' % (i, text[:120]))
        elif kind == 'wrong':
            o, d, frame = dataset.pool().donor(dataset.global_index(i), row)
            wc.require(o['task'] == d['task'] and o['episode_id'] != d['episode_id'] and d['role'] == 'train'
                       and dataset.subset in d['subsets'] and 0 <= frame < d['frames']
                       and frame == min(row - o['start'], d['frames'] - 1),
                       'sample %d: donor %s frame %d is not another training demo of %s' % (i, d['episode_id'], frame, o['task']))
            theirs = wd.split_prompt(release.prompt('I+PM', d['start'] + frame))
            want = '%s\nprogress: %s\nmemory: %s' % (_instruction(own), theirs['progress'], theirs['memory'])
            wc.require(text == want, 'sample %d: wrong prompt differs from the donor construction' % i)
            changed += text != own
        elif kind in w7_data.MIX_CONDITIONS and dataset.mix_mode == 'mix4':
            wc.require(text == release.prompt(kind, row), 'sample %d: mix4 prompt is not the %s entry' % (i, kind))
        else:
            wc.require(text == own, 'sample %d: unaffected sample does not keep the run condition prompt' % i)
        checked[kind] += 1
        if i < 4 * dataset.batch_size:
            tokens[kind] = max(tokens[kind], wd.token_count(sp, text))
    out['prompts_checked'] = dict(checked)
    out['tokens_first_4_batches'] = dict(tokens)
    if mode == 'wrong':
        out['wrong_text_changed_first_batches'] = round(changed / max(1, checked['wrong']), 4)
        bound = wrong_token_bound(release, dataset.subset, sp)
        out['wrong_token_bound'] = max(bound.values())
        wc.require(max(bound.values()) <= max_tokens, 'a wrong-mode prompt can reach %d tokens > %d'
                   % (max(bound.values()), max_tokens))
    if mode == 'unk':
        strings, _ = release.prompts('I')
        out['marker_token_max'] = max(wd.token_count(sp, w7_text.unk_prompt(s)) for s in strings)
        wc.require(out['marker_token_max'] <= max_tokens, 'a marker prompt exceeds %d tokens' % max_tokens)
    wc.require(max(tokens.values()) <= max_tokens, 'a training prompt exceeds max_token_len %d: %s' % (max_tokens, tokens))
    picks = collections.defaultdict(list)
    for i in range(n):
        if len(picks[decisions[i]]) < items:
            picks[decisions[i]].append(i)
    for kind, idx in picks.items():
        for i in idx:
            item = dataset[i]
            env, row = dataset.identity(i)
            wc.require(item['prompt'] == dataset.prompt_for(i, row)[0], '__getitem__(%d) prompt differs (%s)' % (i, kind))
    out['items_loaded'] = {k: v for k, v in picks.items()}
    return out


def check_text_mix_resume(resumed, full, probes=64):
    """A resumed attempt makes exactly the uninterrupted run's choices (they depend only on the global sample index,
    which check_stream_resume already ties to the saved train state)."""
    wc.require(resumed.text_mix == full.text_mix, 'resumed and full-run datasets differ in text_mix')
    step = max(1, (len(resumed) - 1) // probes)
    idx = list(range(min(len(resumed), 2 * resumed.batch_size))) + list(range(0, len(resumed), step))
    for i in idx:
        wc.require(resumed.prompt_condition(i) == full.prompt_condition(resumed.start_sample + i),
                   'resumed sample %d (global %d) has another text_mix decision' % (i, resumed.start_sample + i))
        if resumed.mix_mode == 'wrong' and resumed.prompt_condition(i) == 'wrong':
            env, row = resumed.identity(i)
            wc.require(resumed.prompt_for(i, row)[0] == full.prompt_for(resumed.start_sample + i, row)[0],
                       'resumed sample %d has another donor' % i)
    return {'start_sample': resumed.start_sample, 'probes': len(idx)}


def check_w7_release(release, condition, sp, max_tokens, base_manifest_sha256=None):
    """The w7 table of `condition` is well formed and differs from its base only where it should: every row of an SP-1
    table (I+M-ord / -met / -g2) has the I+M row's instruction and memory narration with only the spatial phrases
    rewritten (same count, no coordinate left); every G2 row is the C row's subgoal with filled slots (or the C text
    itself); I+PM-unk is the marker prompt of the row's instruction. Tokens fit max_token_len. The per-frame equality with
    the simulator replay is the release builder's (build_w7_release.py) and the online audit's (w7_text_audit.py)."""
    wc.require(condition in w7_text.W7, 'not a w7 condition: %s' % condition)
    m = release.manifest
    ext = m.get('extends') or {}
    wc.require(isinstance(ext, dict) and ext.get('manifest_sha256'), 'w7 release has no extends.manifest_sha256')
    if base_manifest_sha256:
        wc.require(ext['manifest_sha256'] == base_manifest_sha256, 'w7 release extends %s, expected %s'
                   % (ext['manifest_sha256'][:16], base_manifest_sha256[:16]))
    wc.require(condition in (m.get('conditions') or []), 'manifest does not declare %s' % condition)
    w_strings, w_index = release.prompts(condition)
    base = {'I+PM-unk': 'I', 'G2': 'C'}.get(condition, 'I+M')
    b_strings, b_index = release.prompts(base)
    pairs = np.unique(np.stack([np.asarray(b_index, np.int64), np.asarray(w_index, np.int64)], 1), axis=0)
    seen, fallback = set(), 0
    mode = (w7_text.W7[condition].get('spatial'))
    for b_i, w_i in pairs:
        got, ref = w_strings[int(w_i)], b_strings[int(b_i)]
        f = w7_text.fields_of(condition, got)
        if condition == 'I+PM-unk':
            wc.require(got == w7_text.unk_prompt(ref), 'I+PM-unk row is not the marker prompt of %r' % ref[:80])
        elif condition == 'G2':
            rf = w7_data.wd.split_prompt(ref.split('\nsubgoal: ', 1)[0])
            c_sub = ref.split('\nsubgoal: ', 1)[1]
            wc.require(f['instruction'] == rf['instruction'], 'G2 instruction differs from C')
            plain = w7_text.g2_plain(f['subgoal'])
            wc.require(plain.casefold() == ' '.join(c_sub.split()).casefold(),
                       'G2 subgoal %r is not the C subgoal %r with filled slots' % (f['subgoal'][:100], c_sub[:100]))
            fallback += f['subgoal'] == c_sub
        else:
            instr, mem = ref.split('\nmemory: ', 1)
            wc.require(f['instruction'] == instr, '%s instruction differs from I+M' % condition)
            wc.require(w7_text.narration(mode, f['memory']) == w7_text.narration('coord', mem),
                       '%s changed more than the spatial phrases: %r vs %r' % (condition, f['memory'][:120], mem[:120]))
            wc.require(not w7_text.SPAN.search(f['memory']) and '<' not in f['memory'],
                       '%s string carries a coordinate: %r' % (condition, f['memory'][:120]))
        seen.add(int(w_i))
    wc.require(len(seen) == len(w_strings), '%s table has unused strings' % condition)
    counts = [wd.token_count(sp, s) for s in w_strings]
    wc.require(max(counts) <= max_tokens, '%s has a %d-token prompt > %d' % (condition, max(counts), max_tokens))
    return {'condition': condition, 'base': base, 'rows': int(len(w_index)), 'unique_strings': len(w_strings),
            'distinct_row_pairs': int(len(pairs)), 'max_tokens': int(max(counts)), 'min_tokens': int(min(counts)),
            'g2_rows_without_slots': fallback if condition == 'G2' else None,
            'extends_manifest_sha256': ext['manifest_sha256']}
