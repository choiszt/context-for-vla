"""R4 fail-fast checks (Context-for-VLA, 2026-11-08, Context-for-VLA). Run inside the training job before
model initialization (train_r4.py, from the job's staged code) and by the dev-host preparation (prepare_r4.py
datacheck, on the NAS release). Every check raises w1_checks.CheckError.

  plan        the staged plan is the one run.json names (sha256), made on the staged release (manifest sha256); every
              planned episode is a training episode of the run subset with the same task / start / frames, and its truth
              progress sequence and transition frames recomputed from the staged I+PM table equal the plan's; every
              planned training episode of the planned tasks is present; every assigned count equals its target; every
              frame of every persistent segment classifies as the segment type (r4_onsets.py's cprog / cmem).
  samples     the first `batches` batches: every prompt keeps the instruction line and the three-line shape; samples of
              unplanned tasks keep the truth text; a planned sample's progress / memory lines classify as the noise
              kind it reports; the sporadic and jitter counts are within 5 sigma (+1) of their expectation; tokens.
  tokens      an upper bound of every prompt the plan can produce (per task: the longest instructions x the longest
              progress values that can be served x the longest memories with the extra entry and every coordinate at
              its largest reachable value) is <= max_token_len.
  resume      a resumed attempt makes exactly the uninterrupted run's choices.
"""
from __future__ import annotations

import collections
import math

import numpy as np

import w1_checks as wc
import w1_data as wd
import r4_data
import r4_noise as rn
from r4_params import cprog, cmem


def check_plan(dataset, tm):
    release = dataset.releases['robomme']
    noise = dataset.noise()  # refuses a plan whose sha256 differs from run.json
    plan = noise.plan
    got = wd.sha_file(release.dir / 'manifest.json')
    wc.require(plan['release']['manifest_sha256'] == got == tm['release_manifest_sha256'],
               'R4 plan release %s / run.json %s / staged %s differ' % (plan['release']['manifest_sha256'][:16],
                                                                      tm['release_manifest_sha256'][:16], got[:16]))
    wc.require(int(plan['seed']) == dataset.seed and plan['subset'] == dataset.subset,
               'R4 plan seed/subset %s/%s != run %s/%s' % (plan['seed'], plan['subset'], dataset.seed, dataset.subset))
    strings, index = release.prompts('I+PM')
    by_id = {e['episode_id']: e for e in release.episodes}
    tasks = set(plan['tasks'])
    want_ids = {e['episode_id'] for e in release.selection('train', dataset.subset) if e['task'] in tasks}
    wc.require(set(plan['episodes']) == want_ids, 'R4 plan episodes != the training episodes of %s (%d vs %d)'
               % (sorted(tasks), len(plan['episodes']), len(want_ids)))
    seg_frames = collections.Counter()
    for eid, ep in plan['episodes'].items():
        e = by_id[eid]
        wc.require((e['task'], e['start'], e['frames']) == (ep['task'], ep['start'], ep['frames']),
                   'R4 plan %s task/start/frames differ from the release' % eid)
        ps, ms = [], []
        for r in range(e['start'], e['end']):
            parts = rn.split3(strings[int(index[r])])
            wc.require(parts is not None, 'R4: %s row %d is not a three-line I+PM prompt' % (eid, r))
            ps.append(parts[1]); ms.append(parts[2])
        seq, trans = [], []
        for k, p in enumerate(ps):
            if p != 'none' and (not seq or seq[-1] != p):
                seq.append(p); trans.append(k)
        wc.require(seq == ep['seq'] and trans == ep['trans'], 'R4 plan %s truth sequence differs from the release' % eid)
        for field in ('progress', 'memory'):
            seg = ep.get(field + '_segment')
            if not seg:
                continue
            wc.require(0 <= seg['a'] < seg['b'] <= ep['frames'], 'R4 plan %s %s segment bounds' % (eid, field))
            n = 0
            for k in range(seg['a'], seg['b']):
                if field == 'progress':
                    p = ps[k]
                    if seg['mode'] == 'one_behind':
                        j = seq.index(p) if p in seq else -1
                        wc.require(j >= 1, 'R4 plan %s lag frame %d without an earlier value' % (eid, k))
                        g = seq[j - 1]
                    else:
                        g = seg['value']
                    c = cprog(g, p, seq)
                else:
                    if ms[k] == 'none':
                        continue
                    g = rn.with_extra(ms[k], seg['extra'], seg['insert_at'])
                    c = cmem(g, ms[k])
                    wc.require(len(rn.highlight_entries(g) or []) == len(rn.highlight_entries(ms[k]) or []) + 1,
                               'R4 plan %s memory frame %d does not take the extra entry' % (eid, k))
                wc.require(c == seg['type'], 'R4 plan %s %s frame %d classifies as %s, segment %s'
                           % (eid, field, k, c, seg['type']))
                n += 1
            wc.require(n > 0, 'R4 plan %s %s segment is empty' % (eid, field))
            seg_frames['%s/%s:%s' % (ep['task'], field, seg['type'])] += n
    assigned = collections.Counter()
    for ep in plan['episodes'].values():
        for field in ('progress', 'memory'):
            seg = ep.get(field + '_segment')
            if seg:
                assigned['%s/%s:%s' % (ep['task'], field, seg['type'])] += 1
    for task, t in plan['tasks'].items():
        for kind, want in t['targets'].items():
            wc.require(assigned['%s/%s' % (task, kind)] == want == t['assigned'][kind],
                       'R4 plan %s %s: %d episodes, target %d' % (task, kind, assigned['%s/%s' % (task, kind)], want))
    return {'plan_sha256': tm['plan_sha256'], 'episodes': len(plan['episodes']), 'tasks': sorted(tasks),
            'segments': dict(assigned), 'segment_frames': dict(seg_frames)}


def worst_coords(memory, max_offset):
    """The memory with every coordinate at its largest reachable value (digit count is the token-relevant part)."""
    return rn.SPAN.sub(lambda m: '<%d, %d>' % (rn.clamp(int(m.group(1)) + max_offset),
                                              rn.clamp(int(m.group(2)) + max_offset)), memory)


def token_bound(dataset, sp, top=(5, 10, 20)):
    """Per planned task: the exact token count of every combination of its top instructions x progress values x memories
    by own token count (memories with the extra entry and worst coordinates)."""
    release = dataset.releases['robomme']
    noise = dataset.noise()
    plan = noise.plan
    strings, index = release.prompts('I+PM')
    out = {}
    for task, t in plan['tasks'].items():
        instr, progress, memory = set(), set(t['vocab']) | {'none'}, set()
        extra = []
        for eid, ep in plan['episodes'].items():
            if ep['task'] != task:
                continue
            for field in ('progress', 'memory'):
                seg = ep.get(field + '_segment')
                if seg and field == 'progress' and seg.get('value') is not None:
                    progress.add(seg['value'])
                if seg and field == 'memory':
                    extra.append((ep, seg))
        rows = set()
        for e in release.selection('train', dataset.subset):
            if e['task'] == task:
                rows.update(int(i) for i in np.unique(np.asarray(index[e['start']:e['end']])))
                instr.add(e['instruction'])
        for i in rows:
            parts = rn.split3(strings[i])
            memory.add(parts[2])
        for ep, seg in extra:
            for r in range(ep['start'] + seg['a'], ep['start'] + seg['b']):
                m = rn.split3(strings[int(index[r])])[2]
                if m != 'none':
                    memory.add(rn.with_extra(m, seg['extra'], seg['insert_at']))
        offs = [abs(int(x)) for k in (t.get('offsets') or {}) for x in k.split(',')]
        mo = max(offs) if offs else 0
        if mo:
            memory = {worst_coords(m, mo) for m in memory} | memory
        ti = sorted(instr, key=lambda s: -wd.token_count(sp, s))[:top[0]]
        tp = sorted(progress, key=lambda s: -wd.token_count(sp, 'progress: ' + s))[:top[1]]
        tm_ = sorted(memory, key=lambda s: -wd.token_count(sp, 'memory: ' + s))[:top[2]]
        out[task] = max(wd.token_count(sp, rn.join3(a, b, c)) for a in ti for b in tp for c in tm_)
    return out


def _expected_sporadic(noise, ep_id, p, seq):
    rates = noise.tasks[noise.episodes[ep_id]['task']]['sporadic']
    if p == 'none':
        cands = ['spurious'] if seq else []
    else:
        j = seq.index(p)
        cands = (['lag'] if j >= 1 else []) + (['lead'] if j <= len(seq) - 2 else []) + ['missing'] + \
                (['other'] if noise.outside(ep_id) else [])
    return min(1.0, sum(float(rates.get(c) or 0) for c in cands))


def check_text_mix(dataset, tm, sp, max_tokens, batches=64, items=3):
    tm = r4_data.validate_text_mix(tm, dataset.seed)
    wc.require(isinstance(dataset, r4_data.R4Dataset) and dataset.text_mix == tm,
               'the training dataset does not apply the run\'s R4 text_mix')
    wc.require(dataset.start_sample == 0, 'check_text_mix needs the full-run dataset')
    wc.require(int(tm['sample_count']) == len(dataset), 'text_mix sample_count %s != run stream length %d'
               % (tm['sample_count'], len(dataset)))
    out = {'plan': check_plan(dataset, tm)}
    release = dataset.releases['robomme']
    noise = dataset.noise()
    n = min(len(dataset), batches * dataset.batch_size)
    kinds = collections.Counter()
    spor_obs = spor_exp = spor_var = 0.0
    jit_obs = jit_exp = jit_var = 0.0
    tokens = 0
    picks = collections.defaultdict(list)
    for i in range(n):
        env, row = dataset.identity(i)
        own = release.prompt('I+PM', row)
        text, info = dataset.prompt_for(i, row, own)
        a, b = rn.split3(text), rn.split3(own)
        wc.require(a is not None and b is not None and a[0] == b[0], 'sample %d: shape or instruction changed' % i)
        if not info['planned']:
            wc.require(text == own, 'sample %d: an unplanned task changed its text' % i)
            kinds['unplanned'] += 1
            continue
        e = release.episodes[release.episode_index_of_row(row)]
        ep = noise.episodes[e['episode_id']]
        seq = ep['seq']
        pk, mk = info['progress'], info['memory']
        if pk == 'exact':
            wc.require(a[1] == b[1], 'sample %d: progress changed without a decision' % i)
        else:
            wc.require(cprog(a[1], b[1], seq) == pk.split(':')[1], 'sample %d: progress %r vs truth %r is not %s'
                       % (i, a[1][:60], b[1][:60], pk))
        if pk == 'exact' or pk.startswith('sporadic:'):
            q = _expected_sporadic(noise, e['episode_id'], b[1], seq)
            spor_exp += q
            spor_var += q * (1 - q)
            spor_obs += pk.startswith('sporadic:')
        if mk == 'exact':
            wc.require(a[2] == b[2], 'sample %d: memory changed without a decision' % i)
        elif mk == 'jitter':
            wc.require(cmem(a[2], b[2]) == 'coords', 'sample %d: jittered memory is not a coordinate change' % i)
        else:
            wc.require(cmem(a[2], b[2]) == 'other' and len(rn.highlight_entries(rn.SPAN.sub('<0, 0>', a[2])) or []) ==
                       len(rn.highlight_entries(rn.SPAN.sub('<0, 0>', b[2])) or []) + 1,
                       'sample %d: memory segment did not add exactly one entry' % i)
        if rn.SPAN.search(b[2]) and mk != 'segment:other':
            q = float(noise.tasks[ep['task']]['jitter_rate'] or 0)
            jit_exp += q
            jit_var += q * (1 - q)
            jit_obs += mk == 'jitter'
        kinds['%s|%s' % (pk, mk)] += 1
        if len(picks[pk]) < items:
            picks[pk].append(i)
        if i < 4 * dataset.batch_size:
            tokens = max(tokens, wd.token_count(sp, text))
    for name, obs, exp, var in (('sporadic', spor_obs, spor_exp, spor_var), ('jitter', jit_obs, jit_exp, jit_var)):
        tol = 5 * math.sqrt(var) + 1
        wc.require(abs(obs - exp) <= tol, '%s count %d over the first %d samples, expected %.1f +- %.1f'
                   % (name, obs, n, exp, tol))
    out['samples'] = {'checked': n, 'kinds': dict(kinds), 'sporadic': [int(spor_obs), round(spor_exp, 1)],
                      'jitter': [int(jit_obs), round(jit_exp, 1)], 'tokens_first_4_batches': tokens}
    bound = token_bound(dataset, sp)
    out['token_bound'] = bound
    wc.require(max(bound.values()) <= max_tokens and tokens <= max_tokens,
               'an R4 prompt can reach %d tokens > max_token_len %d' % (max(max(bound.values()), tokens), max_tokens))
    for kind, idx in picks.items():
        for i in idx:
            item = dataset[i]
            env, row = dataset.identity(i)
            wc.require(item['prompt'] == dataset.prompt_for(i, row)[0], '__getitem__(%d) prompt differs (%s)' % (i, kind))
    out['items_loaded'] = {k: v for k, v in picks.items()}
    return out


def check_text_mix_resume(resumed, full, probes=64):
    """A resumed attempt makes exactly the uninterrupted run's choices (they depend only on the global sample index and
    the row, which check_stream_resume already ties to the saved train state)."""
    wc.require(resumed.text_mix == full.text_mix, 'resumed and full-run datasets differ in text_mix')
    step = max(1, (len(resumed) - 1) // probes)
    idx = list(range(min(len(resumed), 2 * resumed.batch_size))) + list(range(0, len(resumed), step))
    for i in idx:
        env, row = resumed.identity(i)
        wc.require(resumed.prompt_for(i, row)[0] == full.prompt_for(resumed.start_sample + i, row)[0],
                   'resumed sample %d (global %d) has another R4 text' % (i, resumed.start_sample + i))
    return {'start_sample': resumed.start_sample, 'probes': len(idx)}
