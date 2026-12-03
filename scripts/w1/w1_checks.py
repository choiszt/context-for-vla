"""Fail-fast checks for Wave-1 training (run inside every training job before model initialization).

Every check raises CheckError with a specific message; callers exit non-zero and free the GPUs. The same
functions run in the CPU verification (cpu_verify_w1.py) and in the group builder's dry run.
"""
from __future__ import annotations

import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import json
import math
from pathlib import Path

import numpy as np

import w1_data as wd


class CheckError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise CheckError(message)


# ------------------------------------------------------------------------------------------ release


def check_release(release, subset, sp, conditions=wd.CONDITIONS, sample_frames=400, require_alignment=True,
                  min_consistency=0.98, check_files=True, max_tokens=None):
    """Structure, arrays, token lengths, prompt templates, causality proxies and data presence of one release."""
    env = release.env
    spec = wd.ENV_SPEC[env]
    manifest = release.manifest
    out = {'env': env, 'release': manifest.get('release'), 'subset': subset}
    out['layout'] = release.validate_layout()
    # A text-extension release's manifest lists its new conditions either inside the same 'conditions' array as
    # the base ones (RoboMME) or in a separate list next to a 'conditions' that stays just the base 5, under
    # either of two observed key names (RoboCasa: 'new_conditions'; RoboMME's own separate field, unused here
    # since its 'conditions' already includes them, is 'conditions_new') -- declared in either place counts.
    declared = set(manifest.get('conditions', [])) | set(manifest.get('conditions_new') or []) \
        | set(manifest.get('new_conditions') or [])
    missing = [c for c in conditions if c not in declared]
    require(not missing, '%s manifest lacks conditions %s' % (env, missing))
    train = release.selection('train', subset)
    counts = manifest.get('subset_counts', {}).get(subset, {})
    require(counts.get('episodes') == len(train) and counts.get('frames') == sum(e['frames'] for e in train),
            '%s subset %s counts differ from manifest: %s vs %d/%d' % (env, subset, counts, len(train),
                                                                       sum(e['frames'] for e in train)))
    per_task_val = {}
    for e in release.episodes:
        if e['role'] == 'validation':
            per_task_val[e['task']] = per_task_val.get(e['task'], 0) + 1
    tasks = sorted({e['task'] for e in release.episodes})
    expected_val = manifest.get('validation_per_task', 5)
    require(all(per_task_val.get(t, 0) == expected_val for t in tasks),
            '%s validation episodes per task != %s: %s' % (env, expected_val, per_task_val))
    require(all(any(e['task'] == t for e in train) for t in tasks), '%s: a task has no %s episodes' % (env, subset))
    if subset != 'd100':
        big = {e['episode_id'] for e in release.selection('train', 'd100')}
        require(all(e['episode_id'] in big for e in train), '%s: %s is not nested in d100' % (env, subset))
    out['tasks'], out['train_episodes'], out['train_frames'] = len(tasks), len(train), sum(e['frames'] for e in train)

    arrays = release.arrays()
    require(arrays['state'].shape == (release.frames, spec['state_dim']),
            '%s state.npy shape %s' % (env, arrays['state'].shape))
    require(arrays['actions'].shape == (release.frames, spec['action_dim']),
            '%s actions.npy shape %s' % (env, arrays['actions'].shape))
    for name in ('state', 'actions'):
        for begin in range(0, release.frames, 1_000_000):
            require(np.isfinite(np.asarray(arrays[name][begin:begin + 1_000_000])).all(),
                    '%s %s has non-finite values near row %d' % (env, name, begin))

    tables, lengths = {}, {}
    for cond in conditions:
        strings, index = release.prompts(cond)
        require(index.shape == (release.frames,), '%s prompts-%s.npy length %s != %d frames'
                % (env, cond, index.shape, release.frames))
        require(np.issubdtype(index.dtype, np.integer) and int(index.min()) >= 0 and int(index.max()) < len(strings),
                '%s prompts-%s.npy indexes outside its string table' % (env, cond))
        counts_tok = np.asarray([wd.token_count(sp, s) for s in strings], dtype=np.int64)
        tables[cond], lengths[cond] = (strings, np.asarray(index)), counts_tok
        audit = manifest.get('token_audit', {}).get(cond, {})
        out.setdefault('tokens', {})[cond] = {'max': int(counts_tok.max()), 'unique_strings': len(strings),
                                              'manifest_max': audit.get('max_tokens')}
        limit = max_tokens or wd.MAX_TOKEN_LEN  # the run's max_token_len (per mode)
        require(int(counts_tok.max()) <= limit, '%s %s has a %d-token prompt > %d (would be truncated)'
                % (env, cond, int(counts_tok.max()), limit))
        require(audit.get('max_tokens') is None or audit['max_tokens'] <= limit,
                '%s manifest token audit exceeds the cap %d for %s' % (env, limit, cond))

    # Every frame shares the native instruction as line 0 across conditions; I is exactly the instruction.
    rng = np.random.default_rng(20260929)
    rows = set(int(r) for r in rng.integers(0, release.frames, size=min(sample_frames, release.frames)))
    rows |= {int(e['start']) for e in release.episodes[::max(1, len(release.episodes) // 200)]}
    first_rows = {int(e['start']) for e in release.episodes}
    for row in sorted(rows):
        episode = release.episodes[release.episode_index_of_row(row)]
        # This block's template-shape checks (extra-lines, the 'expect' map, I+PM vs I+P/I+M consistency) are
        # specific to the 5 original conditions' "instruction / progress: .. / memory: .." shape. W2-text
        # conditions (D0/D25/D50/D100/C/C+PM/I+PM-KV) have their own, different shapes (e.g. a 'subgoal:' line,
        # or 'progress=' with no space) and their own dedicated checks in robomme_w2_checks.py; they are excluded
        # here rather than made to fit a template that does not describe them, so 'expect[c]' below never sees a
        # condition it has no entry for. Conditions in wd.CONDITIONS (the only ones W1/W2 ever pass) are unaffected.
        parsed = {c: wd.split_prompt(tables[c][0][tables[c][1][row]]) for c in conditions if c in wd.CONDITIONS}
        for c, p in parsed.items():
            require(p['instruction'] == episode['instruction'], '%s %s row %d: line 0 is not the instruction'
                    % (env, c, row))
            require(not p['extra'], '%s %s row %d: unexpected lines %s' % (env, c, row, p['extra']))
        expect = {'I': [], 'I+P': ['progress'], 'I+M': ['memory'], 'I+PM': ['progress', 'memory'],
                  'N': ['progress', 'memory']}
        for c, p in parsed.items():
            require(p['order'] == expect[c], '%s %s row %d: fields %s, expected %s' % (env, c, row, p['order'], expect[c]))
        if {'I+P', 'I+PM'} <= set(parsed):
            require(parsed['I+PM']['progress'] == parsed['I+P']['progress'],
                    '%s row %d: I+PM progress differs from I+P' % (env, row))
        if {'I+M', 'I+PM'} <= set(parsed):
            require(parsed['I+PM']['memory'] == parsed['I+M']['memory'], '%s row %d: I+PM memory differs from I+M'
                    % (env, row))
    out['template_rows_checked'] = len(rows)
    # Causality proxy on every episode: nothing is done yet at its first frame.
    for cond in ('I+P', 'I+PM'):
        if cond in conditions:
            strings, index = tables[cond]
            for start in sorted(first_rows):
                progress = wd.split_prompt(strings[index[start]])['progress']
                require(progress == 'none', '%s %s row %d: progress at the first frame of an episode is %r'
                        % (env, cond, start, progress))

    # N carries no information: constant within every episode, and every episode's N is as long as the task's
    # longest I+PM (+-1 token), so neither its content nor its length says anything about the frame.
    if 'N' in conditions:
        n_index = tables['N'][1]
        n_len, per_task_pm = {}, {}
        for e in release.episodes:
            values = np.unique(n_index[e['start']:e['end']])
            require(len(values) == 1, '%s N varies within episode %s' % (env, e['episode_id']))
            n_len[e['episode_id']] = (e['task'], int(lengths['N'][values[0]]))
            if 'I+PM' in conditions:
                pm = lengths['I+PM'][np.unique(tables['I+PM'][1][e['start']:e['end']])]
                per_task_pm[e['task']] = max(per_task_pm.get(e['task'], 0), int(pm.max()))
        if per_task_pm:
            worst = max(abs(n - per_task_pm[task]) for task, n in n_len.values())
            require(worst <= 1, '%s N length differs from the task\'s longest I+PM by %d tokens' % (env, worst))
            out['n_length_max_abs_diff'] = worst

    audit = manifest.get('consistency_audit') or {}
    agreement = audit.get('agreement')
    require(agreement is not None and agreement >= min_consistency,
            '%s consistency audit %r below %.2f (online replay vs offline text)' % (env, agreement, min_consistency))
    out['consistency_agreement'] = agreement

    if check_files:
        require(release.data_root is not None, '%s: no data root given' % env)
        absent = [p for e in train for p in release.data_paths(e) if not (release.data_root / p).is_file()]
        require(not absent, '%s: %d training data files missing locally, e.g. %s' % (env, len(absent), absent[:2]))
        out['data_files_checked'] = sum(len(release.data_paths(e)) for e in train)
        out['frame_counts_checked'] = check_frame_counts(release, train)
    if require_alignment or (release.dir / 'alignment-sample.json').is_file():
        out['alignment'] = check_alignment_sample(release, conditions, decode_images=check_files)
    return out


def check_frame_counts(release, episodes, threads=8):
    """Every training episode's image sources hold at least its rows (RoboCasa: all three mp4 streams, from
    container metadata; RoboMME: both HDF5 image datasets exactly), so no loader worker can hit a missing
    frame mid-run. Runs on the staged local copies."""
    from concurrent.futures import ThreadPoolExecutor

    def one(e):
        if release.env == 'robocasa':
            need = e['frames'] + int(e.get('video_frame_offset', 0))
            counts = {cam: wd.video_frame_count(release.data_root / rel) for cam, rel in e['videos'].items()}
            return e['episode_id'], all(n >= need for n in counts.values()), counts
        import h5py
        with h5py.File(release.data_root / e['h5'], 'r') as f:
            counts = {cam: len(f[key]) for cam, key in release.h5_keys.items()}
        return e['episode_id'], all(n == e['frames'] for n in counts.values()), counts

    with ThreadPoolExecutor(max_workers=threads) as pool:
        results = list(pool.map(one, episodes))
    bad = [(i, c) for i, ok, c in results if not ok]
    require(not bad, '%s: %d episodes have fewer image frames than rows, e.g. %s' % (release.env, len(bad), bad[:2]))
    return len(results)


def check_alignment_sample(release, conditions=wd.CONDITIONS, decode_images=True, atol_state=1e-4, tol_image=2.0):
    """Rows the release producer re-generated online by replay: text, sim state and image must match the
    staged tables row for row (catches shifted rows between prompts, arrays and frames, channel swaps and
    stale tables). A row whose online text legitimately differs from the offline table (the consistency audit
    is < 100%) carries "texts_equal_offline": false and is checked for state and image only; every training
    task still needs one text-checked row.

    A condition absent from every row's 'texts' (2026-09-30: a W2-text run whose alignment-sample.json is a
    text-extension release's own, e.g. RoboCasa's, which for a condition may be an unextended symlink to the
    base release's sample -- its new conditions were never added to 'texts') is skipped for the text-equality
    and text_checked-coverage requirements for that condition only; state and image are still checked for every
    row regardless. This has no effect when every row already carries every requested condition (true for every
    base W1/W2 release and for RoboMME's self-contained text-extension release), so base behavior is unchanged.
    Likewise a row with no 'state' at all (a release's own differently-shaped audit file, not meant for this
    check) skips the state comparison for that row rather than raising -- 2026-09-30, see RoboCasa's
    alignment-sample-w2.json, which this function is no longer pointed at but which a future release might be."""
    path = release.dir / 'alignment-sample.json'
    require(path.is_file(), '%s: alignment-sample.json missing from the release' % release.env)
    sample = json.loads(path.read_text())
    rows = sample.get('rows', [])
    require(rows, '%s: empty alignment sample' % release.env)
    conditions_in_sample = {c for c in conditions if any(c in r.get('texts', {}) for r in rows)}
    conditions_absent = sorted(c for c in conditions if c not in conditions_in_sample)
    covered, text_checked = set(), set()
    arrays = release.arrays()
    worst_state, worst_image = 0.0, 0.0
    for r in rows:
        row = int(r['row'])
        episode = release.episodes[release.episode_index_of_row(row)]
        require(str(episode['episode_id']) == str(r['episode_id']) and row - episode['start'] == int(r['frame']),
                '%s alignment row %d maps to %s frame %d, sample says %s frame %s' % (
                    release.env, row, episode['episode_id'], row - episode['start'], r['episode_id'], r['frame']))
        if conditions_in_sample and r.get('texts_equal_offline', True):
            for cond in conditions_in_sample:
                require(release.prompt(cond, row) == r['texts'][cond], '%s alignment row %d: %s text differs'
                        % (release.env, row, cond))
            text_checked.add(episode['task'])
        if 'state' in r:
            diff = float(np.max(np.abs(np.asarray(arrays['state'][row], np.float64) - np.asarray(r['state']))))
            worst_state = max(worst_state, diff)
            require(diff <= atol_state, '%s alignment row %d: state differs by %.2e' % (release.env, row, diff))
        if decode_images and r.get('image_mean_rgb'):
            images = release.images(row)
            for cam, mean in r['image_mean_rgb'].items():
                got = images[wd.normalize_camera(cam)].reshape(-1, 3).mean(0)
                d = float(np.max(np.abs(got - np.asarray(mean))))
                worst_image = max(worst_image, d)
                require(d <= tol_image, '%s alignment row %d: %s mean RGB differs by %.2f' % (release.env, row, cam, d))
        covered.add(episode['task'])
    tasks = {e['task'] for e in release.episodes if e['role'] == 'train'}
    require(tasks <= covered, '%s alignment sample misses tasks %s' % (release.env, sorted(tasks - covered)[:5]))
    if conditions_in_sample:
        require(tasks <= text_checked, '%s alignment sample has no text-checked row for tasks %s'
                % (release.env, sorted(tasks - text_checked)[:5]))
    return {'rows': len(rows), 'text_checked_rows': sum(bool(r.get('texts_equal_offline', True)) for r in rows),
            'tasks': len(covered), 'max_state_abs_diff': worst_state, 'max_image_mean_abs_diff': worst_image,
            'images_decoded': bool(decode_images), 'conditions_not_in_sample': conditions_absent}


# --------------------------------------------------------------------------------------------- norm


def check_norm(norm_root, releases, subset):
    out = {}
    for env, release in releases.items():
        directory = Path(norm_root) / wd.norm_dir_name(env, subset)
        require((directory / 'norm_stats.json').is_file() and (directory / 'norm_info.json').is_file(),
                'Norm stats missing for %s/%s in %s' % (env, subset, norm_root))
        stats = json.loads((directory / 'norm_stats.json').read_text())['norm_stats']
        info = json.loads((directory / 'norm_info.json').read_text())
        spec = wd.ENV_SPEC[env]
        kind = wd.NORM_TYPES[env]
        require(info.get('version') == wd.NORM_VERSION, '%s norm version %r' % (env, info.get('version')))
        require(info.get('normalization') == kind, '%s norm stats are %r, W1 uses %r' % (env, info.get('normalization'), kind))
        if release.manifest.get('extends') is None:
            # A base W1/W2 release (never has 'extends'): norm stats must match it exactly, as always.
            require(info.get('release_manifest_sha256') == wd.sha_file(release.dir / 'manifest.json'),
                    '%s norm stats were computed from a different release' % env)
        # else: release.dir is a text-extension release (2026-09-30) -- intentionally a different manifest from
        # the base release the norm stats were computed from (state/actions are unaffected by which condition
        # texts are staged, so the same, unchanged norm archive is reused). prepare_w1_wave1.py already checked
        # this release's 'extends'/'reused_from_w1' record against the loaded base release at prepare time; this
        # exact-manifest-sha256 match does not apply to it (release.dir is never the base release here).
        fields = ('mean', 'std', 'q01', 'q99') if kind == 'quantile' else ('mean', 'std')
        for key, dim in (('state', spec['state_dim']), ('actions', spec['action_dim'])):
            for field in fields:
                vec = stats[key].get(field)
                require(vec is not None and len(vec) == dim and all(math.isfinite(v) for v in vec),
                        '%s norm %s.%s is not a finite %d-vector' % (env, key, field, dim))
            if kind == 'quantile':
                low, high = np.asarray(info['min'][key]), np.asarray(info['max'][key])
                q01, q99 = np.asarray(stats[key]['q01']), np.asarray(stats[key]['q99'])
                varying = high - low > 1e-4
                require(np.all(q99[varying] - q01[varying] >= 1e-4), '%s norm %s has a collapsed quantile range' % (env, key))
            else:
                require(stats[key].get('q01') is None and stats[key].get('q99') is None,
                        '%s is z-score normalized but its norm stats carry quantiles' % env)
                require(min(stats[key]['std']) >= 0, '%s norm %s has a negative std' % (env, key))
        out[env] = {'normalization': kind, 'guarded_dims': info['guarded_dims'] if kind == 'quantile' else None,
                    'train_rows': info['train_rows']}
    return out


def check_stream_resume(record, resumed, full, resume_step, probes=64):
    """A resumed attempt continues the sample stream exactly where the saved train state stopped: the stream
    record written at save time and the resumed dataset agree on configuration, start sample, the next batch's
    identities, and sample-by-sample identities against the full-run stream."""
    require(record.get('version') == wd.STREAM_POSITION_VERSION, 'Unknown stream record %r' % record.get('version'))
    require(record['saved_loop_step'] == resume_step and record['train_state_step'] == resume_step + 1,
            'Stream record is for step %s, resuming from %s' % (record['saved_loop_step'], resume_step))
    for key, value in (('mode', resumed.mode), ('subset', resumed.subset), ('seed', resumed.seed),
                       ('batch_size', resumed.batch_size), ('stream_version', wd.STREAM_VERSION)):
        require(record[key] == value, 'Stream record %s=%r, run has %r' % (key, record[key], value))
    require(resumed.start_sample == record['next_sample_index'] == (resume_step + 1) * resumed.batch_size,
            'Resumed stream starts at sample %d, the saved state expects %d' % (resumed.start_sample, record['next_sample_index']))
    require(wd.batch_identity_sha(resumed, 0) == record['next_batch_identities_sha256'],
            'The first resumed batch differs from the batch the saved state expects next')
    step = max(1, (len(resumed) - 1) // probes)
    for i in list(range(min(len(resumed), 2 * resumed.batch_size))) + list(range(0, len(resumed), step)):
        require(resumed.identity(i) == full.identity(resumed.start_sample + i),
                'Resumed sample %d differs from full-run sample %d' % (i, resumed.start_sample + i))
    return {'resume_step': resume_step, 'next_batch_index': record['next_batch_index'],
            'next_sample_index': record['next_sample_index'], 'next_batch_sha256': record['next_batch_identities_sha256'],
            'probes': min(len(resumed), 2 * resumed.batch_size) + len(range(0, len(resumed), step))}


# ------------------------------------------------------------------------------------------- stream


def check_stream(dataset, expected_fingerprint=None, batches=64):
    """Fingerprint, exact 1:1 mixing per batch and per-environment task balance on the first batches."""
    fingerprint = wd.stream_fingerprint(dataset)
    if expected_fingerprint is not None:
        require(fingerprint == expected_fingerprint, 'Sample stream fingerprint %s != expected %s (release, code '
                'or stream parameters differ from preparation)' % (fingerprint[:16], expected_fingerprint[:16]))
    b = dataset.batch_size
    n = min(batches, len(dataset) // b)
    envs = dataset.envs
    totals = {env: {} for env in envs}
    worst_batch = 0
    for batch in range(n):
        counts = {env: {} for env in envs}
        for i in range(batch * b, (batch + 1) * b):
            env, position = dataset.locate(i)
            task, _ = dataset.streams[env].locate(position)
            counts[env][task] = counts[env].get(task, 0) + 1
            totals[env][task] = totals[env].get(task, 0) + 1
        sizes = {env: sum(c.values()) for env, c in counts.items()}
        want = b // len(envs)
        require(all(v == want for v in sizes.values()), 'Batch %d environment mix %s, expected %d each'
                % (batch, sizes, want))
        for env, c in counts.items():
            per_task = [c.get(t, 0) for t in range(len(dataset.streams[env].tasks))]
            worst_batch = max(worst_batch, max(per_task) - min(per_task))
    require(worst_batch <= 2, 'Task balance within a batch deviates by %d samples' % worst_batch)
    spread = {env: max(t.values()) - min(t.values()) for env, t in totals.items()}
    require(all(v <= 2 for v in spread.values()), 'Task balance over %d batches deviates: %s' % (n, spread))
    return {'fingerprint': fingerprint, 'batches_checked': n, 'env_share_per_batch': {e: b // len(envs) for e in envs},
            'max_task_imbalance_per_batch': worst_batch, 'task_draws_first_batches': {
                env: {dataset.streams[env].tasks[t]: c for t, c in sorted(tt.items())} for env, tt in totals.items()}}


def check_joint_prefix(joint, singles, positions=2048):
    """Joint mode's per-environment sub-stream is exactly the single-environment stream (same order)."""
    for env, single in singles.items():
        for k in range(positions):
            require(joint.streams[env].locate(k) == single.streams[env].locate(k),
                    'Joint %s stream differs from the single-environment stream at position %d' % (env, k))
    # Joint step s consumes positions < s*B/2 of each environment.
    b = joint.batch_size
    seen = {}
    for i in range(4 * b):
        env, position = joint.locate(i)
        seen.setdefault(env, []).append(position)
    require(all(sorted(v) == list(range(len(v))) for v in seen.values()), 'Joint positions are not a prefix')
    return {'positions_compared': positions}


def check_condition_invariance(make_dataset, conditions, run_condition, indices, full_items=6):
    """Datasets that differ only in the condition map every index to the same frame; the loaded images,
    state and action targets are identical and only the prompt differs."""
    datasets = {c: make_dataset(c) for c in conditions}
    base = datasets[conditions[0]]
    for i in indices:
        ident = base.identity(i)
        for c, ds in datasets.items():
            require(ds.identity(i) == ident, 'Condition %s maps index %d to %s, %s maps it to %s'
                    % (c, i, ds.identity(i), conditions[0], ident))
    other = 'I' if run_condition != 'I' else 'I+PM'
    loaded = 0
    for i in list(indices)[:full_items]:
        a, b = datasets[run_condition][i], datasets[other][i]
        require(a['env'] == b['env'] and np.array_equal(a['state'], b['state'])
                and np.array_equal(a['actions'], b['actions']), 'Arrays differ between conditions at index %d' % i)
        require(sorted(a['images']) == sorted(b['images']) and all(np.array_equal(a['images'][k], b['images'][k])
                                                                   for k in a['images']),
                'Images differ between conditions at index %d' % i)
        loaded += 1
    return {'conditions': list(conditions), 'indices_compared': len(indices), 'full_items_compared': loaded,
            'compared_against': other}


def main():
    """CLI: the in-job release checks on one W1 release, on CPU (dev host), before anything is submitted."""
    import argparse
    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument('--release', type=Path, required=True)
    p.add_argument('--env', choices=wd.ENVS, required=True)
    p.add_argument('--data-root', type=Path, help='default: the manifest data_root, else the release directory')
    p.add_argument('--subset', default='d100', choices=wd.SUBSETS)
    p.add_argument('--tokenizer', type=Path,
                   default=Path(('$CVLA_ROOT/cache/big_vision/paligemma_tokenizer.model').replace("$CVLA_ROOT", CVLA_ROOT)))
    p.add_argument('--no-files', action='store_true', help='skip data-file presence, frame counts and image decoding')
    a = p.parse_args()
    import sentencepiece
    sp = sentencepiece.SentencePieceProcessor(model_file=str(a.tokenizer))
    manifest = json.loads((a.release / 'manifest.json').read_text())
    release = wd.EnvRelease(a.release, a.env, a.data_root or Path(manifest.get('data_root') or a.release))
    result = check_release(release, a.subset, sp, check_files=not a.no_files)
    print(json.dumps(result, indent=1, default=str))
    print('W1_RELEASE_CHECK_PASS %s %s' % (a.env, release.manifest.get('release')), flush=True)


if __name__ == '__main__':
    main()
