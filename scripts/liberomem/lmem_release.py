#!/usr/bin/env python3
"""Pack the LIBERO-Mem text release from the re-rendered corpus (Context-for-VLA, 2026-11-01;
a project note). CPU only; the output directory is immutable.

Layout = the LIBERO ladder release (scripts/prepare_ladder_dataset.py), so the pi0.5 loader (scripts/ladder_dataset.py),
its staging (prepare_ladder_u1.prepare) and the GR00T converter (scripts/groot/convert_libero_ladder.py) read it
unchanged: episodes.json (role, subsets, start / end rows, h5 path under the corpus), state.npy (N, 8), actions.npy
(N, 7), prompts-<L>.{npy,json} per level, norm-<subset>/norm_stats.json (training frames of the subset only, actions
over 10-step windows repeating the last action), files.json (sha256 of every corpus HDF5), manifest.json. Images stay in
the corpus HDF5 (image[t, view], view 0 agentview, 1 wrist, 256 x 256, flipped at generation).

Levels: I / I+P / I+M / I+PM (lmem_text: C[0] / C[0,5] / C[0,6]_F[P2] / C[0,5,6]_F[P2]) and byte-identical aliases: L3 = I
(the ladder's own C[0] id, the GR00T converter's default level) and IP / IM / IPM = I+P / I+M / I+PM (the GR00T run
slugs: prepare_groot_runs finds views/<slug>-<subset>, the converter names views <level>-<subset>). Every level uses the
same episodes, frames and sampling; only the prompt differs.
Split (the paper's): per task the first 100 raw demos are the training pool, the last 20 (the evaluation initial states)
are 'validation' (validation loss only, never training or normalisation). Only episodes whose replay completed the
task (receipt success) are eligible. Subsets d100 / d050 / d025 / d010 of the training pool are nested prefixes of a
hashed order per task (seed 'libero-mem-20261101').
Gate: --audit <lmem_audit.py result JSON over the same corpus and text code> must have every check 'pass' (or 'info');
the manifest then records release_gate = {observability_audit: 'pass', audit sha256, its corpus / code identity}. Without
--audit the gate is 'pending' and nothing may train on the release.
Usage (dev host; the policy runtime has sentencepiece): /tmp/context-vla-runtime-20260918/policy/bin/python -I scripts/liberomem/lmem_release.py --corpus datasets/libero-mem-corpus/20261101-v1 \
  --tokenizer cache/big_vision/paligemma_tokenizer.model --output datasets/libero-mem-release-20261101-v1
"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lmem_text as T  # noqa: E402

SPLIT_SEED = 'libero-mem-20261101'
TRAIN_POOL = 100                       # raw demos 1..100 per task; 101..120 are the evaluation initial states
SUBSETS = {'d100': 1.0, 'd050': 0.5, 'd025': 0.25, 'd010': 0.1}
HORIZON = 10
MAX_TOKENS = 200
LEVELS = ('I', 'I+P', 'I+M', 'I+PM', 'L3', 'IP', 'IM', 'IPM')
ALIAS = {'L3': 'I', 'IP': 'I+P', 'IM': 'I+M', 'IPM': 'I+PM'}


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(16 << 20), b''):
            h.update(b)
    return h.hexdigest()


def order_key(eid):
    return hashlib.sha256(('%s:%d' % (SPLIT_SEED, eid)).encode()).hexdigest()


def stats(values):
    import numpy as np
    return {'mean': values.mean(0).tolist(), 'std': values.std(0).tolist(),
            'q01': np.quantile(values, 0.01, axis=0).tolist(), 'q99': np.quantile(values, 0.99, axis=0).tolist()}


def exclusion_reason(r):
    """Why a corpus episode is not eligible, from its receipt (lmem_corpus.py)."""
    rec = {'task_no': r['task_no'], 'demo': r['demo'], 'host': r.get('host'), 'subgoals': r['subgoals'],
           'goal_len': r['goal_len'], 'recorded_frames': r.get('recorded_frames'), 'first_done': r['first_done']}
    if r['subgoals'] < r['goal_len']:
        rec['reason'] = 'final subgoal never registered (its predicate lost in the stop tail)'
    elif r['overshot']:
        rec['reason'] = 'overshoot in the stop tail (final predicate false for > 5 ticks after completion)'
    else:
        rec['reason'] = 'final predicate false at the last step (completed, not yet overshot)'
    return rec


def gate(audit_path, corpus):
    if audit_path is None:
        return {'observability_audit': 'pending'}
    res = json.loads(audit_path.read_text())
    bad = [r for r in res['results'] if r['status'] not in ('pass', 'info')]
    meta = res['meta']
    if bad:
        raise SystemExit('observability audit has failing checks: %s' % [(r['task'], r['check'], r['field']) for r in bad[:8]])
    if meta.get('corpus_identity_sha256') != sha_file(corpus / 'identity.json'):
        raise SystemExit('audit ran on another corpus')
    if meta.get('lmem_text_sha256') != T.module_sha256():
        raise SystemExit('audit ran with another lmem_text.py')
    return {'observability_audit': 'pass', 'audit': str(audit_path.resolve()), 'audit_sha256': sha_file(audit_path),
            'checks': len(res['results']), 'episodes': meta.get('episodes')}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--corpus', type=Path, required=True)
    p.add_argument('--tokenizer', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--hash-workers', type=int, default=8)
    p.add_argument('--audit', type=Path, help='lmem_audit.py result JSON (all checks pass) -> release gate pass')
    p.add_argument('--min-train', type=int, default=10, help='refuse a task with fewer eligible training episodes')
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit('immutable release exists; choose a new version: %s' % a.output)
    import h5py
    import numpy as np
    import sentencepiece
    tok = sentencepiece.SentencePieceProcessor(model_file=str(a.tokenizer))

    def token_count(text):    # OpenPI PaligemmaTokenizer path for pi05 with discrete_state_input=False
        cleaned = text.strip().replace('_', ' ').replace('\n', ' ')
        return len(tok.encode(cleaned, add_bos=True)) + len(tok.encode('\n'))

    started = time.monotonic()
    receipts = [json.loads(r.read_text()) for r in sorted((a.corpus / 'episodes').glob('episode_*.json'))]
    status = json.loads((a.corpus / 'status.json').read_text())
    if status.get('status') != 'complete_requires_review' or status.get('errors'):
        raise SystemExit('corpus not complete or has errors: %s' % {k: status.get(k) for k in ('status', 'errors')})
    eligible = [r for r in receipts if r['success']]
    failed = sorted(r['episode_index'] for r in receipts if not r['success'])
    reasons = {r['episode_index']: exclusion_reason(r) for r in receipts if not r['success']}
    split = {}
    for t in sorted({r['task_no'] for r in receipts}):
        pool = [r for r in eligible if r['task_no'] == t and int(r['demo'].split('_')[1]) <= TRAIN_POOL]
        val = [r['episode_index'] for r in eligible if r['task_no'] == t and int(r['demo'].split('_')[1]) > TRAIN_POOL]
        train = [r['episode_index'] for r in sorted(pool, key=lambda r: order_key(r['episode_index']))]
        if len(train) < a.min_train:
            raise SystemExit('too few eligible training episodes for task %d: %d' % (t, len(train)))
        split[t] = {'train_order': train, 'validation': sorted(val),
                    'subsets': {n: train[:max(1, int(round(len(train) * f)))] for n, f in SUBSETS.items()}}
    by_id = {r['episode_index']: r for r in eligible}
    ordered = [i for t in sorted(split) for i in split[t]['train_order'] + split[t]['validation']]
    episodes, states, actions, texts = [], [], [], {L: [] for L in LEVELS}
    offset = 0
    for count, eid in enumerate(ordered):
        r = by_id[eid]
        rel = 'episodes/episode_%06d.h5' % eid
        with h5py.File(a.corpus / rel, 'r') as f:
            st = f['state'][()].astype(np.float32)
            ac = f['actions'][()].astype(np.float32)
            recs = [json.loads(x) for x in f['context_json'][()]]
            scene = json.loads(f.attrs['scene_json'])
            instruction = str(f.attrs['instruction'])
            if not (len(st) == len(ac) == len(recs) == f['image'].shape[0] == r['frames']):
                raise SystemExit('frame count mismatch: %d' % eid)
            if f['image'].shape[1:] != (2, 256, 256, 3) or not bool(f.attrs['success']):
                raise SystemExit('unexpected image shape or unsuccessful episode: %d' % eid)
        if instruction != r['instruction']:
            raise SystemExit('instruction differs from receipt: %d' % eid)
        for fr in T.episode_texts(r['task_no'], scene, recs):
            for L in LEVELS:
                if L not in ALIAS:
                    texts[L].append(T.prompt(L, instruction, fr))
        t = r['task_no']
        role = 'validation' if eid in split[t]['validation'] else 'train'
        episodes.append({'episode_index': eid, 'instruction': instruction, 'task_id': t - 1, 'task_no': t,
                         'demo': r['demo'], 'suite': 'libero_mem', 'role': role,
                         'subsets': [n for n, ids in split[t]['subsets'].items() if eid in ids] if role == 'train' else [],
                         'frames': len(st), 'start': offset, 'end': offset + len(st), 'h5': rel})
        offset += len(st)
        states.append(st)
        actions.append(ac)
        if count % 100 == 0:
            print(json.dumps({'phase': 'reading', 'episodes': count, 'frames': offset,
                              'elapsed_s': round(time.monotonic() - started, 1)}), flush=True)
    for L, src in ALIAS.items():
        texts[L] = list(texts[src])
    state, action = np.concatenate(states), np.concatenate(actions)
    if not (np.isfinite(state).all() and np.isfinite(action).all()):
        raise SystemExit('non-finite state / action values')
    if any(texts[L] != texts[src] for L, src in ALIAS.items()):
        raise SystemExit('alias tables must equal their source levels')
    a.output.mkdir(parents=True)
    np.save(a.output / 'state.npy', state)
    np.save(a.output / 'actions.npy', action)
    audit = {}
    for L in LEVELS:
        strings = list(dict.fromkeys(texts[L]))
        lookup = {s: i for i, s in enumerate(strings)}
        idx = np.asarray([lookup[s] for s in texts[L]], dtype=np.int32)
        np.save(a.output / ('prompts-%s.npy' % L), idx)
        (a.output / ('prompts-%s.json' % L)).write_text(json.dumps(strings) + '\n')
        lengths = np.asarray([token_count(s) for s in strings])
        per = lengths[idx]
        audit[L] = {'unique_strings': len(strings), 'min_tokens': int(per.min()), 'max_tokens': int(per.max()),
                    'mean_tokens': round(float(per.mean()), 2), 'name': T.LEVELS[ALIAS.get(L, L)]}
        if per.max() > MAX_TOKENS:
            raise SystemExit('token overflow at %s: %d > %d' % (L, per.max(), MAX_TOKENS))
    ends = np.empty(len(state), dtype=np.int64)
    for e in episodes:
        ends[e['start']:e['end']] = e['end']
    counts = {}
    for name in SUBSETS:
        chosen = [e for e in episodes if e['role'] == 'train' and name in e['subsets']]
        rows = np.concatenate([np.arange(e['start'], e['end']) for e in chosen])
        windows = action[np.minimum(rows[:, None] + np.arange(HORIZON), (ends[rows] - 1)[:, None])]
        (a.output / ('norm-' + name)).mkdir()
        (a.output / ('norm-' + name) / 'norm_stats.json').write_text(json.dumps(
            {'norm_stats': {'state': stats(state[rows]), 'actions': stats(windows.reshape(-1, action.shape[1]))}}) + '\n')
        counts[name] = {'episodes': len(chosen), 'frames': int(len(rows))}
    files = [e['h5'] for e in episodes]
    with ThreadPoolExecutor(max_workers=a.hash_workers) as pool:
        hashes = list(pool.map(lambda rel: sha_file(a.corpus / rel), files))
    (a.output / 'files.json').write_text(json.dumps([{'path': rel, 'bytes': (a.corpus / rel).stat().st_size, 'sha256': h}
                                                     for rel, h in zip(files, hashes)]) + '\n')
    (a.output / 'episodes.json').write_text(json.dumps(episodes) + '\n')
    per_task = {t: {'train': len(split[t]['train_order']), 'validation': len(split[t]['validation'])} for t in split}
    manifest = {
        'release': a.output.name, 'status': 'packed_requires_review', 'env': 'liberomem', 'env_code': 'LMEM',
        'text_version': T.VERSION, 'levels': list(LEVELS), 'level_names': {L: audit[L]['name'] for L in LEVELS},
        'level_aliases': ALIAS,
        'split_seed': SPLIT_SEED, 'train_pool_per_task': TRAIN_POOL, 'per_task': per_task,
        'subsets': SUBSETS, 'subset_counts': counts,
        'validation': {'episodes': sum(e['role'] == 'validation' for e in episodes),
                       'frames': sum(e['frames'] for e in episodes if e['role'] == 'validation')},
        'eligible_episodes': len(episodes), 'replay_failed_excluded': failed,
        'replay_failed_reasons': {str(k): v for k, v in sorted(reasons.items())},
        'replay_failed_note': ('excluded, not deleted: the episode files stay in the corpus. Every recorded frame of these '
                               'demos replays as recorded; the benchmark tracker fails in the stop tail, the last raw action '
                               'and 20 open-gripper zero actions stepped in this MuJoCo (3.2.3) from the authors\' last '
                               'recorded state (3.2.2): the released object is pushed off its target at the handover'),
        'frames': int(len(state)),
        'tasks': len(split), 'token_audit': audit, 'max_token_len': MAX_TOKENS,
        'normalization': 'training frames of each subset only; actions over %d-step windows repeating the final action' % HORIZON,
        'images': 'read from corpus HDF5 image[t, view] (view 0 agentview, 1 wrist), 256x256, both axes flipped at generation',
        'corpus': str(a.corpus.resolve()), 'corpus_identity_sha256': sha_file(a.corpus / 'identity.json'),
        'tokenizer_sha256': sha_file(a.tokenizer),
        'code': {n: sha_file(HERE / n) for n in ('lmem_text.py', 'lmem_state.py', 'lmem_release.py', 'lmem_corpus.py')},
        'release_gate': gate(a.audit, a.corpus), 'elapsed_s': round(time.monotonic() - started, 1)}
    (a.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({k: manifest[k] for k in ('eligible_episodes', 'frames', 'subset_counts', 'validation', 'token_audit')}))


if __name__ == '__main__':
    main()
