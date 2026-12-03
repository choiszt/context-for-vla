#!/usr/bin/env python3
"""Part 2 VLM fine-tuning sets in the ms-swift format.

From the frames of scripts/part2/vlm_frames.py (simulator labels only) this writes, for one split definition:
  train-<n>.jsonl   n = every requested size (1k / 5k / 20k / 100k ...): nested subsets of one fixed shuffle of the
                    training pool (the 1k set is inside the 5k set, ...), drawn task-stratified so every task keeps its
                    share; each line {"messages": [{"role": "user", "content": "<image>" + prompt},
                    {"role": "assistant", "content": target}], "images": [absolute mosaic path], "id": frame id}
  dev.jsonl         frames of training-pool episodes held out from every train set (2 per task), in the swift format;
                    test-dev-mme.jsonl / test-dev-lib.jsonl are the same frames as vlm_frames rows: checkpoint selection
  test-<name>.jsonl the evaluation sets of the split (frames files of vlm_frames.py, i.e. vlm_generate.py requests;
                    one environment per file)
  manifest.json     the rule, counts per env / task, sha256 of every file, the vocabulary tables
Prompts are vlm_schema.prompt_text(frame, vocab=True, table=<the env's vocab.json>); targets vlm_schema.target_json(frame):
the same strings vlm_generate.py sends and vlm_score.py reads, so a fine-tuned model is queried exactly as trained.

Split 'v2': RoboMME without one task of each category (V2_HOLDOUT), all LIBERO training demos. Tests: V1 =
the validation demos of the training tasks (RoboMME, LIBERO), V2 = the held-out tasks' validation demos plus a sample
of their training demos (never trained on in this split).
Split 'all' (the main VLM): every RoboMME and LIBERO training demo; tests V1 (all validation demos).
--casa DIR adds RoboCasa365 (env CASA) frames of vlm_frames_casa.py, prompts and targets from that module. Only a build
bound to the published release is accepted (both splits' meta: mode release, released true, one release binding,
no `sim` in any row, vocab.json equal to the release's); a candidate prebuild is refused.
--mix env (the main VLM): every prefix gives each environment the same share and each
task of an environment the same share (a task that runs out leaves its share to the others of its environment);
within a task the frames go round robin over its episodes, each episode's chunk starts evenly spread (van der Corput
order), so a set takes as many episodes as it can. --mix pool (default; the 0c sets): task shares proportional to the
pool. Single frames only: the clip half of the design's mix comes with the clip builds of LIBERO and RoboMME.
Usage (any python3): vlm_sft_data.py --split v2 --sizes 1000,5000,20000,100000 --out DIR [--casa DIR]
                               [--mix pool|env]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import datetime
import hashlib
import json
import random
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vlm_schema as vs  # noqa: E402

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
FRAMES = ROOT / 'datasets/p2-vlm-frames-20261027'
ENVS = {'MME': FRAMES / 'robomme', 'LIB': FRAMES / 'libero'}
V2_HOLDOUT = ['SwingXtimes', 'VideoUnmaskSwap', 'VideoPlaceOrder', 'PatternLock']   # one per RoboMME category
SEED = 20261026
DEV_EPISODES_PER_TASK = 2
V2_TRAIN_SAMPLE = 400            # frames per held-out task taken from its (never trained) training demos for the V2 test


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sft_line(row, table, root):
    if row['env'] == 'CASA':
        import vlm_frames_casa as vc     # imports the RoboCasa365 label module
        prompt, answer = vc.prompt_text(row['task'], table), vc.target_json(row)
    else:
        prompt, answer = vs.prompt_text(row, True, table), vs.target_json(row)
    return {'messages': [{'role': 'user', 'content': '<image>' + prompt}, {'role': 'assistant', 'content': answer}],
            'images': [str(root / row['image'])], 'id': row['id']}


def casa_row(row, tables):
    """A test row as vlm_generate / vlm_score read it; RoboCasa365 rows also carry their prompt and target, so the
    fine-tuning code (vlm_generate) never imports the RoboCasa label module."""
    if row['env'] != 'CASA':
        return row
    import vlm_frames_casa as vc
    return dict(row, prompt=vc.prompt_text(row['task'], tables['CASA']), target=vc.target(row),
                layout=row.get('layout') or vc.LAYOUT_CASA)


def load_casa(root):
    """RoboCasa365 frames, refused unless both splits were built under vlm_frames_casa.py's release gate."""
    metas = {s: json.loads((root / ('meta-%s.json' % s)).read_text()) for s in ('train', 'validation')}
    for s, m in metas.items():
        if not (m.get('mode') == 'release' and m.get('released') is True and m.get('release')
                and m.get('sim_in_rows') is False):
            sys.exit('%s: the RoboCasa365 %s build is not a released build (vlm_frames_casa.py release gate)' % (root, s))
    binding = metas['train']['release']
    if metas['validation']['release'] != binding:
        sys.exit('%s: train and validation are bound to different releases' % root)
    if sha(root / 'vocab.json') != binding['vocab_sha256']:
        sys.exit('%s: vocab.json is not the release vocabulary' % root)
    train, val = read(root / 'frames-train.jsonl'), read(root / 'frames-validation.jsonl')
    if any('sim' in r or 'input' not in r for r in train + val):
        sys.exit('%s: a row carries sim or lacks its input SHA256' % root)
    return train, val, json.loads((root / 'vocab.json').read_text()), binding


def stratified_order(rows, rng):
    """One fixed order of the pool in which every prefix keeps each task's share (round robin over shuffled tasks)."""
    by = collections.defaultdict(list)
    for r in rows:
        by[(r['env'], r['task'])].append(r)
    for k in by:
        rng.shuffle(by[k])
    total = len(rows)
    quota = {k: len(v) / total for k, v in by.items()}
    taken = collections.Counter()
    out = []
    keys = sorted(by)
    while len(out) < total:
        # the task furthest below its share goes next (deterministic ties by key)
        k = min((k for k in keys if taken[k] < len(by[k])), key=lambda k: (taken[k] / max(1e-9, quota[k] * total), k))
        out.append(by[k][taken[k]])
        taken[k] += 1
    return out


def spread(seq):
    """The items of one episode in van der Corput order of their position: every prefix is evenly spread."""
    n, out, seen, j = len(seq), [], set(), 0
    while len(out) < n and j < 64 * n:
        x, f, k = 0.0, 0.5, j
        while k:
            x += f * (k & 1)
            k >>= 1
            f /= 2
        i = int(x * n)
        if i not in seen:
            seen.add(i)
            out.append(seq[i])
        j += 1
    return out + [x for i, x in enumerate(seq) if i not in seen]


def env_mixed_order(rows, rng):
    """--mix env (module doc): equal environment shares, equal task shares within an environment, round robin over
    each task's episodes."""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        by[(r['env'], r['task'])][r['episode_id']].append(r)
    queues = {}
    for k in sorted(by):
        ids = sorted(by[k])
        rng.shuffle(ids)
        per_ep = [spread(sorted(by[k][e], key=lambda r: r['frame'])) for e in ids]
        queues[k] = [p[i] for i in range(max(len(p) for p in per_ep)) for p in per_ep if i < len(p)]
    envs = sorted({k[0] for k in queues})
    tasks = {e: sorted(k for k in queues if k[0] == e) for e in envs}
    taken, env_taken, out = collections.Counter(), collections.Counter(), []
    while len(out) < len(rows):
        live = [e for e in envs if any(taken[k] < len(queues[k]) for k in tasks[e])]
        e = min(live, key=lambda e: (env_taken[e], e))
        k = min((k for k in tasks[e] if taken[k] < len(queues[k])), key=lambda k: (taken[k], k))
        out.append(queues[k][taken[k]])
        taken[k] += 1
        env_taken[e] += 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--split', required=True, choices=['v2', 'all'])
    ap.add_argument('--sizes', default='1000,5000,20000,100000')
    ap.add_argument('--out', required=True)
    ap.add_argument('--casa', help='RoboCasa365 release build of vlm_frames_casa.py (env CASA)')
    ap.add_argument('--mix', choices=['pool', 'env'], default='pool')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    tables = {env: vs.load_vocab(root / 'vocab.json') for env, root in ENVS.items()}
    train, val = [], []
    for env, root in ENVS.items():
        train += read(root / 'frames-train.jsonl')
        val += read(root / 'frames-validation.jsonl')
    root_of, casa = dict(ENVS), None
    if a.casa:
        root_of['CASA'] = Path(a.casa).resolve()
        ct, cv, tables['CASA'], casa = load_casa(root_of['CASA'])
        train += ct
        val += cv
    held = set(V2_HOLDOUT) if a.split == 'v2' else set()
    pool = [r for r in train if not (r['env'] == 'MME' and r['task'] in held)]
    # dev: whole episodes of the pool, DEV_EPISODES_PER_TASK per task, never in any train set
    eps = collections.defaultdict(list)
    for r in pool:
        eps[(r['env'], r['task'])].append(r['episode_id'])
    dev_eps = set()
    for k in sorted(eps):
        ids = sorted(set(eps[k]))
        rng.shuffle(ids)
        dev_eps.update(ids[:DEV_EPISODES_PER_TASK])
    dev = [r for r in pool if r['episode_id'] in dev_eps]
    pool = [r for r in pool if r['episode_id'] not in dev_eps]
    order = env_mixed_order(pool, rng) if a.mix == 'env' else stratified_order(pool, rng)
    sizes = [int(s) for s in a.sizes.split(',') if s]
    files = {}

    def write(name, rows, sft=True):
        p = out / name
        with p.open('w') as f:
            for r in rows:
                f.write(json.dumps(sft_line(r, tables[r['env']], root_of[r['env']]) if sft else casa_row(r, tables),
                                   separators=(',', ':')) + '\n')
        files[name] = {'rows': len(rows), 'sha256': sha(p),
                       'per_env': dict(collections.Counter(r['env'] for r in rows)),
                       'per_task': dict(sorted(collections.Counter('%s/%s' % (r['env'], r['task']) for r in rows).items()))}
    for n in sizes:
        if n > len(order):
            print('size %d > pool %d: capped' % (n, len(order)))
        write('train-%dk.jsonl' % (n // 1000) if n % 1000 == 0 else 'train-%d.jsonl' % n, order[:n])
    write('dev.jsonl', dev)
    tests = {'dev-mme': [r for r in dev if r['env'] == 'MME'], 'dev-lib': [r for r in dev if r['env'] == 'LIB'],
             'v1-mme': [r for r in val if r['env'] == 'MME' and r['task'] not in held],
             'v1-lib': [r for r in val if r['env'] == 'LIB']}
    if casa:
        tests.update({'dev-casa': [r for r in dev if r['env'] == 'CASA'], 'v1-casa': [r for r in val if r['env'] == 'CASA']})
    if held:
        v2 = [r for r in val if r['env'] == 'MME' and r['task'] in held]
        for t in sorted(held):
            cand = [r for r in train if r['env'] == 'MME' and r['task'] == t]
            rng.shuffle(cand)
            v2 += cand[:V2_TRAIN_SAMPLE]
        tests['v2-mme'] = v2
    for name, rows in tests.items():
        write('test-%s.jsonl' % name, rows, sft=False)     # vlm_frames rows: vlm_generate.py requests read these
    man = {'version': 'p2-sft-data-v1', 'at': now(), 'split': a.split, 'mix': a.mix, 'seed': SEED,
           'held_out_tasks': sorted(held),
           'dev_episodes_per_task': DEV_EPISODES_PER_TASK, 'pool_frames': len(order), 'dev_episodes': len(dev_eps),
           'frames_root': {env: str(r) for env, r in root_of.items()},
           'frames_sha256': {'%s/%s' % (env, n): sha(r / n) for env, r in root_of.items()
                             for n in ('frames-train.jsonl', 'frames-validation.jsonl', 'vocab.json')},
           'casa_release': casa, 'casa_module_sha256': sha(HERE / 'vlm_frames_casa.py') if casa else None,
           'schema': vs.VERSION, 'schema_sha256': sha(HERE / 'vlm_schema.py'), 'files': files,
           'rule': ('nested prefixes of one order of the training pool: ' +
                    ('equal environment shares, equal task shares within an environment, round robin over episodes'
                     if a.mix == 'env' else 'task shares proportional to the pool') +
                    '; dev = whole held-out episodes')}
    (out / 'manifest.json').write_text(json.dumps(man, indent=1) + '\n')
    print(json.dumps({k: v for k, v in man.items() if k != 'files'}, indent=1))
    print(json.dumps({k: {'rows': v['rows'], 'per_env': v['per_env']} for k, v in files.items()}, indent=1))


if __name__ == '__main__':
    main()
