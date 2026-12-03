"""Per-draw text mix for GR00T N1.6 fine-tuning (Context-for-VLA core wave 1, 2026-10-17; experiments E4a / E4b / E6 for
GR00T; project notes). The GR00T counterpart of the pi0.5 w7 text mix
(scripts/w7/w7_data.py, w7-text-mix-v1), built like the GR00T field dropout (scripts/groot/groot_field_dropout.py):

  unk    (E4a) nominal condition I+PM; an affected draw gets the same frame's I+PM-unk column string
         '<instruction>\\nprogress: unknown\\nmemory: unknown' (= w7_text.unk_prompt; checked per sample)
  wrong  (E4b) nominal I+PM; an affected draw keeps its own instruction line and gets the progress / memory lines of
         another training episode of the same task at frame min(step, donor length - 1) (= w7_data.DonorPool / the
         evaluation wrong probe); donor = the task's training episodes of the view (episodes.jsonl order = release row
         order) without the own episode, index stable_int(DONOR_SALT, key) % (n - 1), >= own position shifted by one
  mix4   (E6) nominal I+PM; every draw gets the same frame's string of column MIX[stable_int(MIX_SALT, key) % 4],
         MIX = (I, I+M, I+P, I+PM) (= w7_data.MIX_CONDITIONS order); the I+PM case is upstream's own path

Decision key of a draw = (mix_seed, epoch, pos, episode, step), exactly groot_field_dropout's key (the shard schedule
position before the per-rank / per-worker split, so it does not depend on GPU or worker counts):
  affected = stable_int(DECISION_SALT, key) < int(p * 2**63),  DECISION_SALT = 'g16-field-dropout-v1'
so E4a (p 0.3) affects exactly the draws a g16fd-style dropout at p 0.3 would drop, and E4b (p 0.2) a subset of them
-- the pi0.5 relation of w7u to w4f30 and of w7w to w7u, in GR00T's own stream. GR00T samples frames uniformly from
shards (pi0.5: a task-balanced stream of global sample indices), so the GR00T and pi0.5 assignments are the same
functions of each family's own sample key, not the same (frame, text) pairs.

Off unless launch_finetune_tm.py calls install(); the record helpers need only the standard library.
"""
from __future__ import annotations

import atexit
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import threading
import time

VERSION = 'g16-text-mix-v1'
MODES = ('unk', 'wrong', 'mix4')
DECISION_SALT = 'g16-field-dropout-v1'   # = groot_field_dropout.VERSION
DONOR_SALT = 'w7-wrong-donor-v1'          # = w7_data.DONOR_SALT
MIX_SALT = 'w7-mix4-v1'                   # = w7_data.MIX_SALT
MIX = ('I', 'I+M', 'I+P', 'I+PM')        # = w7_data.MIX_CONDITIONS
KEY = {'I': 'annotation.human.cond_I', 'I+M': 'annotation.human.cond_IM', 'I+P': 'annotation.human.cond_IP',
       'I+PM': 'annotation.human.cond_IPM', 'I+PM-unk': 'annotation.human.cond_IPMunk'}
UNKNOWN = 'unknown'
LOG_SUBDIR = 'context_vla_text_mix'
RULES = {
    'unk': 'affected = stable_int(%r, mix_seed, epoch, pos, episode, step) < int(p * 2**63); an affected draw\'s prompt is '
           'the same frame\'s I+PM-unk column (= instruction + "\\nprogress: unknown\\nmemory: unknown"), any other draw '
           'keeps the I+PM prompt' % DECISION_SALT,
    'wrong': 'affected = stable_int(%r, key) < int(p * 2**63); an affected draw\'s prompt = its own instruction line + the '
             'progress / memory lines of donor episode D at frame min(step, len(D) - 1), D = the task\'s training episodes '
             'of the view (episodes.jsonl order) without the own one, index stable_int(%r, key) %% (n - 1) (>= own '
             'position shifted by one)' % (DECISION_SALT, DONOR_SALT),
    'mix4': 'prompt = the same frame\'s string of column %s[stable_int(%r, key) %% 4]; key = (mix_seed, epoch, pos, '
            'episode, step)' % (list(MIX), MIX_SALT)}


# ------------------------------------------------------------------------------------------- record helpers (stdlib)


def stable_int(*parts):
    """= scripts/w1/w1_data.stable_int."""
    digest = hashlib.sha256('|'.join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], 'little') >> 1


def threshold_63(p):
    p = float(p)
    if not 0.0 < p < 1.0:
        raise ValueError('p must be in (0, 1), got %r' % p)
    return int(p * (1 << 63))


def split_prompt(text):
    """= scripts/w1/w1_data.split_prompt."""
    lines = text.split('\n')
    out = {'instruction': lines[0], 'progress': None, 'memory': None, 'extra': [], 'order': []}
    for line in lines[1:]:
        for field in ('progress', 'memory'):
            if line.startswith(field + ': ') and out[field] is None:
                out[field] = line[len(field) + 2:]
                out['order'].append(field)
                break
        else:
            out['extra'].append(line)
    return out


def unk_prompt(instruction):
    """= scripts/w7/w7_text.unk_prompt."""
    return '%s\nprogress: %s\nmemory: %s' % (instruction, UNKNOWN, UNKNOWN)


def wrong_prompt(own, donor):
    """= w7_data.DonorPool.prompt: own instruction line + the donor's progress / memory lines."""
    theirs, mine = split_prompt(donor), split_prompt(own)
    return '\n'.join([mine['instruction']] + ['%s: %s' % (f, theirs[f]) for f in ('progress', 'memory')])


def columns_for(mode):
    return {'unk': ('I+PM', 'I+PM-unk'), 'wrong': ('I+PM',), 'mix4': MIX}[mode]


def record(mode, p=None):
    """The run.json text_mix block of a GR00T run (prepare_core1_groot.py writes it; the launcher checks the CLI)."""
    if mode not in MODES:
        raise ValueError(mode)
    rec = {'version': VERSION, 'mode': mode, 'rule': RULES[mode], 'language_key': KEY['I+PM'],
           'columns': {c: KEY[c] for c in columns_for(mode)}, 'decision_key': '(mix_seed, epoch, pos, episode, step)',
           'mirrors': 'pi0.5 w7 text mix (scripts/w7/w7_data.py, w7-text-mix-v1): same rule, same salts for the donor '
                      '/ mix choice; the decision salt is the GR00T field-dropout salt (g16fd30), as pi0.5 used its w4f salt'}
    if mode in ('unk', 'wrong'):
        rec.update(p=float(p), threshold_63=threshold_63(p), decision_salt=DECISION_SALT)
        if mode == 'wrong':
            rec['donor_salt'] = DONOR_SALT
    else:
        rec.update(mix_salt=MIX_SALT, mix_conditions=list(MIX))
    return rec


def validate_record(rec, mode=None, language_key=None):
    if not isinstance(rec, dict) or rec.get('version') != VERSION or rec.get('mode') not in MODES:
        raise ValueError('run.json has no %s text_mix block' % VERSION)
    if mode is not None and rec['mode'] != mode:
        raise ValueError('--text-mix-mode %s != run.json %s' % (mode, rec['mode']))
    if language_key is not None and language_key != rec['language_key']:
        raise ValueError('--language-key %s != run.json text_mix.language_key %s' % (language_key, rec['language_key']))
    if rec['mode'] in ('unk', 'wrong'):
        if int(rec['threshold_63']) != threshold_63(rec['p']) or rec.get('decision_salt') != DECISION_SALT:
            raise ValueError('threshold / decision salt')
    else:
        if rec.get('mix_salt') != MIX_SALT or list(rec.get('mix_conditions') or []) != list(MIX):
            raise ValueError('mix salt / conditions')
    if rec['columns'] != {c: KEY[c] for c in columns_for(rec['mode'])}:
        raise ValueError('columns')
    return rec


def make_config(rec, log_dir):
    return {'version': VERSION, 'mode': rec['mode'], 'p': rec.get('p'), 'threshold_63': rec.get('threshold_63'),
            'language_key': rec['language_key'], 'columns': dict(rec['columns']), 'log_dir': str(log_dir) if log_dir else None}


def decide(config, key):
    """(kind, column condition or None) of a draw key. kind: 'own' | 'unk' | 'wrong' | one of MIX."""
    mode = config['mode']
    if mode == 'mix4':
        c = MIX[stable_int(MIX_SALT, *key) % len(MIX)]
        return ('own', None) if c == 'I+PM' else (c, c)
    if stable_int(DECISION_SALT, *key) < int(config['threshold_63']):
        return (mode, 'I+PM-unk' if mode == 'unk' else None)
    return 'own', None


# ------------------------------------------------------------------------------------------- GR00T dataset classes

CONFIG = None

try:
    import pandas as pd
    from gr00t.data.dataset.sharded_mixture_dataset import ShardedMixtureDataset
    from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset, extract_step_data
    from gr00t.data.types import MessageType
except ImportError:
    ShardedMixtureDataset = ShardedSingleStepDataset = extract_step_data = MessageType = pd = None


if ShardedSingleStepDataset is not None:

    class TextMixSingleStepDataset(ShardedSingleStepDataset):
        """ShardedSingleStepDataset whose get_shard(idx, draw) gives each draw its text by the run's rule. Sharding,
        episode loading, the processor and the order of datapoints are upstream's; an 'own' draw goes through upstream
        get_datapoint unchanged."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if CONFIG is None:
                raise RuntimeError('groot_text_mix.install() was not called')
            self.text_mix = dict(CONFIG)
            tm = self.text_mix
            lang = list(self.modality_configs['language'].modality_keys)
            if lang != [tm['language_key']]:
                raise ValueError('text mix: training language key %s != %s' % (lang, tm['language_key']))
            ann = self.episode_loader.modality_meta.get('annotation', {})
            self._tm_cols = {}
            for cond, key in tm['columns'].items():
                sub = key[len('annotation.'):]
                if sub not in ann:
                    raise ValueError('text mix: %s not in %s/meta/modality.json' % (key, self.dataset_path))
                col = ann[sub].get('original_key', key)
                if col not in self.episode_loader.feature_config:
                    raise ValueError('text mix: column %s not in meta/info.json' % col)
                self._tm_cols[cond] = col
            self._tm_pool = None
            self._tm_cache = {}
            if tm['mode'] == 'wrong':
                eps = [json.loads(x) for x in (Path(self.dataset_path) / 'meta' / 'episodes.jsonl').read_text().splitlines()
                       if x.strip()]
                meta = self.episode_loader.episodes_metadata
                if len(eps) != len(meta) or any(int(e['episode_index']) != int(m['episode_index'])
                                                 for e, m in zip(eps, meta)):
                    raise ValueError('text mix: episodes.jsonl does not match the episode loader order')
                by_task = {}
                for ep_idx, e in enumerate(eps):
                    by_task.setdefault(e['task_name'], []).append(ep_idx)
                if any(len(v) < 2 for v in by_task.values()):
                    raise ValueError('text mix wrong: a task with < 2 training episodes')
                self._tm_pool = {'task_of': {i: e['task_name'] for i, e in enumerate(eps)}, 'by_task': by_task,
                                 'position': {i: k for v in by_task.values() for k, i in enumerate(v)},
                                 'length': {i: int(m['length']) for i, m in enumerate(meta)}}

        def column_texts(self, ep_idx, cond):
            """The column strings of one episode (rows aligned with episode_loader[ep_idx]); small LRU cache."""
            key = (ep_idx, cond)
            if key in self._tm_cache:
                return self._tm_cache[key]
            loader = self.episode_loader
            meta = loader.episodes_metadata[ep_idx]
            episode_id = meta['episode_index']
            path = loader.dataset_path / loader.data_path_pattern.format(
                episode_chunk=episode_id // loader.chunk_size, episode_index=episode_id)
            col = self._tm_cols[cond]
            column = pd.read_parquet(path, columns=[col])[col]
            n = min(len(column), int(meta['length']))
            texts = [loader.tasks_map[int(x)] for x in column.iloc[:n]]
            if len(self._tm_cache) > 512:
                self._tm_cache.clear()
            self._tm_cache[key] = texts
            return texts

        def donor(self, key, ep_idx, step):
            pool = self._tm_pool
            eps = pool['by_task'][pool['task_of'][ep_idx]]
            k = pool['position'][ep_idx]
            j = stable_int(DONOR_SALT, *key) % (len(eps) - 1)
            if j >= k:
                j += 1
            d = eps[j]
            frame = min(int(step), pool['length'][d] - 1)
            return d, frame

        def mixed_datapoint(self, episode_data, step_index, kind, cond, key, ep_idx):
            vla = extract_step_data(episode_data, step_index, self.modality_configs, self.embodiment_tag,
                                    self.allow_padding)
            own = vla.text
            if kind == 'unk':
                text = self.column_texts(ep_idx, cond)[int(step_index)]
                if text != unk_prompt(own.split('\n', 1)[0]):
                    raise ValueError('text mix unk: column text %r is not unk_prompt(instruction of %r)' % (text[:80], own[:80]))
            elif kind == 'wrong':
                d, frame = self.donor(key, ep_idx, step_index)
                text = wrong_prompt(own, self.column_texts(d, 'I+PM')[frame])
            else:
                text = self.column_texts(ep_idx, cond)[int(step_index)]
                if text.split('\n', 1)[0] != own.split('\n', 1)[0]:
                    raise ValueError('text mix %s: first line differs from the I+PM prompt' % kind)
            vla.text = text
            return self.processor([{'type': MessageType.EPISODE_STEP.value, 'content': vla}]), text == own

        def get_shard(self, idx, draw=None):
            if draw is None:
                raise RuntimeError('text mix: shard %d requested without its draw key' % idx)
            datapoints, counts, same = [], {}, 0
            for ep_idx, step_indices in self.sharded_episodes[idx]:
                episode_data = self.episode_loader[ep_idx]
                for step_index in step_indices:
                    key = (draw['mix_seed'], draw['epoch'], draw['pos'], ep_idx, int(step_index))
                    kind, cond = decide(self.text_mix, key)
                    counts[kind] = counts.get(kind, 0) + 1
                    if kind == 'own':
                        datapoints.append(self.get_datapoint(episode_data, step_index))
                    else:
                        point, unchanged = self.mixed_datapoint(episode_data, step_index, kind, cond, key, ep_idx)
                        datapoints.append(point)
                        same += int(unchanged)
            log_shard(self.text_mix.get('log_dir'), dict(draw, shard=int(idx), counts=counts, unchanged=same))
            return datapoints

    class TextMixMixtureDataset(ShardedMixtureDataset):
        """= groot_field_dropout.FieldDropoutMixtureDataset (upstream schedule; the draw key passed to get_shard)."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if CONFIG is None:
                raise RuntimeError('groot_text_mix.install() was not called')
            self._tm_positions = None
            bad = [type(d).__name__ for d in self.datasets if not isinstance(d, TextMixSingleStepDataset)]
            if bad:
                raise TypeError('text mix: mixture datasets must be TextMixSingleStepDataset, got %s' % bad)

        def filter_shard_sample_schedule(self):
            filtered = super().filter_shard_sample_schedule()
            stride = self.world_size * self.num_workers
            me = self.rank * self.num_workers + self.worker_id
            positions = [i for i in range(len(self.shard_sampling_schedule)) if i % stride == me]
            if [self.shard_sampling_schedule[i] for i in positions] != filtered:
                raise RuntimeError('text mix: global schedule positions do not reproduce the worker schedule')
            self._tm_positions = positions
            return filtered

        def cache_next_shard(self):
            assert self._executor is not None
            if self.curr_shard_index + 1 >= len(self.worker_shard_sampling_schedule):
                self.epoch += 1
                self.shard_sampling_schedule = self.generate_shard_sampling_schedule()
                self.worker_shard_sampling_schedule = self.filter_shard_sample_schedule()
                self.curr_shard_index = -1
            print(f"Rank {self.rank}, Worker {self.worker_id}: Caching shard...")
            j = self.curr_shard_index + 1
            next_dataset_idx, next_shard_idx = self.worker_shard_sampling_schedule[j]
            draw = {'mix_seed': int(self.seed), 'epoch': int(self.epoch), 'pos': int(self._tm_positions[j]),
                    'rank': int(self.rank), 'worker': int(self.worker_id), 'dataset': int(next_dataset_idx)}
            self._cache_job = self._executor.submit(self.datasets[next_dataset_idx].get_shard, next_shard_idx, draw)


def install(config):
    global CONFIG
    if ShardedSingleStepDataset is None:
        raise RuntimeError('the GR00T runtime (gr00t, pandas) is not importable')
    for key in ('version', 'mode', 'language_key', 'columns', 'log_dir'):
        if key not in config:
            raise ValueError('text mix config lacks %r' % key)
    if config['version'] != VERSION:
        raise ValueError('text mix config version %s' % config['version'])
    CONFIG = dict(config)
    from gr00t.data.dataset import factory
    factory.ShardedSingleStepDataset = TextMixSingleStepDataset
    factory.ShardedMixtureDataset = TextMixMixtureDataset
    return CONFIG


# ------------------------------------------------------------------------------------------- audit


def log_shard(log_dir, rec):
    if not log_dir:
        return
    os.makedirs(log_dir, exist_ok=True)
    name = 'r%02d-w%02d-p%d.jsonl' % (int(rec.get('rank', 0)), int(rec.get('worker', 0)), os.getpid())
    with open(os.path.join(log_dir, name), 'a') as f:
        f.write(json.dumps(dict(rec, at_unix=round(time.time(), 3)), sort_keys=True) + '\n')


def summarize(log_dir, config):
    counts, shards = {}, 0
    files = sorted(Path(log_dir).glob('*.jsonl')) if log_dir and Path(log_dir).is_dir() else []
    for path in files:
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            shards += 1
            for k, v in r.get('counts', {}).items():
                counts[k] = counts.get(k, 0) + int(v)
    total = sum(counts.values())
    out = {'version': VERSION, 'mode': config['mode'], 'updated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'host': socket.gethostname(), 'shard_loads': shards, 'samples_loaded': total, 'counts': counts,
           'fractions': {k: round(v / float(total), 5) for k, v in counts.items()} if total else {},
           'note': 'samples of loaded shards (each loader worker consumes a prefix of its last shard)'}
    if config['mode'] in ('unk', 'wrong') and total:
        p = float(config['p'])
        hit = counts.get(config['mode'], 0)
        out['z_vs_p'] = round((hit - p * total) / math.sqrt(total * p * (1 - p)), 3)
    return out


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp%d' % os.getpid())
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + '\n')
    os.replace(tmp, path)


def start_auditor(config, outputs, interval_s=300):
    def once():
        try:
            rec = summarize(config['log_dir'], config)
        except Exception as error:  # noqa: BLE001
            rec = {'error': repr(error)[:300]}
        for out in outputs:
            try:
                write_json(out, rec)
            except Exception:  # noqa: BLE001
                pass

    def loop():
        while True:
            time.sleep(interval_s)
            once()
    threading.Thread(target=loop, name='text-mix-audit', daemon=True).start()
    atexit.register(once)
    return once


# ------------------------------------------------------------------------------------------- preflight (rank 0)


def preflight(dataset_path, config, seed, n_episodes=64, n_keys=200000):
    """Columns exist; on n_episodes episodes: I = first line of I+PM, I+PM has the progress + memory lines, the I+PM-unk
    column = unk_prompt(I) (unk), the I+M / I+P columns start with the instruction (mix4); wrong: every task has >= 2
    episodes; decision rates over n_keys keys within 5 sigma."""
    root = Path(dataset_path)
    meta = root / 'meta'
    modality = json.loads((meta / 'modality.json').read_text())
    info = json.loads((meta / 'info.json').read_text())
    ann = modality.get('annotation', {})
    problems, columns = [], {}
    needed = dict(config['columns'])
    needed.setdefault('I', KEY['I'])
    for cond, key in needed.items():
        sub = key[len('annotation.'):]
        if sub not in ann:
            problems.append('%s not in modality.json' % key)
            continue
        columns[cond] = ann[sub].get('original_key', key)
        if columns[cond] not in info.get('features', {}):
            problems.append('%s not in info.json' % columns[cond])
    tasks = {}
    for line in (meta / 'tasks.jsonl').read_text().splitlines():
        if line.strip():
            t = json.loads(line)
            tasks[int(t['task_index'])] = t['task']
    episodes = [json.loads(x) for x in (meta / 'episodes.jsonl').read_text().splitlines() if x.strip()]
    rows = 0
    bad = {}
    if not problems:
        import pandas as pd_
        picks = sorted({int(round(i * (len(episodes) - 1) / max(1, n_episodes - 1))) for i in range(n_episodes)})
        for ep in picks:
            m = episodes[ep]
            eid = int(m['episode_index'])
            path = root / info['data_path'].format(episode_chunk=eid // int(info['chunks_size']), episode_index=eid)
            df = pd_.read_parquet(path, columns=sorted(set(columns.values())))
            n = min(len(df), int(m['length']))
            for r in range(n):
                txt = {c: tasks[int(df[col].iloc[r])] for c, col in columns.items()}
                rows += 1
                instr = txt['I']
                sp = split_prompt(txt['I+PM'])
                checks = {'ipm_first_line_is_I': sp['instruction'] == instr,
                          'ipm_has_progress_memory': sp['progress'] is not None and sp['memory'] is not None and not sp['extra']}
                if 'I+PM-unk' in txt:
                    checks['unk_is_unk_prompt'] = txt['I+PM-unk'] == unk_prompt(instr)
                for c in ('I+M', 'I+P'):
                    if c in txt:
                        checks['%s_first_line_is_I' % c] = txt[c].split('\n', 1)[0] == instr
                for k, ok in checks.items():
                    if not ok:
                        bad[k] = bad.get(k, 0) + 1
        if bad:
            problems.append('row checks failed: %s' % bad)
    if config['mode'] == 'wrong':
        per_task = {}
        for e in episodes:
            per_task[e.get('task_name')] = per_task.get(e.get('task_name'), 0) + 1
        if None in per_task or min(per_task.values()) < 2:
            problems.append('wrong: tasks with < 2 episodes or no task_name: %s' % per_task)
    hits = {}
    for k in range(n_keys):
        kind, _ = decide(config, (seed, 0, k // 1024, k % 997, k))
        hits[kind] = hits.get(kind, 0) + 1
    frac = {k: round(v / n_keys, 5) for k, v in hits.items()}
    if config['mode'] in ('unk', 'wrong'):
        p = float(config['p'])
        z = (hits.get(config['mode'], 0) - p * n_keys) / math.sqrt(n_keys * p * (1 - p))
        if abs(z) > 5:
            problems.append('decision fraction %s is %.1f sigma from p' % (frac, z))
    else:
        for kind in ('own',) + tuple(c for c in MIX if c != 'I+PM'):
            z = (hits.get(kind, 0) - n_keys / 4.0) / math.sqrt(n_keys * 0.25 * 0.75)
            if abs(z) > 5:
                problems.append('mix share %s %.1f sigma from 1/4' % (kind, z))
    return {'version': VERSION, 'mode': config['mode'], 'dataset': str(root), 'columns': columns, 'rows_checked': rows,
            'row_failures': bad, 'decision_fractions': frac, 'problems': problems, 'pass': not problems,
            'at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'host': socket.gethostname()}
