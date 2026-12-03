"""Whole-field dropout for GR00T N1.6 fine-tuning (Context-for-VLA, 2026-10-11; wave g16fd30,
project notes, stage-1 closure item P1-3).

The GR00T counterpart of the pi0.5 field dropout w4f (scripts/w4/w4_data.py, version w4-field-dropout-v1). A run trains
a field condition (RoboCasa I+PM: the instruction, then the lines "progress: ..." and "memory: ..."), but each training
sample is, with probability p, given the instruction-only prompt instead: the same frame's string in the drop column
(annotation.human.cond_I), which equals the first line of its I+PM prompt and is exactly what the evaluation drop probe
sends (the runner's condition-I rendering). Whole field: all field lines go together, never one alone and never token by
token. Nothing else of the sample (frames, state, action chunk, augmentation, sample order) changes.

Decision -- a pure function of the sample's draw in the run's stream; no RNG state is consumed:

    dropped = stable_int(VERSION, mix_seed, epoch, pos, episode, step) < int(p * 2**63)

  stable_int     w1_data.stable_int (sha256 of '|'.join(parts), first 8 bytes little endian, >> 1)
  mix_seed       ShardedMixtureDataset.seed when the shard is drawn: the run seed (after a resume the GR00T trainer
                 reseeds the mixture with seed + global_step, so resumed draws get fresh decisions, like fresh data)
  epoch, pos     the mixture's epoch and the draw's position in that epoch's global shard schedule (taken before the
                 per-rank / per-worker split, so the decision does not depend on the GPU or DataLoader worker count)
  episode, step  the frame: index into the view's meta/episodes.jsonl, step index within the episode
A frame belongs to exactly one shard and a schedule position is one draw of one shard, so every training-sample draw
has its own independent decision -- pi0.5's (seed, global sample index) rule in GR00T's shard-based sample stream.
As in pi0.5, masks of different p for one key are nested (the threshold is monotone in p).

Off unless launch_finetune_fd.py calls install(): importing this module patches nothing, and launch_finetune_ctx.py
(used by every other GR00T run) is unchanged. The record helpers at the top need only the standard library
(prepare_groot_runs.py imports them on the dev host); the dataset classes need the GR00T runtime.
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

VERSION = 'g16-field-dropout-v1'
DROP_TO = 'I'
FIELDS = ('progress', 'memory')
RULE = ("dropped = stable_int('%s', mix_seed, epoch, pos, episode, step) < int(p * 2**63); stable_int = "
        "w1_data.stable_int; mix_seed = the GR00T ShardedMixtureDataset seed when the shard is drawn, epoch/pos = the "
        "draw's epoch and position in the global shard schedule, episode/step = the frame; a dropped sample's prompt is "
        "the same frame's '%s' column string (the instruction = the first line of the field prompt), any other sample "
        "keeps the run condition's prompt" % (VERSION, DROP_TO))
LOG_SUBDIR = 'context_vla_field_dropout'


# ------------------------------------------------------------------------------------- record helpers (stdlib)


def stable_int(*parts):
    """= scripts/w1/w1_data.stable_int: process- and platform-independent 63-bit integer."""
    digest = hashlib.sha256('|'.join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], 'little') >> 1


def threshold_63(p, allow_zero=False):
    p = float(p)
    if not ((0.0 <= p if allow_zero else 0.0 < p) and p < 1.0):
        raise ValueError('field dropout p must be in (0, 1), got %r' % p)
    return int(p * (1 << 63))


def is_dropped(threshold, mix_seed, epoch, pos, episode, step):
    return stable_int(VERSION, int(mix_seed), int(epoch), int(pos), int(episode), int(step)) < int(threshold)


def dropout_record(p, language_key, drop_language_key):
    """The run.json field_dropout block (written by prepare_groot_runs.py --field-dropout; the job checks its CLI
    against it before training)."""
    return {'version': VERSION, 'p': float(p), 'threshold_63': threshold_63(p), 'drop_to': DROP_TO,
            'language_key': language_key, 'drop_language_key': drop_language_key, 'fields': list(FIELDS),
            'unit': 'sample draw (whole field: every field line at once)', 'rule': RULE,
            'mirrors': 'pi0.5 w4f (scripts/w4/w4_data.py, w4-field-dropout-v1): same p, same whole-field rule, same '
                       'drop target (the I prompt of the same frame = the evaluation drop probe prompt)'}


def validate_record(rec, p=None, language_key=None, drop_language_key=None):
    """Raise ValueError unless rec is a field_dropout block of this version agreeing with the given CLI values."""
    if not isinstance(rec, dict):
        raise ValueError('run.json has no field_dropout block')
    for key in ('version', 'p', 'threshold_63', 'drop_to', 'language_key', 'drop_language_key'):
        if key not in rec:
            raise ValueError('field_dropout lacks %r' % key)
    if rec['version'] != VERSION or rec['drop_to'] != DROP_TO:
        raise ValueError('field_dropout version/drop_to %s/%s, expected %s/%s' % (rec['version'], rec['drop_to'],
                                                                                 VERSION, DROP_TO))
    if int(rec['threshold_63']) != threshold_63(rec['p']):
        raise ValueError('field_dropout threshold %s != int(p * 2**63) for p=%s' % (rec['threshold_63'], rec['p']))
    if p is not None and float(p) != float(rec['p']):
        raise ValueError('--field-dropout-p %s != run.json p %s' % (p, rec['p']))
    if language_key is not None and language_key != rec['language_key']:
        raise ValueError('--language-key %s != run.json field_dropout.language_key %s' % (language_key, rec['language_key']))
    if drop_language_key is not None and drop_language_key != rec['drop_language_key']:
        raise ValueError('--field-dropout-to-key %s != run.json %s' % (drop_language_key, rec['drop_language_key']))
    if rec['language_key'] == rec['drop_language_key']:
        raise ValueError('drop key equals the training language key')
    return rec


def make_config(rec, log_dir, allow_zero=False):
    """Runtime config copied into every dataset instance (instance attribute, so it survives any DataLoader start
    method). allow_zero: tests only (p = 0 must reproduce upstream byte for byte)."""
    t = threshold_63(rec['p'], allow_zero=allow_zero)
    return {'version': VERSION, 'p': float(rec['p']), 'threshold_63': t, 'language_key': rec['language_key'],
            'drop_language_key': rec['drop_language_key'], 'log_dir': str(log_dir) if log_dir else None}


def field_names(text):
    """Names of the field lines of a prompt (lines after the first, 'name: value')."""
    return [line.split(':', 1)[0].strip() for line in text.split('\n')[1:] if ':' in line]


# ------------------------------------------------------------------------------------- GR00T dataset classes

CONFIG = None  # set by install(); copied into every dataset instance at construction (main process)

try:
    import pandas as pd
    from gr00t.data.dataset.sharded_mixture_dataset import ShardedMixtureDataset
    from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset, extract_step_data
    from gr00t.data.types import MessageType
except ImportError:  # dev-host tools (prepare_groot_runs.py) only need the record helpers above
    ShardedMixtureDataset = ShardedSingleStepDataset = extract_step_data = MessageType = pd = None


if ShardedSingleStepDataset is not None:

    class FieldDropoutSingleStepDataset(ShardedSingleStepDataset):
        """ShardedSingleStepDataset whose get_shard(idx, draw) serves the drop column's string to dropped samples.
        Sharding, episode loading, the processor call and the order of datapoints are upstream's; a kept sample goes
        through upstream get_datapoint unchanged."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if CONFIG is None:
                raise RuntimeError('groot_field_dropout.install() was not called')
            self.field_dropout = dict(CONFIG)
            fd = self.field_dropout
            lang = list(self.modality_configs['language'].modality_keys)
            if lang != [fd['language_key']]:
                raise ValueError('field dropout: training language key %s != %s' % (lang, fd['language_key']))
            key = fd['drop_language_key']
            if not key.startswith('annotation.'):
                raise ValueError('field dropout: drop key %r is not an annotation column' % key)
            annotations = self.episode_loader.modality_meta.get('annotation', {})
            sub = key[len('annotation.'):]
            if sub not in annotations:
                raise ValueError('field dropout: %r not listed under annotation in %s/meta/modality.json'
                                 % (sub, self.dataset_path))
            self._fd_column = annotations[sub].get('original_key', key)
            if self._fd_column not in self.episode_loader.feature_config:
                raise ValueError('field dropout: column %r not in %s/meta/info.json' % (self._fd_column, self.dataset_path))
            self._fd_threshold = int(fd['threshold_63'])

        def drop_texts(self, ep_idx):
            """The drop column's strings of episode ep_idx (rows aligned with episode_loader[ep_idx])."""
            loader = self.episode_loader
            meta = loader.episodes_metadata[ep_idx]
            episode_id = meta['episode_index']
            path = loader.dataset_path / loader.data_path_pattern.format(
                episode_chunk=episode_id // loader.chunk_size, episode_index=episode_id)
            column = pd.read_parquet(path, columns=[self._fd_column])[self._fd_column]
            n = min(len(column), int(meta['length']))  # = LeRobotEpisodeLoader.__getitem__'s truncation
            return [loader.tasks_map[int(x)] for x in column.iloc[:n]]

        def dropped_datapoint(self, episode_data, step_index, text):
            vla = extract_step_data(episode_data, step_index, self.modality_configs, self.embodiment_tag,
                                    self.allow_padding)
            full = vla.text
            if full.split('\n', 1)[0] != text:
                raise ValueError('field dropout: drop text %r is not the first line of the training prompt %r'
                                 % (text[:80], full[:160]))
            vla.text = text
            return self.processor([{'type': MessageType.EPISODE_STEP.value, 'content': vla}]), full == text

        def get_shard(self, idx, draw=None):
            if draw is None:
                raise RuntimeError('field dropout: shard %d requested without its draw key' % idx)
            datapoints, n, dropped, noop = [], 0, 0, 0
            for ep_idx, step_indices in self.sharded_episodes[idx]:
                episode_data = self.episode_loader[ep_idx]
                texts = None
                for step_index in step_indices:
                    n += 1
                    if self._fd_threshold and is_dropped(self._fd_threshold, draw['mix_seed'], draw['epoch'],
                                                         draw['pos'], ep_idx, step_index):
                        if texts is None:
                            texts = self.drop_texts(ep_idx)
                        point, same = self.dropped_datapoint(episode_data, step_index, texts[int(step_index)])
                        datapoints.append(point)
                        dropped += 1
                        noop += int(same)
                    else:
                        datapoints.append(self.get_datapoint(episode_data, step_index))
            log_shard(self.field_dropout.get('log_dir'), dict(draw, shard=int(idx), n=n, dropped=dropped, noop=noop))
            return datapoints

    class FieldDropoutMixtureDataset(ShardedMixtureDataset):
        """ShardedMixtureDataset that hands every shard draw its key (mix_seed, epoch, pos) to get_shard. The shard
        schedule, its per-rank/per-worker split and the in-shard shuffle are upstream's (n1d6 @ 9b37aa1c)."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if CONFIG is None:
                raise RuntimeError('groot_field_dropout.install() was not called')
            self.field_dropout = dict(CONFIG)
            self._fd_positions = None
            bad = [type(d).__name__ for d in self.datasets if not isinstance(d, FieldDropoutSingleStepDataset)]
            if bad:
                raise TypeError('field dropout: mixture datasets must be FieldDropoutSingleStepDataset, got %s' % bad)

        def filter_shard_sample_schedule(self):
            filtered = super().filter_shard_sample_schedule()
            stride = self.world_size * self.num_workers
            me = self.rank * self.num_workers + self.worker_id
            positions = [i for i in range(len(self.shard_sampling_schedule)) if i % stride == me]
            if [self.shard_sampling_schedule[i] for i in positions] != filtered:
                raise RuntimeError('field dropout: global schedule positions do not reproduce the worker schedule')
            self._fd_positions = positions
            return filtered

        def cache_next_shard(self):
            """Upstream cache_next_shard with the draw key passed to get_shard."""
            assert self._executor is not None
            if self.curr_shard_index + 1 >= len(self.worker_shard_sampling_schedule):
                self.epoch += 1
                self.shard_sampling_schedule = self.generate_shard_sampling_schedule()
                self.worker_shard_sampling_schedule = self.filter_shard_sample_schedule()
                self.curr_shard_index = -1
            print(f"Rank {self.rank}, Worker {self.worker_id}: Caching shard...")
            j = self.curr_shard_index + 1
            next_dataset_idx, next_shard_idx = self.worker_shard_sampling_schedule[j]
            draw = {'mix_seed': int(self.seed), 'epoch': int(self.epoch), 'pos': int(self._fd_positions[j]),
                    'rank': int(self.rank), 'worker': int(self.worker_id), 'dataset': int(next_dataset_idx)}
            self._cache_job = self._executor.submit(self.datasets[next_dataset_idx].get_shard, next_shard_idx, draw)


def install(config):
    """Route the GR00T DatasetFactory to the field-dropout classes (call before the training pipeline builds its
    datasets; DataLoader workers fork afterwards and inherit it)."""
    global CONFIG
    if ShardedSingleStepDataset is None:
        raise RuntimeError('the GR00T runtime (gr00t, pandas) is not importable')
    for key in ('version', 'p', 'threshold_63', 'language_key', 'drop_language_key', 'log_dir'):
        if key not in config:
            raise ValueError('field dropout config lacks %r' % key)
    if config['version'] != VERSION:
        raise ValueError('field dropout config version %s != %s' % (config['version'], VERSION))
    CONFIG = dict(config)
    from gr00t.data.dataset import factory
    factory.ShardedSingleStepDataset = FieldDropoutSingleStepDataset
    factory.ShardedMixtureDataset = FieldDropoutMixtureDataset
    return CONFIG


# ------------------------------------------------------------------------------------- audit (counts per shard)


def log_shard(log_dir, rec):
    """One line per loaded shard, per DataLoader worker, on the job's local disk (never NAS from a loader)."""
    if not log_dir:
        return
    os.makedirs(log_dir, exist_ok=True)
    name = 'r%02d-w%02d-p%d.jsonl' % (int(rec.get('rank', 0)), int(rec.get('worker', 0)), os.getpid())
    rec = dict(rec, at_unix=round(time.time(), 3))
    with open(os.path.join(log_dir, name), 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


def summarize(log_dir, p):
    """Totals over every shard line under log_dir. Counts are samples of loaded shards: each DataLoader worker
    consumes a prefix of its last (and prefetched) shard, so they slightly exceed the samples trained on."""
    total = dropped = noop = shards = 0
    per_rank = {}
    files = sorted(Path(log_dir).glob('*.jsonl')) if log_dir and Path(log_dir).is_dir() else []
    for path in files:
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            shards += 1
            total += int(r['n'])
            dropped += int(r['dropped'])
            noop += int(r.get('noop', 0))
            pr = per_rank.setdefault(str(r.get('rank', 0)), {'samples': 0, 'dropped': 0, 'shards': 0})
            pr['samples'] += int(r['n'])
            pr['dropped'] += int(r['dropped'])
            pr['shards'] += 1
    frac = dropped / float(total) if total else None
    z = (dropped - p * total) / math.sqrt(total * p * (1 - p)) if total else None
    return {'version': VERSION, 'p': p, 'updated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'host': socket.gethostname(), 'log_files': len(files), 'shard_loads': shards, 'samples_loaded': total,
            'dropped': dropped, 'noop_drops': noop, 'fraction': None if frac is None else round(frac, 6),
            'z_vs_p': None if z is None else round(z, 3), 'within_5_sigma': None if z is None else abs(z) <= 5,
            'per_rank': per_rank,
            'note': 'samples of loaded shards (each loader worker consumes a prefix of its last shard); one decision '
                    'per sample draw; noop_drops = dropped samples whose prompt had no field line'}


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp%d' % os.getpid())
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + '\n')
    os.replace(tmp, path)


def start_auditor(log_dir, outputs, p, interval_s=300):
    """Rank 0: rewrite the summary to every path in outputs every interval_s seconds and at exit. Never raises into
    training (a slow or failing NAS write only delays this daemon thread)."""
    def once():
        try:
            rec = summarize(log_dir, p)
        except Exception as error:  # noqa: BLE001 -- audit only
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

    threading.Thread(target=loop, name='field-dropout-audit', daemon=True).start()
    atexit.register(once)
    return once


# ------------------------------------------------------------------------------------- preflight (rank 0, pre-train)


def preflight(dataset_path, config, seed, n_episodes=64, n_keys=200000):
    """Checks on the staged dataset before training: both annotation columns exist; on n_episodes episodes spread over
    the view, every row's drop string is non-empty and equals the first line of its training prompt, and the field
    lines are the expected ones; the decision rule's drop fraction over n_keys keys is within 5 sigma of p.
    Returns the record ('pass', 'problems'); launch_finetune_fd.py refuses to train unless it passes."""
    import pandas as pd_  # the GR00T runtime has pandas + pyarrow
    root = Path(dataset_path)
    meta = root / 'meta'
    modality = json.loads((meta / 'modality.json').read_text())
    info = json.loads((meta / 'info.json').read_text())
    annotations = modality.get('annotation', {})
    columns = {}
    problems = []
    for role in ('language_key', 'drop_language_key'):
        key = config[role]
        sub = key[len('annotation.'):] if key.startswith('annotation.') else None
        if sub not in annotations:
            problems.append('%s %s not in modality.json annotation' % (role, key))
            continue
        columns[role] = annotations[sub].get('original_key', key)
        if columns[role] not in info.get('features', {}):
            problems.append('%s column %s not in info.json features' % (role, columns[role]))
    tasks = {}
    with open(meta / 'tasks.jsonl') as f:
        for line in f:
            t = json.loads(line)
            tasks[int(t['task_index'])] = t['task']
    with open(meta / 'episodes.jsonl') as f:
        episodes = [json.loads(line) for line in f]
    picks = sorted({int(round(i * (len(episodes) - 1) / max(1, n_episodes - 1))) for i in range(n_episodes)})
    rows = equal = noop = 0
    lines_hist, names_hist = {}, {}
    examples, bad = [], []
    if not problems:
        for ep in picks:
            m = episodes[ep]
            eid = int(m['episode_index'])
            path = root / info['data_path'].format(episode_chunk=eid // int(info['chunks_size']), episode_index=eid)
            df = pd_.read_parquet(path, columns=[columns['language_key'], columns['drop_language_key']])
            n = min(len(df), int(m['length']))
            for full_i, drop_i in zip(df[columns['language_key']].iloc[:n], df[columns['drop_language_key']].iloc[:n]):
                full, drop = tasks[int(full_i)], tasks[int(drop_i)]
                rows += 1
                ok = bool(drop) and full.split('\n', 1)[0] == drop
                equal += int(ok)
                noop += int(full == drop)
                k = len(full.split('\n'))
                lines_hist[k] = lines_hist.get(k, 0) + 1
                names = tuple(field_names(full))
                names_hist['+'.join(names) or '-'] = names_hist.get('+'.join(names) or '-', 0) + 1
                if not ok and len(bad) < 5:
                    bad.append({'episode': ep, 'full': full[:200], 'drop': drop[:200]})
                if ok and names and len(examples) < 2:
                    examples.append({'episode': ep, 'full': full[:200], 'drop': drop[:200]})
        if equal != rows:
            problems.append('%d of %d rows: drop string empty or not the first line of the training prompt'
                            % (rows - equal, rows))
        unexpected = [k for k in names_hist if k not in ('-', '+'.join(FIELDS))]
        if unexpected:
            problems.append('unexpected field lines %s (expected %s)' % (unexpected, '+'.join(FIELDS)))
    t = int(config['threshold_63'])
    hits = sum(is_dropped(t, seed, 0, k // 1024, k % 997, k) for k in range(n_keys))
    p = float(config['p'])
    z = (hits - p * n_keys) / math.sqrt(n_keys * p * (1 - p)) if 0 < p < 1 else 0.0
    if abs(z) > 5:
        problems.append('decision rule fraction %.5f over %d keys is %.1f sigma from p=%s' % (hits / n_keys, n_keys, z, p))
    rec = {'version': VERSION, 'dataset': str(root), 'config': {k: config[k] for k in ('p', 'threshold_63',
                                                                                      'language_key', 'drop_language_key')},
           'columns': columns, 'episodes_in_view': len(episodes), 'episodes_checked': len(picks), 'rows_checked': rows,
           'rows_drop_is_first_line': equal, 'rows_without_field_lines': noop, 'prompt_line_counts': lines_hist,
           'field_names': names_hist, 'decision_keys': n_keys, 'decision_fraction': round(hits / n_keys, 6),
           'decision_z': round(z, 3), 'examples': examples, 'bad_rows': bad, 'problems': problems, 'pass': not problems,
           'at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'host': socket.gethostname()}
    return rec
