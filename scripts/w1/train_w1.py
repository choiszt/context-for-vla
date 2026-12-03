#!/usr/bin/env python3
"""Wave-1 training entry: pi0.5 on RoboMME, RoboCasa365 or both, under one text condition; resumable.

Native OpenPI train.main (optimizer, loss, FSDP, EMA, Orbax, resume) from the unmodified pin, with the
pi05_libero recipe of the LIBERO ladder: full fine-tuning from pi05_base (all Wave-1 runs; --init robocasa75k
remains available for the official RoboCasa pi05_pretrain_human300 step-75000 params), batch 256 on 4 H100,
warmup 10k to 5e-5 then constant (cosine to 5e-5 over 1M steps), AdamW clip 1.0, EMA 0.999, action horizon 10,
max_token_len 256, discrete_state_input=False: state is never tokenized, and pi0.5 has no continuous state
input either, so state only feeds the RoboMME delta-action transform (the official RoboCasa checkpoint had a
discretized state inside its prompt; W1 prompts carry none). Normalization per environment: RoboMME quantile,
RoboCasa z-score. Checkpoints every --save-interval plus the final step.

Resume (--resume-step S, set by the worker after w1_resume.py restored the newest verified published train
state into the local checkpoint directory): native resume=True restores train_state + EMA params of step S;
the restored TrainState.step must be S + 1; the data loader starts at global batch S + 1 and the stream record
written when S was saved must match the resumed stream batch for batch; the loss-plateau bound keeps the first
loss of the run's first attempt. Every save writes <checkpoint dir>/stream/<step>.json (w1_data.stream_position)
for w1_publisher.py to publish next to the train state.

Fail-fast before any model initialization (any failure exits non-zero and frees the GPUs):
  release structure, subset counts, arrays, token lengths (<= 256, recounted with the pin's tokenizer path),
  prompt templates across all five conditions, N information-free and length-matched, progress 'none' at every
  episode start, consistency audit, local data files and frame counts, replayed-online alignment sample; per-env
  norm stats computed from this exact release with the W1 normalization type; sample-stream fingerprint equal to
  the one frozen at preparation (identical for all conditions of a mode/subset/seed), exact 1:1 mix and task
  balance, joint sub-streams equal to the single-environment streams, condition invariance of loaded samples;
  transformed samples (shapes, no truncation); on resume, the stream continuation. During training: non-finite
  metrics, and a loss that has not fallen below loss_drop_factor x the first logged loss by step 2000, abort.
"""
import argparse
import dataclasses
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import w1_checks as wc  # noqa: E402
import w1_data as wd  # noqa: E402

CONFIG_NAMES = {'robomme': 'pi05_w1_robomme', 'robocasa': 'pi05_w1_robocasa', 'joint': 'pi05_w1_joint'}
INITS = ('pi05_base', 'robocasa75k')
RECIPE = ('pi05_libero recipe: full fine-tuning, batch 256, AdamW(clip 1.0), warmup 10k -> 5e-5 constant, '
          'EMA 0.999, action horizon 10, max_token_len 256, discrete_state_input False')


def load_releases(a):
    releases = {}
    for env in wd.MODES[a.mode]:
        releases[env] = wd.EnvRelease(getattr(a, env + '_release'), env, getattr(a, env + '_data'))
    return releases


def tokenizer():
    """The SentencePiece model the pin's PaligemmaTokenizer loads (OPENPI_DATA_HOME cache, no network)."""
    import sentencepiece
    import openpi.shared.download as download
    path = download.maybe_download('gs://big_vision/paligemma_tokenizer.model', gs={'token': 'anon'})
    with path.open('rb') as f:
        return sentencepiece.SentencePieceProcessor(model_proto=f.read())


def make_dataset(releases, a, condition, sample_count=None, start_sample=0):
    count = sample_count if sample_count is not None else (a.steps + 1) * a.batch_size
    return wd.W1Dataset(releases, a.mode, condition, a.subset, a.seed, count, a.batch_size, start_sample=start_sample)


def training_dataset(releases, a):
    """The loader's dataset: the whole run, or on resume from saved loop step S the part from global batch
    S + 1 on (the native loop fetches one batch before training step S + 1 and one after every step)."""
    if a.resume_step is None:
        return make_dataset(releases, a, a.condition)
    first = a.resume_step + 1
    return make_dataset(releases, a, a.condition, sample_count=(a.steps - first + 1) * a.batch_size,
                        start_sample=first * a.batch_size)


def make_train_config(a, init_params):
    """OpenPI TrainConfig for one W1 run (config names pi05_w1_robomme / pi05_w1_robocasa / pi05_w1_joint)."""
    import openpi.training.config as config
    import openpi.training.weight_loaders as weights
    base = config.get_config('pi05_libero')
    factory = wd.make_data_config_factory()
    data = factory(repo_id='context-vla/w1', envs=wd.MODES[a.mode], norm_root=str(a.norm_root), subset=a.subset)
    model = dataclasses.replace(base.model, max_token_len=a.max_token_len)
    if not (model.pi05 and model.action_horizon == wd.HORIZON and not model.discrete_state_input
            and model.action_dim == wd.MODEL_ACTION_DIM):
        raise RuntimeError('pi05_libero model config changed in the pin')
    return dataclasses.replace(
        base, name=CONFIG_NAMES[a.mode], exp_name=a.run_dir.name, project_name='vla', data=data, model=model,
        weight_loader=weights.CheckpointWeightLoader(str(init_params)), checkpoint_base_dir=str(a.checkpoint_root),
        batch_size=a.batch_size, fsdp_devices=a.fsdp_devices, num_workers=a.workers, num_train_steps=a.steps,
        seed=a.seed, save_interval=a.save_interval, keep_period=None, log_interval=a.log_interval,
        resume=a.resume_step is not None, wandb_enabled=True)


def prechecks(a, releases, sp):
    record = {'mode': a.mode, 'condition': a.condition, 'subset': a.subset, 'seed': a.seed, 'steps': a.steps,
              'batch_size': a.batch_size, 'stream_version': wd.STREAM_VERSION, 'attempt': a.attempt,
              'normalization': {env: wd.NORM_TYPES[env] for env in releases}, 'releases': {}}
    # W2-text (2026-09-30): a run whose condition is a text-extension one (wd.W2_TEXT_CONDITIONS: D0/D25/D50/D100/
    # C/C+PM/I+PM-KV) is prepared with its release directory pointed at the text-extension release (its manifest
    # sha256 recorded in run.json as text_release_manifest_sha256), whose alignment-sample.json has no 'texts'
    # entry for the 5 W1/W2 conditions' peers and whose per-row shape check_release's template checks do not
    # describe (see w1_checks.py's 2026-09-30 comment) -- so only the run's own condition (plus 'I' for the
    # cross-condition invariance check) is checked, instead of the 5 W1/W2 conditions. a.text_release_manifest_sha256
    # is None for every W1/W2 run, so this whole branch is a no-op for them (identical to before).
    text_extension = a.text_release_manifest_sha256 is not None
    check_conditions = (a.condition,) if text_extension else wd.CONDITIONS
    invariance_conditions = (a.condition, 'I') if text_extension else wd.CONDITIONS
    for env, release in releases.items():
        record['releases'][env] = wc.check_release(release, a.subset, sp, conditions=check_conditions,
                                                   require_alignment=not a.allow_missing_alignment,
                                                   check_files=not a.skip_file_checks, max_tokens=a.max_token_len)
        if text_extension and env in a.text_release_manifest_sha256:
            got = wd.sha_file(release.dir / 'manifest.json')
            expected = a.text_release_manifest_sha256[env]
            wc.require(got == expected, '%s text-extension release manifest sha256 %s != '
                      'expected %s (staged release differs from the one prepared)' % (env, got, expected))
            record['releases'][env]['text_release_manifest_sha256'] = got
    record['max_token_len'] = a.max_token_len
    record['norm'] = wc.check_norm(a.norm_root, releases, a.subset)
    dataset = make_dataset(releases, a, a.condition)
    record['stream'] = wc.check_stream(dataset, a.expected_fingerprint)
    if a.mode == 'joint':
        singles = {env: wd.W1Dataset(releases, env, a.condition, a.subset, a.seed, 4096, a.batch_size)
                   for env in wd.MODES['joint']}
        record['joint_prefix'] = wc.check_joint_prefix(dataset, singles)
    spread = wd.stream_positions(len(dataset), head=64, spread=64)
    record['condition_invariance'] = wc.check_condition_invariance(
        lambda c: make_dataset(releases, a, c), invariance_conditions, a.condition, spread, full_items=4)
    if a.resume_step is not None:
        stream_file = stream_dir(a) / ('%d.json' % a.resume_step)
        wc.require(stream_file.is_file(), 'Resume from step %d without its stream record %s' % (a.resume_step, stream_file))
        stream_record = json.loads(stream_file.read_text())
        record['resume'] = wc.check_stream_resume(stream_record, training_dataset(releases, a), dataset, a.resume_step)
    return record, dataset


def check_transformed(cfg, dataset, sp, indices):
    """Model inputs of real samples: three 224x224 images, masks, 32-d state, 10x32 actions, 256 tokens that
    decode to the whole cleaned prompt (no truncation)."""
    import numpy as np
    import openpi.training.data_loader as loader
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    transformed = loader.transform_dataset(dataset, dc)
    out = []
    for i in indices:
        raw = dataset[i]
        ex = transformed[i]
        wc.require(sorted(ex['image']) == ['base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb'], 'image keys')
        wc.require(all(v.shape == (224, 224, 3) and v.dtype == np.uint8 for v in ex['image'].values()), 'image shapes')
        masks = {k: bool(v) for k, v in ex['image_mask'].items()}
        wc.require(masks['right_wrist_0_rgb'] == (raw['env'] == 'robocasa'), 'right image mask for ' + raw['env'])
        wc.require(ex['state'].shape == (32,) and ex['actions'].shape == (10, 32), 'state/action padding')
        wc.require(np.isfinite(ex['state']).all() and np.isfinite(ex['actions']).all(), 'non-finite inputs')
        dim = wd.ENV_SPEC[raw['env']]['action_dim']
        wc.require(not ex['actions'][:, dim:].any(), 'padded action dims are not zero')
        wc.require(ex['tokenized_prompt'].shape == (cfg.model.max_token_len,), 'token shape')
        n = int(ex['tokenized_prompt_mask'].sum())
        wc.require(n == wd.token_count(sp, raw['prompt']) and n <= cfg.model.max_token_len, 'prompt truncated or miscounted')
        cleaned = raw['prompt'].strip().replace('_', ' ').replace('\n', ' ')
        decoded = sp.decode([int(t) for t in ex['tokenized_prompt'][:n]])
        wc.require(decoded.strip() == cleaned, 'decoded prompt differs: %r vs %r' % (decoded[:80], cleaned[:80]))
        out.append({'index': int(i), 'env': raw['env'], 'tokens': n, 'actions_absmax': float(np.abs(ex['actions']).max()),
                    'masks': masks})
    return out


def make_loader(cfg, dataset, sharding=None):
    import openpi.training.data_loader as loader
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    stream = loader.TorchDataLoader(loader.transform_dataset(dataset, dc), local_batch_size=cfg.batch_size,
                                    sharding=sharding, shuffle=False, num_workers=cfg.num_workers, seed=cfg.seed)
    return loader.DataLoaderImpl(dc, stream)


def stream_dir(a):
    return a.checkpoint_root / CONFIG_NAMES[a.mode] / a.run_dir.name / 'stream'


def install_stream_recorder(checkpoints_module, full_dataset, directory, attempt):
    """Wrap the native save_state: after each save of loop step s, record where the stream stands (the next
    batch is s + 1) so a later attempt can prove it continues exactly there."""
    original = checkpoints_module.save_state

    def save_state(checkpoint_manager, state, data_loader, step):
        original(checkpoint_manager, state, data_loader, step)
        record = dict(wd.stream_position(full_dataset, int(step)), attempt=attempt, at_unix=time.time())
        directory.mkdir(parents=True, exist_ok=True)
        tmp = directory / ('%d.json.tmp' % step)
        tmp.write_text(json.dumps(record, indent=1) + '\n')
        tmp.replace(directory / ('%d.json' % step))

    checkpoints_module.save_state = save_state


def install_restore_check(checkpoints_module, resume_step, out_path):
    """Wrap the native restore_state: the restored TrainState.step must be resume_step + 1."""
    original = checkpoints_module.restore_state

    def restore_state(checkpoint_manager, state, data_loader, step=None):
        restored = original(checkpoint_manager, state, data_loader, step)
        got = int(restored.step)
        record = {'resume_step': resume_step, 'expected_train_state_step': resume_step + 1,
                  'restored_train_state_step': got, 'at_unix': time.time(), 'ok': got == resume_step + 1}
        out_path.write_text(json.dumps(record, indent=2) + '\n')
        if got != resume_step + 1:
            raise RuntimeError('Restored TrainState.step %d != %d' % (got, resume_step + 1))
        print('W1_RESTORE_CHECK_PASS ' + json.dumps(record), flush=True)
        return restored

    checkpoints_module.restore_state = restore_state


def first_logged_loss(metrics_path):
    """First loss the run ever logged (the first attempt's step-0 record), for the plateau bound on resume."""
    if not metrics_path.is_file():
        return None
    with metrics_path.open() as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if 'loss' in rec and math.isfinite(rec['loss']):
                return float(rec['loss'])
    return None


DEFAULTS = {'subset': 'd100', 'save_interval': 5000, 'batch_size': 256, 'fsdp_devices': 4, 'workers': 24,
            'log_interval': 20, 'init': 'pi05_base', 'loss_drop_factor': 0.9, 'max_token_len': wd.MAX_TOKEN_LEN}
# run.json (written by prepare_w1_wave1.py) -> arguments; paths in run.json are relative to --local-root.
RUN_JSON_FIELDS = ('mode', 'condition', 'subset', 'seed', 'steps', 'save_interval', 'batch_size', 'fsdp_devices',
                   'workers', 'init', 'loss_drop_factor', 'max_token_len',
                   'text_release_manifest_sha256')  # W2-text (2026-09-30); absent (None) for every W1/W2 run
RUN_JSON_PATHS = ('robomme_release', 'robomme_data', 'robocasa_release', 'robocasa_data', 'norm_root', 'weights')


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-json', type=Path, help='take every run parameter from a prepared run.json')
    p.add_argument('--local-root', type=Path, help='job-local root that run.json paths are relative to')
    p.add_argument('--attempt-dir', type=Path, help='per-attempt records (default: the run directory)')
    p.add_argument('--resume-step', type=int, help='saved loop step restored into the local checkpoint directory')
    p.add_argument('--project-root', type=Path)
    p.add_argument('--mode', choices=sorted(wd.MODES))
    p.add_argument('--condition', help='I, I+M, I+P, I+PM, N (or slugs IM, IP, IPM)')
    p.add_argument('--subset', choices=wd.SUBSETS)
    p.add_argument('--seed', type=int)
    p.add_argument('--steps', type=int)
    p.add_argument('--save-interval', type=int)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--fsdp-devices', type=int)
    p.add_argument('--workers', type=int)
    p.add_argument('--log-interval', type=int)
    p.add_argument('--init', choices=INITS)
    p.add_argument('--loss-drop-factor', type=float, help='abort if loss at step >= 2000 > factor x first loss')
    p.add_argument('--max-token-len', type=int, help='per mode, from run.json (release token audits + margin)')
    p.add_argument('--text-release-manifest-sha256',
                   help='W2-text only: expected sha256 of the staged text-extension release manifest.json; also '
                        'narrows the release/condition-invariance prechecks to the run\'s own condition (+ "I")')
    p.add_argument('--weights', type=Path, help='directory holding params/ of the --init checkpoint')
    p.add_argument('--robomme-release', type=Path)
    p.add_argument('--robomme-data', type=Path)
    p.add_argument('--robocasa-release', type=Path)
    p.add_argument('--robocasa-data', type=Path)
    p.add_argument('--norm-root', type=Path)
    p.add_argument('--run-dir', type=Path)
    p.add_argument('--checkpoint-root', type=Path)
    p.add_argument('--expected-fingerprint', help='stream fingerprint frozen at preparation (run.json)')
    p.add_argument('--cpu-audit', action='store_true', help='all checks + a real spawn loader batch, no training')
    p.add_argument('--audit-batch', type=int, default=32)
    p.add_argument('--audit-workers', type=int, default=2)
    p.add_argument('--allow-missing-alignment', action='store_true', help='tests only')
    p.add_argument('--skip-file-checks', action='store_true', help='tests only')
    a = p.parse_args(argv)
    if a.run_json is not None:
        if a.local_root is None:
            p.error('--run-json needs --local-root')
        run = json.loads(a.run_json.read_text())
        for key in RUN_JSON_FIELDS:
            if getattr(a, key) is None and key in run:
                setattr(a, key, run[key])
        for key in RUN_JSON_PATHS:
            if getattr(a, key) is None and run.get('paths', {}).get(key):
                setattr(a, key, a.local_root / run['paths'][key])
        a.expected_fingerprint = a.expected_fingerprint or run.get('expected_stream_fingerprint')
        a.project_root = a.project_root or a.local_root / 'code'
        a.run_dir = a.run_dir or a.run_json.parent
        a.checkpoint_root = a.checkpoint_root or a.local_root / 'checkpoints'
    for key, value in DEFAULTS.items():
        if getattr(a, key) is None:
            setattr(a, key, value)
    for key in ('project_root', 'mode', 'condition', 'seed', 'steps', 'weights', 'norm_root', 'run_dir', 'checkpoint_root'):
        if getattr(a, key) is None:
            p.error('--%s is required (directly or through --run-json)' % key.replace('_', '-'))
    a.condition = wd.canonical_condition(a.condition)
    a.attempt_dir = a.attempt_dir or a.run_dir
    a.attempt = a.attempt_dir.name if a.attempt_dir != a.run_dir else None
    for env in wd.MODES[a.mode]:
        if getattr(a, env + '_release') is None or getattr(a, env + '_data') is None:
            p.error('--%s-release and --%s-data are required for mode %s' % (env, env, a.mode))
    if a.batch_size % 2 and a.mode == 'joint':
        p.error('joint batches must be even')
    if a.resume_step is not None and not 0 <= a.resume_step < a.steps - 1:
        p.error('--resume-step must be a saved step before the final one')
    return a


def main(argv=None):
    a = parse(argv)
    sys.path.insert(0, str(a.project_root / 'third_party/openpi/src'))
    sys.path.insert(0, str(a.project_root / 'third_party/openpi/packages/openpi-client/src'))
    a.run_dir.mkdir(parents=True, exist_ok=True)
    a.attempt_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    sp = tokenizer()
    releases = load_releases(a)
    record, dataset = prechecks(a, releases, sp)
    init_params = a.weights / 'params'
    wc.require(a.resume_step is not None or init_params.is_dir(), 'Initialization params missing: %s' % init_params)
    cfg = make_train_config(a, init_params)
    probe = sorted(set(wd.stream_positions(len(dataset), head=8, spread=8)))
    record['transformed'] = check_transformed(cfg, dataset, sp, probe)
    record['precheck_seconds'] = round(time.monotonic() - started, 1)
    (a.attempt_dir / 'w1-precheck.json').write_text(json.dumps(record, indent=2) + '\n')
    print('W1_PRECHECK_PASS ' + json.dumps({'mode': a.mode, 'condition': a.condition, 'seed': a.seed,
                                             'fingerprint': record['stream']['fingerprint'], 'resume_step': a.resume_step,
                                             'seconds': record['precheck_seconds']}), flush=True)
    import numpy as np
    if a.cpu_audit:
        audit_cfg = dataclasses.replace(cfg, batch_size=a.audit_batch, num_workers=a.audit_workers)
        if a.resume_step is None:
            small = make_dataset(releases, a, a.condition, sample_count=4 * a.audit_batch)
        else:  # the first resumed samples, exactly as the resumed loader will produce them
            small = make_dataset(releases, a, a.condition, sample_count=4 * a.audit_batch,
                                 start_sample=(a.resume_step + 1) * a.batch_size)
        import jax
        sharding = jax.sharding.NamedSharding(jax.sharding.Mesh(jax.devices(), ('B',)), jax.sharding.PartitionSpec('B'))
        stream = make_loader(audit_cfg, small, sharding)
        t0 = time.monotonic()
        observation, targets = next(iter(stream))
        first_batch_s = time.monotonic() - t0
        wc.require(targets.shape == (a.audit_batch, 10, 32), 'collated action shape %s' % (targets.shape,))
        wc.require(observation.tokenized_prompt.shape == (a.audit_batch, a.max_token_len), 'collated token shape')
        wc.require(np.isfinite(np.asarray(targets)).all(), 'non-finite collated targets')
        audit = {'status': 'passed', **{k: record[k] for k in ('mode', 'condition', 'subset', 'seed', 'normalization')},
                 'fingerprint': record['stream']['fingerprint'], 'resume': record.get('resume'),
                 'spawn_workers_tested': a.audit_workers, 'collated_batch_tested': a.audit_batch,
                 'first_batch_seconds': round(first_batch_s, 2),
                 'image_masks': {k: np.asarray(v).tolist()[:8] for k, v in observation.image_masks.items()},
                 'first_identities': [small.identity(i) for i in range(8)],
                 'first_prompts': [small[i]['prompt'] for i in range(2)]}
        (a.attempt_dir / 'cpu-loader-audit.json').write_text(json.dumps(audit, indent=2) + '\n')
        print(json.dumps(audit), flush=True)
        return
    import jax
    import wandb
    import openpi.training.checkpoints as checkpoints
    import openpi.training.data_loader as loader
    from train_posttrain import wrap_metrics_initializer
    if len(jax.devices()) != a.fsdp_devices or any(d.platform != 'gpu' for d in jax.devices()):
        raise RuntimeError('Requested GPU mesh is not present')

    def create_data_loader(native_config, *, sharding=None, shuffle=False, **kwargs):
        return make_loader(native_config, training_dataset(releases, a), sharding)

    loader.create_data_loader = create_data_loader
    install_stream_recorder(checkpoints, dataset, stream_dir(a), a.attempt)
    if a.resume_step is not None:
        install_restore_check(checkpoints, a.resume_step, a.attempt_dir / 'restore-check.json')
    spec = importlib.util.spec_from_file_location('openpi_native_train', a.project_root / 'third_party/openpi/scripts/train.py')
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    first_loss = {}
    if a.resume_step is not None:
        carried = first_logged_loss(a.run_dir / 'metrics.jsonl')
        if carried is not None:
            first_loss['value'] = carried
    plateau_check = a.resume_step is None or 'value' in first_loss

    memory_logged = {}

    def gpu_memory():
        """Per-device BFC stats; peak_bytes_in_use after step 0 is the train step's peak (compiled on a real batch)."""
        import jax
        out = []
        for d in jax.local_devices():
            s = d.memory_stats() or {}
            out.append({'device': str(d), **{k: int(s[k]) for k in ('peak_bytes_in_use', 'bytes_in_use', 'bytes_limit',
                                                                    'largest_alloc_size', 'bytes_reserved') if k in s}})
        return out

    def record_metrics(values, *args, **kwargs):
        rec = {k: float(v) for k, v in values.items() if k in ('loss', 'grad_norm', 'param_norm')}
        if not rec:
            return
        if not all(math.isfinite(v) for v in rec.values()):
            raise FloatingPointError('Non-finite training metric: %s' % rec)
        try:
            mem = gpu_memory()
            peak = max((m.get('peak_bytes_in_use', 0) for m in mem), default=0)
            rec['gpu_peak_gib'] = round(peak / 2**30, 2)
            if not memory_logged:
                memory_logged['first'] = {'step': kwargs.get('step'), 'devices': mem, 'max_token_len': a.max_token_len,
                                          'at_unix': time.time()}
                (a.attempt_dir / 'gpu-memory.json').write_text(json.dumps(memory_logged['first'], indent=1) + '\n')
                limit = min((m.get('bytes_limit', 0) for m in mem), default=0)
                print('W1_GPU_MEMORY ' + json.dumps({'step': kwargs.get('step'), 'peak_gib': round(peak / 2**30, 2),
                                                     'limit_gib': round(limit / 2**30, 2)}), flush=True)
        except Exception as exc:  # noqa: BLE001  (observability only)
            rec['gpu_memory_error'] = repr(exc)[:200]
        step = kwargs.get('step')
        if 'loss' in rec and plateau_check:
            first_loss.setdefault('value', rec['loss'])
            if step is not None and step >= 2000 and rec['loss'] > a.loss_drop_factor * first_loss['value']:
                raise RuntimeError('Loss has not decreased by step %s: %.5f vs %.5f (factor %.2f)'
                                   % (step, rec['loss'], first_loss['value'], a.loss_drop_factor))
        rec.update(step=step, attempt=a.attempt, elapsed_s=time.monotonic() - started, at_unix=time.time())
        with (a.run_dir / 'metrics.jsonl').open('a') as f:
            f.write(json.dumps(rec) + '\n')
            f.flush()

    wrap_metrics_initializer(native, wandb, record_metrics)
    (a.attempt_dir / 'training-config.json').write_text(json.dumps({
        'config_name': cfg.name, 'mode': a.mode, 'condition': a.condition, 'subset': a.subset, 'seed': a.seed,
        'steps': a.steps, 'batch_size': a.batch_size, 'fsdp_devices': a.fsdp_devices, 'workers': a.workers,
        'save_interval': a.save_interval, 'keep_period': None, 'log_interval': a.log_interval,
        'max_token_len': a.max_token_len, 'action_horizon': wd.HORIZON, 'init': a.init,
        'checkpoint_initialization': str(init_params), 'recipe': RECIPE,
        'state_input': 'none (not tokenized, no continuous path in pi0.5; RoboMME deltas only)',
        'normalization': {env: wd.NORM_TYPES[env] for env in releases},
        'lr_schedule': dataclasses.asdict(cfg.lr_schedule), 'optimizer': dataclasses.asdict(cfg.optimizer),
        'ema_decay': cfg.ema_decay, 'stream_fingerprint': record['stream']['fingerprint'],
        'loss_drop_factor': a.loss_drop_factor, 'plateau_check': plateau_check,
        'attempt': a.attempt, 'resume_step': a.resume_step, 'resume': record.get('resume'),
        'train_frames': {env: r['train_frames'] for env, r in record['releases'].items()},
        'releases': {env: r['release'] for env, r in record['releases'].items()},
        'norm_asset_id': 'w1-' + a.subset, 'native_entrypoint': 'openpi/scripts/train.py:main',
        'checkpoint_dir': str(cfg.checkpoint_dir)}, indent=2) + '\n')
    try:
        native.main(cfg)
        (a.attempt_dir / 'train-complete.json').write_text(json.dumps({
            'status': 'complete', 'steps': a.steps, 'resume_step': a.resume_step,
            'elapsed_s': time.monotonic() - started}) + '\n')
    finally:
        wandb.finish()


if __name__ == '__main__':
    main()
