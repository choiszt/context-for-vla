#!/usr/bin/env python3
"""CPU checks of the GR00T N1.6 +blind switch (Context-for-VLA, 2026-11-05; a project note).

train  (check 1; system python3 drives it) the real training entry chain of a prepared +blind run without GPUs, with the
       drivers of check_g16f_trainable.py (imported, unchanged): run.json -> <run>/code/groot_train.py -> torchrun stand-in ->
       <run>/code/launch_finetune_blind.py (tyro CLI, the +blind checks, the trainer swap, context_vla_blind_record.json) ->
       gr00t.experiment.experiment.run(config) -> Gr00tN1d6Pipeline.setup(), where this check takes over: the real
       _create_dataset() of the run's view and _create_collator(); then the trainer class experiment.run instantiates
       (groot_blind.Gr00tTrainerBlind over Gr00tTrainer), built on CPU with the TrainingArguments experiment.run passes
       (minus DeepSpeed / bf16 / tf32, --workers DataLoader workers instead of 8; a one-parameter stand-in model: the data
       path never touches the model), and its own get_train_dataloader() -- the real DataLoader, fork workers, per-device
       batch 640 / 8 = 80. For --batches batches: every image tensor (pixel_values slice of every image of every sample) must
       be byte-identical to the first, and constant per channel; its sha256 is recorded. Controls on the same dataset: the
       raw frames of a few samples are not zero, the upstream (non-blind) get_datapoint of the same samples gives differing
       image tensors, and the processor's eval transform of an all-zero 224 x 224 request frame (the serving path) gives the
       same image tensor as training.
serve  (check 2; GR00T python) the server object a -blind bundle builds (its serve_groot_policy.blind_build: GrootAdapter +
       GrootModel, Gr00tPolicy with groot_blind.install_policy), on CPU (test-only attention shim of cpu_check_n16.py), real
       weights. One LIBERO observation (state, prompt) is sent with different images (a real training frame, seeded noise,
       all zeros); the flow-matching noise is the adapter's own explicit noise: default_rng(stable_seed(experiment_seed,
       task_id, init_id, chunk_index)) with the same four values for every request, injected in place of the action head's
       single torch.randn (NoiseHook; any other draw raises). Pass: the blind actions are bit-identical across images (and a
       repeat of the first request reproduces them: CPU determinism). Control: with the hook removed the same requests give
       different actions, and the all-zero image gives exactly the blind actions; the served image tensor equals check 1's.
Usage (dev host; take the heavy lock):
  flock /tmp/context-vla-heavy.lock python3 scripts/groot/check_blind_cpu.py train --run-dir runs/<run> --work DIR --report FILE
  flock /tmp/context-vla-heavy.lock /tmp/context-vla-groot-n16-20261003/venv/bin/python scripts/groot/check_blind_cpu.py serve \
      --bundle-code DIR --checkpoint runs/<ref>/checkpoints/20000 --run-json runs/<blind run>/run.json --dataset DIR --report FILE
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_g16f_trainable as g16f  # noqa: E402  (drivers reused as a library)


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def tensor_sha(t):
    import numpy as np
    a = t.detach().cpu().contiguous().numpy() if hasattr(t, 'detach') else np.ascontiguousarray(t)
    return sha_bytes(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())


def pv_structure(pv):
    if isinstance(pv, (list, tuple)):
        return {'type': type(pv).__name__, 'len': len(pv), 'first_shapes': [list(getattr(x, 'shape', [])) for x in pv[:3]],
                'dtype': str(getattr(pv[0], 'dtype', None)) if len(pv) else None}
    return {'type': type(pv).__name__, 'shape': list(pv.shape), 'dtype': str(pv.dtype)}


def image_slices(inputs, n_images):
    """pixel_values of a collated batch split into one tensor per image: Eagle returns a list (one entry per image, or per
    sample with its images stacked) or one tensor (n_images * tiles, ...)."""
    pv = inputs['pixel_values']
    if isinstance(pv, (list, tuple)):
        if len(pv) == n_images:
            return list(pv), 1
        if n_images % len(pv) == 0 and all(x.shape[0] == n_images // len(pv) for x in pv):
            return [img for x in pv for img in x], 1
        raise RuntimeError('pixel_values %s do not split into %d images' % (pv_structure(pv), n_images))
    if pv.shape[0] % n_images:
        raise RuntimeError('pixel_values %s do not split into %d images' % (tuple(pv.shape), n_images))
    per = pv.shape[0] // n_images
    return [pv[i * per:(i + 1) * per] for i in range(n_images)], per


def channel_values(t):
    """Per-channel (min, max) of an image tensor (..., C, H, W); overall (min, max) for any other layout."""
    if t.ndim < 3:
        return [[float(t.min()), float(t.max())]]
    c = t.shape[-3]
    x = t.reshape(-1, c, t.shape[-2] * t.shape[-1]).transpose(0, 1).reshape(c, -1)
    return [[float(x[i].min()), float(x[i].max())] for i in range(c)]


def batch_report(inputs, n_views):
    import torch
    b = int(inputs['state'].shape[0])
    slices, per = image_slices(inputs, b * n_views)
    hashes = [tensor_sha(s) for s in slices]
    ids = inputs['input_ids']
    return {'keys': {k: ([list(v.shape), str(v.dtype)] if hasattr(v, 'shape') else pv_structure(v))
                     for k, v in inputs.items()},
            'samples': b, 'images': len(slices), 'tiles_per_image': per, 'unique_image_sha256': sorted(set(hashes)),
            'first_image_channels_min_max': channel_values(slices[0]),
            'unique_input_ids_rows': len({tuple(r.tolist()) for r in ids}),
            'unique_state_rows': len({tuple(r.reshape(-1).tolist()) for r in inputs['state']}),
            'action_finite': bool(torch.isfinite(inputs['action']).all()) if 'action' in inputs else None}


# ------------------------------------------------------------------------------------------------ check 1 (hook side)


def train_hook():
    """Inside the GR00T runtime (started by the torchrun stand-in): sys.argv = [hook, launch_script, *launcher args]."""
    import runpy
    launch_script, args = sys.argv[1], sys.argv[2:]
    report_path = Path(os.environ['CHECK_REPORT'])
    report = {'launcher': launch_script, 'launcher_sha256': sha_bytes(Path(launch_script).read_bytes()),
              'launcher_args': args, 'hook_started_unix': time.time()}
    import torch
    torch.set_num_threads(int(os.environ.get('CHECK_THREADS', '4')))
    from gr00t.model.gr00t_n1d6.setup import Gr00tN1d6Pipeline

    def setup(self):
        try:
            train_check(self, report, launch_script)
        except Exception as exc:  # noqa: BLE001
            report['ok'] = False
            report['error'] = repr(exc)
            report['traceback'] = traceback.format_exc()[-4000:]
        report_path.write_text(json.dumps(report, indent=1, default=str) + '\n')
        print('CHECK_BLIND_TRAIN_HOOK_DONE', report_path, report.get('ok'), flush=True)
        sys.stdout.flush()
        os._exit(0)

    Gr00tN1d6Pipeline.setup = setup
    sys.path.insert(0, str(Path(launch_script).parent))
    sys.argv = [launch_script] + args
    runpy.run_path(launch_script, run_name='__main__')
    report['ok'] = False
    report['error'] = 'launcher returned without reaching Gr00tN1d6Pipeline.setup'
    report_path.write_text(json.dumps(report, indent=1, default=str) + '\n')
    sys.exit(3)


def train_check(self, report, launch_script):
    import resource
    import numpy as np
    import torch
    from transformers import TrainingArguments
    import gr00t.experiment.experiment as experiment
    from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset, extract_step_data
    from gr00t.data.types import MessageType, VLAStepData
    import groot_blind  # the run's code/ copy (the launcher's directory is first on sys.path)

    n_batches, workers = int(os.environ['CHECK_BATCHES']), int(os.environ['CHECK_WORKERS'])
    cfg = self.config
    out = Path(cfg.training.output_dir)
    report['groot_blind'] = {'file': groot_blind.__file__, 'sha256': sha_bytes(Path(groot_blind.__file__).read_bytes()),
                             'version': groot_blind.VERSION}
    for name in ('context_vla_launch.json', groot_blind.RECORD_NAME):
        report[name] = json.loads((out / name).read_text()) if (out / name).is_file() else None
    t = time.time()
    train_ds, _ = self._create_dataset(self.save_cfg_dir)
    collator = self._create_collator()
    report['dataset_seconds'] = round(time.time() - t, 1)
    report['data'] = g16f.data_report(train_ds)
    cls = experiment.Gr00tTrainer
    report['trainer_class_mro'] = [c.__module__ + '.' + c.__name__ for c in cls.__mro__[:3]]

    class Standin(torch.nn.Module):  # the trainer needs a model; nothing in the data path uses it
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, inputs=None, **kwargs):
            return {'loss': self.w.sum()}

    tr = cfg.training
    args = TrainingArguments(
        output_dir=str(out), max_steps=tr.max_steps, per_device_train_batch_size=tr.global_batch_size // tr.num_gpus,
        per_device_eval_batch_size=tr.eval_batch_size, gradient_accumulation_steps=tr.gradient_accumulation_steps,
        learning_rate=tr.learning_rate, lr_scheduler_type=tr.lr_scheduler_type, weight_decay=tr.weight_decay,
        warmup_ratio=tr.warmup_ratio, max_grad_norm=tr.max_grad_norm, logging_steps=tr.logging_steps,
        save_steps=tr.save_steps, save_total_limit=tr.save_total_limit, fp16=False, bf16=False, tf32=False,
        gradient_checkpointing=tr.gradient_checkpointing, optim=tr.optim, dataloader_num_workers=workers, report_to='none',
        seed=cfg.data.seed, deepspeed=None, ddp_find_unused_parameters=False, eval_strategy=tr.eval_strategy,
        batch_eval_metrics=True, remove_unused_columns=tr.remove_unused_columns, ignore_data_skip=True, use_cpu=True)
    trainer = cls(model=Standin(), args=args, train_dataset=train_ds, eval_dataset=None, data_collator=collator,
                  multiprocessing_context=cfg.data.multiprocessing_context)
    report['callbacks'] = [type(c).__name__ for c in trainer.callback_handler.callbacks]
    save_cb = [c for c in trainer.callback_handler.callbacks if type(c).__name__ == 'SaveAtSteps']
    report['save_at_steps'] = sorted(save_cb[0].at) if save_cb else None
    report['datasets_class'] = [type(ds).__module__ + '.' + type(ds).__name__ for ds in train_ds.datasets]
    report['all_blind'] = groot_blind.all_blind(train_ds)
    report['run_config'] = {'max_steps': tr.max_steps, 'save_steps': tr.save_steps, 'global_batch_size': tr.global_batch_size,
                            'num_gpus': tr.num_gpus, 'per_device_batch': tr.global_batch_size // tr.num_gpus,
                            'learning_rate': tr.learning_rate, 'lr_scheduler_type': str(trainer.args.lr_scheduler_type),
                            'warmup_ratio': tr.warmup_ratio, 'hf_warmup_steps': trainer.args.get_warmup_steps(tr.max_steps),
                            'weight_decay': tr.weight_decay, 'seed': cfg.data.seed,
                            'formalize_language': cfg.model.formalize_language, 'color_jitter': cfg.model.color_jitter_params,
                            'dataloader_workers_real': tr.dataloader_num_workers, 'dataloader_workers_here': workers,
                            'multiprocessing_context': cfg.data.multiprocessing_context}
    video = cfg.data.modality_configs[cfg.data.datasets[0].embodiment_tag]['video']
    n_views = len(video.modality_keys) * len(video.delta_indices)
    report['video'] = {'keys': list(video.modality_keys), 'delta_indices': list(video.delta_indices), 'images_per_sample': n_views}

    # the real DataLoader of the trainer
    t = time.time()
    dl = trainer.get_train_dataloader()
    report['dataloader'] = {'class': type(dl).__name__, 'batch_size': dl.batch_size, 'num_workers': dl.num_workers,
                            'persistent_workers': dl.persistent_workers,
                            'multiprocessing_context': str(getattr(dl.multiprocessing_context, '_name', dl.multiprocessing_context))}
    it = iter(dl)
    batches, constant = [], None
    for i in range(n_batches):
        batch = next(it)
        r = batch_report(batch['inputs'], n_views)
        r['seconds_since_start'] = round(time.time() - t, 1)
        batches.append(r)
        print('BATCH', i, json.dumps({k: r[k] for k in ('samples', 'images', 'unique_image_sha256', 'unique_input_ids_rows')}),
              flush=True)
        if i == 0:
            first = image_slices(batch['inputs'], r['samples'] * n_views)[0][0]
            constant = {'sha256': r['unique_image_sha256'][0] if len(r['unique_image_sha256']) == 1 else None,
                        'shape': list(first.shape), 'dtype': str(first.dtype), 'channels_min_max': channel_values(first)}
    it._shutdown_workers()
    report['batches'] = batches
    all_hashes = sorted({h for r in batches for h in r['unique_image_sha256']})
    report['image_constant'] = dict(constant or {}, unique_over_all_batches=all_hashes,
                                    images_checked=sum(r['images'] for r in batches),
                                    samples_checked=sum(r['samples'] for r in batches))

    # controls on the same (blind) dataset: raw frames, upstream get_datapoint, eval transform of a 224 x 224 zero frame
    ds = train_ds.datasets[0]
    ep_idx, steps = ds.sharded_episodes[0][0]
    episode = ds.episode_loader[ep_idx]
    picks = [int(s) for s in list(steps)[:6]]
    raw = [extract_step_data(episode, s, ds.modality_configs, ds.embodiment_tag, ds.allow_padding) for s in picks]
    proc = ds.processor
    report['processor_training_mode'] = getattr(proc, 'training', None)
    blind_feats = [ds.get_datapoint(episode, s) for s in picks]
    plain_feats = [ShardedSingleStepDataset.get_datapoint(ds, episode, s) for s in picks]  # upstream, no blank
    bl = batch_report(collator(blind_feats)['inputs'], n_views)
    pl = batch_report(collator(plain_feats)['inputs'], n_views)
    report['control'] = {
        'episode': int(ep_idx), 'steps': picks,
        'raw_frames': [{v: {'shape': list(np.asarray(f[0]).shape), 'max': int(np.asarray(f[0]).max()),
                            'mean': round(float(np.asarray(f[0]).mean()), 2)} for v, f in st.images.items()} for st in raw],
        'blind_get_datapoint': {'unique_image_sha256': bl['unique_image_sha256'],
                                'pil_images_all_zero': all(not np.asarray(im).any() for f in blind_feats
                                                           for im in f['vlm_content']['images'])},
        'upstream_get_datapoint': {'unique_image_sha256_count': len(pl['unique_image_sha256']), 'images': pl['images'],
                                   'pil_images_all_zero': all(not np.asarray(im).any() for f in plain_feats
                                                              for im in f['vlm_content']['images'])}}
    # the serving path's image: eval transform of all-zero 224 x 224 request frames (the LIBERO runner's size)
    proc.eval()
    try:
        st = raw[0]
        serve_like = VLAStepData(images={v: [np.zeros((224, 224, 3), np.uint8)] for v in st.images},
                                 states=st.states, actions={}, text=st.text, embodiment=st.embodiment)
        feat = proc([{'type': MessageType.EPISODE_STEP.value, 'content': serve_like}])
        sv = batch_report(collator([feat])['inputs'], n_views)
    finally:
        proc.train()
    report['control']['eval_transform_zero_224'] = {'unique_image_sha256': sv['unique_image_sha256']}
    c = report['image_constant'].get('sha256')
    checks = {
        'trainer_is_blind_subclass': report['trainer_class_mro'][0].endswith('Gr00tTrainerBlind'),
        'all_datasets_blind': report['all_blind'],
        'callbacks_present': all(x in report['callbacks'] for x in ('BlindGuard', 'BlindMarker', 'SaveAtSteps')),
        'save_at_steps': report['save_at_steps'] == [1000, 3000, 9000, 15000],
        'one_image_constant_over_all_batches': len(all_hashes) == 1 and c is not None,
        'constant_per_channel': all(lo == hi for lo, hi in (constant or {}).get('channels_min_max', [[0, 1]])),
        'text_varies': any(r['unique_input_ids_rows'] > 1 for r in batches),
        'state_varies': any(r['unique_state_rows'] > 1 for r in batches),
        'raw_frames_not_zero': all(x['max'] > 0 for st in report['control']['raw_frames'] for x in st.values()),
        'blind_get_datapoint_is_the_constant': bl['unique_image_sha256'] == [c],
        'blind_pil_images_all_zero': report['control']['blind_get_datapoint']['pil_images_all_zero'],
        'upstream_images_differ': len(pl['unique_image_sha256']) > 1,
        'serving_eval_transform_gives_the_constant': sv['unique_image_sha256'] == [c],
        'formalize_language_off': cfg.model.formalize_language is False,
    }
    report['checks'] = checks
    report['ok'] = all(checks.values())
    report['peak_rss_gib'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)


def drive_train(a):
    run_dir, work = a.run_dir.resolve(), a.work.resolve()
    run, links = g16f.prepare_work(run_dir, work)
    env = dict(os.environ, CHECK_WORK=str(work), CHECK_GROOT_PY=str(g16f.GROOT_RT / 'venv/bin/python'),
               CHECK_HOOK=str(Path(__file__).resolve()), CHECK_REPORT=str(work / 'hook-report.json'),
               CHECK_THREADS=str(a.threads), CHECK_BATCHES=str(a.batches), CHECK_WORKERS=str(a.workers),
               PYTHONDONTWRITEBYTECODE='1', CHECK_BLIND_HOOK='1')
    cmd = ['python3', str(run_dir / 'code/groot_train.py'), '--run-dir', str(work / 'run'), '--local-root',
           str(work / 'local'), '--attempt-dir', str(work / 'attempt'), '--mode', 'fresh']
    t = time.time()
    with open(work / 'train.log', 'wb') as log:
        code = subprocess.call(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(work))
    hook = json.loads((work / 'hook-report.json').read_text()) if (work / 'hook-report.json').is_file() else {'ok': False}
    argv = (work / 'torchrun-argv.txt').read_text().splitlines() if (work / 'torchrun-argv.txt').is_file() else []
    train_cmd = json.loads((work / 'attempt/train-command.json').read_text()) if (work / 'attempt/train-command.json').is_file() else {}
    report = {'check': 'check 1: training input', 'run_id': run['run_id'], 'run_dir': str(run_dir),
              'groot_train_exit': code, 'seconds': round(time.time() - t, 1), 'links': links,
              'train_command': train_cmd.get('cmd'), 'torchrun_argv': argv, 'hook': hook,
              'pass': bool(code == 0 and hook.get('ok'))}
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=1, default=str) + '\n')
    print(json.dumps({'run': run['run_id'], 'exit': code, 'pass': report['pass'], 'checks': hook.get('checks'),
                      'image_constant': hook.get('image_constant')}, default=str), flush=True)
    return 0 if report['pass'] else 1


# ------------------------------------------------------------------------------------------------ check 2 (GR00T python)


def serve_check(a):
    import importlib.util
    import numpy as np
    for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'NO_ALBUMENTATIONS_UPDATE'):
        os.environ.setdefault(key, '1')
    import torch
    torch.set_num_threads(a.threads)
    code = a.bundle_code / 'scripts' / 'groot'
    spec = importlib.util.spec_from_file_location('serve_groot_policy', code / 'serve_groot_policy.py')
    srv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(srv)  # the bundle's server: the +blind shim over serve_groot_policy_base.py
    import groot_blind
    import groot_policy as gp
    report = {'check': 'check 2: serving', 'bundle_code': str(a.bundle_code), 'checkpoint': str(a.checkpoint),
              'run_json': str(a.run_json),
              'server_files_sha256': {p.name: sha_bytes(p.read_bytes()) for p in
                                      (code / 'serve_groot_policy.py', code / 'serve_groot_policy_base.py',
                                       code / 'groot_blind.py', code / 'groot_policy.py')},
              'groot_blind_module': groot_blind.__file__, 'groot_policy_module': gp.__file__}
    g16f.cpu_construction_shim()  # test-only: Eagle requires flash-attention 2, which has no CPU kernel
    ns = argparse.Namespace(openpi_root=None, checkpoint=a.checkpoint, run_json=a.run_json, run_id=None, step=None,
                            env='libero', condition=a.condition, probe=None, donor_release=None, io_spec=None, port_file=None,
                            instance_id='blind-check-cpu', host='127.0.0.1', device='cpu', max_token_len=0,
                            paligemma_tokenizer=None, require_prompt_budget=False, pylib=[], stub_model=None,
                            require_gpu=False, no_warmup=True, allow_truncation=False, allow_formalize_language=False,
                            audit_log=None)
    t = time.time()
    adapter, identity, _ = srv.blind_build(ns, allow_unmarked=a.allow_unmarked)
    report['build_seconds'] = round(time.time() - t, 1)
    pol = adapter.model.policy
    report['attention_cpu'] = g16f.switch_attention(pol.model)
    report['identity_blind'] = identity.get('blind')
    report['identity'] = {k: identity.get(k) for k in ('run_id', 'step', 'config', 'model_family', 'noise', 'pairing',
                                                         'formalize_language', 'image_preprocessing', 'adapter_sha256')}
    captured = []
    collate = pol.collate_fn

    def hooked(features):
        out = collate(features)
        captured.append(out)
        return out

    pol.collate_fn = hooked
    # one LIBERO observation from the training data: frame 0 of episode a.episode (images resized 256 -> 224, as the
    # runner's resize_with_pad of a square frame), its state and its instruction
    import pandas as pd
    from PIL import Image
    from gr00t.utils.video_utils import get_frames_by_indices
    ds = Path(a.dataset)
    info = json.loads((ds / 'meta/info.json').read_text())
    chunk = a.episode // int(info['chunks_size'])
    df = pd.read_parquet(ds / info['data_path'].format(episode_chunk=chunk, episode_index=a.episode))
    tasks = {json.loads(x)['task_index']: json.loads(x)['task'] for x in (ds / 'meta/tasks.jsonl').read_text().splitlines()}
    modality = json.loads((ds / 'meta/modality.json').read_text())
    col = modality['annotation']['human.action.task_description'].get('original_key', 'annotation.human.action.task_description')
    prompt = tasks[int(np.asarray(df[col].iloc[0]).reshape(-1)[0])]
    state = np.asarray(df['observation.state'].iloc[0], dtype=np.float32)

    def frame(key):
        path = ds / info['video_path'].format(episode_chunk=chunk, video_key=key, episode_index=a.episode)
        f = get_frames_by_indices(str(path), [0], video_backend='torchcodec')[0]
        return np.asarray(Image.fromarray(f).resize((224, 224), Image.BILINEAR), dtype=np.uint8)

    real = (frame('observation.images.image'), frame('observation.images.wrist_image'))
    rng = np.random.default_rng(12345)
    noise_img = tuple(rng.integers(0, 256, (224, 224, 3), dtype=np.uint8) for _ in range(2))
    zeros = tuple(np.zeros((224, 224, 3), np.uint8) for _ in range(2))
    images = {'real': real, 'noise': noise_img, 'zeros': zeros}
    report['observation'] = {'dataset': str(ds), 'episode': a.episode, 'frame': 0, 'prompt': prompt,
                             'state': [round(float(x), 6) for x in state],
                             'images_sha256': {k: [sha_bytes(x.tobytes())[:16] for x in v] for k, v in images.items()},
                             'images_mean': {k: [round(float(x.mean()), 2) for x in v] for k, v in images.items()}}
    control = {'protocol': adapter.protocol, 'command': 'infer', 'chunk_index': 0, 'experiment_seed': a.seed,
               'task_id': a.task_id, 'init_id': a.init_id}
    report['noise_control'] = dict(control, how='adapter.noise_for: numpy default_rng(stable_seed(experiment_seed, task_id, '
                                                'init_id, chunk_index)).standard_normal(noise_shape), the same four values '
                                                'for every request; NoiseHook injects it as the action head\'s only '
                                                'torch.randn (exactly one consumption per request, else an error)')
    results = {}

    def ask(tag, imgs):
        key = 'blind-check-%s' % tag
        adapter.infer({gp.CONTROL_KEY: {'protocol': adapter.protocol, 'command': 'reset', 'episode_key': key}})
        el = {'observation/image': imgs[0], 'observation/wrist_image': imgs[1], 'observation/state': state,
              'prompt': prompt, gp.CONTROL_KEY: dict(control, episode_key=key)}
        n = len(captured)
        t0 = time.time()
        out = adapter.infer(el)
        if 'error' in out:
            raise RuntimeError('%s refused: %s' % (tag, out))
        acts = np.asarray(out['actions'], dtype=np.float32)
        pv = captured[n]['inputs']['pixel_values'] if len(captured) > n else None
        slices = image_slices(captured[n]['inputs'], 2)[0] if pv is not None else []
        res = {'seconds': round(time.time() - t0, 1), 'actions_sha256': sha_bytes(acts.tobytes()),
               'actions_shape': list(acts.shape), 'actions_first_row': [round(float(x), 6) for x in acts[0]],
               'noise_seed': out['context_audit'].get('noise_seed'), 'noise_sha256': out['context_audit'].get('noise_sha256'),
               'pixel_values': pv_structure(pv) if pv is not None else None,
               'image_sha256_per_view': [tensor_sha(s) for s in slices],
               'image_sha256': sorted({tensor_sha(s) for s in slices}) if pv is not None else None}
        results[tag] = (acts, res)
        print('SERVE', tag, json.dumps({k: res[k] for k in ('seconds', 'actions_sha256', 'noise_sha256', 'image_sha256')}),
              flush=True)
        return acts

    for tag in ('real', 'noise', 'zeros'):
        ask('blind-' + tag, images[tag])
    ask('blind-real-repeat', images['real'])
    del pol._to_vla_step_data  # control: the hook removed (Gr00tPolicy's own method again)
    for tag in ('real', 'noise', 'zeros'):
        ask('noblind-' + tag, images[tag])
    eq = lambda x, y: bool(np.array_equal(results[x][0], results[y][0]))  # noqa: E731
    maxdiff = lambda x, y: float(np.abs(results[x][0] - results[y][0]).max())  # noqa: E731
    report['requests'] = {k: v[1] for k, v in results.items()}
    train_const = None
    if a.train_report and a.train_report.is_file():
        train_const = (json.loads(a.train_report.read_text()).get('hook') or {}).get('image_constant', {}).get('sha256')
    blind_imgs = {t: results[t][1]['image_sha256'] for t in ('blind-real', 'blind-noise', 'blind-zeros', 'blind-real-repeat')}
    checks = {
        'identity_blind_enabled_and_applied': bool((identity.get('blind') or {}).get('enabled')
                                                   and (identity.get('blind') or {}).get('applied')),
        'same_noise_every_request': len({v[1]['noise_sha256'] for v in results.values()}) == 1,
        'blind_real_eq_noise_bitwise': eq('blind-real', 'blind-noise'),
        'blind_real_eq_zeros_bitwise': eq('blind-real', 'blind-zeros'),
        'blind_repeat_reproduces': eq('blind-real', 'blind-real-repeat'),
        'blind_one_image_tensor': len({h for v in blind_imgs.values() for h in (v or [])}) == 1,
        'control_noblind_real_ne_noise': not eq('noblind-real', 'noblind-noise'),
        'control_noblind_zeros_eq_blind': eq('noblind-zeros', 'blind-real'),
    }
    if train_const:
        checks['served_image_tensor_eq_training_constant'] = blind_imgs['blind-real'] == [train_const]
    report['max_abs_action_diff'] = {'blind real vs noise': maxdiff('blind-real', 'blind-noise'),
                                     'noblind real vs noise': maxdiff('noblind-real', 'noblind-noise'),
                                     'noblind real vs zeros': maxdiff('noblind-real', 'noblind-zeros')}
    report['training_image_constant_sha256'] = train_const
    report['checks'] = checks
    report['pass'] = all(checks.values())
    import resource
    report['peak_rss_gib'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=1, default=str) + '\n')
    print(json.dumps({'pass': report['pass'], 'checks': checks, 'max_abs_action_diff': report['max_abs_action_diff']}),
          flush=True)
    return 0 if report['pass'] else 1


def refusal_check(a):
    """The -blind server's run.json / checkpoint-marker rules (serve_groot_policy_blind.blind_build) without weights: the
    base build is replaced by a recorder, so only the +blind decisions run. Any python with numpy."""
    import importlib.util
    import shutil
    import tempfile
    code = a.bundle_code / 'scripts' / 'groot'
    spec = importlib.util.spec_from_file_location('serve_groot_policy', code / 'serve_groot_policy.py')
    srv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(srv)
    import groot_blind
    blind_run = json.loads(a.run_json.read_text())
    plain_run = {k: v for k, v in blind_run.items() if k != 'blind'}
    tmp = Path(tempfile.mkdtemp(prefix='blind-refusal-'))
    calls = []

    class Model:  # stands in for StubGroot: no GR00T policy behind the adapter
        pass

    class Adapter:
        model = Model()

    srv.BASE_BUILD = lambda ns: calls.append(ns.checkpoint) or (Adapter(), {}, None)
    marker = {'version': groot_blind.VERSION, 'blind': True, 'run_id': blind_run['run_id'], 'step': 1000}
    cases = {}

    def case(name, run, marker_rec, allow, expect_refusal):
        ck = tmp / name
        ck.mkdir()
        if marker_rec is not None:
            (ck / groot_blind.MARKER_NAME).write_text(json.dumps(marker_rec))
        rj = tmp / (name + '.run.json')
        rj.write_text(json.dumps(run))
        ns = argparse.Namespace(run_json=rj, checkpoint=ck)
        n = len(calls)
        try:
            _, ident, _ = srv.blind_build(ns, allow_unmarked=allow)
            got = {'refused': False, 'blind': ident.get('blind')}
        except SystemExit as e:
            got = {'refused': True, 'message': str(e)[:200]}
        got['base_build_called'] = len(calls) > n
        got['ok'] = got['refused'] == expect_refusal and got['base_build_called'] == (not expect_refusal)
        cases[name] = got

    case('blind_run_marked_checkpoint', blind_run, marker, False, False)
    case('blind_run_unmarked_checkpoint', blind_run, None, False, True)
    case('blind_run_marker_of_another_run', blind_run, dict(marker, run_id='g16-libero-L3-d100-s0'), False, True)
    case('blind_run_marker_other_version', blind_run, dict(marker, version='g16blind-v0'), False, True)
    case('plain_run_marked_checkpoint', plain_run, marker, False, True)
    case('plain_run_unmarked_checkpoint', plain_run, None, False, False)
    case('blind_run_bad_block', dict(blind_run, blind={'enabled': True}), marker, False, True)
    shutil.rmtree(tmp)
    ok = all(c['ok'] for c in cases.values()) and cases['blind_run_marked_checkpoint']['blind'].get('enabled') is True \
        and cases['plain_run_unmarked_checkpoint']['blind'].get('enabled') is False
    report = {'check': 'check 2b: -blind server run.json / marker rules', 'bundle_code': str(a.bundle_code),
              'run_json': str(a.run_json), 'cases': cases, 'pass': ok}
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=1, default=str) + '\n')
    print(json.dumps({'pass': ok, 'cases': {k: (v['refused'], v['ok']) for k, v in cases.items()}}), flush=True)
    return 0 if ok else 1


def main():
    if os.environ.get('CHECK_BLIND_HOOK') == '1' and len(sys.argv) > 1 and sys.argv[1].endswith('.py'):
        train_hook()
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    t = sp.add_parser('train')
    t.add_argument('--run-dir', type=Path, required=True)
    t.add_argument('--work', type=Path, required=True)
    t.add_argument('--report', type=Path, required=True)
    t.add_argument('--batches', type=int, default=6)
    t.add_argument('--workers', type=int, default=2)
    t.add_argument('--threads', type=int, default=4)
    s = sp.add_parser('serve')
    s.add_argument('--bundle-code', type=Path, required=True, help='extracted -blind bundle code.tar.gz (contains scripts/)')
    s.add_argument('--checkpoint', type=Path, required=True)
    s.add_argument('--run-json', type=Path, required=True)
    s.add_argument('--dataset', type=Path, required=True, help='a GR00T LIBERO view (meta/, data/, videos/)')
    s.add_argument('--episode', type=int, default=0)
    s.add_argument('--condition', default='L3')
    s.add_argument('--seed', type=int, default=7)
    s.add_argument('--task-id', type=int, default=0)
    s.add_argument('--init-id', type=int, default=0)
    s.add_argument('--threads', type=int, default=6)
    s.add_argument('--allow-unmarked', action='store_true', help='checks only: a checkpoint without the blind marker')
    s.add_argument('--train-report', type=Path, help='check 1 report: compare the served image tensor with its constant')
    s.add_argument('--report', type=Path, required=True)
    r = sp.add_parser('refusals')
    r.add_argument('--bundle-code', type=Path, required=True)
    r.add_argument('--run-json', type=Path, required=True)
    r.add_argument('--report', type=Path, required=True)
    a = ap.parse_args()
    sys.exit({'train': drive_train, 'serve': serve_check, 'refusals': refusal_check}[a.cmd](a))


if __name__ == '__main__':
    main()
