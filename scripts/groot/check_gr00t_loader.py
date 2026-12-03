#!/usr/bin/env python3
"""Load the converted LIBERO ladder dataset with GR00T N1.6's own data pipeline (CPU only).

Run with the GR00T N1.6 runtime's python. Checks, for the root and every view:
  * gr00t.data.stats.check_stats_validity is True (fine-tuning will not rewrite stats.json), and
    generate_stats / generate_rel_stats(LIBERO_PANDA) leave the dataset untouched;
  * LeRobotEpisodeLoader with the pre-registered LIBERO_PANDA modality config (torchcodec backend) returns the
    expected episodes, and the language column it resolves carries the release prompt of the view's condition;
  * decoded frames (torchcodec) match the corpus HDF5 images (PSNR) for a few episodes;
  * GR00T's generate_stats on a scratch copy of the root reproduces meta/stats.json;
  * one ShardedSingleStepDataset sample through ShardedMixtureDataset + Gr00tN1d6Processor.from_pretrained(base)
    (exactly the fine-tuning path), for the default and the empty-text (L0) condition: keys and shapes printed.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
RELEASE = ROOT / 'datasets/ladder-20260926-v3'
LANG = 'annotation.human.action.task_description'


def jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def snapshot(d):
    """Content of every meta file (name -> sha256); a rewrite with identical bytes counts as unchanged."""
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((d / 'meta').iterdir())}


def mtimes(d):
    return {p.name: p.stat().st_mtime_ns for p in (d / 'meta').iterdir()}


def describe(x, depth=0):
    import torch
    if isinstance(x, dict):
        return {k: describe(v, depth + 1) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        if x and all(isinstance(v, str) for v in x):
            return 'list[str] len=%d' % len(x)
        return [describe(v, depth + 1) for v in x[:3]] + (['... (%d items)' % len(x)] if len(x) > 3 else [])
    if isinstance(x, torch.Tensor):
        return 'Tensor%s %s' % (tuple(x.shape), str(x.dtype).replace('torch.', ''))
    if isinstance(x, np.ndarray):
        return 'ndarray%s %s' % (x.shape, x.dtype)
    if isinstance(x, str):
        return 'str %r' % (x[:160] + ('...' if len(x) > 160 else ''))
    if hasattr(x, 'size') and hasattr(x, 'mode'):
        return 'PIL %s %s' % (x.size, x.mode)
    return repr(x)[:120]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--groot-repo', type=Path, required=True)
    p.add_argument('--base-model', type=Path, required=True, help='local nvidia/GR00T-N1.6-3B directory')
    p.add_argument('--release', type=Path, default=RELEASE)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--skip-processor', action='store_true')
    p.add_argument('--ctx-scripts', type=Path, help='dir with launch_finetune_ctx.py: also run the training pipeline')
    p.add_argument('--source-frames', type=Path, required=True, help='dir of episode_<k>.npy corpus frames (k=0,700,1500)')
    a = p.parse_args()
    sys.path.insert(0, str(a.groot_repo))
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data import stats as gstats
    D = a.dataset
    rep = {'dataset': str(D), 'groot_repo': str(a.groot_repo)}
    cfg = MODALITY_CONFIGS['libero_panda']
    rep['libero_panda_config'] = {k: {'keys': v.modality_keys, 'delta': [v.delta_indices[0], v.delta_indices[-1]]}
                                  for k, v in cfg.items()}
    splits = json.loads((D / 'meta/splits.json').read_text())
    smap = splits['episodes']
    tasks = [t['task'] for t in jsonl(D / 'meta/tasks.jsonl')]
    prompts = {L: (json.loads((a.release / ('prompts-%s.json' % L)).read_text()),
                   np.load(a.release / ('prompts-%s.npy' % L))) for L in splits['levels']}

    targets = [('root', D, 'L3')] + [(v.name, v, v.name.rsplit('-', 1)[0]) for v in sorted((D / 'views').iterdir())]
    results = {}
    for name, path, cond in targets:
        before = snapshot(path)
        before_t = mtimes(path)
        with open(path / 'meta/info.json') as f:
            feats = json.load(f)['features']
        lowdim = [k for k in feats if 'float' in feats[k]['dtype']]
        valid = gstats.check_stats_validity(path, lowdim)
        gstats.generate_stats(path)
        gstats.generate_rel_stats(path, EmbodimentTag('libero_panda'))
        untouched = snapshot(path) == before and mtimes(path) == before_t
        t0 = time.time()
        loader = LeRobotEpisodeLoader(dataset_path=path, modality_configs=cfg, video_backend='torchcodec')
        n = len(loader)
        lens = loader.get_episode_lengths()
        first_ep = loader.episodes_metadata[0]['episode_index']
        picks = sorted({0, n - 1})
        text_ok, shapes = True, None
        strings, idx = prompts[cond]
        for k in picks:
            df = loader[k]
            e = smap[loader.episodes_metadata[k]['episode_index']]
            a0, b0 = e['release_rows']
            want = [strings[j] for j in idx[a0:b0]]
            got = list(df['language.' + LANG])
            text_ok &= got == want and len(df) == e['length']
            if shapes is None:
                shapes = {c: (describe(df[c].iloc[0]) if not c.startswith('language') else repr(df[c].iloc[0])[:100])
                          for c in df.columns}
        results[name] = {'condition': cond, 'episodes': n, 'frames': int(sum(lens)), 'first_episode_index': first_ep,
                         'stats_valid_so_no_regeneration': bool(valid), 'meta_untouched_by_generate_stats': untouched,
                         'language_text_matches_release': bool(text_ok), 'load_s': round(time.time() - t0, 2)}
        if name in ('root', 'L0-d010'):
            results[name]['episode_dataframe_columns'] = shapes
        print(name, json.dumps(results[name]), flush=True)
    rep['targets'] = results

    # torchcodec frames vs corpus HDF5 (the runtime has no h5py: frames are dumped beforehand by the conversion venv,
    # see run_gr00t_check.sh, as <source-frames>/episode_<k>.npy = corpus image[t, view] uint8 (T, 2, 256, 256, 3))
    loader = LeRobotEpisodeLoader(dataset_path=D, modality_configs=cfg, video_backend='torchcodec')
    pix = []
    for k in (0, 700, 1500):
        e = smap[k]
        df = loader[k]
        src = np.load(a.source_frames / ('episode_%06d.npy' % k))
        assert src.shape[0] == e['length'], (src.shape, e['length'])
        for cam, view in (('image', 0), ('wrist_image', 1)):
            dec = np.stack(list(df['video.' + cam]))
            mse = float(np.mean((dec.astype(np.float64) - src[:, view]) ** 2))
            pix.append({'episode': k, 'camera': cam, 'frames': len(dec), 'shape': list(dec.shape[1:]), 'dtype': str(dec.dtype),
                        'psnr_db': round(10 * np.log10(255 ** 2 / mse), 2),
                        'mae': round(float(np.mean(np.abs(dec.astype(np.int16) - src[:, view]))), 3)})
    rep['torchcodec_vs_corpus'] = pix
    print('torchcodec_vs_corpus', json.dumps(pix), flush=True)

    # GR00T's own stats on a scratch copy of the root (no stats.json) == our meta/stats.json
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        t = Path(tmp) / 'root'
        (t / 'meta').mkdir(parents=True)
        for f in ('info.json', 'episodes.jsonl', 'tasks.jsonl', 'modality.json'):
            shutil.copy(D / 'meta' / f, t / 'meta' / f)
        os.symlink((D / 'data').resolve(), t / 'data')
        gstats.generate_stats(t)
        theirs = json.loads((t / 'meta/stats.json').read_text())
    ours = json.loads((D / 'meta/stats.json').read_text())
    diff = {k: {q: float(np.max(np.abs(np.asarray(ours[k][q]) - np.asarray(theirs[k][q])))) for q in theirs[k]}
            for k in theirs}
    rep['gr00t_generate_stats_vs_ours_max_abs_diff'] = diff
    print('stats diff', json.dumps(diff), flush=True)

    if not a.skip_processor:
        from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset, extract_step_data
        from gr00t.data.dataset.sharded_mixture_dataset import ShardedMixtureDataset
        from gr00t.model.gr00t_n1d6.processing_gr00t_n1d6 import Gr00tN1d6Processor
        samples = {}
        for view in ('L3-d010', 'L0-d010', 'L5-d010'):
            ds = ShardedSingleStepDataset(dataset_path=D / 'views' / view, embodiment_tag=EmbodimentTag('libero_panda'),
                                          modality_configs=cfg, video_backend='torchcodec', shard_size=32,
                                          episode_sampling_rate=0.1, seed=42)
            # setup.py (fine-tuning) path: from_pretrained(base) with the registered modality configs as override
            proc = Gr00tN1d6Processor.from_pretrained(str(a.base_model), modality_configs={'libero_panda': cfg},
                                                      use_relative_action=True)
            mix = ShardedMixtureDataset(datasets=[ds], weights=[1.0], processor=proc, seed=42, training=True,
                                        num_shards_per_epoch=4)
            sample = next(iter(mix))
            step = ds.episode_loader[0]
            vla = extract_step_data(step, 0, cfg, EmbodimentTag('libero_panda'))
            samples[view] = {
                'num_shards': len(ds), 'step_text': vla.text,
                'step_states': {k: list(v.shape) for k, v in vla.states.items()},
                'step_actions': {k: list(v.shape) for k, v in vla.actions.items()},
                'step_images': {k: [len(v)] + list(np.asarray(v[0]).shape) for k, v in vla.images.items()},
                'processed_sample': describe(sample),
                'processor_formalize_language': proc.formalize_language,
                'embodiment_id': proc.embodiment_id_mapping['libero_panda'],
                'normalization_stats_libero_panda_action_min_max': [
                    proc.state_action_processor.statistics['libero_panda']['action']['x']['min'],
                    proc.state_action_processor.statistics['libero_panda']['action']['gripper']['max']]}
            print(view, json.dumps(samples[view], indent=1, default=str), flush=True)
        rep['processor_samples'] = samples

    if a.ctx_scripts is not None:
        # The real fine-tuning data path: config assembly -> Gr00tN1d6Pipeline._create_dataset (DatasetFactory:
        # generate_stats/generate_rel_stats, ShardedSingleStepDataset, ShardedMixtureDataset, processor from the base
        # checkpoint) -> 8 processed samples -> collator. Config assembly via launch_finetune_ctx.build_config (a copy of
        # upstream launch_finetune.py); language_key=None and formalize_language=True reproduce the stock launcher.
        import re
        sys.path.insert(0, str(a.ctx_scripts))
        import launch_finetune_ctx as Lc
        from gr00t.model.gr00t_n1d6.setup import Gr00tN1d6Pipeline
        pipe_rep = {}
        cases = (('stock_launcher_view_L5N-d010', 'L5N-d010', None, True, 'L5N'),
                 ('stock_launcher_view_L0-d010', 'L0-d010', None, True, 'L0'),
                 ('ctx_language_key_cond_L5_on_L3-d010', 'L3-d010', 'annotation.human.cond_L5', False, 'L5'))
        for name, view, key, formalize, cond in cases:
            work = Path(tempfile.mkdtemp(dir=str(a.report.parent), prefix='pipe-'))
            before = snapshot(D / 'views' / view)
            before_t = mtimes(D / 'views' / view)
            ft = Lc.CtxFinetuneConfig(
                base_model_path=str(a.base_model), dataset_path=str(D / 'views' / view),
                embodiment_tag=EmbodimentTag.LIBERO_PANDA, language_key=key, formalize_language=formalize,
                global_batch_size=8, dataloader_num_workers=0, output_dir=str(work / 'out'), num_gpus=1, max_steps=20,
                save_steps=20, shard_size=256,
                color_jitter_params={'brightness': 0.3, 'contrast': 0.4, 'saturation': 0.5, 'hue': 0.08})
            Lc.apply_patches(ft)
            config, language = Lc.build_config(ft)
            config.validate()
            cfg_dir = work / 'out' / 'experiment_cfg'
            cfg_dir.mkdir(parents=True, exist_ok=True)
            pipe = Gr00tN1d6Pipeline(config, cfg_dir)
            train_ds, _ = pipe._create_dataset(cfg_dir)
            proc = pipe.processor
            it = iter(train_ds)
            got = [next(it) for _ in range(8)]
            batch = proc.collator(got)['inputs']
            col = 'annotation.human.cond_%s' % cond
            vm = json.loads((D / 'views' / view / 'meta/modality.json').read_text())
            norm = (lambda s: re.sub(r'[^\w\s]', '', s.lower())) if formalize else (lambda s: s)
            strings, _ = prompts[cond]
            expected = sorted({norm(s) for s in strings}, key=len, reverse=True)
            natives = {norm(s) for s in prompts['L3'][0]}
            found = []
            for s in got:
                text = s['vlm_content']['text']
                if cond == 'L0':
                    found.append('EMPTY_OK' if not any(n in text for n in natives) else 'INSTRUCTION_PRESENT')
                else:
                    found.append(next((t for t in expected if t and t in text), 'NOT FOUND'))
            pipe_rep[name] = {
                'view': view, 'language_key_flag': key, 'formalize_language': proc.formalize_language,
                'processor_language_keys': proc.modality_configs['libero_panda']['language'].modality_keys,
                'data_side_mapping': vm['annotation']['human.action.task_description'],
                'expected_column': col, 'texts_found_in_8_samples': found,
                'all_found': all(f != 'NOT FOUND' and f != 'INSTRUCTION_PRESENT' for f in found),
                'example_vlm_text': got[0]['vlm_content']['text'],
                'collated_shapes': {k: list(v.shape) for k, v in batch.items() if hasattr(v, 'shape')},
                'dataset_meta_content_unchanged': snapshot(D / 'views' / view) == before,
                'dataset_meta_files_rewritten': sorted(k for k, t in mtimes(D / 'views' / view).items()
                                                       if before_t.get(k) != t)}
            print(name, json.dumps(pipe_rep[name], indent=1, default=str), flush=True)
            del train_ds, it, got, batch, pipe
        rep['training_pipeline'] = pipe_rep
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(rep, indent=1, default=str) + '\n')


if __name__ == '__main__':
    main()
