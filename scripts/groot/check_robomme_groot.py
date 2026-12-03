#!/usr/bin/env python3
"""Load the RoboMME GR00T-LeRobot dataset with GR00T N1.6's own data pipeline (CPU only; 2026-10-03).

Two modes:
  --make-reference  (conversion venv: h5py, av, PIL) decodes a few episodes from the release JPEG and from the mp4 with
                    PyAV into an .npz, so the GR00T runtime needs neither h5py nor av.
  default           (GR00T N1.6 runtime python, robomme_context_config.py next to this file):
   1. root + every view: gr00t.data.stats.check_stats_validity is True (fine-tuning keeps meta/stats.json);
      generate_stats on a scratch copy without stats.json (data/ = that dataset's own files) reproduces
      meta/stats.json; for the four train views generate_rel_stats(NEW_EMBODIMENT) with robomme_context_config (arm
      RELATIVE, horizon 16) on the scratch copy: seconds and the result vs an independent numpy computation from the
      release arrays. --write-relative-stats copies that GR00T-generated relative_stats.json into the view's meta/
      (staging copy only, before archiving).
   2. parquet path: LeRobotEpisodeLoader._load_parquet_data for every root episode and every condition (no video):
      language strings == release prompts on every frame; state / action groups == state.npy / actions.npy.
   3. full items with the GR00T video backend (torchcodec): loader[k] for the reference episodes: frame count,
      dtype, shape; frames vs the PyAV decode of the same mp4 and vs the release JPEG.
   4. one training sample: ShardedSingleStepDataset(train-d010 view) -> ShardedMixtureDataset ->
      Gr00tN1d6Processor.from_pretrained(base) with formalize_language=False (as launch_finetune_ctx.py), then the
      collator: keys and shapes; the prompt reaches the VLM text verbatim.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import datetime
import json
import os
import pathlib
import shutil
import sys
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
RELEASE = ROOT / 'datasets/w1-robomme-20260929'
CONDS = {'I': 'annotation.human.cond_I', 'I+P': 'annotation.human.cond_IP', 'I+M': 'annotation.human.cond_IM',
         'I+PM': 'annotation.human.cond_IPM', 'N': 'annotation.human.cond_N'}
VIEWS = ('train-d100', 'train-d050', 'train-d025', 'train-d010', 'validation')
CAMS = (('front', 'front_jpeg', 'observation.images.front'), ('wrist', 'wrist_jpeg', 'observation.images.wrist'))
REF_EPISODES = (0, 700, 1563)
HORIZON = 16


def jsonl(path):
    return [json.loads(x) for x in pathlib.Path(path).read_text().splitlines() if x.strip()]


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else round(10 * np.log10(255.0 ** 2 / mse), 3)


def describe(x):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return 'Tensor%s %s' % (tuple(x.shape), str(x.dtype).replace('torch.', ''))
    except ImportError:
        pass
    if isinstance(x, np.ndarray):
        return 'ndarray%s %s' % (x.shape, x.dtype)
    if isinstance(x, dict):
        return {k: describe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return '%s[%d] of %s' % (type(x).__name__, len(x), describe(x[0]) if len(x) else '-')
    if isinstance(x, str):
        return 'str(%d chars) %r' % (len(x), x[:200])
    if hasattr(x, 'size') and hasattr(x, 'mode'):
        return 'PIL %s %s' % (x.size, x.mode)
    return '%s %r' % (type(x).__name__, x)


# ------------------------------------------------------------------------------------------------- reference mode
def make_reference(dataset, out):
    import io
    import av
    import h5py
    from PIL import Image
    eps = sorted(json.loads((RELEASE / 'episodes.json').read_text()), key=lambda e: e['start'])
    arrays = {}
    for i in REF_EPISODES:
        with h5py.File(RELEASE / eps[i]['h5'], 'r') as h:
            for cam, key, vkey in CAMS:
                arrays['jpeg_%d_%s' % (i, cam)] = np.stack([np.asarray(Image.open(io.BytesIO(b.tobytes())).convert('RGB'))
                                                            for b in h[key][()]])
                path = dataset / ('videos/chunk-%03d/%s/episode_%06d.mp4' % (i // 1000, vkey, i))
                with av.open(str(path)) as c:
                    arrays['pyav_%d_%s' % (i, cam)] = np.stack([f.to_ndarray(format='rgb24') for f in c.decode(video=0)])
    np.savez(out, **arrays)
    print(json.dumps({'reference': str(out), 'arrays': {k: list(v.shape) for k, v in arrays.items()}}))


# ------------------------------------------------------------------------------------------------------ GR00T mode
def scratch_copy(src, dst):
    """meta without stats.json / relative_stats.json, data/ and videos/ symlinked to src's own directories."""
    (dst / 'meta').mkdir(parents=True)
    for f in ('info.json', 'episodes.jsonl', 'modality.json'):
        shutil.copy(src / 'meta' / f, dst / 'meta' / f)
    os.symlink((src / 'meta/tasks.jsonl').resolve(), dst / 'meta/tasks.jsonl')
    for d in ('data', 'videos'):
        os.symlink((src / d).resolve(), dst / d)


def numpy_relative_stats(rel, episodes, idx):
    """gr00t.data.stats.calculate_stats_for_key for arm RELATIVE (state_key arm), horizon 16, from the release arrays."""
    trajs = []
    for i in idx:
        e = episodes[i]
        s = rel['state'][e['start']:e['end'], :7]
        a = rel['actions'][e['start']:e['end'], :7]
        n = e['frames'] - (HORIZON - 1)
        if n <= 0:
            continue
        win = np.arange(n)[:, None] + np.arange(HORIZON)[None, :]
        trajs.append((a[win].astype(np.float64) - s[:n, None, :].astype(np.float64)).astype(np.float32))
    t = np.concatenate(trajs, axis=0)
    return {'max': np.max(t, axis=0), 'min': np.min(t, axis=0), 'q01': np.quantile(t, 0.01, axis=0),
            'q99': np.quantile(t, 0.99, axis=0), 'mean': np.mean(t, axis=0), 'std': np.std(t, axis=0)}, len(t)


def max_diff(a, b):
    return max(float(np.max(np.abs(np.asarray(a[k], dtype=np.float64) - np.asarray(b[k], dtype=np.float64))))
               for k in b)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=pathlib.Path, required=True)
    p.add_argument('--make-reference', type=pathlib.Path, help='write the reference .npz and exit (conversion venv)')
    p.add_argument('--reference', type=pathlib.Path, help='reference .npz made with --make-reference')
    p.add_argument('--base-model', type=pathlib.Path, help='local nvidia/GR00T-N1.6-3B directory (step 4)')
    p.add_argument('--report', type=pathlib.Path, required=False)
    p.add_argument('--scratch', type=pathlib.Path, default=pathlib.Path('/tmp'))
    p.add_argument('--write-relative-stats', action='store_true')
    p.add_argument('--video-backend', default='torchcodec')
    p.add_argument('--skip', nargs='*', default=[], choices=['stats', 'parquet', 'items', 'processor'])
    a = p.parse_args()
    D = a.dataset
    if a.make_reference:
        make_reference(D, a.make_reference)
        return 0
    os.environ['CVLA_GROOT_NO_REGISTER'] = '1'
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import robomme_context_config as cfgmod
    import gr00t
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS, register_modality_config
    from gr00t.data import stats as gstats
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.embodiment_tags import EmbodimentTag
    tag = EmbodimentTag.NEW_EMBODIMENT
    if tag.value not in MODALITY_CONFIGS:
        register_modality_config(cfgmod.make_config(CONDS['I+PM']), embodiment_tag=tag)
    episodes = sorted(json.loads((RELEASE / 'episodes.json').read_text()), key=lambda e: e['start'])
    rel = {'state': np.load(RELEASE / 'state.npy'), 'actions': np.load(RELEASE / 'actions.npy'),
           'prompts': {c: (json.loads((RELEASE / ('prompts-%s.json' % c)).read_text()),
                           np.load(RELEASE / ('prompts-%s.npy' % c))) for c in CONDS}}
    rep = {'dataset': str(D), 'gr00t_module': os.path.dirname(gr00t.__file__), 'video_backend': a.video_backend,
           'numpy': np.__version__, 'groot_commit': os.environ.get('GROOT_COMMIT_HASH'),
           'started': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
    problems = []
    t0 = time.monotonic()
    targets = [('root', D)] + [(v, D / 'views' / v) for v in VIEWS]
    scratch_root = pathlib.Path(tempfile.mkdtemp(prefix='groot-robomme-check-', dir=a.scratch))
    scratch = {}

    # 1. stats
    if 'stats' not in a.skip:
        rep['stats'] = {}
        for name, path in targets:
            info = json.loads((path / 'meta/info.json').read_text())
            lowdim = [k for k in info['features'] if 'float' in info['features'][k]['dtype']]
            valid = gstats.check_stats_validity(path, lowdim)
            s = scratch_root / name
            scratch_copy(path, s)
            scratch[name] = s
            t = time.monotonic()
            gstats.generate_stats(s)
            t_stats = time.monotonic() - t
            theirs = json.loads((s / 'meta/stats.json').read_text())
            ours = json.loads((path / 'meta/stats.json').read_text())
            d_stats = max(max_diff(ours[k], theirs[k]) for k in theirs)
            # float32 statistics; numpy versions differ in summation order (converter numpy 2.x, runtime 1.26), so
            # agreement means float32 rounding level, not bit equality
            close = all(np.allclose(np.asarray(ours[k][q], np.float64), np.asarray(theirs[k][q], np.float64),
                                    rtol=1e-6, atol=1e-6) for k in theirs for q in theirs[k])
            rec = {'stats_valid_no_regeneration': bool(valid), 'gr00t_generate_stats_seconds': round(t_stats, 1),
                   'gr00t_stats_vs_shipped_max_abs_diff': d_stats, 'gr00t_stats_close_rtol_atol_1e-6': close}
            if not valid or set(theirs) != set(ours) or not close:
                problems.append('%s: stats.json not reproduced by GR00T (valid=%s, diff=%g)' % (name, valid, d_stats))
            if name.startswith('train-'):  # relative stats only matter where GR00T trains
                t = time.monotonic()
                gstats.generate_rel_stats(s, tag)
                t_rel = time.monotonic() - t
                relstats = json.loads((s / 'meta/relative_stats.json').read_text())
                idx = [m['episode_index'] for m in jsonl(path / 'meta/episodes.jsonl')]
                mine, n_traj = numpy_relative_stats(rel, episodes, idx)
                d_rel = max_diff(relstats['arm'], mine)
                rec.update({'relative_stats_keys': sorted(relstats),
                            'relative_arm_shape': list(np.asarray(relstats['arm']['min']).shape),
                            'gr00t_generate_rel_stats_seconds': round(t_rel, 1), 'relative_chunks': n_traj,
                            'gr00t_rel_stats_vs_numpy_max_abs_diff': d_rel})
                if relstats.keys() != {'arm'} or d_rel > 1e-6:
                    problems.append('%s: relative stats keys %s / diff vs numpy %g' % (name, sorted(relstats), d_rel))
                if a.write_relative_stats:
                    shutil.copyfile(s / 'meta/relative_stats.json', path / 'meta/relative_stats.json')
                    rec['written'] = str(path / 'meta/relative_stats.json')
            rep['stats'][name] = rec
            print(json.dumps({'stats': name, **rec}), flush=True)

    # 2. parquet path, every root episode, every condition
    if 'parquet' not in a.skip:
        loaders = {c: LeRobotEpisodeLoader(D, cfgmod.make_config(k), video_backend=a.video_backend)
                   for c, k in CONDS.items()}
        frames = dict.fromkeys(CONDS, 0)
        for meta in loaders['I'].episodes_metadata:
            i = meta['episode_index']
            e = episodes[i]
            for c, key in CONDS.items():
                df = loaders[c]._load_parquet_data(i)
                strings, index = rel['prompts'][c]
                want = [strings[j] for j in index[e['start']:e['end']].tolist()]
                if df['language.' + key].tolist() != want:
                    problems.append('episode %d: %s language differs' % (i, c))
                frames[c] += len(df)
                if c == 'I':
                    st = np.concatenate([np.vstack([np.asarray(x, np.float32) for x in df['state.' + g]])
                                         for g in ('arm', 'gripper')], 1)
                    ac = np.concatenate([np.vstack([np.asarray(x, np.float32) for x in df['action.' + g]])
                                         for g in ('arm', 'gripper')], 1)
                    if not np.array_equal(st, rel['state'][e['start']:e['end']]) or \
                            not np.array_equal(ac, rel['actions'][e['start']:e['end']]):
                        problems.append('episode %d: GR00T state/action groups differ from the release' % i)
        rep['parquet_frames_checked'] = frames
        print(json.dumps({'parquet_frames_checked': frames, 'problems': len(problems),
                          's': round(time.monotonic() - t0)}), flush=True)

    # 3. full items with video
    if 'items' not in a.skip:
        ref = np.load(a.reference) if a.reference else None
        loader = LeRobotEpisodeLoader(D, cfgmod.make_config(CONDS['I+PM']), video_backend=a.video_backend)
        items = []
        for i in REF_EPISODES:
            t = time.monotonic()
            df = loader[i]
            rec = {'episode': i, 'rows': len(df), 'length': episodes[i]['frames'], 'seconds': round(time.monotonic() - t, 2),
                   'columns': {k: describe(df[k].iloc[0]) for k in df.columns}}
            for cam, _, _ in CAMS:
                dec = np.stack(list(df['video.' + cam]))
                rec[cam] = {'frames': len(dec), 'shape': list(dec.shape[1:]), 'dtype': str(dec.dtype)}
                if ref is not None:
                    rec[cam]['psnr_vs_pyav_db'] = psnr(dec, ref['pyav_%d_%s' % (i, cam)])
                    rec[cam]['max_abs_vs_pyav'] = int(np.abs(dec.astype(np.int16) - ref['pyav_%d_%s' % (i, cam)]).max())
                    rec[cam]['psnr_vs_release_jpeg_db'] = psnr(dec, ref['jpeg_%d_%s' % (i, cam)])
                if len(dec) != episodes[i]['frames'] or dec.shape[1:] != (256, 256, 3) or dec.dtype != np.uint8:
                    problems.append('episode %d %s: GR00T video %s' % (i, cam, rec[cam]))
            items.append(rec)
            print(json.dumps({'item': i, **{c: rec[c] for c, _, _ in CAMS}, 'seconds': rec['seconds']}), flush=True)
        rep['items'] = items

    # 4. one training sample through the fine-tuning data path
    if 'processor' not in a.skip and a.base_model:
        from gr00t.data.dataset.sharded_mixture_dataset import ShardedMixtureDataset
        from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset, extract_step_data
        from gr00t.model.gr00t_n1d6.processing_gr00t_n1d6 import Gr00tN1d6Processor
        view = 'train-d010'
        path = scratch.get(view)  # GR00T-generated relative_stats.json lives in the scratch copy
        if path is None or not (path / 'meta/relative_stats.json').exists():
            path = D / 'views' / view
        cfg = cfgmod.make_config(CONDS['I+PM'])
        MODALITY_CONFIGS[tag.value] = cfg
        ds = ShardedSingleStepDataset(dataset_path=path, embodiment_tag=tag, modality_configs=cfg,
                                      video_backend=a.video_backend, shard_size=32, episode_sampling_rate=0.1, seed=42)
        df = ds.episode_loader[0]
        step = extract_step_data(df, 0, cfg, tag)
        proc = Gr00tN1d6Processor.from_pretrained(str(a.base_model), modality_configs={tag.value: cfg},
                                                  use_relative_action=True)
        base_formalize = proc.formalize_language
        proc.formalize_language = False
        mix = ShardedMixtureDataset(datasets=[ds], weights=[1.0], processor=proc, seed=42, training=True,
                                    num_shards_per_epoch=4)
        sample = next(iter(mix))
        batch = proc.collator([sample])
        text = sample['vlm_content']['text'] if 'vlm_content' in sample else ''
        first_ep = ds.episode_loader.episodes_metadata[0]['episode_index']
        prompt0 = rel['prompts']['I+PM'][0][int(rel['prompts']['I+PM'][1][episodes[first_ep]['start']])]
        rep['processor_sample'] = {
            'view': view, 'dataset_path': str(path), 'num_shards': len(ds), 'language_key': CONDS['I+PM'],
            'step_data': {'images': {k: '%d x %s' % (len(v), describe(np.asarray(v[0]))) for k, v in step.images.items()},
                          'states': {k: list(v.shape) for k, v in step.states.items()},
                          'actions': {k: list(v.shape) for k, v in step.actions.items()},
                          'text': step.text, 'text_equals_release_I+PM_frame0': step.text == prompt0},
            'base_processor_formalize_language': base_formalize, 'formalize_language_used': proc.formalize_language,
            'embodiment_id': proc.embodiment_id_mapping[tag.value],
            'processed_sample': describe({k: v for k, v in sample.items() if k != 'vlm_content'}),
            'vlm_text_tail': text[-400:],
            'collated_batch': describe(dict(batch['inputs'])),
            'normalization': {m: sorted(proc.state_action_processor.statistics[tag.value][m])
                              for m in proc.state_action_processor.statistics[tag.value]}}
        if step.text != prompt0:
            problems.append('processor step text differs from the release prompt')
        print(json.dumps(rep['processor_sample'], indent=1, default=str), flush=True)
    shutil.rmtree(scratch_root, ignore_errors=True)
    rep.update(ok=not problems, problems=problems[:100], n_problems=len(problems),
               seconds=round(time.monotonic() - t0, 1),
               finished=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(rep, indent=1, default=str) + '\n')
    print(json.dumps({'ok': rep['ok'], 'n_problems': len(problems), 'problems': problems[:10],
                      'seconds': rep['seconds']}), flush=True)
    return 0 if rep['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
