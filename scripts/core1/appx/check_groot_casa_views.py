#!/usr/bin/env python3
"""GR00T-loader check of the appendix-ready RoboCasa merged views train-d010 / train-d050 (Context-for-VLA,
2026-10-17; project notes). Steps 2-4 of scripts/groot/check_robocasa_groot.py
(GR00T N1.6's own classes, the same calls), on the merged layout only:
  * ShardedSingleStepDataset(view, NEW_EMBODIMENT, robocasa365_context_config I+PM): episode count = views.json,
    shards, statistics keys; one full loader item (all frames of the three cameras) and its extract_step_data;
  * gr00t.data.stats.check_stats_validity (fine-tuning keeps the shipped stats.json).
Root: a temp dir with merged/store -> the NAS dataset's merged/store (parquet + video symlinks to the official mp4) and
merged/<view> = the published view (meta + the two relative links), i.e. the layout stage_robocasa_rr_axr.py assembles
in the job (there with the re-rendered videos at the same paths).
Usage (GR00T runtime):
  source /tmp/context-vla-groot-n16-20261003/env.sh && /tmp/context-vla-groot-n16-20261003/venv/bin/python \\
      scripts/core1/appx/check_groot_casa_views.py --out logs/core-wave1-20261017/groot-casa-views-check.json
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
import pathlib
import shutil
import sys
import tempfile
import time

ROOT = pathlib.Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
NAS = ROOT / 'datasets/groot-robocasa-20261003/root'
VIEWS = ROOT / 'datasets/groot-robocasa-axr-views-20261017'
sys.path.insert(0, str(ROOT / 'scripts/groot'))


def describe(x):
    import numpy as np
    if isinstance(x, np.ndarray):
        return {'shape': list(x.shape), 'dtype': str(x.dtype)}
    if isinstance(x, dict):
        return {k: describe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [describe(v) for v in x[:3]]
    return str(type(x).__name__) if not isinstance(x, (str, int, float)) else x


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=pathlib.Path, required=True)
    p.add_argument('--video-backend', default='torchcodec')
    a = p.parse_args()
    import robocasa365_context_config as cfg
    from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset, extract_step_data
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data import stats as gstats
    vj = json.loads((VIEWS / 'views.json').read_text())
    problems, result = [], {'views': {}, 'started': time.time()}
    tmp = pathlib.Path(tempfile.mkdtemp(prefix='appx-g16rc-root-', dir='/tmp'))
    try:
        (tmp / 'merged').mkdir()
        (tmp / 'merged' / 'store').symlink_to(NAS / 'merged' / 'store')
        for view, spec in vj['views'].items():
            shutil.copytree(VIEWS / 'merged' / view, tmp / 'merged' / view, symlinks=True)
            d = tmp / 'merged' / view
            ds = ShardedSingleStepDataset(d, EmbodimentTag.NEW_EMBODIMENT, cfg.make_config('annotation.human.cond_IPM'),
                                          video_backend=a.video_backend, shard_size=1024, episode_sampling_rate=0.1, seed=42)
            info = {'episodes': len(ds.episode_loader), 'shards': len(ds),
                    'statistics_keys': {m: sorted(v) for m, v in ds.get_dataset_statistics().items() if isinstance(v, dict)}}
            if info['episodes'] != spec['episodes']:
                problems.append('%s: %d episodes, views.json %d' % (view, info['episodes'], spec['episodes']))
            loader = ds.episode_loader
            meta = loader.episodes_metadata[0]
            df = loader[0]
            vids = {k: len(df[k]) for k in df.columns if k.startswith('video.')}
            if len(df) != meta['length'] or any(n != meta['length'] for n in vids.values()):
                problems.append('%s ep %d: %d rows, video %s, length %d' % (view, meta['episode_index'], len(df), vids,
                                                                           meta['length']))
            step = extract_step_data(df, 0, ds.modality_configs, ds.embodiment_tag)
            info['item'] = {'episode_index': meta['episode_index'], 'episode_id': meta.get('episode_id'), 'rows': len(df),
                            'video': vids, 'step0': {'images': describe(step.images), 'states': describe(step.states),
                                                     'actions': describe(step.actions), 'text': describe(step.text)}}
            minfo = json.loads((d / 'meta' / 'info.json').read_text())
            lowdim = [k for k, f in minfo['features'].items() if 'float' in f['dtype']]
            info['stats_valid'] = bool(gstats.check_stats_validity(d, lowdim))
            if not info['stats_valid']:
                problems.append('%s: check_stats_validity False' % view)
            result['views'][view] = info
            print(json.dumps({'view': view, **{k: v for k, v in info.items() if k != 'item'}}), flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    result.update(ok=not problems, problems=problems, seconds=round(time.time() - result.pop('started'), 1))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1, default=str) + '\n')
    print('APPX_GROOT_CASA_VIEWS_%s %s' % ('PASS' if not problems else 'FAIL', problems), flush=True)
    return 0 if not problems else 1


if __name__ == '__main__':
    sys.exit(main())
