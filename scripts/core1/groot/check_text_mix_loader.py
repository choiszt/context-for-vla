#!/usr/bin/env python
"""Loader-level check of the GR00T per-draw text mix (core wave 1, 2026-10-17; E4a / E4b / E6 for GR00T). Dev host,
CPU only, GR00T runtime, no model and no video decoding (the structure of scripts/groot/check_field_dropout_loader.py):

  source /tmp/context-vla-groot-n16-20261003/env.sh
  python scripts/core1/groot/check_text_mix_loader.py --out logs/core-wave1-20261017/groot-text-mix-loader-check.json

On the w7 dataset view groot-robomme-20261016-w7s/views/train-d100 (language key cond_IPM; the training settings:
shard 1024, episode sampling 0.1, 100k shards per epoch; state + action + language; a stub processor returning the
VLAStepData content), for each mode (unk p 0.3, wrong p 0.2, mix4) and seed:
  A  upstream classes, I+PM                         (what g16-robomme-IPM-d100-s0 trained on)
  C  the text-mix classes                           -> same samples, order, states, actions as A; only texts differ
  C' C again                                        -> byte-identical (deterministic)
and every datapoint of C is recomputed independently: its draw key (mix_seed, epoch, pos, episode, step) -> the kind
by the rule -> the expected text from the parquet columns read here with pandas (unk: unk_prompt(I); wrong: own
instruction + the donor's fields, via scripts/w1/w1_data.split_prompt, donor by the rule on meta/episodes.jsonl;
mix4: the chosen column); must equal C's text. Rates vs p (unk / wrong) and 1/4 (mix4). Also: importing the module
patches nothing; install() routes the factory; preflight() passes on the view. Memory guard as the field-dropout check.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import datetime
import gc
import json
import os
from pathlib import Path
import pickle
import sys
import threading
import time

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
HERE = Path(__file__).resolve().parent
VIEW = ROOT / 'datasets/groot-robomme-20261016-w7s/views/train-d100'
CONFIG_PY = ROOT / 'scripts/w7/groot/robomme_context_config.py'
CGROUP = Path('/sys/fs/cgroup/memory')
GIB = 1 << 30


def cgroup_rss():
    try:
        for line in (CGROUP / 'memory.stat').read_text().splitlines():
            if line.startswith('total_rss '):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def own_rss():
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):
            return int(line.split()[1]) * 1024
    return 0


def guard(max_rss, max_cgroup):
    def loop():
        while True:
            time.sleep(2)
            mine, total = own_rss(), cgroup_rss()
            if mine > max_rss or (total is not None and total > max_cgroup):
                sys.stderr.write('MEMORY_GUARD exit: own %.2f GiB, cgroup rss %s GiB\n' % (mine / GIB, total))
                sys.stderr.flush()
                os._exit(3)
    threading.Thread(target=loop, daemon=True).start()


class StubProcessor:
    def set_statistics(self, statistics, override=False):
        self.statistics = statistics

    def __call__(self, messages):
        vla = messages[0]['content']
        return {'text': vla.text, 'states': {k: v for k, v in sorted(vla.states.items())},
                'actions': {k: v for k, v in sorted(vla.actions.items())}, 'embodiment': str(vla.embodiment)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--view', type=Path, default=VIEW)
    ap.add_argument('--seeds', default='0,1')
    ap.add_argument('--samples', type=int, default=4096)
    ap.add_argument('--max-rss-gib', type=float, default=4.0)
    a = ap.parse_args()
    total = cgroup_rss()
    if total is not None and total > 26 * GIB:
        raise SystemExit('dev host cgroup RSS %.1f GiB: not starting' % (total / GIB))
    guard(a.max_rss_gib * GIB, 31 * GIB)
    t0 = time.time()
    os.environ['CVLA_GROOT_NO_REGISTER'] = '1'
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(ROOT / 'scripts/w1'))
    import groot_text_mix as gtm
    import w1_data
    import importlib.util
    import pandas as pd
    from gr00t.data.dataset import factory
    from gr00t.data.dataset.sharded_mixture_dataset import ShardedMixtureDataset
    from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset
    from gr00t.data.embodiment_tags import EmbodimentTag
    spec = importlib.util.spec_from_file_location('robomme_context_config_w7', str(CONFIG_PY))
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)
    report = {'at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'view': str(a.view),
              'samples_per_seed': a.samples, 'checks': [], 'modes': {}}

    def check(name, ok, detail=None):
        report['checks'].append({'check': name, 'pass': bool(ok), 'detail': detail})
        print(('PASS ' if ok else 'FAIL ') + name + ('' if detail is None else ' ' + json.dumps(detail, default=str)[:400]),
              flush=True)

    check('importing groot_text_mix patches nothing',
          factory.ShardedSingleStepDataset is ShardedSingleStepDataset and factory.ShardedMixtureDataset is ShardedMixtureDataset)
    check('split_prompt = w1_data.split_prompt on sample strings',
          all(gtm.split_prompt(s) == w1_data.split_prompt(s) for s in
              ['a\nprogress: x\nmemory: y', 'a', 'a\nmemory: y', 'a\nprogress: none\nmemory: the cube at <1, 2>; b']))
    lang = gtm.KEY['I+PM']
    configs = {k: v for k, v in rc.make_config(lang).items() if k != 'video'}
    tag = EmbodimentTag.NEW_EMBODIMENT
    kw = dict(dataset_path=str(a.view), embodiment_tag=tag, modality_configs=configs, shard_size=1024,
              episode_sampling_rate=0.1, allow_padding=False)
    meta = a.view / 'meta'
    info = json.loads((meta / 'info.json').read_text())
    modality = json.loads((meta / 'modality.json').read_text())
    tasks = {}
    for line in (meta / 'tasks.jsonl').read_text().splitlines():
        if line.strip():
            t = json.loads(line)
            tasks[int(t['task_index'])] = t['task']
    episodes = [json.loads(x) for x in (meta / 'episodes.jsonl').read_text().splitlines() if x.strip()]
    col_cache = {}

    def col_texts(ep_idx, cond):
        key = (ep_idx, cond)
        if key not in col_cache:
            sub = gtm.KEY[cond][len('annotation.'):]
            col = modality['annotation'][sub].get('original_key', gtm.KEY[cond])
            m = episodes[ep_idx]
            eid = int(m['episode_index'])
            path = a.view / info['data_path'].format(episode_chunk=eid // int(info['chunks_size']), episode_index=eid)
            s = pd.read_parquet(path, columns=[col])[col]
            col_cache[key] = [tasks[int(x)] for x in s.iloc[:int(m['length'])]]
        return col_cache[key]

    by_task = {}
    for i, e in enumerate(episodes):
        by_task.setdefault(e['task_name'], []).append(i)

    def expected(mode, p, key):
        ep_idx, step = key[3], key[4]
        own = col_texts(ep_idx, 'I+PM')[step]
        cfg = {'mode': mode, 'threshold_63': gtm.threshold_63(p) if p else None}
        kind, cond = gtm.decide(cfg, key)
        if kind == 'own':
            return kind, own
        if kind == 'unk':
            return kind, gtm.unk_prompt(col_texts(ep_idx, 'I')[step])
        if kind == 'wrong':
            eps = by_task[episodes[ep_idx]['task_name']]
            k = eps.index(ep_idx)
            j = gtm.stable_int(gtm.DONOR_SALT, *key) % (len(eps) - 1)
            j = j + 1 if j >= k else j
            d = eps[j]
            frame = min(step, int(episodes[d]['length']) - 1)
            mine, theirs = w1_data.split_prompt(own), w1_data.split_prompt(col_texts(d, 'I+PM')[frame])
            return kind, '\n'.join([mine['instruction']] + ['%s: %s' % (f, theirs[f]) for f in ('progress', 'memory')])
        return kind, col_texts(ep_idx, cond)[step]

    class Probe(gtm.TextMixSingleStepDataset if gtm.ShardedSingleStepDataset else object):
        """Attach (key) to every datapoint, in get_shard's own iteration order."""

        def get_shard(self, idx, draw=None):
            points = super().get_shard(idx, draw)
            keys = [(draw['mix_seed'], draw['epoch'], draw['pos'], ep_idx, int(s))
                    for ep_idx, steps in self.sharded_episodes[idx] for s in steps]
            assert len(keys) == len(points)
            return [dict(pt, _key=k) for pt, k in zip(points, keys)]

    def draw_n(mixture, n):
        out, it = [], iter(mixture)
        for _ in range(n):
            out.append(next(it))
        if mixture._executor is not None:
            mixture._executor.shutdown(wait=True)
        return out

    log_root = a.out.parent / ('text-mix-check-shards-%d' % os.getpid())
    modes = (('unk', 0.3), ('wrong', 0.2), ('mix4', None))
    for mode, p in modes:
        rec = gtm.record(mode, p)
        gtm.validate_record(rec, mode=mode, language_key=lang)
        res = {'samples': 0, 'other_differences': 0, 'text_mismatch': 0, 'kinds': {}, 'rerun_identical': None}
        for seed in [int(s) for s in a.seeds.split(',')]:
            gc.collect()
            A = draw_n(ShardedMixtureDataset(datasets=[ShardedSingleStepDataset(seed=seed, **kw)], weights=[1.0],
                                             processor=StubProcessor(), seed=seed, training=True,
                                             num_shards_per_epoch=100000), a.samples)
            runs = []
            for rep in range(2 if seed == int(a.seeds.split(',')[0]) else 1):
                gtm.CONFIG = gtm.make_config(rec, log_root / ('%s-s%d-r%d' % (mode, seed, rep)))
                ds = Probe(seed=seed, **kw)
                runs.append(draw_n(gtm.TextMixMixtureDataset(datasets=[ds], weights=[1.0], processor=StubProcessor(),
                                                             seed=seed, training=True, num_shards_per_epoch=100000),
                                   a.samples))
            C = runs[0]
            if len(runs) > 1:
                res['rerun_identical'] = sum(pickle.dumps(x, 4) == pickle.dumps(y, 4) for x, y in zip(runs[0], runs[1]))
            for x, z in zip(A, C):
                zz = dict(z)
                key = tuple(zz.pop('_key'))
                if pickle.dumps(dict(x, text=None), 4) != pickle.dumps(dict(zz, text=None), 4):
                    res['other_differences'] += 1
                    continue
                kind, want = expected(mode, p, key)
                res['kinds'][kind] = res['kinds'].get(kind, 0) + 1
                if zz['text'] != want or (kind == 'own' and zz['text'] != x['text']):
                    res['text_mismatch'] += 1
            res['samples'] += a.samples
            print(mode, 'seed', seed, json.dumps(res), 'rss %.2f GiB' % (own_rss() / GIB), flush=True)
        n = res['samples']
        report['modes'][mode] = res
        check('%s: samples, order, states, actions identical to upstream I+PM' % mode, res['other_differences'] == 0,
              {'other_differences': res['other_differences']})
        check('%s: every text equals its independent recomputation (key -> rule -> parquet columns)' % mode,
              res['text_mismatch'] == 0, {'mismatch': res['text_mismatch'], 'kinds': res['kinds']})
        check('%s: deterministic rerun' % mode, res['rerun_identical'] == a.samples,
              {'identical': res['rerun_identical'], 'of': a.samples})
        if p:
            hit = res['kinds'].get(mode, 0)
            z = (hit - p * n) / (n * p * (1 - p)) ** 0.5
            check('%s: affected fraction within 4 sigma of p=%s' % (mode, p), abs(z) <= 4,
                  {'fraction': round(hit / n, 4), 'z': round(z, 2)})
        else:
            shares = {k: round(v / n, 4) for k, v in res['kinds'].items()}
            ok = all(abs(res['kinds'].get(k, 0) - n / 4.0) <= 4 * (n * 0.1875) ** 0.5 for k in ('own', 'I', 'I+M', 'I+P'))
            check('mix4: shares within 4 sigma of 1/4 (own = I+PM)', ok, shares)
        pre = gtm.preflight(str(a.view), gtm.make_config(rec, None), 0)
        report['modes'][mode]['preflight'] = pre
        check('%s: preflight on the view passes' % mode, pre['pass'], {k: pre[k] for k in ('rows_checked', 'row_failures',
                                                                                            'decision_fractions', 'problems')})
    gtm.CONFIG = None
    gtm.install(gtm.make_config(gtm.record('unk', 0.3), log_root / 'install'))
    check('install() routes the factory to the text-mix classes',
          factory.ShardedSingleStepDataset is gtm.TextMixSingleStepDataset
          and factory.ShardedMixtureDataset is gtm.TextMixMixtureDataset)
    report['all_pass'] = all(c['pass'] for c in report['checks'])
    report['seconds'] = round(time.time() - t0, 1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1, default=str) + '\n')
    print('TEXT_MIX_LOADER_CHECK', 'PASS' if report['all_pass'] else 'FAIL', flush=True)


if __name__ == '__main__':
    main()
