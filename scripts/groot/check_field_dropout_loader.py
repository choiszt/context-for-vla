#!/usr/bin/env python
"""Loader-level check of the GR00T whole-field dropout (Context-for-VLA, 2026-10-11, P1-3; project notes). Dev host, CPU only, GR00T runtime, no model and no video decoding:

  source /tmp/context-vla-groot-n16-20261003/env.sh
  python scripts/groot/check_field_dropout_loader.py --out logs/p1-train-20261011/loader-check.json

On the RoboCasa view datasets/groot-robocasa-20261003/root/merged/train-d100 (language key cond_IPM, drop key cond_I,
state + action + language modalities; video left out, it does not touch the text path), for each seed it draws the
first --samples samples of the training stream three ways, with the training settings (shard 1024, episode sampling 0.1,
100k shards per epoch) and a stub processor that returns the VLAStepData content:
  A  upstream ShardedSingleStepDataset + ShardedMixtureDataset (what every other GR00T run trains on)
  B  the field-dropout classes with p = 0              -> must equal A byte for byte (pickled datapoints)
  C  the field-dropout classes with p = 0.3            -> same samples in the same order; a sample either equals A, or
     differs only in its text, which is A's first line (both field lines gone together)
  C' C again                                           -> identical to C (deterministic)
and reports the empirical drop rate per field (progress, memory) and jointly. Also: importing groot_field_dropout patches
nothing (the factory still builds upstream classes) and install() routes the factory to the new classes; preflight() on
the same view. Memory guard: refuses to start with < 5 GiB free in the 32 GiB dev-host cgroup, exits if its own RSS
exceeds --max-rss-gib (default 3.5) or the cgroup RSS exceeds 31 GiB.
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
VIEW = ROOT / 'datasets/groot-robocasa-20261003/root/merged/train-d100'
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
                sys.stderr.write('MEMORY_GUARD exit: own %.2f GiB, cgroup rss %s GiB\n'
                                 % (mine / GIB, None if total is None else round(total / GIB, 2)))
                sys.stderr.flush()
                os._exit(3)
    threading.Thread(target=loop, daemon=True).start()


class StubProcessor:
    """Returns the processor input content; deterministic, no augmentation."""

    def set_statistics(self, statistics, override=False):
        self.statistics = statistics

    def __call__(self, messages):
        vla = messages[0]['content']
        return {'text': vla.text, 'states': {k: v for k, v in sorted(vla.states.items())},
                'actions': {k: v for k, v in sorted(vla.actions.items())}, 'embodiment': str(vla.embodiment)}


def draw(mixture, n):
    out = []
    it = iter(mixture)
    for _ in range(n):
        out.append(next(it))
    if mixture._executor is not None:
        mixture._executor.shutdown(wait=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--view', type=Path, default=VIEW)
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--samples', type=int, default=4096)
    ap.add_argument('--p', type=float, default=0.3)
    ap.add_argument('--max-rss-gib', type=float, default=3.5)
    a = ap.parse_args()
    total = cgroup_rss()
    if total is not None and total > 27 * GIB:
        raise SystemExit('dev host cgroup RSS %.1f GiB: less than 5 GiB headroom, not starting' % (total / GIB))
    guard(a.max_rss_gib * GIB, 31 * GIB)
    t0 = time.time()
    os.environ['CVLA_GROOT_NO_REGISTER'] = '1'
    sys.path.insert(0, str(HERE))
    import groot_field_dropout as gfd
    from gr00t.data.dataset import factory
    from gr00t.data.dataset.sharded_mixture_dataset import ShardedMixtureDataset
    from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset
    from gr00t.data.embodiment_tags import EmbodimentTag
    import robocasa365_context_config as rc

    report = {'at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'view': str(a.view), 'p': a.p,
              'samples_per_seed': a.samples, 'checks': []}

    def check(name, ok, detail=None):
        report['checks'].append({'check': name, 'pass': bool(ok), 'detail': detail})
        print(('PASS ' if ok else 'FAIL ') + name + ('' if detail is None else ' ' + json.dumps(detail, default=str)[:300]),
              flush=True)

    check('importing groot_field_dropout patches nothing (factory builds upstream classes)',
          factory.ShardedSingleStepDataset is ShardedSingleStepDataset and factory.ShardedMixtureDataset is ShardedMixtureDataset)
    lang, drop = 'annotation.human.cond_IPM', 'annotation.human.cond_I'
    configs = rc.make_config(lang)
    configs = {k: v for k, v in configs.items() if k != 'video'}  # the text path only; video untouched by dropout
    tag = EmbodimentTag.NEW_EMBODIMENT
    kw = dict(dataset_path=str(a.view), embodiment_tag=tag, modality_configs=configs, shard_size=1024,
              episode_sampling_rate=0.1, allow_padding=False)
    rec = gfd.dropout_record(a.p, lang, drop)
    gfd.validate_record(rec, p=a.p, language_key=lang, drop_language_key=drop)
    log_dir = a.out.parent / ('loader-check-shards-%d' % os.getpid())

    def build(classes, seed, p, tag=''):
        single, mixture = classes
        gc.collect()
        if single is not ShardedSingleStepDataset:
            gfd.CONFIG = gfd.make_config(dict(rec, p=p, threshold_63=gfd.threshold_63(p, allow_zero=True)),
                                         log_dir / ('s%d-p%g%s' % (seed, p, tag)), allow_zero=True)
        ds = single(seed=seed, **kw)
        return mixture(datasets=[ds], weights=[1.0], processor=StubProcessor(), seed=seed, training=True,
                       num_shards_per_epoch=100000)

    up = (ShardedSingleStepDataset, ShardedMixtureDataset)
    fdc = (gfd.FieldDropoutSingleStepDataset, gfd.FieldDropoutMixtureDataset)
    per_field = {f: {'present': 0, 'dropped': 0} for f in gfd.FIELDS}
    totals = {'samples': 0, 'dropped': 0, 'partial_field_drops': 0, 'other_differences': 0, 'first_line_mismatch': 0,
              'p0_byte_identical': 0, 'rerun_identical': 0}
    per_seed = {}
    for seed in [int(s) for s in a.seeds.split(',')]:
        A = draw(build(up, seed, 0.0), a.samples)
        B = draw(build(fdc, seed, 0.0), a.samples)
        C = draw(build(fdc, seed, a.p), a.samples)
        C2 = draw(build(fdc, seed, a.p, '-rerun'), a.samples) if seed == int(a.seeds.split(',')[0]) else None
        same_b = sum(pickle.dumps(x, 4) == pickle.dumps(y, 4) for x, y in zip(A, B))
        totals['p0_byte_identical'] += same_b
        dropped = partial = other = mismatch = 0
        for x, z in zip(A, C):
            fx = gfd.field_names(x['text'])
            if pickle.dumps(x, 4) == pickle.dumps(z, 4):
                for f in gfd.FIELDS:
                    per_field[f]['present'] += int(f in fx)
                continue
            if pickle.dumps(dict(x, text=None), 4) != pickle.dumps(dict(z, text=None), 4):
                other += 1
                continue
            dropped += 1
            if z['text'] != x['text'].split('\n', 1)[0]:
                mismatch += 1
            fz = gfd.field_names(z['text'])
            gone = [f for f in fx if f not in fz]
            if fz:
                partial += 1
            for f in gfd.FIELDS:
                per_field[f]['present'] += int(f in fx)
                per_field[f]['dropped'] += int(f in gone)
        rerun = None
        if C2 is not None:
            rerun = sum(pickle.dumps(x, 4) == pickle.dumps(y, 4) for x, y in zip(C, C2))
            totals['rerun_identical'] += rerun
        totals['samples'] += a.samples
        totals['dropped'] += dropped
        totals['partial_field_drops'] += partial
        totals['other_differences'] += other
        totals['first_line_mismatch'] += mismatch
        per_seed[seed] = {'samples': a.samples, 'dropped': dropped, 'fraction': round(dropped / a.samples, 4),
                          'p0_byte_identical': same_b, 'rerun_identical': rerun, 'other_differences': other,
                          'distinct_texts': len({x['text'] for x in A})}
        print('seed', seed, json.dumps(per_seed[seed]), 'own rss %.2f GiB' % (own_rss() / GIB), flush=True)
    n = totals['samples']
    report['per_seed'] = per_seed
    report['totals'] = totals
    report['per_field'] = {f: dict(v, rate=round(v['dropped'] / v['present'], 4) if v['present'] else None)
                           for f, v in per_field.items()}
    frac = totals['dropped'] / float(n)
    z = (totals['dropped'] - a.p * n) / (n * a.p * (1 - a.p)) ** 0.5
    report['fraction'] = round(frac, 5)
    report['z_vs_p'] = round(z, 2)
    check('p=0: every datapoint byte-identical to upstream', totals['p0_byte_identical'] == n,
          {'identical': totals['p0_byte_identical'], 'of': n})
    check('p=%s: samples, order, state, action identical to upstream; only dropped texts differ' % a.p,
          totals['other_differences'] == 0, {'other_differences': totals['other_differences']})
    check('dropped text = first line (instruction) of the training prompt', totals['first_line_mismatch'] == 0,
          {'mismatch': totals['first_line_mismatch'], 'dropped': totals['dropped']})
    check('whole field: never one field line alone', totals['partial_field_drops'] == 0,
          {'partial': totals['partial_field_drops']})
    check('drop fraction within 4 sigma of p', abs(z) <= 4, {'fraction': report['fraction'], 'z': report['z_vs_p'], 'n': n})
    check('per-field drop rates within 4 sigma of p',
          all(abs(v['dropped'] - a.p * v['present']) <= 4 * (v['present'] * a.p * (1 - a.p)) ** 0.5
              for v in per_field.values() if v['present']), report['per_field'])
    check('deterministic: a second p=%s pass is byte-identical' % a.p, totals['rerun_identical'] == a.samples,
          {'identical': totals['rerun_identical'], 'of': a.samples})
    logged = {s_: gfd.summarize(log_dir / ('s%d-p%g' % (s_, a.p)), a.p) for s_ in per_seed}
    zero = {s_: gfd.summarize(log_dir / ('s%d-p0' % s_), a.p) for s_ in per_seed}
    check('per-shard audit lines (loaded shards, incl. the prefetched one): p=%s rate near p, p=0 none dropped' % a.p,
          all(v['shard_loads'] > 0 and v['within_5_sigma'] for v in logged.values())
          and all(v['shard_loads'] > 0 and v['dropped'] == 0 for v in zero.values()),
          {s_: {k: v[k] for k in ('shard_loads', 'samples_loaded', 'dropped', 'fraction', 'z_vs_p')} for s_, v in logged.items()})
    report['audit_summary_of_check_runs'] = {'p': logged, 'p0': zero}
    gfd.CONFIG = None
    cfg = gfd.make_config(rec, log_dir)
    gfd.install(cfg)
    check('install() routes the factory to the field-dropout classes',
          factory.ShardedSingleStepDataset is gfd.FieldDropoutSingleStepDataset
          and factory.ShardedMixtureDataset is gfd.FieldDropoutMixtureDataset)
    pre = gfd.preflight(str(a.view), cfg, 0)
    report['preflight'] = pre
    check('preflight on the view passes', pre['pass'], {k: pre[k] for k in ('rows_checked', 'rows_drop_is_first_line',
                                                                              'field_names', 'decision_fraction', 'problems')})
    report['all_pass'] = all(c['pass'] for c in report['checks'])
    report['seconds'] = round(time.time() - t0, 1)
    report['max_own_rss_gib_at_end'] = round(own_rss() / GIB, 2)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1, default=str) + '\n')
    print('LOADER_CHECK', 'PASS' if report['all_pass'] else 'FAIL', json.dumps(
        {'fraction': report['fraction'], 'per_field': report['per_field'], 'n': n}), flush=True)


if __name__ == '__main__':
    main()
