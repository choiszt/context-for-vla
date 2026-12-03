#!/usr/bin/env python3
"""CPU check of the GR00T N1.6 frozen-backbone variant (wave g16f, 2026-10-06; project notes).

Runs the real training entry chain of one prepared run on the dev host, without GPUs and without training:
  run.json -> <run>/code/groot_train.py (unchanged; builds the torchrun command from run.json groot.cli exactly as the
  worker does) -> a torchrun stand-in (records its argv, then runs the launcher once, single process) ->
  <run>/code/launch_finetune_ctx.py main() (tyro CLI, apply_patches, build_config, context_vla_launch.json) ->
  gr00t.experiment.experiment.run(config) (config.validate, experiment_cfg/config.yaml) -> Gr00tN1d6Pipeline.setup(),
  where the check takes over: the real _create_model() (AutoModel.from_pretrained of the base checkpoint, patched by the
  launcher when --tune-top-llm-layers is given) and the real _create_dataset(); it records the trainable parameters
  per module, the LLM layers that train, the data shard schedule (seeded by --seed only), optionally one forward and
  backward pass on a real training sample (which parameters receive gradients), writes a JSON report and exits before
  the Trainer is built.
Test-only CPU shims: flash-attention 2 has no CPU kernel, so its availability test is bypassed at construction and,
for the optional forward pass only, attention is switched to SDPA (scripts/groot/cpu_check_n16.py does the same).
Usage (dev host, GR00T runtime unpacked at /tmp/context-vla-groot-n16-20261003; ~15 GB RSS, take the heavy lock):
  flock /tmp/context-vla-heavy.lock python3 scripts/groot/check_g16f_trainable.py --run-dir runs/<run> --work DIR \
      --report FILE [--forward]
  compare: check_g16f_trainable.py --compare BASE_REPORT VARIANT_REPORT --report FILE
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
GROOT_RT = Path('/tmp/context-vla-groot-n16-20261003')
LINKS = {'weights/GR00T-N1.6-3B': ROOT / 'weights/GR00T-N1.6-3B'}  # staged path -> NAS source (no copies)


# ------------------------------------------------------------------------------------------------ hook (GR00T python)


def group_of(name):
    parts = name.split('.')
    if name.startswith('backbone.model.language_model.model.layers.'):
        return 'backbone.llm.layer%02d' % int(parts[5])
    if name.startswith('backbone.model.language_model.'):
        return 'backbone.llm.' + parts[4] if parts[3] == 'model' else 'backbone.llm.' + parts[3]
    if name.startswith('backbone.model.'):
        return 'backbone.' + parts[2]
    if name.startswith('backbone.'):
        return 'backbone.' + parts[1]
    return '.'.join(parts[:2])


def param_report(model, config):
    import torch
    groups = collections.OrderedDict()
    total = trainable = 0
    dtypes = collections.Counter()
    for n, p in model.named_parameters():
        g = groups.setdefault(group_of(n), {'params': 0, 'trainable': 0, 'tensors': 0, 'trainable_tensors': 0})
        g['params'] += p.numel()
        g['tensors'] += 1
        total += p.numel()
        if p.requires_grad:
            g['trainable'] += p.numel()
            g['trainable_tensors'] += 1
            trainable += p.numel()
            dtypes[str(p.dtype)] += p.numel()
    llm = model.backbone.model.language_model
    layers = llm.model.layers
    llm_trainable = sum(p.numel() for p in llm.parameters() if p.requires_grad)
    vision_trainable = sum(p.numel() for p in model.backbone.model.vision_model.parameters() if p.requires_grad)
    backbone_trainable = sum(p.numel() for p in model.backbone.parameters() if p.requires_grad)
    collapsed = collections.OrderedDict()  # LLM layers summarised
    for k, v in groups.items():
        key = 'backbone.llm.layers' if k.startswith('backbone.llm.layer') else k
        c = collapsed.setdefault(key, {'params': 0, 'trainable': 0})
        c['params'] += v['params']
        c['trainable'] += v['trainable']
    return {'params_total': total, 'params_trainable': trainable, 'trainable_pct': round(100.0 * trainable / total, 3),
            'trainable_dtypes': dict(dtypes), 'llm_layers_kept': len(layers),
            'trainable_llm_layer_indices': [i for i, l in enumerate(layers) if any(p.requires_grad for p in l.parameters())],
            'llm_params_trainable': llm_trainable, 'vision_params_trainable': vision_trainable,
            'backbone_params_trainable': backbone_trainable,
            'action_head_params_trainable': sum(p.numel() for p in model.action_head.parameters() if p.requires_grad),
            'model_config': {k: getattr(model.config, k, None) for k in
                             ('tune_top_llm_layers', 'tune_llm', 'tune_visual', 'select_layer', 'tune_projector',
                              'tune_diffusion_model', 'tune_vlln', 'backbone_trainable_params_fp32', 'load_bf16')},
            'backbone_flags': {'tune_llm': model.backbone.tune_llm, 'tune_visual': model.backbone.tune_visual},
            'pipeline_config_model_tune_top_llm_layers': config.model.tune_top_llm_layers,
            'training_gradient_checkpointing': config.training.gradient_checkpointing,
            'groups': collapsed, 'groups_detail': groups}


def data_report(train_ds, n_schedule=4096):
    sched = [tuple(int(v) for v in x) for x in train_ds.shard_sampling_schedule]
    h = hashlib.sha256(json.dumps(sched).encode()).hexdigest()
    h_head = hashlib.sha256(json.dumps(sched[:n_schedule]).encode()).hexdigest()
    shards = []
    for ds in train_ds.datasets:
        d = hashlib.sha256()
        for shard in ds.sharded_episodes:
            for ep, steps in shard:
                d.update(b'%d:' % int(ep))
                d.update(json.dumps([int(s) for s in steps]).encode())
            d.update(b'|')
        shards.append({'path': str(ds.dataset_path), 'shards': len(ds.sharded_episodes), 'steps': int(sum(ds.shard_lengths)),
                       'episodes': len(ds.episode_loader.episode_lengths), 'seed': int(ds.seed),
                       'shard_contents_sha256': d.hexdigest()})
    return {'mixture_seed': int(train_ds.seed), 'schedule_len': len(sched), 'schedule_sha256': h,
            'schedule_head_sha256': h_head, 'schedule_head': sched[:8], 'datasets': shards}


def cpu_construction_shim():
    import torch
    import torch.nn.functional as F
    import transformers.modeling_utils as mu

    mu.PreTrainedModel._check_and_enable_flash_attn_2 = classmethod(lambda cls, config, *a, **k: config)

    def per_image_sdpa(module, query, key, value, attention_mask=None, dropout=0.0, scaling=None,
                       seq_len_list=None, **kwargs):
        lens = seq_len_list or [query.shape[2]]
        outs, s = [], 0
        for n in lens:
            outs.append(F.scaled_dot_product_attention(query[:, :, s:s + n], key[:, :, s:s + n], value[:, :, s:s + n],
                                                       scale=scaling, is_causal=False))
            s += n
        assert s == query.shape[2]
        return torch.cat(outs, dim=2).transpose(1, 2).contiguous(), None

    mu.AttentionInterface._global_mapping['cpu_per_image_sdpa'] = per_image_sdpa


def switch_attention(model):
    switched = {}
    for m in model.modules():
        cfg = getattr(m, 'config', None)
        for c in [cfg] + [getattr(cfg, n, None) for n in ('text_config', 'vision_config')]:
            mt = getattr(c, 'model_type', None)
            if mt == 'qwen3':
                c._attn_implementation = 'sdpa'
            elif mt == 'siglip2_vision_model':
                c._attn_implementation = 'cpu_per_image_sdpa'
            else:
                continue
            switched[mt] = c._attn_implementation
    return switched


def forward_backward(model, train_ds, processor):
    import torch
    switched = switch_attention(model)
    model.train()
    t = time.time()
    sample = next(iter(train_ds))
    batch = processor.collator([sample])
    data_s = time.time() - t
    torch.manual_seed(0)
    t = time.time()
    # the loaded model mixes bf16 (frozen) and fp32 (trainable, backbone_trainable_params_fp32) weights; on the GPU the
    # trainer runs it under bf16 (DeepSpeed), here CPU autocast plays that role
    with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        out = model(**batch)
    loss = out['loss'].float()
    loss.backward()
    fb_s = time.time() - t
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    with_grad = {n for n, p in model.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0}
    by_group = collections.Counter(group_of(n) for n in with_grad)
    layers = sorted({int(n.split('.')[5]) for n in with_grad if n.startswith('backbone.model.language_model.model.layers.')})
    return {'attention_cpu': switched, 'loss': float(loss.detach()), 'data_seconds': round(data_s, 1),
            'forward_backward_seconds': round(fb_s, 1), 'tensors_with_nonzero_grad': len(with_grad),
            'trainable_tensors': len(trainable), 'grads_only_on_trainable': with_grad <= trainable,
            'trainable_without_grad': sorted(trainable - with_grad)[:20],
            'backbone_tensors_with_grad': sorted(n for n in with_grad if n.startswith('backbone.'))[:12],
            'llm_layers_with_grad': layers, 'tensors_with_grad_by_group': dict(sorted(by_group.items()))}


def hook_main():
    """Inside the GR00T runtime (started by the torchrun stand-in): sys.argv = [hook, launch_script, *launcher args]."""
    import runpy
    launch_script, args = sys.argv[1], sys.argv[2:]
    report_path = Path(os.environ['CHECK_REPORT'])
    forward = os.environ.get('CHECK_FORWARD') == '1'
    report = {'launcher': launch_script, 'launcher_sha256': hashlib.sha256(Path(launch_script).read_bytes()).hexdigest(),
              'launcher_args': args, 'hook_started_unix': time.time()}
    cpu_construction_shim()
    import torch
    torch.set_num_threads(int(os.environ.get('CHECK_THREADS', '16')))
    from gr00t.model.gr00t_n1d6.setup import Gr00tN1d6Pipeline

    def setup(self):
        import resource
        t = time.time()
        model = self._create_model()
        report['model_seconds'] = round(time.time() - t, 1)
        report['model'] = param_report(model, self.config)
        report['autmodel_in_setup_module'] = repr(__import__('gr00t.model.gr00t_n1d6.setup', fromlist=['AutoModel']).AutoModel)
        t = time.time()
        train_ds, _ = self._create_dataset(self.save_cfg_dir)
        report['dataset_seconds'] = round(time.time() - t, 1)
        report['data'] = data_report(train_ds)
        report['processor_formalize_language'] = getattr(self.processor, 'formalize_language', None)
        report['language_keys'] = {k: v['language'].modality_keys for k, v in self.config.data.modality_configs.items()}
        out = Path(self.config.training.output_dir)
        rec = out / 'context_vla_launch.json'
        report['context_vla_launch'] = json.loads(rec.read_text()) if rec.is_file() else None
        cfg_yaml = self.save_cfg_dir / 'config.yaml'
        report['config_yaml'] = str(cfg_yaml) if cfg_yaml.is_file() else None
        report['ok'] = True
        report_path.write_text(json.dumps(report, indent=1, default=str) + '\n')  # before the optional forward pass
        if forward:
            try:
                report['forward_backward'] = forward_backward(model, train_ds, self.processor)
            except Exception as exc:  # noqa: BLE001  (the parameter report above stands; the forward pass is extra)
                import traceback
                report['forward_backward'] = {'error': repr(exc), 'traceback': traceback.format_exc()[-3000:]}
        report['peak_rss_gib'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)
        report_path.write_text(json.dumps(report, indent=1, default=str) + '\n')
        print('CHECK_G16F_HOOK_DONE', report_path, flush=True)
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


# ------------------------------------------------------------------------------------------------ driver (system python)


TORCHRUN_SHIM = '''#!/usr/bin/env bash
# torchrun stand-in for check_g16f_trainable.py (test only): record argv, run the launcher once through the check hook
set -euo pipefail
printf '%s\\n' "$@" > "$CHECK_WORK/torchrun-argv.txt"
args=("$@")
i=0
while [[ $i -lt ${#args[@]} && "${args[$i]}" != *.py ]]; do i=$((i+1)); done
exec env CHECK_HOOK_MODE=1 "$CHECK_GROOT_PY" "$CHECK_HOOK" "${args[@]:$i}"
'''


def prepare_work(run_dir, work):
    run = json.loads((run_dir / 'run.json').read_text())
    if work.exists():
        shutil.rmtree(work)
    fake, local, att, shim = work / 'run', work / 'local', work / 'attempt', work / 'shim' / 'bin'
    for d in (fake, local / 'data', local / 'weights', att, shim):
        d.mkdir(parents=True)
    test_run = json.loads(json.dumps(run))
    test_run['groot']['python'] = str(shim / 'python')  # groot_train.py takes torchrun from python's directory
    (fake / 'run.json').write_text(json.dumps(test_run, indent=1) + '\n')
    (fake / 'code').symlink_to(run_dir / 'code')  # the run's frozen launcher, configs and groot_train.py
    (shim / 'python').symlink_to(GROOT_RT / 'venv/bin/python')
    (shim / 'torchrun').write_text(TORCHRUN_SHIM)
    (shim / 'torchrun').chmod(0o755)
    (local / 'weights/GR00T-N1.6-3B').symlink_to(LINKS['weights/GR00T-N1.6-3B'])
    # the dataset archive of the stage manifest unpacks to data/<name>/: link the unpacked NAS copy of that archive
    sm = json.loads((run_dir / 'stage-manifest.json').read_text())
    data = [f for f in sm['files'] if f['destination'].startswith('data/') and f['destination'].endswith('.tar')]
    links = {}
    for f in data:
        name = Path(f['destination']).name[:-len('.tar')]
        src = Path(f['source'][:-len('.tar')])
        if not (src / 'meta').is_dir() and not any(src.glob('views/*/meta')):
            raise SystemExit('no unpacked copy of %s next to it on NAS' % f['source'])
        (local / 'data' / name).symlink_to(src)
        links['data/' + name] = str(src)
    (att / 'resume.json').write_text(json.dumps({'step': 0}) + '\n')
    return run, links


def drive(a):
    run_dir = a.run_dir.resolve()
    work = a.work.resolve()
    run, links = prepare_work(run_dir, work)
    env = dict(os.environ, CHECK_WORK=str(work), CHECK_GROOT_PY=str(GROOT_RT / 'venv/bin/python'),
               CHECK_HOOK=str(Path(__file__).resolve()), CHECK_REPORT=str(work / 'hook-report.json'),
               CHECK_FORWARD='1' if a.forward else '0', CHECK_THREADS=str(a.threads), PYTHONDONTWRITEBYTECODE='1')
    env.pop('CHECK_HOOK_MODE', None)
    cmd = ['python3', str(run_dir / 'code/groot_train.py'), '--run-dir', str(work / 'run'), '--local-root',
           str(work / 'local'), '--attempt-dir', str(work / 'attempt'), '--mode', 'fresh']
    t = time.time()
    with open(work / 'train.log', 'wb') as log:
        code = subprocess.call(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(work))
    hook = json.loads((work / 'hook-report.json').read_text()) if (work / 'hook-report.json').is_file() else {'ok': False}
    argv = (work / 'torchrun-argv.txt').read_text().splitlines() if (work / 'torchrun-argv.txt').is_file() else []
    train_cmd = json.loads((work / 'attempt/train-command.json').read_text())
    cfg_yaml = Path(hook['config_yaml']) if hook.get('config_yaml') else None
    report = {'run_id': run['run_id'], 'run_dir': str(run_dir), 'wave': run['wave'], 'condition': run['condition'],
              'seed': run['seed'], 'recipe': run['recipe'], 'run_json_cli_tail': run['groot']['cli'][-6:],
              'groot_train_exit': code, 'seconds': round(time.time() - t, 1), 'links': links,
              'train_command': train_cmd['cmd'], 'torchrun_argv': argv,
              'config_yaml_text': cfg_yaml.read_text() if cfg_yaml and cfg_yaml.is_file() else None,
              # conf.yaml = OmegaConf of the whole config (every field resolved); config.yaml omits class defaults
              'conf_yaml_text': (cfg_yaml.parent / 'conf.yaml').read_text()
              if cfg_yaml and (cfg_yaml.parent / 'conf.yaml').is_file() else None, 'hook': hook}
    a.report.write_text(json.dumps(report, indent=1, default=str) + '\n')
    m = hook.get('model') or {}
    print(json.dumps({'run': run['run_id'], 'exit': code, 'ok': hook.get('ok'), 'trainable': m.get('params_trainable'),
                      'total': m.get('params_total'), 'llm_layers': m.get('trainable_llm_layer_indices'),
                      'llm_trainable': m.get('llm_params_trainable'), 'schedule': (hook.get('data') or {}).get('schedule_sha256'),
                      'fb': (hook.get('forward_backward') or {}).get('llm_layers_with_grad')}, default=str), flush=True)
    return 0 if code == 0 and hook.get('ok') else 1


def compare(a):
    """Base (g16) vs variant (g16f) reports: what differs and what must not."""
    import re
    base, var = (json.loads(Path(p).read_text()) for p in a.compare)
    checks = []

    def check(name, ok, detail=None):
        checks.append({'check': name, 'ok': bool(ok), 'detail': detail})
        print('%s %s %s' % ('PASS' if ok else 'FAIL', name, json.dumps(detail, default=str)[:500] if detail else ''), flush=True)

    bh, vh = base['hook'], var['hook']
    check('both chains reached the pipeline (groot_train exit 0, hook ok)',
          base['groot_train_exit'] == 0 and var['groot_train_exit'] == 0 and bh.get('ok') and vh.get('ok'))
    # launcher argv: the variant = the base + --tune-top-llm-layers 0 (paths aside)
    def norm(xs):  # the two checks ran in different work dirs: compare the paths relative to them
        return [re.sub(r'/tmp/\S*?/(local|run)/', '<\\1>/', x) for x in xs]

    ba, va = norm(bh['launcher_args']), norm(vh['launcher_args'])
    # groot_train.py appends --output-dir <local>/output after run.json groot.cli
    check('launcher argv: variant = base with --tune-top-llm-layers 0 after run.json cli (before --output-dir)',
          ba[-2] == '--output-dir' and va == ba[:-2] + ['--tune-top-llm-layers', '0'] + ba[-2:],
          {'base_tail': ba[-6:], 'variant_tail': va[-8:]})
    eb, ev = (bh.get('context_vla_launch') or {}).get('effective', {}), (vh.get('context_vla_launch') or {}).get('effective', {})
    check('context_vla_launch.json effective tune_top_llm_layers: base "checkpoint" (4), variant 0',
          eb.get('tune_top_llm_layers') == 'checkpoint' and ev.get('tune_top_llm_layers') == 0,
          {'base': eb.get('tune_top_llm_layers'), 'variant': ev.get('tune_top_llm_layers')})
    same_eff = {k: eb.get(k) == ev.get(k) for k in ('formalize_language', 'language_key', 'seed', 'video_backend', 'use_ddp')}
    check('launch record otherwise equal (formalize, language key, seed, video backend, DDP flag)', all(same_eff.values()),
          same_eff)
    import difflib

    def yaml_diff(key):
        texts = []
        for rep in (base, var):
            text = rep.get(key)
            if text is None and key == 'conf_yaml_text' and rep['hook'].get('config_yaml'):  # reports written before
                p = Path(rep['hook']['config_yaml']).parent / 'conf.yaml'                  # conf.yaml was embedded
                text = p.read_text() if p.is_file() else None
            texts.append([re.sub(r'/tmp/\S*?/(local|run)/', '<\\1>/', l) for l in (text or '').splitlines()])
        return bool(texts[0]), [(l[0], l[1:].strip()) for l in difflib.unified_diff(texts[0], texts[1], lineterm='', n=0)
                                if l[:1] in '+-' and l[:3] not in ('+++', '---')]

    # conf.yaml (OmegaConf of the full config, every field resolved): only tune_top_llm_layers 4 -> 0 differs;
    # config.yaml (python-object dump) omits class defaults, so there the variant only adds the explicit 0
    have, diff = yaml_diff('conf_yaml_text')
    check('experiment_cfg/conf.yaml (full resolved config): only model tune_top_llm_layers 4 -> 0 differs',
          have and sorted(diff) == [('+', 'tune_top_llm_layers: 0'), ('-', 'tune_top_llm_layers: 4')], diff[:10])
    have, diff = yaml_diff('config_yaml_text')
    check('experiment_cfg/config.yaml: the variant only adds the explicit tune_top_llm_layers: 0',
          have and diff == [('+', 'tune_top_llm_layers: 0')], diff[:10])
    bm, vm = bh['model'], vh['model']
    check('base: LLM layers 12-15 train (tune_top_llm_layers 4), vision frozen',
          bm['trainable_llm_layer_indices'] == [12, 13, 14, 15] and bm['vision_params_trainable'] == 0
          and bm['model_config']['tune_top_llm_layers'] == 4, {k: bm[k] for k in ('trainable_llm_layer_indices',
                                                                                  'llm_params_trainable', 'llm_layers_kept')})
    check('variant: no LLM parameter trains, vision frozen, whole backbone frozen',
          vm['trainable_llm_layer_indices'] == [] and vm['llm_params_trainable'] == 0 and vm['vision_params_trainable'] == 0
          and vm['backbone_params_trainable'] == 0 and vm['model_config']['tune_top_llm_layers'] == 0,
          {k: vm[k] for k in ('trainable_llm_layer_indices', 'llm_params_trainable', 'backbone_params_trainable')})
    ah = {g: (v['params'], v['trainable']) for g, v in bm['groups'].items() if g.startswith('action_head')}
    av = {g: (v['params'], v['trainable']) for g, v in vm['groups'].items() if g.startswith('action_head')}
    check('action head identical: same modules, sizes and trainable counts', ah == av, av)
    check('trainable difference = exactly the 4 top LLM layers',
          bm['params_trainable'] - vm['params_trainable'] == bm['llm_params_trainable']
          and bm['backbone_params_trainable'] == bm['llm_params_trainable'],
          {'base': bm['params_trainable'], 'variant': vm['params_trainable'], 'llm_top4': bm['llm_params_trainable']})
    check('same total parameter count and architecture', bm['params_total'] == vm['params_total']
          and bm['llm_layers_kept'] == vm['llm_layers_kept'] == 16, (bm['params_total'], bm['llm_layers_kept']))
    bd, vd = bh['data'], vh['data']
    check('data: identical shard schedule and shard contents (seeded by --seed only)',
          bd['schedule_sha256'] == vd['schedule_sha256'] and [d['shard_contents_sha256'] for d in bd['datasets']]
          == [d['shard_contents_sha256'] for d in vd['datasets']] and bd['mixture_seed'] == vd['mixture_seed'],
          {'schedule': vd['schedule_sha256'][:16], 'shards': [d['shards'] for d in vd['datasets']]})
    check('same language key and verbatim text setting', bh['language_keys'] == vh['language_keys']
          and bh['processor_formalize_language'] is False and vh['processor_formalize_language'] is False,
          vh['language_keys'])
    if 'forward_backward' in bh and 'forward_backward' in vh:
        bf, vf = bh['forward_backward'], vh['forward_backward']
        check('backward: base gradients reach LLM layers 12-15 only; variant: no backbone gradient',
              bf['llm_layers_with_grad'] == [12, 13, 14, 15] and vf['llm_layers_with_grad'] == []
              and not vf['backbone_tensors_with_grad'] and bf['grads_only_on_trainable'] and vf['grads_only_on_trainable'],
              {'base': bf['llm_layers_with_grad'], 'variant_backbone': vf['backbone_tensors_with_grad'][:3]})
    out = {'base': base['run_id'], 'variant': var['run_id'], 'checks': checks, 'ok': all(c['ok'] for c in checks),
           'table': {'base': {g: v for g, v in bm['groups'].items()}, 'variant': {g: v for g, v in vm['groups'].items()},
                     'base_trainable': bm['params_trainable'], 'variant_trainable': vm['params_trainable'],
                     'total': bm['params_total']}}
    a.report.write_text(json.dumps(out, indent=1, default=str) + '\n')
    print('G16F_TRAINABLE_COMPARE %s %d/%d' % ('PASS' if out['ok'] else 'FAIL', sum(c['ok'] for c in checks), len(checks)))
    return 0 if out['ok'] else 1


def main():
    if os.environ.get('CHECK_HOOK_MODE') == '1':
        return hook_main()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run-dir', type=Path)
    ap.add_argument('--work', type=Path)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--forward', action='store_true', help='also one forward+backward pass on a real training sample')
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--compare', nargs=2, type=Path, metavar=('BASE_REPORT', 'VARIANT_REPORT'))
    a = ap.parse_args()
    if a.compare:
        return compare(a)
    if not (a.run_dir and a.work):
        raise SystemExit('--run-dir and --work are required')
    return drive(a)


if __name__ == '__main__':
    sys.exit(main())
