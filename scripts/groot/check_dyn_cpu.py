#!/usr/bin/env python3
"""CPU check of a prepared GR00T +dyn run on the real model (Context-for-VLA, 2026-10-26; the experiment record).

Runs the real training entry chain of the run without GPUs and without training, with the drivers of
scripts/groot/check_g16f_trainable.py (imported, unchanged): run.json -> <run>/code/groot_train.py -> torchrun stand-in ->
<run>/code/launch_finetune_dyn.py (tyro CLI, launch_finetune_ctx.build_config, the +dyn checks, the trainer swap,
context_vla_dyn.json) -> gr00t.experiment.experiment.run(config) -> Gr00tN1d6Pipeline.setup(), where this check takes
over: the real _create_model() (GR00T-N1.6-3B, ~15 GB RSS) and _create_dataset() of the run's view, then the trainer
class experiment.run would instantiate (groot_dyn.Gr00tTrainerDyn over Gr00tTrainer) is built on CPU with the
TrainingArguments experiment.run passes (minus DeepSpeed / tf32 / bf16, which do not change the optimizer or the
schedule) and its own create_optimizer_and_scheduler(). Reported: trainable parameters per module and LLM layer, the
optimizer parameter groups (tensors, parameters, weight decay), the callbacks, and the learning rate of every parameter
group after s scheduler steps for s in TABLE_STEPS at 12k / 18k / 36k steps (each with warmup ratio 1000 / steps).
Usage (dev host, GR00T runtime at /tmp/context-vla-groot-n16-20261003; take the heavy lock):
  flock /tmp/context-vla-heavy.lock python3 scripts/groot/check_dyn_cpu.py --run-dir runs/<run> --work DIR --report FILE
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_g16f_trainable as g16f  # noqa: E402  (drivers reused as a library)

TABLE_STEPS = (0, 500, 999, 1000, 1001, 12000, 18000, 36000)
LENGTHS = (12000, 18000, 36000)


def hook_main():
    """Inside the GR00T runtime (started by the torchrun stand-in): sys.argv = [hook, launch_script, *launcher args]."""
    import runpy
    import warnings
    launch_script, args = sys.argv[1], sys.argv[2:]
    report_path = Path(os.environ['CHECK_REPORT'])
    report = {'launcher': launch_script, 'launcher_args': args, 'hook_started_unix': time.time()}
    g16f.cpu_construction_shim()
    import torch
    torch.set_num_threads(int(os.environ.get('CHECK_THREADS', '16')))
    from gr00t.model.gr00t_n1d6.setup import Gr00tN1d6Pipeline

    def setup(self):
        import resource
        sys.path.insert(0, str(Path(launch_script).parent))
        import groot_dyn
        import gr00t.experiment.experiment as experiment
        from transformers import TrainingArguments
        t = time.time()
        model = self._create_model()
        report['model_seconds'] = round(time.time() - t, 1)
        report['model'] = g16f.param_report(model, self.config)
        t = time.time()
        train_ds, _ = self._create_dataset(self.save_cfg_dir)
        report['dataset_seconds'] = round(time.time() - t, 1)
        report['data'] = g16f.data_report(train_ds)
        cfg = self.config
        out = Path(cfg.training.output_dir)
        for name in ('context_vla_launch.json', 'context_vla_dyn.json'):
            report[name] = json.loads((out / name).read_text()) if (out / name).is_file() else None
        cfg_yaml = self.save_cfg_dir / 'config.yaml'
        report['config_yaml_has'] = {k: (k in cfg_yaml.read_text()) if cfg_yaml.is_file() else None for k in
                                     ('lr_scheduler_type: constant_with_warmup', 'save_steps: %d' % cfg.training.save_steps)}
        cls = experiment.Gr00tTrainer
        report['trainer_class_mro'] = [c.__module__ + '.' + c.__name__ for c in cls.__mro__[:3]]

        def targs(max_steps, ratio):  # experiment.run's TrainingArguments, on one CPU process
            return TrainingArguments(
                output_dir=str(out), max_steps=max_steps,
                per_device_train_batch_size=cfg.training.global_batch_size // cfg.training.num_gpus,
                per_device_eval_batch_size=cfg.training.eval_batch_size,
                gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
                learning_rate=cfg.training.learning_rate, lr_scheduler_type=cfg.training.lr_scheduler_type,
                weight_decay=cfg.training.weight_decay, warmup_ratio=ratio, max_grad_norm=cfg.training.max_grad_norm,
                logging_steps=cfg.training.logging_steps, save_steps=cfg.training.save_steps,
                save_total_limit=cfg.training.save_total_limit, fp16=False, bf16=False, tf32=False,
                gradient_checkpointing=cfg.training.gradient_checkpointing, optim=cfg.training.optim,
                dataloader_num_workers=0, report_to='none', seed=cfg.data.seed, deepspeed=None,
                ddp_find_unused_parameters=False, eval_strategy=cfg.training.eval_strategy, batch_eval_metrics=True,
                remove_unused_columns=cfg.training.remove_unused_columns, ignore_data_skip=True, use_cpu=True)

        trainer = cls(model=model, args=targs(cfg.training.max_steps, cfg.training.warmup_ratio), train_dataset=train_ds,
                      eval_dataset=None, data_collator=None, multiprocessing_context=cfg.data.multiprocessing_context)
        report['callbacks'] = [type(c).__name__ for c in trainer.callback_handler.callbacks]
        save_cb = [c for c in trainer.callback_handler.callbacks if type(c).__name__ == 'SaveAtSteps']
        report['save_at_steps'] = sorted(save_cb[0].at) if save_cb else None
        report['run_config'] = {'max_steps': cfg.training.max_steps, 'warmup_ratio': repr(cfg.training.warmup_ratio),
                                'hf_warmup': trainer.args.get_warmup_steps(cfg.training.max_steps),
                                'lr_scheduler_type': str(trainer.args.lr_scheduler_type),
                                'save_steps': cfg.training.save_steps, 'learning_rate': cfg.training.learning_rate,
                                'weight_decay': cfg.training.weight_decay, 'optim': cfg.training.optim,
                                'global_batch_size': cfg.training.global_batch_size}
        decay = set(trainer.get_decay_parameter_names(model))
        report['trainable'] = groot_dyn.trainable_summary(model, decay)
        table = {}
        warnings.filterwarnings('ignore', message='Detected call of `lr_scheduler.step\\(\\)`')
        for length in LENGTHS:
            trainer.args = targs(length, float(str(1000 / length)))
            trainer.optimizer, trainer.lr_scheduler = None, None
            trainer.create_optimizer_and_scheduler(num_training_steps=length)
            opt, sched = trainer.optimizer, trainer.lr_scheduler
            groups = [{'group': i, 'weight_decay': g['weight_decay'], 'tensors': len(g['params']),
                       'params': int(sum(p.numel() for p in g['params']))} for i, g in enumerate(opt.param_groups)]
            rows, s = {}, 0
            for target in [x for x in TABLE_STEPS if x <= length]:
                while s < target:
                    sched.step()
                    s += 1
                rows[target] = {'lr_held_for_next_update': [g['lr'] for g in opt.param_groups],
                                'scheduler_last_epoch': sched.last_epoch,
                                'lr_of_update_s': [b * f(s - 1) for b, f in zip(sched.base_lrs, sched.lr_lambdas)]
                                if s >= 1 else None}
            table[length] = {'hf_warmup': trainer.args.get_warmup_steps(length), 'scheduler': type(sched).__name__,
                             'groups': groups, 'rows': rows}
        report['lr_table'] = table
        report['ok'] = True
        report['peak_rss_gib'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)
        report_path.write_text(json.dumps(report, indent=1, default=str) + '\n')
        print('CHECK_DYN_CPU_HOOK_DONE', report_path, flush=True)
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


def drive(a):
    run_dir, work = a.run_dir.resolve(), a.work.resolve()
    run, links = g16f.prepare_work(run_dir, work)
    env = dict(os.environ, CHECK_WORK=str(work), CHECK_GROOT_PY=str(g16f.GROOT_RT / 'venv/bin/python'),
               CHECK_HOOK=str(Path(__file__).resolve()), CHECK_REPORT=str(work / 'hook-report.json'),
               CHECK_THREADS=str(a.threads), PYTHONDONTWRITEBYTECODE='1', CHECK_DYN_HOOK='1')
    cmd = ['python3', str(run_dir / 'code/groot_train.py'), '--run-dir', str(work / 'run'), '--local-root',
           str(work / 'local'), '--attempt-dir', str(work / 'attempt'), '--mode', 'fresh']
    t = time.time()
    with open(work / 'train.log', 'wb') as log:
        code = subprocess.call(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(work))
    hook = json.loads((work / 'hook-report.json').read_text()) if (work / 'hook-report.json').is_file() else {'ok': False}
    report = {'run_id': run['run_id'], 'run_dir': str(run_dir), 'groot_train_exit': code,
              'seconds': round(time.time() - t, 1), 'links': links, 'hook': hook}
    a.report.write_text(json.dumps(report, indent=1, default=str) + '\n')
    m = hook.get('model') or {}
    print(json.dumps({'run': run['run_id'], 'exit': code, 'ok': hook.get('ok'), 'trainable': m.get('params_trainable'),
                      'llm_layers': m.get('trainable_llm_layer_indices'), 'callbacks': hook.get('callbacks'),
                      'run_config': hook.get('run_config')}, default=str), flush=True)
    return 0 if code == 0 and hook.get('ok') else 1


def main():
    if os.environ.get('CHECK_DYN_HOOK') == '1' and len(sys.argv) > 1 and sys.argv[1].endswith('.py'):
        hook_main()
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run-dir', type=Path, required=True)
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--threads', type=int, default=16)
    sys.exit(drive(ap.parse_args()))


if __name__ == '__main__':
    main()
