#!/usr/bin/env python3
"""Project data adapter into unmodified OpenPI native JAX train.main.

Optimizer, forward/backward, sharding, updates, EMA and checkpointing are native.
The adapter supplies the controlled stream and local metrics for W&B export.
"""
import argparse
import dataclasses
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time


def wrap_metrics_initializer(native, wandb, record_metrics):
    """Attach the mirror after wandb.init has rebound its public log method."""
    native_init_wandb = native.init_wandb
    def init_wandb_and_metrics(*args, **kwargs):
        result = native_init_wandb(*args, **kwargs)
        original_log = wandb.log
        def log_metrics(values, *log_args, **log_kwargs):
            record_metrics(values, *log_args, **log_kwargs)
            return original_log(values, *log_args, **log_kwargs)
        wandb.log = log_metrics
        return result
    native.init_wandb = init_wandb_and_metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--checkpoint-root',type=Path)
    p.add_argument('--condition',choices=['S0','S1','S2','S3','R'],default='S3')
    p.add_argument('--probability',type=float,default=1.0)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--fsdp-devices',type=int,default=4)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--cpu-audit',action='store_true')
    a=p.parse_args()
    sys.path.insert(0,str(a.project_root/'third_party/openpi/src'))
    sys.path.insert(0,str(a.project_root/'third_party/openpi/packages/openpi-client/src'))
    import numpy as np
    import jax
    import wandb
    import openpi.training.config as config
    import openpi.training.data_loader as loader
    import openpi.training.weight_loaders as weights
    from posttrain_dataset import ContextDataset
    from openpi.shared import normalize
    base=config.get_config('pi05_libero')
    data=dataclasses.replace(base.data,repo_id='context-vla/preflight',
        assets=config.AssetsConfig(assets_dir=str(a.data),asset_id='normalization'))
    cfg=dataclasses.replace(base,name='pi05_context',exp_name=a.run_dir.name,project_name='vla',data=data,
        model=dataclasses.replace(base.model,max_token_len=200),
        weight_loader=weights.CheckpointWeightLoader(str(a.weights/'params')),
        checkpoint_base_dir=str(a.checkpoint_root or a.run_dir/'checkpoints'),batch_size=a.batch_size,
        fsdp_devices=a.fsdp_devices,num_workers=a.workers,num_train_steps=a.steps,seed=a.seed,
        save_interval=1000,keep_period=1000,log_interval=10,resume=a.resume)
    start_step=0
    if a.resume:
        import orbax.checkpoint as ocp
        manager=ocp.CheckpointManager(str(cfg.checkpoint_dir))
        latest=manager.latest_step()
        manager.close()
        if latest is None:
            raise ValueError('Cannot resume without a committed checkpoint')
        start_step=int(latest)+1
    probability=0.0 if a.condition=='S0' else a.probability
    def dataset():
        return ContextDataset(a.data,a.condition,a.seed,probability,
            (a.steps-start_step+1)*a.batch_size,start_sample=start_step*a.batch_size)
    def create_data_loader(native_config,*,sharding=None,shuffle=False,**kwargs):
        dc=native_config.data.create(native_config.assets_dirs,native_config.model)
        ds=loader.transform_dataset(dataset(),dc)
        stream=loader.TorchDataLoader(ds,local_batch_size=native_config.batch_size,sharding=sharding,
            shuffle=False,num_workers=native_config.num_workers,seed=native_config.seed)
        return loader.DataLoaderImpl(dc,stream)
    a.run_dir.mkdir(parents=True,exist_ok=True)
    if a.cpu_audit:
        dc=data.create(cfg.assets_dirs,cfg.model)
        ds=dataset()
        transformed=loader.transform_dataset(ds,dc)
        for i in [0,1,255,len(ds)-1]:
            ex=transformed[i]
            assert ex['actions'].shape==(10,32)
            assert ex['tokenized_prompt'].shape==(200,)
            assert all(np.isfinite(ex[k]).all() for k in ('state','actions'))
        # Exercise the real spawn/collation path; per-item transforms alone do
        # not cover native-library imports or serialization in loader workers.
        audit_cfg=dataclasses.replace(cfg,batch_size=32,num_workers=2)
        stream=create_data_loader(audit_cfg)
        iterator=iter(stream)
        observation,targets=next(iterator)
        assert targets.shape==(32,10,32)
        assert observation.tokenized_prompt.shape==(32,200)
        assert np.isfinite(np.asarray(targets)).all()
        del iterator,stream
        record={'status':'passed','frames':ds.meta['frames'],'condition':a.condition,
                'normalization_dimensions':{k:len(v.mean) for k,v in normalize.load(a.data/'normalization').items()},
                'batch_size':a.batch_size,'spawn_workers_tested':2,'collated_batch_tested':32,
                'initial_sample_rows':[ds.identity(i)[0] for i in range(16)]}
        (a.run_dir/'cpu-loader-audit.json').write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(record),flush=True)
        return
    if len(jax.devices())!=a.fsdp_devices or any(d.platform!='gpu' for d in jax.devices()):
        raise RuntimeError('Requested GPU mesh is not present')
    loader.create_data_loader=create_data_loader
    spec=importlib.util.spec_from_file_location('openpi_native_train',a.project_root/'third_party/openpi/scripts/train.py')
    native=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    started=time.monotonic()
    def record_metrics(values,*args,**kwargs):
        record={k:float(v) for k,v in values.items() if k in ('loss','grad_norm','param_norm')}
        if record:
            if not all(math.isfinite(v) for v in record.values()):
                raise FloatingPointError('Non-finite training metric')
            record.update(step=kwargs.get('step'),elapsed_s=time.monotonic()-started,at_unix=time.time())
            with (a.run_dir/'metrics.jsonl').open('a') as f:
                f.write(json.dumps(record)+'\n');f.flush()
    # wandb.init replaces the module-level log binding. Install only after the
    # native initializer returns, otherwise the first init silently erases us.
    wrap_metrics_initializer(native,wandb,record_metrics)
    (a.run_dir/'training-config.json').write_text(json.dumps({'condition':a.condition,'seed':a.seed,
        'context_probability':probability,'steps':a.steps,'batch_size':a.batch_size,'fsdp_devices':a.fsdp_devices,
        'start_step':start_step,'data':str(a.data),'checkpoint_initialization':str(a.weights),
        'purpose':'technical_preflight_only','native_entrypoint':'openpi/scripts/train.py:main'},indent=2)+'\n')
    try:
        native.main(cfg)
        (a.run_dir/('resume-complete.json' if a.resume else 'train-complete.json')).write_text(json.dumps({
            'status':'complete','steps':a.steps,'start_step':start_step,'elapsed_s':time.monotonic()-started})+'\n')
    finally:
        wandb.finish()


if __name__=='__main__':
    main()
