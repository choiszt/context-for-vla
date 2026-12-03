#!/usr/bin/env python3
"""Serve one published ladder checkpoint through the audited condition adapter.

Evaluation only: parameters are frozen. The model is the pi05_libero architecture
with the checkpoint's own training-subset normalization (assets/norm-<subset>).
Prompt tokenization audit, truncation refusal and task/init/chunk-paired noise
are those of serve_condition_policy.ConditionPolicy, so every checkpoint sees
identical noise for the same (task, init, chunk).
"""
import argparse
import dataclasses
import hashlib
import json
import logging
import os
import pathlib
import subprocess
import sys

from libero_conditions import PROTOCOL_VERSION
from policy_serving import serve
from serve_condition_policy import ConditionPolicy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--openpi-root', type=pathlib.Path, required=True)
    p.add_argument('--checkpoint', type=pathlib.Path, required=True)
    p.add_argument('--subset', choices=['d100', 'd050', 'd025', 'd010'], required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--step', type=int, required=True)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port-file', type=pathlib.Path, required=True)
    p.add_argument('--instance-id', required=True)
    a = p.parse_args()
    root = a.openpi_root.resolve()
    sys.path.insert(0, str(root / 'src'))
    from openpi.training import config
    from openpi.policies import policy_config
    from openpi.models.tokenizer import PaligemmaTokenizer
    norm = a.checkpoint / 'assets' / ('norm-' + a.subset) / 'norm_stats.json'
    if not norm.is_file() or not (a.checkpoint / 'params').is_dir():
        raise FileNotFoundError('Published checkpoint lacks params or %s' % norm)
    base = config.get_config('pi05_libero')
    data = dataclasses.replace(base.data, repo_id='context-vla/ladder',
                               assets=config.AssetsConfig(assets_dir=str(a.checkpoint / 'assets'), asset_id='norm-' + a.subset))
    # Default (every ladder checkpoint): pi05_libero serving, no state in the prompt. LADDER_DISCRETE_STATE_INPUT=1
    # serves pi05_base in its pretraining format (openpi's pi05 default): the normalized state discretized into the prompt.
    discrete = os.environ.get('LADDER_DISCRETE_STATE_INPUT') == '1'
    cfg = dataclasses.replace(base, name='pi05_ladder', data=data,
                              model=dataclasses.replace(base.model, max_token_len=200, discrete_state_input=discrete))
    policy = policy_config.create_trained_policy(cfg, a.checkpoint)
    adapter = ConditionPolicy(policy, cfg.model, PaligemmaTokenizer(cfg.model.max_token_len), allow_discrete_state=discrete)
    revision = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    metadata = dict(policy.metadata)
    metadata['context_vla'] = {
        'protocol': PROTOCOL_VERSION, 'config': 'pi05_ladder', 'checkpoint': str(a.checkpoint), 'run_id': a.run_id,
        'step': a.step, 'subset': a.subset, 'openpi_commit': revision, 'weights_frozen': True,
        'action_horizon': cfg.model.action_horizon, 'action_dim': cfg.model.action_dim,
        'max_token_len': cfg.model.max_token_len, 'discrete_state_input': cfg.model.discrete_state_input,
        'norm_stats_sha256': hashlib.sha256(norm.read_bytes()).hexdigest(),
        'pairing': 'numpy.PCG64 float32 noise from SHA256(seed, task, init, chunk); condition and checkpoint excluded',
        'adapter_sha256': hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
        'instance_id': a.instance_id}
    logging.info('Ladder checkpoint server metadata: %s', json.dumps(metadata['context_vla'], sort_keys=True))
    serve(adapter, metadata, a.port_file, host=a.host)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
