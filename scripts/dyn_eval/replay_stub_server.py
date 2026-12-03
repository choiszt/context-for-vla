#!/usr/bin/env python3
"""CPU stand-in policy for the dyn1 runner tests (Context-for-VLA, 2026-10-26): serve_condition_policy.py's protocol and
attestations (as scripts/dummy_condition_server.py), but the actions replay a training demonstration, so that rollouts
grasp, open, push and sometimes finish -- the annotations, probes and GSWAP scoring see real interactions. Never used
for results; loads no model.

The demonstration is chosen from the PROMPT: the task whose instruction starts it (longest match; a GSWAP prompt is the
swapped-in instruction, so the stub tries to do the new task) or, for a prompt without one (L0), the episode's own task
(control task_id). Chunk c returns demo actions [5c, 5c + 10) of the task's first training demonstration in the release
(datasets/ladder-20260926-v5 actions.npy, the corpus actions), padded with the idle action [0]*6 + [-1].
Policy runtime python (numpy, openpi):
  policy/bin/python scripts/dyn_eval/replay_stub_server.py --openpi-root third_party/openpi --port-file F --instance-id I
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
import logging
import pathlib
import sys

ROOT = pathlib.Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from libero_conditions import PROTOCOL_VERSION, stable_seed  # noqa: E402

CONTROL_KEY = '_context_vla'
SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')


class ReplayPolicy:
    def __init__(self, release, tasks):
        import numpy as np
        self.np = np
        episodes = sorted(json.loads((release / 'episodes.json').read_text()), key=lambda e: e['episode_index'])
        actions = np.load(release / 'actions.npy', mmap_mode='r')
        self.demo = {}
        for e in episodes:
            if e['role'] == 'train' and e['instruction'] not in self.demo:
                self.demo[e['instruction']] = (e['episode_index'], np.asarray(actions[e['start']:e['end']], np.float32))
        self.tasks = tasks  # global task id -> instruction
        self.episodes = set()
        self.served = []

    def reset(self):
        pass

    def infer(self, incoming):
        np = self.np
        obs = dict(incoming)
        control = obs.pop(CONTROL_KEY)
        if control.get('protocol') != PROTOCOL_VERSION:
            raise ValueError('protocol')
        episode = str(control['episode_key'])
        if control['command'] == 'reset':
            self.episodes.add(episode)
            return {'context_audit': {'reset': True, 'episode_key': episode, 'protocol': PROTOCOL_VERSION}}
        if episode not in self.episodes:
            raise ValueError('reset required')
        prompt = obs['prompt']
        ins = max((i for i in self.demo if prompt == i or prompt.startswith(i + '.')), key=len, default=None)
        ins = ins or self.tasks[int(control['task_id'])]
        _, demo = self.demo[ins]
        chunk = int(control['chunk_index'])
        actions = np.zeros((10, 7), dtype=np.float32)
        actions[:, 6] = -1.0
        part = demo[5 * chunk:5 * chunk + 10]
        actions[:len(part)] = part
        seed = stable_seed(int(control['experiment_seed']), int(control['task_id']), int(control['init_id']), chunk)
        return {'actions': actions, 'context_audit': {
            'prompt': prompt, 'episode_key': episode, 'chunk_index': chunk, 'protocol': PROTOCOL_VERSION,
            'tokens_before_truncation': len(prompt.split()) + 2, 'truncated': False, 'noise_seed': seed,
            'noise_sha256': 'replay-stub:%s' % ins[:40]}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--openpi-root', type=pathlib.Path, required=True)
    p.add_argument('--port-file', type=pathlib.Path, required=True)
    p.add_argument('--instance-id', default='')
    p.add_argument('--release', type=pathlib.Path, default=ROOT / 'datasets/ladder-20260926-v5')
    p.add_argument('--tasks-json', type=pathlib.Path, required=True, help='[instruction per global task id 0-39]')
    a = p.parse_args()
    sys.path.insert(0, str(a.openpi_root.resolve() / 'src'))
    import subprocess
    revision = subprocess.check_output(['git', '-C', str(a.openpi_root), 'rev-parse', 'HEAD'], text=True).strip()
    metadata = {'context_vla': {'protocol': PROTOCOL_VERSION, 'config': 'pi05_libero', 'weights_frozen': True,
                                'discrete_state_input': False, 'action_horizon': 10, 'max_token_len': 200,
                                'openpi_commit': revision, 'dummy_server_not_for_results': True,
                                'instance_id': a.instance_id, 'run_id': '', 'step': -1}}
    from policy_serving import serve
    serve(ReplayPolicy(a.release, json.loads(a.tasks_json.read_text())), metadata, a.port_file)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
