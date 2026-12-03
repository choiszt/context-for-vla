#!/usr/bin/env python3
"""CPU stub policy server for plumbing smokes of the LIBERO-Plus / PRO serving split ONLY (Context-for-VLA, 2026-11-13).
Loads no model; never use for results (metadata says stub_model true / dummy_server_not_for_results).

Speaks what the runners check: the context_vla identity (protocol, config pi05_ladder or groot_n16_ladder + model_family
groot-n1.6, weights_frozen, no discrete state, action_horizon 10, max_token_len 200, instance id, run id and step), the
reset acknowledgement, and per chunk an attestation of the received prompt, episode key, chunk index and the noise seed
stable_seed(experiment_seed, task_id, init_id, chunk_index) -- the pairing rule of the real servers. Actions: a (10, 7)
draw from that seed, scaled small (arm deltas 0.3, gripper +-1), so episodes move and the observed memory sees changes.
One port per model (as the batched server); discovery as the batched server (--discovery FILE) or as hosted forwarders
(--discovery-dir DIR: <key>.json each, own instance id). Heartbeat every 30 s; exits when <plan>/ALL_DONE or --stop-file
appears, or after --minutes. Logs every prompt it attests to --prompt-log (JSON lines) for the prompt checks.
Python >= 3.10 with numpy, websockets, msgpack (the policy runtime); openpi's WebsocketPolicyServer.
  stub_pp_server.py --code-root CODE --family pi05 --model m0=lad1026-dyn-L5-d100-s0@89999 ... --discovery PLAN/discovery.json
"""
import argparse
import datetime
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path


def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp-%d' % os.getpid())
    tmp.write_text(json.dumps(data, indent=1) + '\n')
    os.replace(tmp, path)


def free_port(host):
    fam = socket.AF_INET6 if ':' in host else socket.AF_INET
    s = socket.socket(fam, socket.SOCK_STREAM)
    s.bind((host, 0))
    port = s.getsockname()[1]
    s.close()
    return port


class StubPolicy:
    def __init__(self, key, run_id, step, log, lock, replay=None):
        self.key, self.run_id, self.step = key, run_id, step
        self.log, self.lock = log, lock
        self.requests = 0
        self.replay = replay or {}      # pairing_key -> [recorded action chunk (10 x 7), ...] (prompt checks)
        self.model_id = '%s-k%d' % (run_id, step)

    def reset(self):
        pass

    def infer(self, incoming):
        import numpy as np
        from libero_conditions import PROTOCOL_VERSION, stable_seed
        obs = dict(incoming)
        control = obs.pop('_context_vla')
        if control.get('protocol') != PROTOCOL_VERSION:
            raise ValueError('protocol')
        key = str(control['episode_key'])
        if control['command'] == 'reset':
            return {'context_audit': {'reset': True, 'episode_key': key, 'protocol': PROTOCOL_VERSION}}
        seed = stable_seed(int(control['experiment_seed']), int(control['task_id']), int(control['init_id']),
                           int(control['chunk_index']))
        rng = np.random.default_rng(seed)
        actions = np.clip(rng.standard_normal((10, 7)).astype(np.float32) * 0.3, -1, 1)
        actions[:, 6] = np.where(rng.standard_normal(10) > 0, 1.0, -1.0)
        replayed = None
        if self.replay:
            pk = key[:-(len(self.model_id) + 1)] if key.endswith('-' + self.model_id) else key
            chunks = self.replay.get(pk) or []
            chunk = int(control['chunk_index'])
            if chunk < len(chunks):
                actions = np.asarray(chunks[chunk], dtype=np.float32)
                replayed = True
            else:
                actions = np.zeros((10, 7), dtype=np.float32)
                actions[:, 6] = -1.0
                replayed = False
        prompt = obs['prompt'] if isinstance(obs['prompt'], str) else str(np.asarray(obs['prompt']).item())
        for k, shape in (('observation/image', (224, 224, 3)), ('observation/wrist_image', (224, 224, 3))):
            if tuple(np.asarray(obs[k]).shape) != shape:
                raise ValueError('%s shape %s' % (k, np.asarray(obs[k]).shape))
        self.requests += 1
        if self.log is not None:
            with self.lock:
                self.log.write(json.dumps({'model': self.key, 'run_id': self.run_id, 'episode_key': key,
                                           'chunk_index': int(control['chunk_index']), 'prompt': prompt,
                                           'replayed': replayed}) + '\n')
                self.log.flush()
        return {'actions': actions, 'context_audit': {
            'prompt': prompt, 'episode_key': key, 'chunk_index': int(control['chunk_index']), 'protocol': PROTOCOL_VERSION,
            'tokens_before_truncation': len(prompt.split()) + 2, 'truncated': False, 'noise_seed': seed,
            'noise_sha256': 'stub', 'stub_model': True}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--code-root', type=Path, required=True)
    ap.add_argument('--family', choices=('pi05', 'groot'), required=True)
    ap.add_argument('--model', action='append', required=True, help='KEY=RUN@STEP')
    ap.add_argument('--host', default='::1')
    ap.add_argument('--discovery', type=Path, help='batched-server discovery.json')
    ap.add_argument('--discovery-dir', type=Path, help='hosted: <dir>/<key>.json per model')
    ap.add_argument('--plan', type=Path, help='stop at <plan>/ALL_DONE')
    ap.add_argument('--stop-file', type=Path)
    ap.add_argument('--minutes', type=float, default=240)
    ap.add_argument('--prompt-log', type=Path)
    ap.add_argument('--replay', type=Path, help='prompt checks: {KEY: {pairing_key: [action chunks]}} to send back')
    a = ap.parse_args()
    replay = json.loads(a.replay.read_text()) if a.replay else {}
    openpi = a.code_root / 'third_party' / 'openpi'
    sys.path[:0] = [str(a.code_root / 'scripts'), str(openpi / 'src'), str(openpi / 'packages' / 'openpi-client' / 'src')]
    from libero_conditions import PROTOCOL_VERSION
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    log = a.prompt_log.open('a') if a.prompt_log else None
    lock = threading.Lock()
    base_instance = 'stub-%s-%d' % (socket.gethostname(), os.getpid())
    models, servers = {}, []
    for spec in a.model:
        key, rest = spec.split('=', 1)
        run_id, step = rest.rsplit('@', 1)
        port = free_port(a.host)
        instance = base_instance + ('-' + key if a.discovery_dir else '')
        meta = {'protocol': PROTOCOL_VERSION, 'config': 'pi05_ladder' if a.family == 'pi05' else 'groot_n16_ladder',
                'weights_frozen': True, 'discrete_state_input': False, 'action_horizon': 10, 'max_token_len': 200,
                'instance_id': instance, 'run_id': run_id, 'step': int(step), 'stub_model': True, 'stub_mode': 'noise',
                'dummy_server_not_for_results': True}
        if a.family == 'groot':
            meta['model_family'] = 'groot-n1.6'
        server = WebsocketPolicyServer(StubPolicy(key, run_id, int(step), log, lock, replay.get(key)), host=a.host,
                                       port=port, metadata={'context_vla': meta})
        threading.Thread(target=server.serve_forever, daemon=True).start()
        models[key] = {'port': port, 'run_id': run_id, 'step': int(step), 'instance_id': instance}
    host = a.host
    url_host = '[%s]' % host if ':' in host else host
    ready = now_iso()
    deadline = time.time() + a.minutes * 60

    def publish(stopped=False):
        beat = now_iso()
        if a.discovery:
            rec = {'instance_id': base_instance, 'host': host, 'url_host': url_host, 'pid': os.getpid(),
                   'ready_at': ready, 'heartbeat_at': beat, 'expires_at_epoch': deadline,
                   'models': {k: {'port': m['port'], 'run_id': m['run_id'], 'step': m['step']} for k, m in models.items()},
                   'stub': True}
            if stopped:
                rec['stopped_at'] = beat
            atomic_json(a.discovery, rec)
        if a.discovery_dir:
            a.discovery_dir.mkdir(parents=True, exist_ok=True)
            for k, m in models.items():
                rec = {'instance_id': m['instance_id'], 'url_host': url_host, 'port': m['port'], 'run_id': m['run_id'],
                       'step': m['step'], 'heartbeat_at': beat, 'expires_at_epoch': deadline, 'stub': True}
                if stopped:
                    rec['stopped_at'] = beat
                atomic_json(a.discovery_dir / (k + '.json'), rec)

    time.sleep(2)
    publish()
    print(json.dumps({'stub_ready': models, 'url_host': url_host}), flush=True)
    while time.time() < deadline:
        if (a.plan and (a.plan / 'ALL_DONE').exists()) or (a.stop_file and a.stop_file.exists()):
            break
        time.sleep(30)
        publish()
    publish(stopped=True)
    print(json.dumps({'stub_stopped': now_iso()}), flush=True)


if __name__ == '__main__':
    main()
