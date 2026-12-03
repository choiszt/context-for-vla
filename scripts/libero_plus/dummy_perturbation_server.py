#!/usr/bin/env python3
"""CPU-only stand-in for serve_ladder_policy.py/serve_condition_policy.py, for local plumbing
tests of run_perturbation_eval.py only. Returns zero actions with the same control handling and
attestation fields as the real adapters, but keyed on this harness's own protocol
(env_seed/noise_seed derive from (experiment_seed, pairing_key, chunk_index), not
(experiment_seed, task_id, init_id, chunk_index) the ladder-eval control dict uses) -- see
run_perturbation_eval.py's `element[pilot.CONTROL_KEY]`. Loads no model; never use for results.
"""
import argparse
import logging
import pathlib
import sys

from libero_conditions import PROTOCOL_VERSION, stable_seed

CONTROL_KEY = "_context_vla"


class DummyPolicy:
    def __init__(self):
        self.episodes = set()

    def reset(self):
        pass

    def infer(self, incoming):
        import numpy as np
        obs = dict(incoming)
        control = obs.pop(CONTROL_KEY)
        if control.get("protocol") != PROTOCOL_VERSION:
            raise ValueError("protocol")
        episode = str(control["episode_key"])
        if control["command"] == "reset":
            self.episodes.add(episode)
            return {"context_audit": {"reset": True, "episode_key": episode, "protocol": PROTOCOL_VERSION}}
        if episode not in self.episodes:
            raise ValueError("reset required")
        seed = stable_seed(int(control["experiment_seed"]), str(control["pairing_key"]), int(control["chunk_index"]))
        actions = np.zeros((10, 7), dtype=np.float32)
        actions[:, 6] = -1.0
        return {"actions": actions, "context_audit": {
            "prompt": obs["prompt"], "episode_key": episode, "chunk_index": int(control["chunk_index"]),
            "protocol": PROTOCOL_VERSION, "tokens_before_truncation": len(obs["prompt"].split()) + 2,
            "truncated": False, "noise_seed": seed, "noise_sha256": "dummy"}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--openpi-root", type=pathlib.Path, required=True)
    p.add_argument("--port", type=int, default=8499)
    p.add_argument("--port-file", type=pathlib.Path)
    p.add_argument("--instance-id", default="")
    p.add_argument("--config", default="pi05_ladder")
    p.add_argument("--run-id", default="")
    p.add_argument("--step", type=int, default=-1)
    a = p.parse_args()
    sys.path.insert(0, str(a.openpi_root.resolve() / "src"))
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    import subprocess
    revision = subprocess.check_output(["git", "-C", str(a.openpi_root), "rev-parse", "HEAD"], text=True).strip()
    metadata = {"context_vla": {"protocol": PROTOCOL_VERSION, "config": a.config, "weights_frozen": True,
                                "discrete_state_input": False, "action_horizon": 10, "max_token_len": 200,
                                "openpi_commit": revision, "dummy_server_not_for_results": True,
                                "instance_id": a.instance_id, "run_id": a.run_id, "step": a.step}}
    if a.port_file:
        from policy_serving import serve
        serve(DummyPolicy(), metadata, a.port_file)
    else:
        WebsocketPolicyServer(DummyPolicy(), host="127.0.0.1", port=a.port, metadata=metadata).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
