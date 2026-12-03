#!/usr/bin/env python3
"""Thin experiment adapter around official OpenPI Policy + WebsocketPolicyServer.

Run in the OpenPI server Python environment, NOT the Python 3.8 LIBERO client.
No model parameters, normalizers, sampling steps, or observation values change.
Reserved experiment metadata is removed before the official input transforms.
"""
import argparse
import copy
import hashlib
import json
import logging
import pathlib
import subprocess
import sys
import time

from libero_conditions import PROTOCOL_VERSION, stable_seed

CONTROL_KEY = "_context_vla"


class ConditionPolicy:
    def __init__(self, policy, model_config, tokenizer, allow_discrete_state=False):
        if model_config.discrete_state_input and not allow_discrete_state:
            raise ValueError("This audit adapter requires pi05_libero discrete_state_input=False")
        self.discrete_state = bool(model_config.discrete_state_input)
        self.policy = policy
        self.config = model_config
        self.tokenizer = tokenizer
        # Episodes reset on this server. Several runners may share one server: the model
        # is stateless and noise depends only on (seed, task, init, chunk) of each request.
        self.episodes = set()
        self.reset_count = 0

    def reset(self):
        self.policy.reset()

    def _audit_prompt(self, obs):
        import numpy as np
        start = time.perf_counter()
        prompt = obs["prompt"]
        cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
        sp = self.tokenizer._tokenizer
        transformed = self.policy._input_transform(copy.deepcopy(obs))
        actual_ids = np.asarray(transformed["tokenized_prompt"])
        mask = np.asarray(transformed["tokenized_prompt_mask"], dtype=bool)
        kept = actual_ids[mask].tolist()
        if self.discrete_state:
            # Pi05 pretraining format: "Task: <prompt>, State: <256-bin state>;\nAction: ". The normalized state is
            # internal to the transforms, so check the decoded prompt; a truncated prompt loses its "Action:" tail.
            decoded = sp.decode(kept)
            if not decoded.startswith("Task: %s, State: " % cleaned):
                raise ValueError("Discrete-state prompt does not start with the task: %r" % decoded[:120])
            truncated = not decoded.rstrip().endswith(";\nAction:")
            return {"prompt": prompt, "cleaned_prompt": cleaned, "prompt_format": "pi05 discrete state",
                    "decoded_prompt": decoded, "tokens_before_truncation": None if truncated else len(kept),
                    "tokens_after_truncation": len(kept), "max_token_len": int(self.config.max_token_len),
                    "truncated": truncated, "token_ids": kept, "token_mask": mask.tolist(),
                    "token_audit_ms": (time.perf_counter() - start) * 1000}
        # Exact PaligemmaTokenizer no-state path at the pinned OpenPI revision.
        full_ids = sp.encode(cleaned, add_bos=True) + sp.encode("\n")
        expected = full_ids[:self.config.max_token_len]
        if kept != expected:
            raise ValueError("Actual policy tokenization differs from pre-truncation audit")
        return {"prompt": prompt, "cleaned_prompt": cleaned,
                "tokens_before_truncation": len(full_ids), "tokens_after_truncation": len(kept),
                "max_token_len": int(self.config.max_token_len),
                "truncated": len(full_ids) > self.config.max_token_len,
                "token_ids": kept, "token_mask": mask.tolist(),
                "token_audit_ms": (time.perf_counter() - start) * 1000}

    def infer(self, incoming):
        import numpy as np
        obs = dict(incoming)
        control = obs.pop(CONTROL_KEY, None)
        if not isinstance(control, dict) or control.get("protocol") != PROTOCOL_VERSION:
            raise ValueError("Experiment protocol required; use run_libero_condition_pilot.py")
        episode = str(control["episode_key"])
        if control.get("command") == "reset":
            self.reset()
            self.episodes.add(episode)
            self.reset_count += 1
            return {"context_audit": {"reset": True, "episode_key": episode,
                    "reset_count": self.reset_count, "protocol": PROTOCOL_VERSION,
                    "pairing": "explicit condition-independent noise per task/init/chunk"}}
        if control.get("command") != "infer" or episode not in self.episodes:
            raise ValueError("Missing episode reset for this server instance")
        audit = self._audit_prompt(obs)
        audit.update({"episode_key": episode, "chunk_index": int(control["chunk_index"]),
                      "protocol": PROTOCOL_VERSION})
        if audit["truncated"]:
            return {"error": "prompt_truncated", "context_audit": audit}
        noise_seed = stable_seed(int(control["experiment_seed"]), int(control["task_id"]),
                                 int(control["init_id"]), int(control["chunk_index"]))
        noise = np.random.default_rng(noise_seed).standard_normal(
            (self.config.action_horizon, self.config.action_dim)).astype(np.float32)
        audit.update({"noise_seed": noise_seed, "noise_sha256": hashlib.sha256(noise.tobytes()).hexdigest(),
                      "noise_shape": list(noise.shape)})
        result = self.policy.infer(obs, noise=noise)
        result["context_audit"] = audit
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openpi-root", type=pathlib.Path, required=True)
    parser.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    parser.add_argument("--config", default="pi05_libero", choices=["pi05_libero"])
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--port-file", type=pathlib.Path, help="Bind an OS-assigned port and publish it here")
    parser.add_argument("--instance-id", default="", help="Job-unique server identity, verified by the runner")
    args = parser.parse_args()
    root = args.openpi_root.resolve()
    sys.path.insert(0, str(root / "src"))
    from openpi.training import config
    from openpi.policies import policy_config
    from openpi.models.tokenizer import PaligemmaTokenizer
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    cfg = config.get_config(args.config)
    policy = policy_config.create_trained_policy(cfg, args.checkpoint)
    adapter = ConditionPolicy(policy, cfg.model, PaligemmaTokenizer(cfg.model.max_token_len))
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    metadata = dict(policy.metadata)
    metadata["context_vla"] = {
        "protocol": PROTOCOL_VERSION, "config": args.config, "checkpoint": args.checkpoint,
        "openpi_commit": revision, "weights_frozen": True,
        "action_horizon": cfg.model.action_horizon, "action_dim": cfg.model.action_dim,
        "max_token_len": cfg.model.max_token_len,
        "discrete_state_input": cfg.model.discrete_state_input,
        "pairing": "numpy.PCG64 float32 noise from SHA256(seed, task, init, chunk); condition excluded",
        "adapter_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
        "instance_id": args.instance_id,
    }
    logging.info("Condition experiment server metadata: %s", json.dumps(metadata, sort_keys=True))
    if args.port_file:
        from policy_serving import serve
        serve(adapter, metadata, args.port_file, host=args.host)
    else:
        WebsocketPolicyServer(adapter, host=args.host, port=args.port, metadata=metadata).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
