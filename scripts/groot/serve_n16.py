#!/usr/bin/env python
"""GR00T N1.6 policy server for Context-for-VLA.

Wraps Isaac-GR00T ``gr00t/eval/run_gr00t_server.py`` (n1d6, 9b37aa1ce69c) and keeps its CLI
(--model-path, --embodiment-tag, --device, --host, --port, --strict, --use-sim-policy-wrapper), adding:

--formalize-language {checkpoint,true,false}
    checkpoint (default): use processor_config.json of the checkpoint. Checkpoints trained with
    launch_finetune_ctx.py --no-formalize-language store False; nvidia/GR00T-N1.6-3B stores True.
    true/false: force it (e.g. query the base model with raw text).
--api-token TOKEN   every request must carry "api_token": TOKEN (others get {"error": "Unauthorized..."}).
--port 0            bind an ephemeral port; the endpoint is printed and written to --ready-file.
--ready-file PATH   JSON written once the socket is bound: endpoint, port, pid, language key, flags.

Protocol (upstream gr00t/policy/server_client.py, unchanged): ZeroMQ REQ/REP, one msgpack message each way.
numpy arrays travel as {"__ndarray_class__": True, "as_npy": <bytes of np.save>}.
  request  {"endpoint": "get_action", "data": {"observation": OBS, "options": None}, "api_token": TOKEN}
  reply    [ACTION, INFO]           (other endpoints: ping, reset, get_modality_config, kill)
  error    {"error": "<message>"}
OBS for Gr00tPolicy: {"video": {cam: uint8 (B,T,H,W,3)}, "state": {key: float32 (B,T,D)},
                      "language": {<language key>: [[text]] * B}}
ACTION: {key: float32 (B, horizon, D)} in physical units (relative actions already converted to absolute).
With --use-sim-policy-wrapper the observation is flat ("video.<cam>", "state.<key>", <language key>: [text]*B)
and the action keys are "action.<key>".
"""

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Literal

import tyro
import zmq

from gr00t.eval.run_gr00t_server import ServerConfig


@dataclass
class CtxServerConfig(ServerConfig):
    formalize_language: Literal["checkpoint", "true", "false"] = "checkpoint"
    """Instruction normalization: checkpoint value, or force true/false."""

    api_token: str | None = None
    """Shared secret every request must carry (None: no check)."""

    ready_file: str | None = None
    """Write a JSON file with the bound endpoint once the server listens."""


def main(cfg: CtxServerConfig):
    from gr00t.policy.gr00t_policy import Gr00tPolicy, Gr00tSimPolicyWrapper
    from gr00t.policy.server_client import PolicyServer

    if not cfg.model_path:
        raise SystemExit("--model-path is required")
    if cfg.model_path.startswith("/") and not os.path.exists(cfg.model_path):
        raise FileNotFoundError(f"Model path {cfg.model_path} does not exist")
    policy = Gr00tPolicy(
        embodiment_tag=cfg.embodiment_tag, model_path=cfg.model_path, device=cfg.device, strict=cfg.strict
    )
    checkpoint_flag = policy.processor.formalize_language
    if cfg.formalize_language != "checkpoint":
        policy.processor.formalize_language = cfg.formalize_language == "true"
    served = Gr00tSimPolicyWrapper(policy) if cfg.use_sim_policy_wrapper else policy

    port = "*" if cfg.port == 0 else cfg.port  # tcp://host:* = ephemeral port (libzmq wildcard)
    server = PolicyServer(policy=served, host=cfg.host, port=port, api_token=cfg.api_token)
    endpoint = server.socket.getsockopt_string(zmq.LAST_ENDPOINT)
    info = {
        "endpoint": endpoint,
        "port": int(endpoint.rsplit(":", 1)[1]),
        "pid": os.getpid(),
        "model_path": cfg.model_path,
        "embodiment_tag": cfg.embodiment_tag.value,
        "language_key": policy.language_key,
        "formalize_language": policy.processor.formalize_language,
        "formalize_language_checkpoint": checkpoint_flag,
        "sim_policy_wrapper": cfg.use_sim_policy_wrapper,
        "token_required": cfg.api_token is not None,
    }
    print("[context-vla] serving " + json.dumps(info), flush=True)
    if cfg.ready_file:
        tmp = Path(cfg.ready_file + ".tmp")
        tmp.write_text(json.dumps(info) + "\n")
        tmp.replace(cfg.ready_file)
    try:
        server.run()
    except KeyboardInterrupt:
        print("Shutting down server...", flush=True)


if __name__ == "__main__":
    main(tyro.cli(CtxServerConfig, description=__doc__))
