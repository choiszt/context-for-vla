#!/usr/bin/env python3
"""Demo-replay policy server for the Wave-1 online-vs-offline context audit (Context-for-VLA, 2026-09-29).

Serves the recorded execution actions of RoboMME train demos through the evaluation protocol of robomme_eval.py
(openpi websocket + msgpack-numpy, control key "_context_vla": reset / infer / end, port file + instance ID).
For an infer request at runner step t of (task, episode) it returns joint_action[t + offset : t + offset + H] of the
execution timesteps of episode_<episode> in <h5-dir>/record_dataset_<task>.h5 (last action repeated at the end).
offset=1 aligns the closed loop with the offline replay: timestep_0 of a recording is the environment's own
initial step inside reset(), so after reset the state equals recorded frame 0 and the next action is a_1.
Runs in the RoboMME runtime; the pin's openpi-client provides msgpack_numpy.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import asyncio
import json
import os
import pathlib
import sys
import time

PROTOCOL = "robomme-eval-v1"
CONTROL_KEY = "_context_vla"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5-dir", required=True, help="directory with record_dataset_<Task>.h5")
    ap.add_argument("--offset", type=int, default=1)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--port-file", required=True)
    ap.add_argument("--instance-id", default="")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--openpi-client-src", default=os.environ.get(
        "OPENPI_CLIENT_SRC", ("$CVLA_ROOT/third_party/openpi/packages/openpi-client/src").replace("$CVLA_ROOT", CVLA_ROOT)))
    a = ap.parse_args()
    sys.path.insert(0, a.openpi_client_src)
    import h5py
    import numpy as np
    import websockets.asyncio.server as wss
    from openpi_client import msgpack_numpy

    cache, episodes = {}, {}

    def actions(task, ep):
        key = (task, int(ep))
        if key not in cache:
            with h5py.File(pathlib.Path(a.h5_dir) / ("record_dataset_%s.h5" % task), "r") as f:
                g = f["episode_%d" % int(ep)]
                ks = sorted((k for k in g if k.startswith("timestep_")), key=lambda k: int(k.split("_")[1]))
                cache[key] = np.stack([np.asarray(g[k]["action"]["joint_action"][()], np.float32) for k in ks
                                       if not bool(g[k]["info"]["is_video_demo"][()])])
        return cache[key]

    metadata = {"context_vla": {"protocol": PROTOCOL, "instance_id": a.instance_id, "variant": "demo-replay",
                                "mock": "replay", "offset": a.offset, "action_horizon": a.horizon,
                                "h5_dir": a.h5_dir}}

    def policy(obs):
        control = obs.pop(CONTROL_KEY, None)
        if not isinstance(control, dict) or control.get("protocol") != PROTOCOL:
            raise ValueError("protocol required")
        cmd, key = control.get("command"), str(control.get("episode_key"))
        if cmd == "reset":
            episodes[key] = 0
            return {"reset_ok": True, "episode_key": key}
        if cmd == "end":
            episodes.pop(key, None)
            return {"end_ok": True}
        if key not in episodes or int(control["chunk_index"]) != episodes[key]:
            raise ValueError("reset missing or chunk out of order")
        episodes[key] += 1
        acts = actions(control["task"], control["episode"])
        t = int(control["step"]) + a.offset
        idx = np.minimum(np.arange(t, t + a.horizon), len(acts) - 1)
        return {"actions": acts[idx], "context_audit": {"replay_step": t, "chunk_index": int(control["chunk_index"]),
                                                        "prompt": obs.get("prompt"), "truncated": False}}

    async def handler(ws):
        packer = msgpack_numpy.Packer()
        await ws.send(packer.pack(metadata))
        while True:
            try:
                obs = msgpack_numpy.unpackb(await ws.recv())
            except Exception:
                break
            t0 = time.monotonic()
            try:
                out = policy(obs)
            except Exception as e:
                await ws.send("replay server error: %r" % e)
                await ws.close()
                break
            out["server_timing"] = {"infer_ms": (time.monotonic() - t0) * 1000}
            await ws.send(packer.pack(out))

    async def run():
        async with wss.serve(handler, a.host, 0, compression=None, max_size=None) as server:
            port = next(iter(server.sockets)).getsockname()[1]
            path = pathlib.Path(a.port_file)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps({"port": port, "pid": os.getpid(), "instance_id": a.instance_id}) + "\n")
            os.replace(tmp, path)
            print("replay server on %s:%d" % (a.host, port), flush=True)
            await server.serve_forever()

    asyncio.run(run())


if __name__ == "__main__":
    main()
