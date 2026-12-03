#!/usr/bin/env python3
"""Demo-replay policy server for the Wave-1 closed-loop context audit, fed from the staged per-demo release HDF5
(Context-for-VLA, 2026-09-29).

Same protocol and action semantics as robomme_replay_server.py (openpi websocket + msgpack-numpy, control key
"_context_vla": reset / infer / end, port file + instance ID, offset 1, horizon 10), but the recorded execution actions
come from <episodes-dir>/<Task>/epNNN.h5 dataset "actions" (= joint_action of the execution timesteps, float32; the same
array the old server stacked from record_dataset_<Task>.h5), so the audit needs no source archive.
Every connection and message updates --heartbeat (local JSON: count, last_unix) for the caller's stall watchdog.
Runs in the RoboMME runtime; the pin's openpi-client provides msgpack_numpy.
"""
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
    ap.add_argument("--episodes-dir", required=True, help="staged release episodes/ (holds <Task>/epNNN.h5)")
    ap.add_argument("--offset", type=int, default=1)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--port-file", required=True)
    ap.add_argument("--heartbeat", required=True)
    ap.add_argument("--instance-id", default="")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--openpi-client-src", default=os.environ.get("OPENPI_CLIENT_SRC"))
    a = ap.parse_args()
    if a.openpi_client_src:
        sys.path.insert(0, a.openpi_client_src)
    import h5py
    import numpy as np
    import websockets.asyncio.server as wss
    from openpi_client import msgpack_numpy

    cache, episodes = {}, {}
    beat = {"count": 0, "infer": 0, "last_unix": time.time(), "last": "start"}
    hb = pathlib.Path(a.heartbeat)

    def pulse(what):
        beat["count"] += 1
        beat["last_unix"] = time.time()
        beat["last"] = what
        tmp = hb.with_name(hb.name + ".tmp")
        tmp.write_text(json.dumps(beat))
        os.replace(tmp, hb)

    def actions(task, ep):
        key = (task, int(ep))
        if key not in cache:
            with h5py.File(pathlib.Path(a.episodes_dir) / task / ("ep%03d.h5" % int(ep)), "r") as f:
                cache[key] = np.asarray(f["actions"][()], np.float32)
        return cache[key]

    metadata = {"context_vla": {"protocol": PROTOCOL, "instance_id": a.instance_id, "variant": "demo-replay",
                                "mock": "replay", "offset": a.offset, "action_horizon": a.horizon,
                                "source": "release-episodes", "episodes_dir": a.episodes_dir}}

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
        beat["infer"] += 1
        return {"actions": acts[idx], "context_audit": {"replay_step": t, "chunk_index": int(control["chunk_index"]),
                                                        "prompt": obs.get("prompt"), "truncated": False}}

    async def handler(ws):
        pulse("connect")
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
            pulse("message")
            await ws.send(packer.pack(out))

    async def run():
        async with wss.serve(handler, a.host, 0, compression=None, max_size=None) as server:
            port = next(iter(server.sockets)).getsockname()[1]
            path = pathlib.Path(a.port_file)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps({"port": port, "pid": os.getpid(), "instance_id": a.instance_id}) + "\n")
            os.replace(tmp, path)
            pulse("listening")
            print("audit replay server on %s:%d" % (a.host, port), flush=True)
            await server.serve_forever()

    asyncio.run(run())


if __name__ == "__main__":
    main()
