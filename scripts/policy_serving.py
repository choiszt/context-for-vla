"""Serve a policy adapter on an OS-assigned localhost port and publish that port.

Co-located cluster jobs share the host network namespace: in wave 1 two diagnostic
shards on one host both used 127.0.0.1:8471, one bind failed and both runners
drove the surviving server. Here the server binds port 0 and, only once it is
listening, atomically writes {port, pid, instance_id} to a job-local port file.
The instance ID is also in the handshake metadata, which the runner verifies.
"""
import json
import os
from pathlib import Path


def serve(adapter, metadata, port_file, host='127.0.0.1'):
    from openpi.serving import websocket_policy_server as wps
    import websockets.asyncio.server as _server
    instance = metadata['context_vla']['instance_id']
    path = Path(port_file)

    class Server(wps.WebsocketPolicyServer):
        async def run(self):
            async with _server.serve(self._handler, self._host, 0, compression=None, max_size=None,
                                     process_request=wps._health_check) as server:
                port = next(iter(server.sockets)).getsockname()[1]
                temporary = path.with_name(path.name + '.tmp')
                temporary.write_text(json.dumps({'port': port, 'pid': os.getpid(), 'instance_id': instance}) + '\n')
                os.replace(temporary, path)
                await server.serve_forever()

    Server(adapter, host=host, port=0, metadata=metadata).serve_forever()
