#!/usr/bin/env python3
"""Match converted episodes to raw demonstrations by complete filtered actions.

CPU only. Inputs remain immutable. Duplicate action sequences and ambiguous
matches fail closed; the resulting index is diagnostic, not a training release.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq
from PIL import Image


def filtered_actions(actions):
    kept = []
    for action in actions:
        previous = kept[-1] if kept else None
        noop = np.linalg.norm(action[:-1]) < 1e-4
        if noop and (previous is None or action[-1] == previous[-1]):
            continue
        kept.append(action)
    return np.asarray(kept, dtype='<f4')


def fingerprint(actions):
    return hashlib.sha256(np.asarray(actions, dtype='<f4').tobytes()).hexdigest()


def atomic(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(path)


def raw_index(path):
    result = []
    with h5py.File(path, 'r') as source:
        data = source['data']
        task = json.loads(data.attrs['problem_info'])['language_instruction']
        bddl = Path(data.attrs['bddl_file_name']).name
        for name in data:
            actions = filtered_actions(data[name]['actions'][()])
            result.append((fingerprint(actions), {'raw_file': str(path), 'raw_demo': name,
                'suite': path.parent.name, 'bddl': bddl, 'instruction': task, 'frames': len(actions)}))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / 'inputs').mkdir(exist_ok=True)
    lookup = {}
    files = sorted((a.assets / 'libero_raw').glob('*/*.hdf5'))
    if len(files) != 40:
        raise ValueError('Expected the pinned 40 raw task files')
    with ThreadPoolExecutor(max_workers=8) as pool:
        for rows in pool.map(raw_index, files):
            for key, row in rows:
                lookup.setdefault(key, []).append(row)
    metadata = [json.loads(x) for x in (a.assets / 'libero_openpi/meta/episodes.jsonl').read_text().splitlines()]
    seen = set()
    def convert(ep):
        eid = ep['episode_index']
        path = a.assets / ('libero_openpi/data/chunk-%03d/episode_%06d.parquet' % (eid // 1000, eid))
        table = pq.read_table(path)
        actions = np.asarray(table['actions'].to_pylist(), dtype='<f4')
        state = np.asarray(table['state'].to_pylist(), dtype='<f4')
        key = fingerprint(actions)
        matches = lookup.get(key, [])
        if len(matches) != 1:
            raise ValueError('Episode %d has %d raw action matches' % (eid, len(matches)))
        row = dict(matches[0], episode_index=eid, action_sha256=key, converted_file=str(path))
        if ep['length'] != len(actions) or ep['tasks'] != [row['instruction']]:
            raise ValueError('Episode metadata or task mismatch: %d' % eid)
        if not np.isfinite(actions).all() or not np.isfinite(state).all():
            raise ValueError('Non-finite data')
        checks = np.unique([0, len(actions) // 2, len(actions)-1])
        images = {}
        for col in ('image', 'wrist_image'):
            images[col] = np.stack([np.asarray(Image.open(io.BytesIO(table[col][int(i)].as_py()['bytes'])).convert('RGB')) for i in checks])
        np.savez_compressed(a.output / 'inputs' / ('episode_%06d.npz' % eid), actions=actions, state=state,
                            image_frames=checks, **images)
        return row
    episodes = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for row in pool.map(convert, metadata):
            if row['action_sha256'] in seen:
                raise ValueError('Duplicate complete action trajectory: %d' % row['episode_index'])
            seen.add(row['action_sha256'])
            episodes.append(row)
            if len(episodes) % 100 == 0:
                print(json.dumps({'indexed': len(episodes), 'total': len(metadata)}), flush=True)
    atomic(a.output / 'episode-index.json', {'status': 'matched_pending_replay', 'episodes': episodes,
            'count': len(episodes), 'tasks': len({x['instruction'] for x in episodes}),
            'duplicate_action_sequences': 0, 'method': 'exact float32 SHA256 of complete filtered action sequence'})
    print(json.dumps({'status': 'complete', 'count': len(episodes)}), flush=True)


if __name__ == '__main__':
    main()
