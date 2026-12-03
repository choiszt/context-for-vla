#!/usr/bin/env python3
"""Time RoboCasa frame reads from local disk (2026-11-07, Context-for-VLA; read-only on NAS).

  time_robocasa_decode.py RELEASE RERENDER_ROOT LOCAL_DIR [--episodes 12] [--samples 40]

Copies the three clean videos of N random d100 training episodes to LOCAL_DIR (the layout under the rerender root),
then times what a NEO sample reads (cvla_neo_reader W1Reader.frames_at: the frames at t and at a history step p for the
three cameras) and, for comparison, a whole-episode decode of the three videos. A training node stages the videos to
its local disk as the clean-protocol runs do; the dev host's 12 s per sample was NAS reads."""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np


def main():
    release, rerender, local = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    n_ep = int(sys.argv[sys.argv.index('--episodes') + 1]) if '--episodes' in sys.argv else 12
    n_s = int(sys.argv[sys.argv.index('--samples') + 1]) if '--samples' in sys.argv else 40
    import cvla_neo_reader as nr
    reader = nr.make_reader('robocasa', {'release': str(release), 'data_root': str(local)}, 'I', 'd100', 0)
    rel = reader.source.release
    rng = np.random.default_rng(3)
    positions = rng.choice(len(reader.kept_starts), size=n_ep, replace=False)
    t0 = time.time()
    copied = 0
    for pos in positions:
        e = rel.episodes[rel.episode_index_of_row(int(reader.kept_starts[pos]))]
        for v in e['videos'].values():
            dst = local / v
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(rerender / v, dst)
                copied += dst.stat().st_size
    print(json.dumps({'copied_gb': round(copied / 1e9, 2), 'copy_s': round(time.time() - t0, 1)}), flush=True)
    times = []
    for i in range(n_s):
        pos = int(positions[i % n_ep])
        first, last = reader.bounds(pos)
        t = int(rng.integers(8, last - first))
        p = int(rng.integers(0, t - 7))
        t1 = time.time()
        fr = reader.frames_at(pos, (t, p))
        times.append(time.time() - t1)
    print(json.dumps({'sample_s': {'median': round(float(np.median(times)), 3), 'p90': round(float(np.quantile(times, 0.9)), 3),
                                   'max': round(float(np.max(times)), 3)},
                      'frame_shape': list(fr[0]['eye_in_hand'].shape)}), flush=True)
    # whole-episode decode, three cameras, for comparison
    import av
    pos = int(positions[0])
    e = rel.episodes[rel.episode_index_of_row(int(reader.kept_starts[pos]))]
    t1 = time.time()
    frames = 0
    for v in e['videos'].values():
        with av.open(str(local / v)) as c:
            s = c.streams.video[0]
            s.thread_type = 'AUTO'
            for f in c.decode(s):
                f.to_ndarray(format='rgb24')
                frames += 1
    secs = time.time() - t1
    print(json.dumps({'episode_frames_3cams': frames, 'episode_decode_s': round(secs, 2),
                      'fps': round(frames / secs, 1)}), flush=True)


if __name__ == '__main__':
    main()
