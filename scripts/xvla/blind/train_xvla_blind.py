#!/usr/bin/env python3
"""+blind training entry for X-VLA (Context-for-VLA, 2026-11-05; a project note).

run.json xvla.entry of the xvblind runs ({RUN_DIR}/code/train_xvla_blind.py), launched exactly like train_xvla_ctx.py
(accelerate launch ... --run-json R --local-root L --output-dir O [--resume-dir D --resume-step N] [--cpu]); the
arguments go to train_xvla_ctx.main() unchanged. train_xvla_ctx.py itself is not edited. Before its main() builds
anything, this process (and therefore every DataLoader worker forked from it):
  * refuses a run.json without the +blind record (run.json "blind": true and recipe "blind" == cvla_xvla_blind.SPEC);
  * cvla_xvla_data.SampleBuilder := BlindSampleBuilder (cvla_xvla_blind.BlindImages in front of SampleBuilder): every
    camera frame -> cvla_xvla_blind.blank() before resize_with_pad / ColorJitter; a non-zero pixel raises;
  * cvla_xvla_data.VERSION := 'xvla-data-v1+xvla-blind-v1' (context_vla_launch.json data_version and the data_version of
    every checkpoint sidecar, which the blind eval bundle's server reads together with the sidecar's recipe "blind");
  * train_xvla_ctx.launch_record wrapped: the first batch must hold all-zero images with the visible view mask; its
    record (sha256 of the uint8 tensor and of the normalized model input) goes into context_vla_launch.json "blind"
    and the log (CVLA_BLIND);
  * CVLA_BLIND_TRACE=<jsonl> (dev-host CPU check only): one line per micro-batch at xvla_model.normalize_images.
Model, optimizer, learning-rate schedule, steps, batch, sample stream, RNG seeding, checkpoints and resume are those
of train_xvla_ctx.py.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cvla_xvla_blind as blind  # noqa: E402
import cvla_xvla_data as cd  # noqa: E402  (numpy only at import)


class BlindSampleBuilder(blind.BlindImages, cd.SampleBuilder):
    """cvla_xvla_data.SampleBuilder with every camera frame replaced by cvla_xvla_blind.blank() (module level, so a
    DataLoader worker can unpickle it under any start method)."""


def run_json_arg(argv):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--run-json', type=Path, required=True)
    p.add_argument('--output-dir', type=Path)
    a, _ = p.parse_known_args(argv)
    return a


def sha_tensor(t):
    return hashlib.sha256(blind.to_numpy(t).tobytes()).hexdigest()


def install(run):
    import numpy as np
    import xvla_model as xm
    import train_xvla_ctx as tc
    if cd.SampleBuilder is BlindSampleBuilder:
        return tc
    if BlindSampleBuilder.__mro__[2] is not cd.SampleBuilder:
        raise SystemExit('+blind: cvla_xvla_data.SampleBuilder was replaced before install')
    cd.SampleBuilder = BlindSampleBuilder
    cd.VERSION = '%s+%s' % (cd.VERSION, blind.VERSION)
    orig_launch = tc.launch_record

    def launch_record(out, run_, batch, *args, **kwargs):
        info = blind.batch_record(batch['images'], batch['mask'])
        x, _ = xm.normalize_images(batch['images'], batch['mask'])
        per = {sha_tensor(x[i]) for i in range(x.shape[0])}
        info.update(normalized_sha256=sha_tensor(x), normalized_distinct_sample_tensors=len(per),
                    normalized_view_values=[[float(v) for v in x[0, j, :, 0, 0]] for j in range(x.shape[1])],
                    spec=blind.SPEC, data_version=cd.VERSION, builder='BlindSampleBuilder')
        if len(per) != 1:
            raise SystemExit('+blind: %d distinct normalized image tensors in the first batch' % len(per))
        orig_launch(out, run_, batch, *args, **kwargs)
        path = Path(out) / 'context_vla_launch.json'
        rec = json.loads(path.read_text())
        rec['blind'] = info
        path.write_text(json.dumps(rec, indent=1, default=str) + '\n')
        print('CVLA_BLIND ' + json.dumps(info, default=str), flush=True)

    tc.launch_record = launch_record
    trace = os.environ.get('CVLA_BLIND_TRACE')
    if trace:
        orig_norm = xm.normalize_images

        def normalize_images(images, mask, device=None):
            y, m = orig_norm(images, mask, device)
            x = blind.to_numpy(images)
            per = sorted({sha_tensor(y[i]) for i in range(y.shape[0])})
            with open(trace, 'a') as f:
                f.write(json.dumps({'pid': os.getpid(), 'shape': list(x.shape), 'dtype': str(x.dtype),
                                    'nonzero_pixels': int(np.count_nonzero(x)),
                                    'uint8_sha256': hashlib.sha256(x.tobytes()).hexdigest(),
                                    'normalized_distinct_sample_tensors': len(per), 'normalized_sample_sha256': per,
                                    'mask_rows': sorted({tuple(bool(v) for v in r) for r in blind.to_numpy(m)})}) + '\n')
            return y, m

        xm.normalize_images = normalize_images
    return tc


def main():
    a = run_json_arg(sys.argv[1:])
    run = json.loads(a.run_json.read_text())
    if blind.run_spec(run) is None:
        raise SystemExit('%s: train_xvla_blind.py is the +blind entry; run.json has no +blind record' % run.get('run_id'))
    tc = install(run)
    print('CVLA_BLIND_ENTRY ' + json.dumps({'run_id': run.get('run_id'), 'version': blind.VERSION,
                                            'blank_sha256': blind.BLANK_SHA256}), flush=True)
    tc.main()


if __name__ == '__main__':
    main()
