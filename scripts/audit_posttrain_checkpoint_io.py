#!/usr/bin/env python3
"""Exercise real Orbax save, NAS publication, checked readback and restore on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time
import numpy as np
import orbax.checkpoint as ocp
from copy_posttrain_checkpoint import copy_tree


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    value=np.arange(4096,dtype=np.float32).reshape(128,32)
    with tempfile.TemporaryDirectory(prefix='context-vla-checkpoint-io-') as directory:
        local=Path(directory)
        checkpointer=ocp.PyTreeCheckpointer()
        checkpointer.save(str(local/'native/99'),{'array':value})
        published=copy_tree(local/'native',args.output/'published')
        restored=copy_tree(args.output/'published',local/'readback',verify=True)
        actual=checkpointer.restore(str(local/'readback/99'))
        np.testing.assert_array_equal(actual['array'],value)
        checkpointer.close()
        # A wrong checksum must fail before the destination can be published.
        original_manifest=(args.output/'published/transfer-manifest.json').read_bytes()
        manifest=json.loads(original_manifest)
        manifest['files'][0]['sha256']='0'*64
        (local/'readback/transfer-manifest.json').write_text(json.dumps(manifest))
        try:
            copy_tree(local/'readback',local/'must-not-publish',verify=True)
        except ValueError:
            assert not (local/'must-not-publish').exists()
        else:
            raise AssertionError('Corrupt manifest was accepted')
    receipt={'status':'passed','at_unix':time.time(),'real_orbax_restore':True,
        'checksum_corruption_rejected':True,'published_files':len(published['files']),
        'published_bytes':published['bytes'],'readback_verified':restored['verified_against_source_manifest'],
        'copy_script_sha256':hashlib.sha256(Path(__file__).with_name('copy_posttrain_checkpoint.py').read_bytes()).hexdigest()}
    (args.output/'audit.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))


if __name__=='__main__':main()
