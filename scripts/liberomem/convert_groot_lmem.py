#!/usr/bin/env python3
"""GR00T LeRobot conversion of the LIBERO-Mem release with scripts/groot/convert_libero_ladder.py itself (Context-for-VLA,
2026-11-01; a project note section 5). The converter's per-episode guard compares the corpus
HDF5 attribute source_episode (the LIBERO corpus's name for the corpus episode id) with the release's episode_index; the
LIBERO-Mem corpus (lmem_corpus.py, pinned: its files are in the release's sha256 list) stores the same id as
episode_index. This wrapper lets attrs['source_episode'] read episode_index for a file that has no source_episode, then
runs the converter's own main() with the same command line, in this process and its forked video workers
(ProcessPoolExecutor, fork). Every check stays the converter's: corpus file sha256 against the release, instruction, the
episode id, image array shape, state / actions against the release arrays, decode-back of every frame.
  /tmp/groot-conv-venv/bin/python convert_groot_lmem.py <convert_libero_ladder.py arguments>
"""
from pathlib import Path
import runpy

import h5py

CONVERTER = Path(__file__).resolve().parents[1] / 'groot' / 'convert_libero_ladder.py'
_getitem = h5py.AttributeManager.__getitem__


def getitem(self, name):
    if name == 'source_episode' and name not in self and 'episode_index' in self:
        name = 'episode_index'
    return _getitem(self, name)


if __name__ == '__main__':
    h5py.AttributeManager.__getitem__ = getitem
    runpy.run_path(str(CONVERTER), run_name='__main__')   # sys.argv[0] reads the converter's path while it runs
