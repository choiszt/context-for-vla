"""Staged text-ladder release: HDF5 images plus packed state/actions/prompts.

The sample stream depends only on (subset, seed, epoch), never on the text
level, so every level at the same subset and seed sees identical frames,
images, states and action targets in identical order. Only the prompt differs.
"""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

HORIZON = 10


class LadderDataset:
    def __init__(self, release, episodes_root, level, subset, seed, sample_count, start_sample=0,
                 role='train', max_open_files=128):
        self.release = str(release)
        self.episodes_root = str(episodes_root)
        self.level = level
        self.subset = subset
        self.seed = seed
        self.sample_count = sample_count
        self.start_sample = start_sample
        self.max_open_files = max_open_files
        episodes = json.loads((Path(release) / 'episodes.json').read_text())
        if role == 'train':
            chosen = [e for e in episodes if e['role'] == 'train' and subset in e['subsets']]
        elif role == 'validation':
            chosen = [e for e in episodes if e['role'] == 'validation']
        else:
            raise ValueError('Unknown role: ' + role)
        if not chosen:
            raise ValueError('Empty %s selection for subset %s' % (role, subset))
        self.episodes = chosen
        self.rows = np.concatenate([np.arange(e['start'], e['end']) for e in chosen]).astype(np.int64)
        total = max(e['end'] for e in episodes)
        self.ends = np.zeros(total, dtype=np.int64)
        self.starts = np.zeros(total, dtype=np.int64)
        self.files = np.full(total, -1, dtype=np.int32)
        for i, e in enumerate(chosen):
            self.ends[e['start']:e['end']] = e['end']
            self.starts[e['start']:e['end']] = e['start']
            self.files[e['start']:e['end']] = i
        self.strings = json.loads((Path(release) / ('prompts-%s.json' % level)).read_text())
        self._arrays = None
        self._handles = None

    def __getstate__(self):
        state = dict(self.__dict__)
        state['_arrays'] = None
        state['_handles'] = None
        return state

    @lru_cache(maxsize=2)
    def epoch(self, epoch):
        return np.random.default_rng(np.random.SeedSequence([self.seed, epoch, 0])).permutation(len(self.rows))

    def identity(self, index):
        position = self.start_sample + int(index)
        epoch, offset = divmod(position, len(self.rows))
        return int(self.rows[self.epoch(epoch)[offset]])

    def __len__(self):
        return self.sample_count

    def _open(self, file_index):
        import h5py
        if self._handles is None:
            self._handles = {}
        handle = self._handles.get(file_index)
        if handle is None:
            if len(self._handles) >= self.max_open_files:
                oldest = next(iter(self._handles))
                self._handles.pop(oldest).close()
            handle = h5py.File(Path(self.episodes_root) / self.episodes[file_index]['h5'], 'r')
            self._handles[file_index] = handle
        return handle

    def __getitem__(self, index):
        if self._arrays is None:
            root = Path(self.release)
            self._arrays = {'state': np.load(root / 'state.npy', mmap_mode='r'),
                            'actions': np.load(root / 'actions.npy', mmap_mode='r'),
                            'prompt': np.load(root / ('prompts-%s.npy' % self.level), mmap_mode='r')}
        row = self.identity(index)
        file_index = int(self.files[row])
        images = self._open(file_index)['image'][row - int(self.starts[row])]
        future = np.minimum(np.arange(row, row + HORIZON), self.ends[row] - 1)
        return {'image': np.ascontiguousarray(images[0]), 'wrist_image': np.ascontiguousarray(images[1]),
                'state': np.array(self._arrays['state'][row]), 'actions': np.array(self._arrays['actions'][future]),
                'prompt': self.strings[int(self._arrays['prompt'][row])]}
