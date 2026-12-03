"""Local mmap data and a deterministic, condition-independent sample stream."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np


class ContextDataset:
    def __init__(self, root, condition, seed, probability, sample_count, start_sample=0):
        self.root = str(root)
        self.condition = condition
        self.seed = seed
        self.probability = probability
        self.sample_count = sample_count
        self.start_sample = start_sample
        self.meta = json.loads((Path(root)/'manifest.json').read_text())
        self.texts = json.loads((Path(root)/'prompts.json').read_text())
        self.ends = np.empty(self.meta['frames'],dtype=np.int64)
        self.tasks = {}
        for ep in self.meta['episodes']:
            self.ends[ep['start']:ep['end']] = ep['end']
            self.tasks.setdefault(ep['instruction'], []).extend(range(ep['start'],ep['end']))
        self._arrays = None

    def __getstate__(self):
        d = dict(self.__dict__)
        d['_arrays'] = None
        return d

    @lru_cache(maxsize=2)
    def epoch(self, epoch):
        n = self.meta['frames']
        order = np.random.default_rng(np.random.SeedSequence([self.seed,epoch,0])).permutation(n)
        enabled = np.zeros(n,dtype=bool)
        for task_index, task in enumerate(sorted(self.tasks)):
            ids = np.array(self.tasks[task])
            rng = np.random.default_rng(np.random.SeedSequence([self.seed,epoch,task_index,1]))
            ids = rng.permutation(ids)
            enabled[ids[:int(round(len(ids)*self.probability))]] = True
        return order,enabled

    def identity(self, index):
        position = self.start_sample + int(index)
        epoch, offset = divmod(position,self.meta['frames'])
        order, enabled = self.epoch(epoch)
        row = int(order[offset])
        return row, bool(enabled[row])

    def __len__(self):
        return self.sample_count

    def __getitem__(self, index):
        if self._arrays is None:
            self._arrays = {k:np.load(Path(self.root)/(k+'.npy'),mmap_mode='r') for k in ('images','state','actions')}
        row, enabled = self.identity(index)
        future = np.minimum(np.arange(row,row+10), self.ends[row]-1)
        condition = self.condition if enabled else 'S0'
        return {'image':np.array(self._arrays['images'][row,0]),
            'wrist_image':np.array(self._arrays['images'][row,1]),
            'state':np.array(self._arrays['state'][row]), 'actions':np.array(self._arrays['actions'][future]),
            'prompt':self.texts[row][condition]}
