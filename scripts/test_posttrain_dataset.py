"""Scientific invariants: targets, boundaries, resume and context randomization."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from posttrain_dataset import ContextDataset


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        episodes=[{'episode_index':9,'instruction':'a','start':0,'end':4,'frames':4},
                  {'episode_index':31,'instruction':'b','start':4,'end':10,'frames':6}]
        (self.root/'manifest.json').write_text(json.dumps({'frames':10,'episodes':episodes}))
        (self.root/'prompts.json').write_text(json.dumps([{c:c+'-'+str(i) for c in ('S0','S1','S2','S3','R')} for i in range(10)]))
        np.save(self.root/'images.npy',np.zeros((10,2,16,16,3),dtype=np.uint8))
        np.save(self.root/'state.npy',np.arange(80,dtype=np.float32).reshape(10,8))
        np.save(self.root/'actions.npy',np.repeat(np.arange(10,dtype=np.float32)[:,None],7,axis=1))
    def tearDown(self):
        self.tmp.cleanup()
    def test_matched_inputs_and_episode_boundary(self):
        datasets=[ContextDataset(self.root,c,17,p,50) for c,p in [('S0',0),('S1',1),('S2',1),('S3',1),('S3',0.5)]]
        for i in range(50):
            row=datasets[0].identity(i)[0]
            reference=datasets[0][i]
            expected=np.minimum(np.arange(row,row+10),3 if row<4 else 9)
            np.testing.assert_array_equal(reference['actions'][:,0],expected)
            for ds in datasets[1:]:
                self.assertEqual(ds.identity(i)[0],row)
                for key in ('state','actions','image','wrist_image'):
                    np.testing.assert_array_equal(ds[i][key],reference[key])
    def test_resume_and_balanced_availability(self):
        whole=ContextDataset(self.root,'S3',2,0.5,100)
        resumed=ContextDataset(self.root,'S3',2,0.5,63,start_sample=37)
        for i in range(63):
            self.assertEqual(whole.identity(i+37),resumed.identity(i))
        for epoch in range(10):
            pairs=[whole.identity(epoch*10+i) for i in range(10)]
            self.assertEqual(sorted(x[0] for x in pairs),list(range(10)))
            self.assertEqual(sum(enabled for row,enabled in pairs if row<4),2)
            self.assertEqual(sum(enabled for row,enabled in pairs if row>=4),3)
        self.assertNotEqual(whole.epoch(0)[1].tolist(),whole.epoch(1)[1].tolist())


if __name__=='__main__':
    unittest.main()
