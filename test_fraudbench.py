import unittest
from pathlib import Path
import tempfile
import hashlib
import numpy as np
from PIL import Image
from split_fraudbench import partition,HOLDOUT_GENERATOR

class SplitTests(unittest.TestCase):
    def test_group_and_generator_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rng=np.random.default_rng(42)
            rows=[]
            for i in range(10):
                for condition,label,gen,group in (
                    ('Positive','0','camera',f'positive/{i}'),
                    ('Negative','0','camera',f'negative/{i}'),
                    ('DeepFake','1','seen',f'positive/{i}'),
                    ('DeepFake','1',HOLDOUT_GENERATOR,f'positive/{i}')):
                    file=f'{len(rows)}.png'
                    image=Image.fromarray(rng.integers(0,256,(64,64,3),dtype=np.uint8))
                    image.save(root/file)
                    rows.append(dict(file=file,pixel_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                                     condition=condition,label=label,generator=gen,group=group))
            out,stats=partition(rows,root)
            self.assertEqual(len(out),40)
            self.assertTrue(any(r['split']=='test' for r in out))
            self.assertTrue(any(r['split']=='val' for r in out))
            self.assertTrue(any(r['split']=='train' for r in out))
            for group in {r['group'] for r in out}:
                self.assertLessEqual(len({r['split'] for r in out if r['group']==group and r['split']!='excluded_holdout'}),1)
            for r in out:
                if r['generator']==HOLDOUT_GENERATOR:
                    self.assertIn(r['split'],('test','excluded_holdout'))
    def test_duplicate_conflicting_labels_are_dropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);Image.new('RGB',(64,64),'orange').save(root/'x.png')
            rows=[dict(file='x.png',pixel_sha256='same',condition=c,label=l,generator=g,group='positive/0')
                  for c,l,g in [('Positive','0','camera'),('DeepFake','1','seen')]]
            out,stats=partition(rows,root)
            self.assertEqual(out,[])
            self.assertEqual(stats['conflicting_exact_labels_dropped'],2)

if __name__=='__main__':unittest.main()
