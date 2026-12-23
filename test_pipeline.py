import unittest,tempfile
from train import audit,Path,Image

class TestAudit(unittest.TestCase):
    def test_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for label in ['real','ai']:
                (root/label).mkdir()
            image=Image.new('RGB',(16,16),'red')
            image.save(root/'real/a.png')
            image.save(root/'real/b.png')
            (root/'ai/c.png').write_bytes(b'invalid')
            rows,issues=audit(root)
            self.assertEqual((len(rows),len(issues)),(1,2))
            image.save(root/'ai/d.png')
            with self.assertRaises(ValueError):
                audit(root)
