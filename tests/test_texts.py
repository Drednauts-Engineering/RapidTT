"""The long texts of texts.py."""
from hashlib import sha256
import unittest

from rapidtt.spec import MACHINE
from tests import texts


class Texts(unittest.TestCase):
    def test_same(self):
        """What was measured with them can only be compared as long as they stay the same."""
        found = {kind: sha256(texts.text(kind).encode()).hexdigest()[:12] for kind in texts.KINDS}
        self.assertIn(found.pop('tools'), ('dc95bf63ead0', 'c2fecc7221ca'))      # the second one is in the source that others have
        self.assertEqual(found, dict(english='8f7ab015a346', japanese='e0672e28fbdc', code='083bf8a4da9d', words='a700554d32dd'))

    @unittest.skipUnless((MACHINE.weights/'texts').exists(), 'the IDs')
    def test_ids(self):
        models = [p.stem for p in (MACHINE.weights/'texts').glob('*.npz')]
        self.assertTrue(models)
        for model in models:
            for kind in texts.KINDS:
                with self.subTest(model, kind=kind):
                    ids = texts.ids(kind, model)
                    self.assertGreater(len(ids), 131072+8192)
                    self.assertEqual(texts.which(ids[70000:72048].tolist(), model), kind)
            self.assertEqual(texts.which(list(range(2048)), model), '')


if __name__ == '__main__':
    unittest.main()
