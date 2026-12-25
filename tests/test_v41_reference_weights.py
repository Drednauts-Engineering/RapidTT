"""The reference reads the experts that the precision profile names: turned by H32, with the signs of Down folded into Up."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.spec import PRECISION
from rapidtt.v41 import bfp
from rapidtt.v41.reference_experts import swiglu
from rapidtt.v41.reference_weights import CPU
from tests import v41_expert_pages as codec

INNER, HIDDEN = 2304, 5120


def stored(rng, n, k, bits):
    """A matrix that the format holds exactly, with exponents that differ as those of real weights do."""
    scale = np.exp2(rng.integers(-9, -3, (n, k//16))).astype(np.float32).repeat(16, axis=1)
    return codec.quantize(rng.standard_normal((n, k), np.float32)*scale, bits)


class Pages(unittest.TestCase):
    def test_unpack(self):
        rng = np.random.default_rng(3)
        for bits in (2, 4):
            for shape in ((INNER, HIDDEN), (HIDDEN, INNER)):
                w = stored(rng, *shape, bits)
                with self.subTest(bits=bits, shape=shape):
                    np.testing.assert_array_equal(bfp.unpack(codec.pages(w, bits), *shape), w)


class Experts(unittest.TestCase):
    def test_an_expert_of_every_format(self):
        """Compared with the matrices of the model itself: not turned, without folded signs, in FP64."""
        rng = np.random.default_rng(4)
        root = Path(self.enterContext(TemporaryDirectory()))
        tables = tuple(np.full((40, 384), 2, np.int8) for _ in 'gd')
        h = np.kron(np.eye(HIDDEN//32), codec.hadamard32()/codec.hadamard32()[0, 0]/np.sqrt(32))
        plain = {}
        for eid, gu, dn in ((8, 2, 2), (9, 2, 4), (12, 4, 2), (383, 4, 4)):
            tables[0][7, eid], tables[1][7, eid] = gu, dn
            gate, up, down = stored(rng, INNER, HIDDEN, gu), stored(rng, INNER, HIDDEN, gu), stored(rng, HIDDEN, INNER, dn)
            sign = rng.choice([-1, 1], INNER)
            plain[eid] = gate@h, sign[:, None]*(up@h), (down@h[:INNER, :INNER] if dn == 2 else down)*sign
            folder, row = root/f'rank{eid % 2}', {}
            folder.mkdir(exist_ok=True)
            for key, bits, parts in ((f'gu{gu}', gu, (gate, up)), ('dn2' if dn == 2 else 'dn4i', dn, (down,))):
                data = b''.join(codec.pages(w, bits).tobytes() for w in parts)
                with (folder/f'layer-07.{key}.bin').open('ab') as f:
                    row[key] = f.tell(), len(data)
                    f.write(data)
            index = folder/'layer-07.json'
            experts = json.loads(index.read_text())['experts'] if index.exists() else {}
            index.write_text(json.dumps(dict(experts={**experts, str(eid): row})))
        profile = replace(PRECISION, source=dict(PRECISION.source, experts=str(root)), experts=tables)
        with patch('rapidtt.v41.reference_weights.PRECISION', profile):
            cpu = CPU(None)
        x, coeff = rng.standard_normal((3, HIDDEN), np.float32), np.float32([.5, 1, .25])
        for eid, (gate, up, down) in plain.items():
            want = swiglu(x@gate.T, x@up.T, coeff)@down.T
            with self.subTest(expert=eid):
                self.assertGreater(np.abs(want).max(), 1)
                np.testing.assert_allclose(cpu.expert(7, eid, x, coeff), want, rtol=0, atol=2e-5*np.abs(want).max())


if __name__ == '__main__':
    unittest.main()
