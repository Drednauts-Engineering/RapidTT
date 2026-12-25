"""The circular buffers that both attention programs of the prefill start from."""
import unittest
from types import SimpleNamespace as NS
from rapidtt.v41 import chunk_heads


class Host(unittest.TestCase):
    def test_layout(self):
        tt=NS(float32='fp',bfloat16='bf',uint32='u');b=chunk_heads.layout(tt)
        self.assertLess(sum(x*n for _,x,n in b.values()),1_035_000)
        self.assertEqual(b[2],('fp',4096,16));self.assertGreaterEqual(b[11][1]*b[11][2],34816+32768)


if __name__ == '__main__':
    unittest.main()
