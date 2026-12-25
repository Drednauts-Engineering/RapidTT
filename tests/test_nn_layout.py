"""Every score, sum and place of the plain attention has one core, whatever the rows of a step or the text before a chunk (attention_layout.cpp). No card."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CXX = shutil.which('c++')


@unittest.skipUnless(CXX, 'a C++ compiler')
class Layout(unittest.TestCase):
    def ask(self, **constants):
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run([CXX, '-std=c++20', '-O2', '-I', HERE.parent/'rapidtt/kernels', *(f'-DNN_{k}={v}' for k, v in constants.items()),
                            HERE/'attention_layout.cpp', '-o', folder+'/ask'], check=True)
            said = subprocess.run([folder+'/ask'], stdout=subprocess.PIPE, text=True).stdout
        self.assertGreater(int(said) if said.strip().isdigit() else 0, 100, said)

    def test_steps(self):
        for heads, kv, block in (8, 1, 0), (16, 1, 0), (32, 2, 0), (32, 8, 1), (8, 2, 1):
            for most in 8, 32:
                with self.subTest(heads=heads, kv=kv, most=most):
                    self.ask(HEADS=heads, KV=kv, MOST=most, WIDE=11, DOWN=10, BLOCK=block, GATED=1-block, NUMBERS=8-4*block)

    def test_chunks(self):
        for heads, kv in (8, 1), (16, 1), (32, 2):
            for tall in (16, 20, 60, 64) if heads == 8 else (20, 60):
                for window in 0, 2048:
                    with self.subTest(heads=heads, kv=kv, tall=tall, window=window):
                        self.ask(HEADS=heads, KV=kv, TALL=tall, WIDE=11, DOWN=10, WINDOW=window, TURNED=int(window > 0), BYTES_X=0)


if __name__ == '__main__':
    unittest.main()
