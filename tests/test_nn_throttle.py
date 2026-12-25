"""What the kernels of the models do when the firmware of a card asks for a third of the products (docs/measure.md): do their products take three times as long
then, and is every answer the same? One card: bin/rapidtt python -m tests.on_cards tests.test_nn_throttle"""
import os
import unittest

import numpy as np

from rapidtt.nn.launch import Launch
from rapidtt.nn.rows import everywhere
from rapidtt.nn.weights import pack, unpack
from tests import test_nn_attention, test_nn_chunk, test_nn_lookup, test_nn_matrix, test_nn_patches
from tests.on_cards import cards

SIMULATED = 'RAPIDTT_SIMULATED' in os.environ
DEEP, SUMS, COLUMNS = 13, 2 if SIMULATED else 40, 4
KINDS = {'nn_fpu, LoFi': (0, 'LoFi', 1, 'bfp4'), 'nn_fpu, HiFi2': (0, 'HiFi2', 2, 'bfp8'), 'nn_product, LoFi': (1, 'LoFi', 1, 'bfp4'),
         'nn_product, HiFi2': (1, 'HiFi2', 2, 'bfp8'), 'nn_products': (2, 'LoFi', 1, 'bfp4'), 'nn_products, fine': (3, 'HiFi2', 2, 'bfp8')}


def flag(cards, value):
    """What the firmware says to all cores: an odd number asks for a third."""
    p, spare = Launch(cards), everywhere(cards, 4)
    p.move('../../tests/nn_flag', p.all, 0, common=[value])
    p.run(spare, spare)


class Third(unittest.TestCase):
    def test_third(self):
        c = cards(trace_bytes=32 << 20)
        self.addCleanup(c.close)
        tt, grid, rng = c.tt, c.grid, np.random.default_rng(0)
        n, table = grid.x*grid.y, everywhere(c, 4)

        def put(values, format):
            tiles, shape = pack(values, format), (n*len(values), values.shape[1])
            memory = tt.create_sharded_memory_config(shape, tt.CoreGrid(y=grid.y, x=grid.x), tt.ShardStrategy.HEIGHT, orientation=tt.ShardOrientation.ROW_MAJOR)
            return tt.to_memory_config(c.tiles([np.tile(tiles, (n, 1))]*c.per_host, shape, format), memory), unpack(tiles, format, values.shape)

        a, b = rng.standard_normal((32, 32*DEEP), 'f'), rng.standard_normal((32*DEEP, 32*COLUMNS), 'f')
        x, left = put(a, 'bfp8')
        self.addCleanup(flag, c, 0)
        for name, (kind, fidelity, phases, format) in KINDS.items():
            (w, right), (y, _) = put(b, format), put(np.zeros((32, 32*COLUMNS), 'f'), 'bf16')
            work, first = SUMS*8*DEEP*COLUMNS*16*phases, None               # clocks that the FPU needs for it
            for value in 0, 1, 2, 0:                                        # an even number asks for nothing
                flag(c, value)
                p = Launch(c)
                for i, tensor in enumerate((x, w, y)):
                    p.shard(i, tensor)
                p.compute('../../tests/nn_throttle_compute', p.all, common=[table.buffer_address()], fidelity=fidelity, full=True, kind=kind, phases=phases,
                          deep=DEEP, sums=SUMS)
                p.run(x, w, y)
                clocks = np.concatenate([t.reshape(-1, 4)[:, 0] for t in c.read(table)])
                flag(c, 0)
                got = c.read(tt.to_memory_config(y, tt.DRAM_MEMORY_CONFIG))[0].reshape(n, 32, 32*COLUMNS)
                first = got if first is None else first
                np.testing.assert_array_equal(got, first)                   # to the bit
                print(f'{name:18s} flag {value}: {np.median(clocks)/work:.3f} times the clocks of the FPU ({clocks.min()} to {clocks.max()}, {work} for the products)',
                      flush=True)
                if not SIMULATED:
                    self.assertLess(abs(np.median(clocks)/work-(3 if value % 2 else 1)), .15)
            np.testing.assert_allclose(first[0], 8*left.astype('d') @ right, atol=.03*(8*left.astype('d') @ right).std())


class Slow:
    def setUp(self):
        super().setUp()
        flag(self.cards, 1)
        self.addCleanup(flag, self.cards, 0)


def slow(case, *tests):
    """Some tests of another file, while the firmware asks for less."""
    return type(f'Slow{case.__module__.split("_")[-1].title()}{case.__name__}', (Slow, case), {name: None for name in dir(case) if name[:5] == 'test_' and name not in tests})


SlowMatrixProducts = slow(test_nn_matrix.Products, 'test_bfp8', 'test_phases')
SlowChunks = slow(test_nn_chunk.Chunks, 'test_one_pass', 'test_formats', 'test_phases')
SlowStep = slow(test_nn_attention.Step, 'test_many', 'test_drafts')
SlowChunk = slow(test_nn_attention.Chunk, 'test_parts')
SlowPrograms = slow(test_nn_patches.Programs, 'test_start', 'test_layer', 'test_attend', 'test_end')
SlowLookup = slow(test_nn_lookup.Step, 'test_qwen4', 'test_qwen4_chunks', 'test_fidelity')


if __name__ == '__main__':
    unittest.main()
