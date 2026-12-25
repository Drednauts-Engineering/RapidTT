"""The engine that serves, without cards: what its buffers cost, and who reads the keys of the index."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from rapidtt.spec import LAYOUT
from rapidtt.v41 import kv_plan
from rapidtt.v41.executor import Step
from rapidtt.v41.kv_plan import KEY_RING, LONG_CONTEXT, reserve_bytes
from tests.v41_graph import Census, engine


class ReserveTests(TestCase):
    def test_smaller_slots(self):
        """Fewer positions in all free GDDR on both hosts."""
        self.addCleanup(kv_plan.configure)
        whole = [kv_plan.kv_bytes(rank, 0) for rank in (0, 1)]
        for slots, positions in ((8, 64 << 10), (4, 128 << 10), (8, 32 << 10)):
            kv_plan.configure(slots, positions)
            for rank in (0, 1):
                self.assertLess(kv_plan.kv_bytes(rank, 0), whole[rank]-(400 << 20))

    def test_widths(self):
        # The FP32 keys are a short ring. The scans read the tiles.
        for rank, planes in enumerate((3840, 2560)):
            self.assertEqual(reserve_bytes(rank, LONG_CONTEXT, direct=True), (planes+768) << 20)
            for width in range(1, 33):
                self.assertEqual(reserve_bytes(rank, 2048, direct=True, width=width), 2304 << 20)
                self.assertEqual(reserve_bytes(rank, LONG_CONTEXT, width=width), (planes+2816) << 20)
                amount = reserve_bytes(rank, LONG_CONTEXT, direct=True, width=width)
                self.assertEqual(amount, (planes + (832 if rank == 1 and width > 24 else 768)) << 20)
        for width in (0, 33, 1.5, True, None):
            with self.assertRaises(ValueError):
                reserve_bytes(0, LONG_CONTEXT, direct=True, width=width)

    def test_key_consumers(self):
        """The FP32 keys go into a ring that only the refresh of the tiles reads. The scans read the tiles."""
        for rank, sources in enumerate(((2, 8, 14), (20,))):
            e = engine(rank)
            with patch('rapidtt.v41.executor.Graph', Census):
                step = Step(e, 6, 8, True)
            g = step.queues[0]

            def uses(name):
                buf = g.pages[name]
                return [(Path(op.kernels[0].kernel_source).stem, i) for fn, tensors, op in g.ops
                        if fn is g.tt.generic_op for i, tensor in enumerate(tensors) if tensor is buf]

            for source in sources:
                self.assertEqual(g.pages[f'attn.keys.{source}'].shape, (KEY_RING, 128))
                self.assertEqual(uses(f'attn.keys.{source}'), [('v41_compressor_io', 3), ('v41_index_keys_io', 1)])
                # The four later lookups of the decoder read the blocks that were copied out for all of them.
                self.assertEqual(uses(f'attn.tiles.{source}'), [('v41_index_keys_io', 2), ('v41_index_score_io', 3)]
                                 + [('v41_index_blocks_keys', 1)]*rank)
            step.close()

    def test_socket_credit(self):
        """The routes of the draft, five rows of a table, or eight pages of a payload are on their way without a wait. Of the logits four.
        They alone have a socket between the hosts: what else a step sends goes straight into the memory of the other card."""
        edges = engine(0).edges
        self.assertEqual(list(edges.host), [(1-LAYOUT.head_rank, 2048)])
        sizes = [call.args[1] for call in edges.tt.SocketMemoryConfig.call_args_list]
        self.assertCountEqual(sizes, [8*128]*2 + [8*2048]*2 + [4*2048])
