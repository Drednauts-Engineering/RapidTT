"""kvcut (DS004): the sources keep FP32 index keys only in a ring.

The tile refresh (index_keys) is the only reader of attn.keys.*, and it reads
rows [panel*32, visible) of the panels a step touches. The ring must still hold
the newest version of each such row.
"""
import unittest

import numpy as np

from rapidtt.v41.compressor import key
from rapidtt.v41.executor import controls
from rapidtt.v41.index_keys import append
from rapidtt.v41.kv_plan import KEY_RING, LONG_CONTEXT, plan
from tests.test_v41_index_score import score_graph


def defines(desc):
    return {k: v for kernel in desc.kernels for k, v in kernel.defines}


def walk(ring, steps, seed=1017, restart=0.002):
    """Replay committed-prefix verification steps; return the first stale ring read or None."""
    rng = np.random.default_rng(seed)
    full, rows = {}, {}
    committed, request = 0, 0
    for step in range(steps):
        if rng.random() < restart:
            committed, request = 0, request+1
        b = int(rng.integers(1, 33))
        if committed+b > LONG_CONTEXT:
            committed, request = 0, request+1
        spec = plan(2, b)
        ctrl = controls(range(committed, committed+b), [0]*b, LONG_CONTEXT)
        for r in spec.rows(ctrl):
            if r.append is not None:
                stamp = (request, step)
                full[r.append] = stamp
                rows[r.append % ring] = (r.append, stamp)
        # v41_index_keys_io: first = pos/ratio, visible = (pos+batch)/ratio.
        first, visible = committed//2, (committed+b)//2
        for panel in range(first//32, (visible-1)//32+1 if visible else 0):
            for k in range(panel*32, min(visible, panel*32+32)):
                if full.get(k, (None,))[0] != request or rows.get(k % ring) != (k, full[k]):
                    return step, k
        committed += int(rng.integers(1, b+1))  # at least the first row is accepted
    return None


class KeyRingTests(unittest.TestCase):
    def test_ring_holds_every_row_a_tile_refresh_reads(self):
        self.assertIsNone(walk(KEY_RING, 20000))
        self.assertIsNone(walk(64, 20000, seed=7))
        # The replay is able to see a too-short ring.
        self.assertIsNotNone(walk(32, 2000))

    def test_programs_address_the_ring(self):
        for layer in (2, 8, 14, 20):
            for batch in (1, 6, 32):
                spec = plan(layer, batch)
                g = score_graph(spec, 1)
                g.layer = layer
                g.weights[f'blk.{layer}.indexer.k_norm.weight'] = g.empty(1, 1024)
                keys, tiles = g.empty(KEY_RING, 128), g.empty(*spec.tiles_shape)
                key(g, g.empty(batch, 128), keys, spec.key_config)
                append(g, keys, tiles, spec.key_config)
                for (_, tensors, desc), i in zip(g.ops, (3, 1), strict=True):
                    self.assertIs(tensors[i], keys)
                    self.assertEqual(defines(desc)['RAPIDTT_KEY_RING'], str(KEY_RING))
                with self.assertRaises(ValueError):
                    key(g, g.empty(batch, 128), g.empty(spec.capacity, 128), spec.key_config)


if __name__ == '__main__':
    unittest.main()
