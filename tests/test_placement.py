"""The calibration that the expert planner starts from: one kind of file, and what is no such file. And the RAM of a host beside its experts."""
from contextlib import redirect_stderr
from dataclasses import replace
import io
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt import placement, serve_worker
from rapidtt.placement import for_kv, load_calibration
from rapidtt.spec import MACHINE


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory()))/'calibration.npz'

    def test_counts_and_routes(self):
        counts, routes = np.ones((40, 384), np.int64), np.tile(np.arange(6, dtype=np.uint16), (3, 40, 1))
        np.savez(self.path, counts=counts, routes=routes)
        for got, want in zip(load_calibration(self.path), (counts, routes), strict=True):
            np.testing.assert_array_equal(got, want)
            self.assertEqual(got.dtype, want.dtype)

    def test_none_yet(self):
        counts, routes = load_calibration(None)
        self.assertEqual((counts.shape, counts.any(), routes.shape), ((40, 384), False, (0, 40, 6)))

    def test_reject_malformed_files(self):
        valid, counts = np.tile(np.arange(6), (1, 40, 1)), np.ones((40, 384), np.int64)
        routes = [valid[0], valid[:, :39], valid[:, :, :5], valid.astype(float),
                  valid.astype(object), valid-1, valid+379, np.zeros_like(valid)]
        for fields in [dict(counts=counts, routes=rows) for rows in routes]+[
                dict(routes=valid), dict(counts=counts), dict(counts=counts, routes=valid, pairs=counts),
                *(dict(counts=c, routes=valid) for c in (counts-2, counts[1:], counts.astype('i4')))]:
            np.savez(self.path, **fields)
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                load_calibration(self.path)

    def test_kv_that_leaves_the_cards(self):
        """It gets what is asked for, or what a full host has left."""
        self.assertEqual([for_kv(16, 4, free) for free in (100, 24, 17.5, 6)], [16, 16, 9.5, 0])

    def test_two_hosts_agree_on_it(self):
        """By the description of the machine and the experts that both have in RAM. What is free only counts where there is no other host."""
        def gets(ranks, ram_gib, *experts, free=100, own=0, processes=1):
            ours = NS(kv_offload_gb=16, radix_snapshot_gb=4, experts_in_ram=[b << 30 for b in experts])
            with patch.multiple(serve_worker, MACHINE=replace(MACHINE, ram_gib=ram_gib, processes=processes), LAYOUT=NS(ranks=ranks)), \
                    patch.multiple('rapidtt.placement', host_free=lambda: free << 30, host_taken=lambda: dict(own=own)), redirect_stderr(io.StringIO()):
                return serve_worker._offload(ours, None, False)
        # Each keeps 9 GiB for itself, 4 for the snapshots and 4 that stay free.
        self.assertEqual([gets(2, 122, 17, 24), gets(2, 58, 17, 24, free=1), gets(2, 58, 27, 31), gets(2, 58, 48, 52)], [16, 16, 10, 0])
        self.assertEqual(gets(2, 116, 27, 31, processes=2), 10)                 # two ranks on one host
        self.assertEqual([gets(1, 122, 100, free=30, own=112), gets(1, 122, 84, free=14, own=90), gets(1, 58, free=60, own=40)], [2, 6, 10])

    def test_two_hosts_give_the_same(self):
        """On nn/ the host with less room says how much."""
        asked = NS(kv_offload_gb=16., radix_snapshot_gb=4., experts_in_ram=())
        for free, other, on_nn, ranks, want in ((100, 16, True, 2, 16), (13, 16, True, 2, 5), (100, 3.5, True, 2, 3.5), (17.5, 0, True, 1, 9.5)):
            link = NS(both=lambda layer, count, words: (words, struct.pack('<f', other)))
            with (patch.object(placement, 'host_free', lambda: free*(1 << 30)), patch.object(serve_worker, 'LAYOUT', NS(ranks=ranks)),
                  redirect_stderr(io.StringIO())):
                self.assertEqual(serve_worker._offload(asked, link, on_nn), want)


if __name__ == '__main__':
    unittest.main()
