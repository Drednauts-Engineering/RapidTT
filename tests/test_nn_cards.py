"""The cards as one mesh (nn/cards.py): with bin/rapidtt python -m tests.on_cards tests.test_nn_cards [--cards 2], on the four cards of two
hosts, and with tools/sim 1, 2 or 4."""
import unittest

from tests.nn_cards import check
from tests.on_cards import cards


class Mesh(unittest.TestCase):
    def test_what_it_must_do(self):
        mesh = cards(trace_bytes=32 << 20)
        self.addCleanup(mesh.close)
        check(self, mesh)
