"""The store of the converted draft weights: which files it accepts, and what a card gets of them."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

import numpy as np

from rapidtt.spec import HUB, LEAF, MODEL
from rapidtt.spec.machine import Place
from rapidtt.v41 import draft, draft_experts, draft_converted
from rapidtt.v41.draft_formats import FORMATS

LAYERS, EXPERTS = len(MODEL.draft.layers), draft_experts.EXPERTS
PITCH = 4                   # words of a page here


def write(folder, bits=2, **index):
    """A store with one page for each matrix of an expert, which holds its number, and two dense matrices. Returns the settings."""
    layers = {}
    for layer in range(LAYERS):
        pages = np.arange(3*EXPERTS, dtype=np.uint32).repeat(PITCH) + 1000*layer
        pages.tofile(folder/f'L{layer}.bin')
        layers[layer] = {e: dict(gu=bits, dn=bits, file=f'L{layer}.bin', words=[[(3*e+i)*PITCH, PITCH, PITCH] for i in range(3)])
                         for e in range(EXPERTS)}
    np.arange(6*PITCH, dtype=np.uint32).tofile(folder/'dense.bin')
    dense = {'head': dict(bits=4, file='dense.bin', words=[[0, PITCH, PITCH], [PITCH, 2*PITCH, PITCH]]),
             'mtp.0.attn.wq_b.weight': dict(bits=4, file='elsewhere.bin', words=[[0, PITCH, PITCH]])}
    (folder/'store.json').write_text(json.dumps(dict(version=1, layers=layers, dense=dense, **index)))
    return settings(folder)


def settings(folder):
    return dict(store=Place(folder, 'test'), files={
        p.name: [p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()] for p in folder.iterdir()})


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_pages(self):
        store = draft_converted.Store(write(self.folder))
        self.assertEqual(store.formats(1), dict.fromkeys(range(EXPERTS), (2, 2)))
        self.assertEqual([p.tolist() for p in store.pages(1, 5)], [[[1015+i]*PITCH] for i in range(3)])
        np.testing.assert_array_equal(store.dense_pages('head', 4), np.arange(3*PITCH).reshape(3, PITCH))
        for name, bits in ('head', 8), ('tail', 4):
            with self.subTest(name=name, bits=bits), self.assertRaisesRegex(ValueError, f'no {name} in {bits} bits'):
                store.dense_pages(name, bits)
        with self.assertRaisesRegex(ValueError, 'does not name'):
            store.dense_pages('mtp.0.attn.wq_b.weight', 4)

    def test_every_file_is_checked_first(self):
        pinned, path = write(self.folder), self.folder/'L2.bin'
        data = path.read_bytes()
        for changed, error in ((data[:-1]+b'x', 'SHA-256'), (data+b'x', 'bytes instead of')):
            path.write_bytes(changed)
            with self.subTest(error), self.assertRaisesRegex(ValueError, error):
                draft_converted.Store(pinned)
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            draft_converted.Store(pinned)

    def test_other_stores_are_refused(self):
        for index in dict(xrot=1), dict(version=2), dict(layers={}):
            write(self.folder)
            path = self.folder/'store.json'
            path.write_text(json.dumps(json.loads(path.read_text()) | index))
            with self.subTest(index), self.assertRaisesRegex(ValueError, 'does not hold the experts'):
                draft_converted.Store(settings(self.folder))

    def bank(self, layer, card, **index):
        dev = draft._Device.__new__(draft._Device)
        dev.store, self.pins = draft_converted.Store(write(self.folder, **index)), []
        dev.cards, dev.tt = ['hub', 'leaf'], NS(synchronize_device=lambda card: None)
        dev.pin = lambda card, words: self.pins.append((card, int(words[0, 0]))) or 64*len(self.pins)
        return dev.bank(layer, card)

    def test_a_card_gets_its_experts(self):
        for card in (HUB, LEAF):
            with self.subTest(card=card):
                bank, mine = self.bank(1, card), draft_experts.owned(card)
                self.assertEqual(self.pins, [(card, 1000+3*e+i) for e in mine for i in range(3)])
                np.testing.assert_array_equal(bank[mine, :3], 64*np.arange(1, 3*len(mine)+1).reshape(-1, 3))
                self.assertEqual(set(bank[mine, 3]), {FORMATS['experts'] | FORMATS['experts'] << 8})
                other = draft_experts.owned(LEAF if card == HUB else HUB)
                np.testing.assert_array_equal(bank[other], [[0, 0, 0, draft_experts.REMOTE]]*len(other))
        with self.assertRaisesRegex(ValueError, 'not stored in 2 bits'):
            self.bank(1, HUB, bits=4)


if __name__ == '__main__':
    unittest.main()
