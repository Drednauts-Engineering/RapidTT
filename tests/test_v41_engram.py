"""The caches of the n-gram rows (engram.py, native/engram.cpp). The card here is a model of kernels/v41_engram_gather.cpp: it does what the commands of a step say, and every token has
to get its own rows, whatever has left the caches before, and whichever program runs first."""
from ctypes import POINTER, c_uint16, cast
import os
from threading import Event
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.images import FIRST
from rapidtt.spec.ngram import Hash
from rapidtt.v41 import engram
from rapidtt.v41.engram import Engram
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.reference_model import engram_ids

LAYERS = 1, 14
# A small table of 48 x 257 rows. 24 of its 257-row parts belong to each layer.
HASH = Hash(list(range(128)), 0, dict.fromkeys(LAYERS, [1, 2, 4, 8]), dict.fromkeys(LAYERS, [257]*24),
            {l: [257*(24*i+j) for j in range(24)] for i, l in enumerate(LAYERS)})
ROWS = 48*257


def row(key):
    """BF16 words that no two rows share."""
    words = np.arange(256, dtype=np.uint16)+0x3f80
    words[:2] = key//257, key % 257
    return words


def reader(log=(), before=lambda: 0):
    """What reads rows of this table. log: gets the keys of every read. before: is called first, and may give an error."""
    def read(fd, keys, places, count, limit, out):
        if error := before():
            return error
        table = cast(out, POINTER(c_uint16))
        keys = keys[:count]
        for key, place in zip(keys, places[:count]):
            np.ctypeslib.as_array(cast(table, POINTER(c_uint16*256))[place])[:] = row(key)
        if isinstance(log, list):
            log.append(keys)
        return 0
    return engram._READ(read)


def no_file(store):
    return os.open(os.devnull, os.O_RDONLY)


class Card:
    """TT-NN with one card."""
    uint32, bfloat16, float32, ROW_MAJOR_LAYOUT = 'u', 'b', 'f', 'rm'
    Shape, TensorSpec = tuple, staticmethod(lambda shape, dtype, layout: shape)

    def __init__(self):
        self.buffers = {}

    def empty(self, shape, dtype, layout, device):
        address, page = 4096*(len(self.buffers)+1), shape[1]*(2 if dtype == 'b' else 4)
        t = NS(shape=tuple(shape), dtype=dtype, words=np.zeros((shape[0], page//2), np.uint16), buffer_address=lambda: address, buffer_page_size=lambda: page)
        self.buffers[address] = t
        return t

    def host_tensor_from_bytes(self, data, spec):
        words = data.view(np.uint32).reshape(spec)
        return NS(to_numpy=lambda: words)

    def copy_host_to_device_tensor(self, host, t):
        t.words[:] = host.to_numpy().view(np.uint16).reshape(t.words.shape)

    def gather(self, commands, cache, out):
        """One run of the program: its cores read and write in any order."""
        words = commands.words.view(np.uint32).reshape(-1, 2)
        fills = {int(w >> 16)-1: self.buffers[int(a)].words[w & 0xffff].copy() for a, w in words if w >> 16}
        assert len(fills) == np.count_nonzero(words[:, 1] >> 16) and not {int(w) for a, w in words if a == cache.buffer_address()} & set(fills)
        out[:] = [self.buffers[int(a)].words[w & 0xffff] for a, w in words]
        for place, data in fills.items():
            cache.words[place] = data


class Plan(Graph):
    def op(self, name, tensors, **kwargs):
        self.ops.append((name, tensors, kwargs))


class Caches(unittest.TestCase):
    def make(self, rows=None, host_rows=4096, read=None):
        for name, value in dict(_ROWS=rows or engram._ROWS, _HOST_ROWS=host_rows, _reader=lambda: read or reader(), direct=no_file).items():
            self.enterContext(patch.object(engram, name, value))
        self.card = Card()
        store = NS(ngram=HASH, engram=dict(rows=ROWS))
        e = Engram(Storage(NS(tt=self.card, cards=[NS(), None], store=store), 0, 32))
        self.addCleanup(e.close)
        return e

    def graph(self, e, batch):
        g = Plan(e.storage, 0, batch, [])
        for layer in LAYERS:
            out = e.output(g, layer)
            self.assertEqual((out.shape, out.dtype), ((batch, 6144), 'b'))
        return g

    def step(self, e, graphs, histories, order=None, apart=False):
        """A step, and what its programs make of it. order: of the graphs, each with its two programs. apart: the layers get their rows one after the other."""
        e.begin_step(histories)
        first, todo = 0, []
        for g in graphs:
            for layers in [[l] for l in LAYERS] if apart else [LAYERS]:
                e.stage(g, layers, first)
            todo.append((g, first))
            first += g.batch
        for i in order if order is not None else range(len(graphs)):
            g, first = todo[i]
            for (_, (commands, cache, _), _), layer in zip(g.ops, LAYERS, strict=True):
                out = np.empty((g.batch*24, 256), np.uint16)
                self.card.gather(commands, cache, out)
                want = [row(k) for h in histories[first:first+g.batch] for k in engram_ids(HASH, layer, h)]
                np.testing.assert_array_equal(out, np.stack(want))

    def test_random_steps(self):
        """Steps of several graphs, tokens of short texts and of images among them, with caches that hold little more than one step."""
        e, rng = self.make(1700, 1600), np.random.default_rng(1214)
        graphs = {n: self.graph(e, n) for n in (1, 6, 8)}
        old, needed = [1, 2, 3, 4], 0
        for n in range(400):
            some = rng.permutation([1, 6, 8])[:rng.integers(1, 4)]
            histories = []
            for _ in range(sum(some)):
                token = int(rng.integers(128)) if rng.random() < .6 else old[rng.integers(len(old))]
                old.append(token)
                at = rng.integers(max(1, len(old)-3), len(old)+1) if rng.random() < .5 else rng.integers(1, len(old)+1)
                h = old[max(0, at-rng.integers(1, 5)):at]
                histories.append([FIRST+7, *h[1:]] if rng.random() < .1 else h)
            if rng.random() < .3:
                (e.warm if rng.random() < .5 else e.prefetch)(histories[:2])
            if rng.random() < .1:                               # a step that never comes
                e.begin_step([[int(t)] for t in rng.integers(128, size=8)])
            self.step(e, [graphs[int(k)] for k in some], histories, rng.permutation(len(some)), rng.random() < .5)
            needed += len(histories)*48
        s = e.stats()
        self.assertEqual(s['hits']+s['misses']+s['coalesced'], needed)
        self.assertEqual((s['rows'], s['index_bytes'], s['row_bytes']), (1700, needed*8, s['misses']*512))
        self.assertGreater(min(s['hits'], s['coalesced'], s['evictions'], s['host_hits'], s['host_misses']), 500)

    def test_the_read_begins_at_once_and_every_row_is_read_once(self):
        begun, go_on, log = Event(), Event(), []

        def wait():
            begun.set()
            return 0 if go_on.wait(5) else 1
        e = self.make(read=reader(log, wait))
        g, histories = self.graph(e, 2), [[1, 2, 3, 4]]*2
        e.begin_step(histories)
        self.assertTrue(begun.wait(5))                          # and begin_step() has returned
        go_on.set()
        self.step(e, [g], histories)
        self.step(e, [g], histories)
        self.assertEqual([sorted(keys) for keys in log], [sorted(engram_ids(HASH, l, histories[0])) for l in LAYERS])
        self.assertEqual({k: e.stats()[k] for k in ('hits', 'misses', 'coalesced', 'host_misses')}, dict(hits=96, misses=48, coalesced=48, host_misses=48))

    def test_the_first_layer_does_not_wait_for_the_rows_of_the_second(self):
        """The cards begin the first one meanwhile (Step.execute). Nor does it if it needs none itself."""
        ways, go_on = [0], Event()

        def wait():
            ways[0] += 1
            return 0 if ways[0] % 2 or go_on.wait(5) else 1
        e = self.make(read=reader(before=wait))
        g = self.graph(e, 1)
        e.begin_step([[1, 2, 3, 4]])
        e.stage(g, LAYERS[:1])
        self.assertEqual((g.locals['engram.upload', LAYERS[0]].words[:, :2].tolist(), g.locals['engram.upload', LAYERS[1]].words.any()),
                         ([row(k)[:2].tolist() for k in engram_ids(HASH, LAYERS[0], [1, 2, 3, 4])], False))
        go_on.set()
        e.stage(g, LAYERS[1:])
        self.assertEqual(g.locals['engram.upload', LAYERS[1]].words[:, :2].tolist(), [row(k)[:2].tolist() for k in engram_ids(HASH, LAYERS[1], [1, 2, 3, 4])])

    def test_rows_that_were_read_ahead(self):
        log = []
        e = self.make(read=reader(log))
        g = self.graph(e, 1)
        e.warm([[3, 4, 9, 20]])
        self.step(e, [g], [[3, 4, 9, 20]])
        self.assertEqual(sorted(k for keys in log for k in keys), sorted(k for l in LAYERS for k in engram_ids(HASH, l, [3, 4, 9, 20])))
        e.warm([[3, 4, 9, 20]])                                 # the card has them now
        self.assertEqual((len(log), e.stats()['host_hits']), (2, 48))

    def test_an_error_of_the_file(self):
        errors = [-3, -5, 0]
        e = self.make(read=reader(before=lambda: errors.pop(0) if errors else 0))
        g = self.graph(e, 1)
        self.step_fails(e, g, ValueError, 'short Engram read')
        e.warm([[1]])                                           # says nothing
        self.assertEqual((errors, e.stats()['rows']), ([0], 0))
        self.step(e, [g], [[1]])                                # and nobody takes a row that never came
        self.step(e, [g], [[1]])
        errors[:] = 0, -3
        e.begin_step([[2]])
        e.stage(g, LAYERS[:1])                                  # the rows of this layer have come
        with self.assertRaisesRegex(ValueError, 'short Engram read'):
            e.stage(g, LAYERS[1:])
        self.step(e, [g], [[2]])

    def step_fails(self, e, g, error, words):
        e.begin_step([[1]])
        with self.assertRaisesRegex(error, words):
            e.stage(g)

    def test_a_cache_that_is_too_small(self):
        e = self.make(47)
        self.step_fails(e, self.graph(e, 1), ValueError, 'more Engram rows than a cache has')

    def test_a_full_step(self):
        """32 different tokens in two graphs fit into what the device has left for uploads."""
        e = self.make()
        graphs = [self.graph(e, 17), self.graph(e, 15)]
        self.step(e, graphs, [[i] for i in range(1, 33)])
        self.assertEqual(e.stats()['misses'], 2*32*24)
        self.assertLess(sum(t.words.nbytes for t in self.card.buffers.values()), 32 << 20)


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device')
class DeviceEngramTests(unittest.TestCase):
    def test_cold_reverse_order_then_mixed_and_hit_replays(self):
        import ttnn as tt
        device = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        self.addCleanup(tt.close_mesh_device, device)
        self.enterContext(patch.multiple(engram, _reader=reader, direct=no_file))
        dev = NS(tt=tt, cards=[device], store=NS(ngram=HASH, engram=dict(rows=ROWS)))
        storage = Storage(dev, 0, 3)
        self.addCleanup(storage.close)
        e = Engram(storage)
        self.addCleanup(e.close)
        graphs = [Graph(storage, 0, n, []) for n in (2, 1)]
        outputs = {}
        for g in graphs:
            self.addCleanup(g.close)
            for layer in LAYERS:
                outputs[g, layer] = e.output(g, layer)
        for histories in ([[1], [1], [1]], [[1, 2, 3, 4], [1], [1, 2, 3, 4]], [[1], [1, 2, 3, 4], [1]]):
            groups = [(graphs[0], histories[:2]), (graphs[1], histories[2:])]
            e.begin_step(histories)
            for i, (g, tokens) in enumerate(groups):
                e.stage(g, first=2*i)
            for g, tokens in reversed(groups):
                if g.trace is None:
                    for fn, tensors, desc in g.ops:
                        fn(tensors, desc)
                    g.capture()
                else:
                    tt.execute_trace(device, g.trace, blocking=False)
                for layer in LAYERS:
                    words = np.stack([row(k) for history in tokens for k in engram_ids(HASH, layer, history)])
                    expected = (words.astype(np.uint32) << 16).view(np.float32).reshape(g.batch, -1)
                    actual = tt.to_dtype(outputs[g, layer].cpu(), tt.float32).to_numpy()
                    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
