"""How the dense weights of the release get onto the cards. CPU only.

1. weight_shares.distribute between two simulated hosts, then card_weights._pin_projections, with the real shapes: the parts are the pages of
   dense_pages (Q_b, O_a and O_b in BFP4_B at 4,608 B, the head and the n-gram matrices in BFP8_B at 8,704 B). Every set of pages crosses
   once under its SHA-256, at the width that both hosts read from the configuration. The parts of every matrix are the pages of the host of
   its layer, each on one of the four cards. The matrix with Q_a, K and V stays in BFP8_B, the shared expert on card 1 of the owner is in
   BFP4_B, Q_b of the index in BF16. Bytes on each card and between the hosts.
2. Single layers from the source "official": attention_pages pages in BFP8_B instead, on both ranks at the width that they agree on.
3. The steps of 1, 6 and 8 rows with and without a draft on both ranks with these weights: every product reads a matrix of its own card with
   the right width, pitch, format and number of stripes.
4. What config/dense_pages.json lists of every layer."""
from collections import Counter
import copy
from dataclasses import replace
import json
import queue
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.link import HELLO, IDS
from rapidtt.spec import PRECISION
from rapidtt.v41 import bfp, dense_pages, attention_pages, release_weights, parallel, weight_shares
from rapidtt.v41.card_weights import Resident
from rapidtt.v41.executor import Step
from rapidtt.v41.reference_experts import names
from rapidtt.v41.weight_stream import DOWN, GATE, GROUPED, LINEAR, QUERY, SECOND
from tests import v41_graph
from tests.v41_graph import Census

PAGE = {4: 4608, 8: 8704, 16: 16384}
CAPTURE = '1797336477119820789-ld4-gram-9f26488de4'
# Bytes of the matrices on each card of a rank
PINS = ([1914306560, 2015150080], [1959997440, 2380718080])
# Bytes between the hosts, if Q_b, O_a and O_b were in BFP8_B and the head and the n-gram matrices in BF16
PLAIN_PAYLOAD = 3666421760
DIVIDED = ('attn_q_b.weight', 'attn_output_a.weight', 'attn_output_b.weight', 'engram_kv.weight')


def expected_bits(name):
    """Width of a pinned projection in the precision profiles of today."""
    if '.indexer.' in name:
        return 16
    if name == 'output.weight' or name.endswith(('.engram_kv.weight', '.attn_q_a.weight')):
        return 8
    return 4        # Q_b, O_a, O_b and the shared expert's Gate/Up/Down: BFP4_B


class Pair:
    """Two simulated hosts: blocking per-direction frames and the host rendezvous of weight_shares._exchange."""
    def __init__(self):
        self.inbox = [queue.Queue(), queue.Queue()]
        self.barrier = threading.Barrier(2, timeout=120)
        self.sent = Counter()
        self.frames = []


class Link:
    def __init__(self, pair, rank):
        self.pair, self.rank, self.device = pair, rank, None
        self.tt = NS(distributed_context_barrier=pair.barrier.wait, synchronize_device=lambda device: None,
                     release_trace=lambda device, tid: None)
        self.traces, self.buffers, self.free = {}, {}, []

    def send(self, kind, layer, count, data):
        payload = np.array(np.frombuffer(data, np.uint8) if isinstance(data, bytes) else data, copy=True)
        self.pair.sent[kind] += payload.nbytes
        self.pair.frames.append((self.rank, kind, payload.nbytes))
        self.pair.inbox[1-self.rank].put((kind, layer, count, payload))

    def recv(self, kind, layer, count, size):
        got = self.pair.inbox[self.rank].get(timeout=120)
        if got[:3] != (kind, layer, count) or got[3].nbytes != size:
            raise AssertionError(f'frame mismatch on rank {self.rank}: {got[:3]} {got[3].nbytes} != {kind, layer, count, size}')
        return got[3].tobytes() if kind == HELLO else got[3]

    def drained(self):
        pass


class Pages:
    """Synthetic dense page files with the real geometry: word 0 = (tensor tag << 20) | page, word 1 = width."""
    def __init__(self, src):
        self.tags = {n: i+1 for i, n in enumerate(sorted(src.tensors))}

    def tag(self, name, count):
        return (self.tags[name] << 20) | np.arange(count, dtype=np.uint32)

    def get(self, store, name, n, k):
        layer, role = store._resolve(name)
        if layer//20 != store.rank:
            raise ValueError(f'wrong dense owner: {name}')
        bits = store.bits(name)
        if bits == 8 and role not in ('head', 'engram', 'qa'):
            return bits, None
        count = n//32*(k//256 | 1)
        pages = np.zeros((count, PAGE[bits]//4), '<u4')
        pages[:, 0] = self.tag(name, count)
        pages[:, 1] = bits
        return bits, pages


class FakeFixed8:
    """attention_pages.Layer stand-in: BF16 pages of the right geometry (bfp.compress makes the real BFP8_B words)."""
    def __init__(self, layer, gamma, store):
        self.layer = layer

    @staticmethod
    def raw(tensor):
        n, k = tensor.shape
        count = n//32*(k//256 | 1)
        rng = np.random.default_rng(int(tensor.name.split('.')[1])*7+len(tensor.name))
        return (rng.integers(0, 2**16, (count, 4096), dtype=np.uint32) & 0x807f807f) | 0x3c003c00

    def pages(self, tensor):
        return self.raw(tensor)


def device(src):
    d = Resident.__new__(Resident)
    d.pinned, d.pin_bytes, d.dense, d.constants, d.chunked = {}, [0, 0], {}, {}, False
    d.store = src
    d.weight = lambda name: np.zeros(src.tensors[name].shape if name in src.tensors else 64, np.float32)
    d.recorded = {}
    ptrs = iter(range(1 << 16, 1 << 40, 1 << 16))

    def pin(card, pages):
        ptr = next(ptrs)
        d.recorded[card, ptr] = (pages.shape, pages.strides, np.array(pages[:, 0]), None)
        return ptr
    d.pin = pin
    return d


def read(src):
    def read(name, transient=False):
        if '.indexer.' in name:
            return np.zeros(src.tensors[name].shape, np.uint16)
        return b''
    return read


def preload_pair(src, pages, fixed=None, precision=PRECISION):
    """Both ranks: weight_shares.distribute through a simulated Fabric pair, then the real _pin_projections."""
    pair = Pair()
    devs = [device(src) for _ in range(2)]
    errors = []

    def run(rank):
        try:
            weight_shares.distribute(devs[rank], Link(pair, rank))
            devs[rank]._pin_projections(rank)
        except BaseException as exc:     # surface either host's failure
            errors.append((rank, exc))
            pair.barrier.abort()
    patches = [patch.object(dense_pages.Store, 'get', lambda store, name, n, k: pages.get(store, name, n, k)),
               patch.object(src, 'read', read(src)), patch.object(dense_pages, 'PRECISION', precision)]
    if fixed is not None:
        patches.append(patch.object(attention_pages, 'Layer', fixed))
    for p in patches:
        p.start()
    try:
        threads = [threading.Thread(target=run, args=(r,)) for r in (0, 1)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(600)
    finally:
        for p in reversed(patches):
            p.stop()
    if errors:
        raise errors[0][1]
    return devs, pair


def subset(src, keep):
    s = copy.copy(src)
    s.tensors = {n: t for n, t in src.tensors.items() if keep(n)}
    return s


class QuadPreload(unittest.TestCase):
    """1. Every matrix with its real shape, on both ranks."""
    @classmethod
    def setUpClass(cls):
        cls.src = release_weights.Store()
        cls.pages = Pages(cls.src)
        cls.devs, cls.pair = preload_pair(cls.src, cls.pages)

    def test_tp4_shards_are_the_stage_hosts_dense_pages_exactly_once(self):
        devs, src = self.devs, self.src
        seen = Counter()
        for name, tensor in src.tensors.items():
            split = parallel.partition(name)
            if not split or not name.endswith(DIVIDED + ('output.weight',)):
                continue
            n, k = tensor.shape
            bits, step = expected_bits(name), k//256 | 1
            words = []
            for rank, d in enumerate(devs):
                for card, key in ((0, name), (1, name+parallel.SUFFIX)):
                    stripes = split[2*rank+card]
                    if not stripes:
                        self.assertNotIn(key, d.pinned)
                        continue
                    c, cols, kk, ptr = d.pinned[key]
                    shape, strides, tags, _ = d.recorded[card, ptr]
                    self.assertEqual((c, kk, d.dense_bits[card, ptr]), (card, k, bits), key)
                    self.assertEqual(cols, n if card == 0 else stripes*32, key)        # logical N stays on c0
                    self.assertEqual(shape, (stripes*step, PAGE[bits]//4), key)
                    self.assertEqual(strides[0], PAGE[bits], key)
                    words.append(tags)
            np.testing.assert_array_equal(np.concatenate(words), self.pages.tag(name, n//32*step), name)
            role = 'output.weight' if name == 'output.weight' else name.split('.', 2)[-1]
            seen[role, bits, tuple(split)] += 1
        self.assertEqual(seen, Counter({('attn_q_b.weight', 4, parallel.QB_STRIPES): 40,
                                        ('attn_output_a.weight', 4, parallel.OA_STRIPES): 40,
                                        ('attn_output_b.weight', 4, parallel.OB_STRIPES): 40,
                                        ('engram_kv.weight', 8, parallel.ENGRAM_STRIPES): 1,
                                        ('engram_kv.weight', 8, parallel.LEAF_STRIPES): 1,
                                        ('output.weight', 8, parallel.VOCAB_STRIPES): 1}))
        self.assertEqual((parallel.QB_STRIPES, parallel.OA_STRIPES, parallel.OB_STRIPES, parallel.VOCAB_STRIPES, parallel.ENGRAM_STRIPES),
                         ((256,)*4, (64,)*4, (40,)*4, (1128, 1112, 944, 856), (200,)*4))

    def test_owner_only_dense_pins(self):
        for rank, d in enumerate(self.devs):
            got = Counter()
            for key, (card, n, k, ptr) in d.pinned.items():
                name = key.removesuffix(parallel.SUFFIX)
                if parallel.partition(name) and name.endswith(DIVIDED + ('output.weight',)):
                    continue
                bits = d.dense_bits[card, ptr]
                shape, strides, tags, _ = d.recorded[card, ptr]
                self.assertEqual(bits, expected_bits(name), key)
                self.assertEqual(strides[0], PAGE[bits], key)
                self.assertEqual(shape[0], n//32*(k//256 | 1), key)
                self.assertEqual(int(name.split('.')[1])//20, rank, key)
                got[name.split('.', 2)[-1], card, n//32, k, bits] += 1
            self.assertEqual(got, Counter({('attn_q_a.weight', 0, 56, 5120, 8): 20,
                                           ('indexer.attn_q_b.weight', 0, 128, 1280, 16): (3, 5)[rank],
                                           ('ffn_gate_shexp.weight', 1, 72, 5120, 4): 20,
                                           ('ffn_up_shexp.weight', 1, 72, 5120, 4): 20,
                                           ('ffn_down_shexp.weight', 1, 160, 2304, 4): 20}), rank)

    def test_pin_bytes_and_payload(self):
        for rank, d in enumerate(self.devs):
            total = [0, 0]
            for key, (card, n, k, ptr) in d.pinned.items():
                shape, strides, _, _ = d.recorded[card, ptr]
                total[card] += shape[0]*strides[0]
            self.assertEqual(d.pin_bytes, total)
        # the scatter: remote stripes x pages x pitch of every TP4 matrix, plus the 40 sink vectors, plus HELLO digests
        want = old = 0
        for name, tensor in self.src.tensors.items():
            split = parallel.partition(name)
            if not split:
                continue
            n, k = tensor.shape
            owner = 1 if name == 'output.weight' else int(name.split('.')[1])//20
            remote = sum(split[2:]) if owner == 0 else sum(split[:2])
            want += remote*(k//256 | 1)*PAGE[expected_bits(name)]
            old += remote*(k//256 | 1)*PAGE[8 if name.endswith(DIVIDED[:3]) else 16]
        sinks = 2*20*64*4
        index = 8*2560*1280*4                           # the queries that the cards of the other host compute
        for rank, d in enumerate(self.devs):
            self.assertEqual(set(d.tp_index),{f'blk.{l}.indexer.attn_q_b.weight' for l in
                             (2,8,14,20,24,28,32,36) if l//20!=rank})
            self.assertEqual(sum(row.nbytes for row in d.tp_index.values()),(5,3)[rank]*2560*1280*4)
        self.assertEqual(self.pair.sent[IDS], want+sinks+index)
        self.assertEqual(old+sinks, PLAIN_PAYLOAD)
        self.assertLess(want, 0.56*old)
        print(f'TP4 scatter payload {want+sinks} B + {index} B index (with plain formats {PLAIN_PAYLOAD} B), '
              f'{sum(1 for f in self.pair.frames if f[1] == IDS)} payload frames', flush=True)

    def test_no_tp4_pages_left_and_every_pin_unique(self):
        for d in self.devs:
            self.assertFalse(d.tp_segments)
            self.assertEqual(len(d.dense_bits), len(d.pinned))
            self.assertEqual(len(set(d.dense_bits)), len(d.recorded))


class Fallbacks(unittest.TestCase):
    """2. Official BFP8 pages for single layers of TP4 roles."""
    def setUp(self):
        self.src = release_weights.Store()
        self.pages = Pages(self.src)

    def test_tp4_roles_ship_fixed8_bfp8(self):
        keep = {'blk.1.attn_output_a.weight', 'blk.21.attn_output_b.weight', 'blk.2.attn_output_a.weight'}
        src = subset(self.src, lambda n: n in keep)
        value, source = dict(PRECISION.value), dict(PRECISION.source)
        for part, layer in (('attention.output_a', 1), ('attention.output_b', 21)):
            value[part] = tuple('bfp8' if l == layer else 'bfp4' for l in range(40))
            source[part] = tuple('official' if l == layer else 'dense_pages.json' for l in range(40))
        devs, pair = preload_pair(src, self.pages, fixed=FakeFixed8,
                                  precision=replace(PRECISION, value=value, source=source))
        for name in sorted(keep):
            n, k = src.tensors[name].shape
            bits = 4 if name == 'blk.2.attn_output_a.weight' else 8
            split = parallel.partition(name)
            shards = []
            for rank, d in enumerate(devs):
                for card, key in ((0, name), (1, name+parallel.SUFFIX)):
                    if not split[2*rank+card]:
                        continue
                    ptr = d.pinned[key][-1]
                    shape, strides, tags, full = d.recorded[card, ptr]
                    self.assertEqual((d.dense_bits[card, ptr], strides[0]), (bits, PAGE[bits]), key)
                    self.assertEqual(shape[0], split[2*rank+card]*(k//256 | 1))
                    shards.append(tags)
            if bits == 8:
                # both hosts hold the official attention_pages pages' BFP8_B words, split by output stripes, exactly once
                want = bfp.compress(np.ascontiguousarray(FakeFixed8.raw(src.tensors[name])), 8)
                np.testing.assert_array_equal(np.concatenate(shards), want[:, 0], name)
            else:
                np.testing.assert_array_equal(np.concatenate(shards), self.pages.tag(name, n//32*(k//256 | 1)))

class Recorded(Census):
    def const(self, data):
        t = super().const(data)
        if data.shape == (1, 80):
            t.words = data
        return t


def streams(g):
    """(reader, writer, compute, the job, circular buffers) of every dense product. A launch may have two of them, or one
    beside another operation; its buffers cannot be told apart then."""
    for fn, data, desc in g.ops:
        if fn is g.tt.generic_op:
            first = [i for i, k in enumerate(desc.kernels) if k.kernel_source.endswith('/v41_weight_stream_io.cpp')][::2]
            at = 0      # the tensors of a product: the rows, the table of its jobs if it has one, and the result
            for i in first:
                io = desc.kernels[i]
                only = dict(io.defines)['RAPIDTT_JOB_KNOWN'] == '1'          # its only job is in the program (weight_stream.py)
                jobs = io.common_runtime_args if only else data[at+1].words[0]
                at += 2 if only else 3
                yield *desc.kernels[i:i+3], jobs, desc.cbs if len(desc.kernels) == 3 else None


def pooled(g):
    """(Gate and Up, or Down; the three pins) of the shared expert's programs for six to eight rows (expert_shared.py)."""
    for fn, data, desc in g.ops:
        if fn is g.tt.generic_op and desc.kernels[0].kernel_source.endswith('/v41_expert_shared_io.cpp'):
            yield dict(desc.kernels[0].defines)['POOL_GU'] == '1', desc.kernels[0].runtime_args[0][0][4:7]


def stream_census(test, step, d, rank):
    seen, pages = Counter(), set()
    tt = step.queues[0].tt
    for g in step.queues:
        for io, writer, compute, jobs, cbs in streams(g):
            flags = dict(io.defines)
            m = io.compile_time_args[2]
            for idx in {GATE: [0, 1], DOWN: [2], SECOND: [1]}.get(m, [0]):
                key = g.card, int(jobs[idx])
                if key not in d.dense_bits:          # private DSA constants
                    test.assertEqual(flags['RAPIDTT_WEIGHT_PAGE'], '16384')
                    continue
                bits = d.dense_bits[key]
                n = int(flags['RAPIDTT_STRIPES'])
                k = io.compile_time_args[1]*256
                for kernel in (io, writer, compute):
                    test.assertEqual(dict(kernel.defines)['RAPIDTT_WEIGHT_PAGE'], str(PAGE[bits]))
                if cbs is not None:
                    cb = {f[0]: f[1:3] for formats in cbs for f in formats}
                    fmt = {4: tt.bfloat4_b, 8: tt.bfloat8_b}[bits]
                    for slot in (1, 4):
                        test.assertEqual(cb[slot], (fmt, PAGE[bits]//8))
                seen[g.card, m, n, k, bits] += 1
                pages.add(key)
        for gate, pins in pooled(g):
            for pin in pins[:2] if gate else pins[2:]:
                seen[(g.card, *((GATE, 72, 5120) if gate else (DOWN, 160, 2304)), d.dense_bits[g.card, pin])] += 1
                pages.add((g.card, pin))
    return seen, pages


def census_target(rank, predict):
    t = Counter()
    for c in (0, 1):
        t[c, SECOND, 256, 1280, 4] = 40           # Q_b: 16 heads per card, every layer, every card
        t[c, GROUPED, 64, 4096, 4] = 40           # O_a: two groups of eight heads
        t[c, SECOND, 40, 8192, 4] = 40            # O_b: a quarter of its columns
        t[c, LINEAR, 200, 6144, 8] = 1            # Engram KV of layer 1
        if predict:
            t[c, LINEAR, parallel.VOCAB_STRIPES[2*rank+c], 5120, 8] = 1
    t[1, LINEAR, 400, 6144, 8] = 5                # Engram KV of layer 14 on the leaves, in five bands
    t[0, QUERY, 56, 5120, 8] = 20                 # QKV.a (Q_a + KV) on the owner
    t[1, GATE, 72, 5120, 4] = 40                  # shared Gate/Up (one paired program, two pointers)
    t[1, DOWN, 160, 2304, 4] = 20                 # shared Down
    return t


class QuadSteps(unittest.TestCase):
    """3. Production Steps on the preloaded pins of both ranks."""
    @classmethod
    def setUpClass(cls):
        cls.devs = QuadPreload.devs if hasattr(QuadPreload, 'devs') else None
        if cls.devs is None:
            src = release_weights.Store()
            cls.devs, _ = preload_pair(src, Pages(src))

    def engine(self, rank, real):
        e = v41_graph.engine(rank)
        dev = e.storage.dev
        dev.pinned.update(real.pinned)
        dev.dense_bits.update(real.dense_bits)
        dev.shared = {l: tuple(dev.pinned[n][-1] for n in names(l, None)) for l in range(20*rank, 20*rank+20)}
        tt = dev.tt
        tt.CBFormatDescriptor = lambda *args: args
        tt.CBDescriptor = lambda size, cores, formats: formats
        return e

    def test_steps_read_their_own_pins(self):
        for rank in (0, 1):
            e = self.engine(rank, self.devs[rank])
            for b in (6, 1, 8):
                for predict in (True, False):
                    with self.subTest(b=b, predict=predict, rank=rank), patch('rapidtt.v41.executor.Graph', Recorded):
                        step = Step(e, b, 8, predict)
                        seen, pages = stream_census(self, step, self.devs[rank], rank)
                        self.assertEqual(seen, census_target(rank, predict))
                        step.close()


class Configuration(unittest.TestCase):
    """4. The list of the converted pages."""

    def test_pages_of_every_layer(self):
        cfg = json.loads((dense_pages.CONFIG/'dense_pages.json').read_text())
        self.assertEqual((cfg['directory'], cfg['damp']), ('dense_ldlq4/'+CAPTURE, 0.04))
        for layer in range(40):
            keys = set(cfg['layers'][str(layer)])
            want = {'qa.4', 'qa.8', 'qb.4', 'oa.4', 'ob.4', 'gate.4', 'up.4', 'down.4'}
            want |= {'engram.8'} if layer in (1, 14) else set()
            want |= {'head.8'} if layer == 39 else set()
            self.assertEqual(keys, want, layer)
            self.assertTrue(all(len(h) == 64 for h in cfg['layers'][str(layer)].values()))


if __name__ == '__main__':
    unittest.main()
