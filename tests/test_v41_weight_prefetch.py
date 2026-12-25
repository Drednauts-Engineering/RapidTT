"""Products that find some of their weights in L1 give the same words as those that read all of them (rapidtt/v41/weight_prefetch.py).

    python3 -B -m unittest tests.test_v41_weight_prefetch.Steps
    tools/sim 1 -m unittest tests.test_v41_weight_prefetch.Same tests.test_v41_weight_prefetch.Shared
    bin/rapidtt python -m tests.on_cards tests.test_v41_weight_prefetch.Time                         # how long they take with all of them there, half of them and none
"""
from collections import Counter
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.spec import HUB, LAYOUT, MODEL
from rapidtt.v41 import chunk_run, expert_router, kv_plan, reference_experts, expert_shared, weight_prefetch, weight_stream, expert_products, parallel, l1_slab
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.weight_stream import OA_CARD, OB_CARD, QB_CARD, QKV
from tests import on_cards, v41_small, test_v41_step_l1 as audit
from tools import measure

BITS = {QKV[0]: 8, QB_CARD: 4, OA_CARD: 4, OB_CARD: 4}
ROUTER = weight_prefetch.ROUTER
NAMES = dict(zip((*BITS, ROUTER), ('Q_a', 'Q_b', 'O_a', 'O_b', 'the router')))
ROLES = {dims: role for role, dims in weight_prefetch.ROLES}
NEAR = 3                            # a layer that finds the input of Q_a in L1. Layer 0 does not, and its Q_a has other cores
LAYERS = 0, NEAR, MODEL.depth//2    # of the hub of rank 0, and of the other host's: Q_b has other cores on the owner than on the other cards
CASES = [(dims, layer) for dims in NAMES for layer in {QB_CARD: LAYERS[::2], QKV[0]: LAYERS[:2]}.get(dims, LAYERS[:1])]


@unittest.skipUnless(LAYOUT.shards == 4, 'the parts of four cards')
class Case(unittest.TestCase):
    def setUp(self):
        self.cards = on_cards.cards(trace_bytes=32 << 20)
        self.addCleanup(self.cards.close)
        tt, card = self.tt, self.card = self.cards.tt, self.cards.mesh
        self.pinned, bits = {}, {}
        box = weight_stream.allocate_expert_mailbox(tt, card)
        self.keep = [box]
        for dims, wide in BITS.items():
            (n, k), role = dims[:2], ROLES[dims]
            self.keep.append(weight_stream.place(tt, card, v41_small.pages(role, n, k, wide)))
            at = self.keep[-1].buffer_address()
            self.pinned.update({f'blk.{layer}.{role}': (HUB, n, k, at) for layer in LAYERS})
            bits[HUB, at] = wide
        rng = np.random.default_rng(34)
        router = {ROLES[ROUTER]: rng.standard_normal(ROUTER, 'f')*.05, 'exp_probs_b.bias': rng.standard_normal((1, ROUTER[0]), 'f')*.1}         # of every layer
        dev = NS(tt=tt, cards=[card]*2, expert_mailboxes=[box]*2, pinned=self.pinned, dense_bits=bits, weight=lambda name: router[name.split('.', 2)[2]])
        self.storage = Storage(dev, 0, kv_plan.SLOTS)
        self.addCleanup(self.storage.close)
        g = Graph(self.storage, HUB, 6, [])
        self.slab, _ = parallel._slab(g), l1_slab.slab(g)
        self.turbo = g.weights['slab.l1']
        on_cards.soil(self.cards)

    def made(self, dims, rows, layer=0):
        """A graph with the product, the tensors that get its input, and those with its results."""
        g = Graph(self.storage, HUB, rows, [])
        self.addCleanup(g.close)
        g.layer, g.router_sends, tt = layer, True, self.tt
        if dims == ROUTER:
            x, info, g.next_router = g.empty(rows, MODEL.hidden), g.empty(rows, 32), self.turbo.buffer_address()
            return g, lambda: expert_router.route(g, x, info, 'sends'), [self.turbo], [info]
        ptr = self.pinned[f'blk.{layer}.{ROLES[dims]}'][-1]
        jobs, box = parallel._jobs(g, (ptr if dims != OB_CARD and dims != QB_CARD else 0, ptr, 0)), self.keep[0].buffer_address()
        middle = lambda dims: g.buffer(('middle', dims), *weight_stream.midtile_shape(dims, 8, parallel.PITCH), tt.bfloat16)             # noqa: E731
        if dims == QKV[0]:
            merged, y, x = g.empty(rows, 34560), middle(dims), g.bf16(rows, 5120)
            return (g, lambda: parallel._project(g, dims, x, jobs, y, ptr, box, parallel.PITCH, merged, qa=self.turbo.buffer_address() if layer == NEAR else 0),
                    [self.turbo if layer == NEAR else x], [merged, y])
        if dims == QB_CARD:
            x, y, how = middle(QKV[0]), g.empty(rows, 34560), dict(l1=self.slab.buffer_address())
            if layer:
                return g, lambda: parallel._project(g, dims, x, jobs, y, ptr, box, parallel.PITCH, **how), [x], [self.slab]
            return g, lambda: g.append(tt.generic_op, *parallel._project(g, dims, x, jobs, y, ptr, box, parallel.PITCH, rect=weight_stream.LOW, **how)), [x], [self.slab]
        full = g.buffer('full', parallel.wire_pages(8, 8192*2), parallel.PITCH//2, tt.bfloat16)
        if dims == OA_CARD:
            return g, lambda: parallel._project(g, dims, full, jobs, full, ptr, box, parallel.PITCH, l1=self.slab.buffer_address(), among=(0, 256)), [self.slab], [full]
        y = g.empty(rows, OB_CARD[0])
        return g, lambda: parallel._project(g, dims, full, jobs, y, ptr, box, parallel.PITCH), [full], [y]

    def put(self, tensor, rng):
        """Numbers from 1/16 to 1 with any sign, in BF16."""
        words = tensor.shape[0]*tensor.buffer_page_size()//2
        data = (rng.integers(0x3d80, 0x3f80, words)+(rng.integers(2, size=words) << 15)).astype('<u2')
        if tensor is self.turbo:
            data.reshape(110, -1)[:, 4096:l1_slab.INPUT//2] = 0         # behind the input of the router: no row has a number that is not finite
        v41_small.write(tensor, data)

    def run_it(self, g):
        for fn, tensors, desc in g.ops:
            fn(tensors, desc)
        g.ops.clear(), g.order.clear()

    def fill(self, g, some, pages, **how):
        """Bring the first pages of every core."""
        _, desc = weight_prefetch.fill(g, some, most=pages, told=False, **how)
        g.append(self.tt.generic_op, self.keep[1:3], desc)                  # TT-NN wants two tensors


class Same(Case):
    def test_all(self):
        """None, some, those of a burst that is not whole, and all. Then the programs go on with what another one has begun."""
        for dims, layer in CASES:
            rows = 6
            results = {}
            for pages in 0, 3, 11, 100, (4, 100):
                g, product, inputs, outputs = self.made(dims, rows, layer)
                rng = np.random.default_rng(25)
                for t in [*outputs, *inputs]:               # the results have to come from the program: what it does not write stays
                    self.put(t, rng)
                some = {dims: weight_prefetch.items(g, layer)[dims]}
                if pages:
                    first, *rest = pages if isinstance(pages, tuple) else (pages,)
                    self.fill(g, some, first)
                    for more in rest:
                        self.fill(g, some, more, goes_on=True)
                product()
                self.assertFalse(getattr(g, 'stash', {}))
                self.assertEqual(any(name in dict(g.ops[-1][2].kernels[0].defines) for name in ('RAPIDTT_STASH', 'VEC_STASH')), bool(pages))
                copies = [g.empty(t.shape[0], t.buffer_page_size()//4) for t in outputs if t is not self.slab]
                for t, words in zip([t for t in outputs if t is not self.slab], copies):
                    g.copy(t, words)
                self.run_it(g)
                results[pages] = [v41_small.read(t).copy() for t in (copies or [self.slab])]
            if dims == ROUTER:
                routes, = results[0]
                self.assertTrue((routes[:, 12] == 0).all() and (routes[:, :6] < ROUTER[0]).all() and len(np.unique(routes[:, :6])) > 6)
            for pages, found in results.items():
                for want, got in zip(results[0], found):
                    with self.subTest(NAMES[dims], layer=layer, rows=rows, pages=pages):
                        np.testing.assert_array_equal(got, want)


class SharedCase(unittest.TestCase):
    """The shared expert of a leaf on one card."""
    def setUp(self):
        self.cards = on_cards.cards(trace_bytes=32 << 20)
        self.addCleanup(self.cards.close)
        tt, card = self.tt, self.card = self.cards.tt, self.cards.mesh
        box, mid = weight_stream.allocate_expert_mailbox(tt, card), expert_products.allocate_mid(tt, card)
        self.keep, pinned = [box, mid], {}
        for name, (n, k) in zip(reference_experts.names(0, None), [(MODEL.moe.shared_inner, MODEL.hidden)]*2+[(MODEL.hidden, MODEL.moe.shared_inner)]):
            self.keep.append(weight_stream.place(tt, card, v41_small.pages(name, n, k, 4)))
            pinned[name] = LAYOUT.shared_card, n, k, self.keep[-1].buffer_address()
        dev = NS(tt=tt, cards=[card]*2, expert_mailboxes=[box]*2, pinned=pinned, dense_bits={(card, at): 4 for card, _, _, at in pinned.values()}, expert_set=NS(mid=[mid.buffer_address()]*2))
        self.storage = Storage(dev, 0, kv_plan.SLOTS)
        self.addCleanup(self.storage.close)

    def made(self, rows, pages):
        """A graph with so many pages of every core brought ahead, and its input and result."""
        g = Graph(self.storage, LAYOUT.shared_card, rows, [])
        self.addCleanup(g.close)
        g.layer, g.shares = 0, True
        x, y = g.bf16(rows, MODEL.hidden), g.empty(rows, MODEL.hidden)
        if pages:
            _, desc = weight_prefetch.shared(g, pages)
            g.append(self.tt.generic_op, self.keep[2:4], desc)
        ahead = len(g.ops)
        expert_shared.append(g, x, y)
        self.assertFalse(getattr(g, 'stash', {}))
        return g, x, y, ahead


class Shared(SharedCase):
    def test_all(self):
        """None, some of those of Gate and Up, all of these and some of Down, and all."""
        for rows in 8, 6, 1:
            results = {}
            for pages in 0, 3, 22, 31, 100:
                g, x, y, _ = self.made(rows, pages)
                rng, words = np.random.default_rng(25), rows*MODEL.hidden
                v41_small.write(x, (rng.integers(0x3d80, 0x3f80, words)+(rng.integers(2, size=words) << 15)).astype('<u2'))
                v41_small.write(y, np.full((rows, MODEL.hidden), 0x7fc00000, '<u4'))
                for fn, tensors, desc in g.ops:
                    fn(tensors, desc)
                results[pages] = v41_small.read(y).copy()
            self.assertTrue(np.isfinite(results[0].view('<f4')).all() and results[0].any(-1).all())
            for pages, got in results.items():
                with self.subTest(rows=rows, pages=pages):
                    np.testing.assert_array_equal(got, results[0])


class WholeCase(unittest.TestCase):
    """A card's part of the two matrices that all cores of all cards multiply by, on one card."""
    NAMES = f'blk.{MODEL.ngram_layers[0]}.engram_kv.weight', 'output.weight'

    def setUp(self):
        self.cards = on_cards.cards(trace_bytes=32 << 20)
        self.addCleanup(self.cards.close)
        tt, card = self.tt, self.card = self.cards.tt, self.cards.mesh
        # The simulator gets a vocabulary of four stripes a core: more than there is room for.
        self.parts = {name: 440 if name == 'output.weight' and 'RAPIDTT_SIMULATED' in os.environ else parallel.partition(name)[0] for name in self.NAMES}
        self.enterContext(patch.object(parallel, 'partition', lambda name: [self.parts[name]]*LAYOUT.shards))
        self.enterContext(patch.object(parallel, 'VOCAB_STRIPES', [self.parts['output.weight']]))
        self.keep, self.pinned = [weight_stream.allocate_expert_mailbox(tt, card)], {}
        for name, k in zip(self.NAMES, (MODEL.ngram.width, MODEL.hidden)):
            self.keep.append(weight_stream.place(tt, card, v41_small.pages(name, 32*self.parts[name], k, 8)))
            self.pinned[name] = HUB, 32*self.parts[name], k, self.keep[-1].buffer_address()
        dev = NS(tt=tt, cards=[card]*2, expert_mailboxes=self.keep[:1]*2, pinned=self.pinned, dense_bits={(HUB, p[-1]): 8 for p in self.pinned.values()})
        self.storage = Storage(dev, 0, kv_plan.SLOTS)
        self.addCleanup(self.storage.close)
        l1_slab.slab(Graph(self.storage, HUB, 6, []))
        on_cards.soil(self.cards)

    def made(self, name, rows, pages, old=False):
        """A graph with the product behind programs that bring so many pages of every core, its input, its result, and how many programs come before it."""
        g = Graph(self.storage, HUB, rows, [])
        self.addCleanup(g.close)
        g.layer, g.shares = 0, True
        _, n, k, ptr = self.pinned[name]
        x = g.bf16(rows, k)
        some = weight_prefetch.part(g, name)
        for i, more in enumerate(pages):
            g.append(self.tt.generic_op, self.keep[1:3], weight_prefetch.fill(g, some, most=more, told=False, goes_on=i > 0)[1])
        with patch.object(parallel, '_whole_box', (lambda c: 0) if old else parallel._whole_box):
            y = parallel._linear_part(g, x, 'whole', k, n, ptr)
        self.assertFalse(getattr(g, 'stash', {}))
        return g, x, y, len(pages)

    def put(self, x):
        rng, words = np.random.default_rng(25), x.shape[0]*x.buffer_page_size()//2
        v41_small.write(x, (rng.integers(0x3d80, 0x3f80, words)+(rng.integers(2, size=words) << 15)).astype('<u2'))


class Whole(WholeCase):
    def test_all(self):
        """Where every core reads the rows itself and all of the weights, and with one that multicasts the rows, and none, some or all of the weights there that have room."""
        for name in self.NAMES:
            for rows in 6, 8:
                results = {}
                for how in 'old', (), (3,), (11,), (4, 100), (100,):
                    g, x, y, ahead = self.made(name, rows, () if how == 'old' else how, how == 'old')
                    self.put(x)
                    v41_small.write(y, np.full(y.shape[0]*y.buffer_page_size()//4, 0x7fc00000, '<u4'))
                    self.assertEqual('RAPIDTT_STASH' in dict(g.ops[ahead][2].kernels[0].defines), bool(how) and how != 'old')
                    for fn, tensors, desc in g.ops:
                        fn(tensors, desc)
                    results[how] = v41_small.read(y).copy()
                self.assertTrue(np.isfinite(results['old'].view('<f4')).all() and results['old'].any(-1).all())
                for how, got in results.items():
                    with self.subTest(name, rows=rows, how=how):
                        np.testing.assert_array_equal(got, results['old'])


class Pieces(unittest.TestCase):
    def test_rectangles(self):
        rng = np.random.default_rng(3)
        for _ in range(200):
            cells = {(x, y) for x in range(rng.integers(1, 11)) for y in range(rng.integers(1, 10)) if rng.random() < .9} or {(1, 1)}
            found = [{(x, y) for x in range(a, c+1) for y in range(b, d+1)} for a, b, c, d in weight_prefetch.rectangles(cells)]
            self.assertEqual((sum(map(len, found)), set().union(*found)), (len(cells), cells))
        self.assertEqual(weight_prefetch.rectangles({(x, y) for x in range(3, 8) for y in range(8)}-{(3, 0), (7, 0), (4, 1)}),
                         [(4, 0, 6, 0), (3, 1, 3, 1), (5, 1, 7, 1), (3, 2, 7, 7)])


    def test_whole(self):
        for n, blocks in (200, 24), (400, 24), (1008, 20), (1120, 20), (4040, 20):
            spans = weight_stream.split_whole(n, blocks)
            self.assertEqual([first for first, _, _ in spans], np.cumsum([0]+[count for _, count, _ in spans[:-1]]).tolist())
            self.assertEqual((len(spans), sum(count for _, count, _ in spans)), (110, n))
            self.assertLessEqual(max(count for _, count, _ in spans), -(-n//110))
            self.assertTrue(1 <= spans[0][1] <= min(count for _, count, _ in spans[1:]))


class Filling(unittest.TestCase):
    def test_what_is_there(self):
        """The kernel, compiled for this host, with a NoC that takes a command some time after it was given and counts it only from then on. The line says how many pages are there: none that
        is still on its way, also when the core that waits for other cards ends the program at any moment."""
        header = r'''
#include <cstdint>
#include <cstdio>
#define tt_l1_ptr
#define tt_reg_ptr
#define FORCE_INLINE inline
constexpr uint32_t many = 40, piece = 64, noc_index = 0, read_cmd_buf = 0, NUM_DRAM_BANKS = 8, line = 64;
alignas(64) static uint32_t l1[(line+many*2*piece)/4], over[16];
static uint32_t now, end, tag, asked, seed;
#define RISCV_DEBUG_REG_WALL_CLOCK_L (&now)
static struct { uint32_t to, id, when; int state; } reads[many];            // state: 1 not taken yet, 2 on its way, 3 there. when: that changes
inline uint32_t after() { return now+1+(seed = seed*1103515245+12345, seed >> 16)%9; }
inline void tick() {
    if (++now == end) over[0] = 1;
    for (uint32_t i = 0; i < asked; ++i)
        if (reads[i].state < 3 && now >= reads[i].when) {
            reads[i].when = after();
            if (++reads[i].state == 3) for (uint32_t k = 0; k < piece/4; ++k) reinterpret_cast<uint32_t*>(uintptr_t(reads[i].to))[k] = 77;
        }
}
inline bool noc_cmd_buf_ready(uint32_t, uint32_t) { return tick(), !asked || reads[asked-1].state > 1; }
inline void noc_async_read_set_trid(uint32_t id) { while (!noc_cmd_buf_ready(0, 0)) {} tag = id; }
inline void noc_async_read_one_packet(uint64_t, uint32_t to, uint32_t) { while (!noc_cmd_buf_ready(0, 0)) {} reads[asked].to = to, reads[asked].id = tag, reads[asked].state = 1, reads[asked].when = after(), ++asked; }
inline bool ncrisc_noc_read_with_transaction_id_flushed(uint32_t, uint32_t id) {
    tick();
    for (uint32_t i = 0; i < asked; ++i) if (reads[i].id == id && reads[i].state == 2) return false;
    return true;
}
template<bool> inline uint64_t get_noc_addr_from_bank_id(uint32_t, uint32_t a) { return a; }
constexpr uint32_t get_compile_time_arg_val(uint32_t) { return 0; }
template<class T> inline T get_arg_val(uint32_t) { return many << 16; }                                    // its stripes, of one page each
template<class T> inline T get_common_arg_val(uint32_t i) { const T all[] = {0, 4096, 1, 0, 0, 2*piece, 0, many}; return all[i]; }
inline uint32_t get_write_ptr(uint32_t) { return uint32_t(uintptr_t(l1)); }
inline uint32_t get_semaphore(uint32_t) { return uint32_t(uintptr_t(over)); }
inline void invalidate_l1_cache() {}
'''
        main = r'''
#include "v41_weight_prefetch_io.cpp"
int main() {
    for (end = 1; end < 900; ++end) {
        now = asked = over[0] = 0, seed = end;
        for (uint32_t& w : l1) w = 0;
        kernel_main();
        for (uint32_t i = 0; i < asked; ++i)
            if (l1[0] != asked || reads[i].state != 3) return printf("the end at %u: the line says %u pages, %u were asked for, and number %u is in state %d\n", end, l1[0], asked, i, reads[i].state), 1;
    }
    return asked != many;
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            for name in 'api/dataflow/dataflow_api.h', 'internal/tt-1xx/cache.h':
                (Path(tmp)/name).parent.mkdir(parents=True)
                (Path(tmp)/name).write_text('#pragma once\n'+header*('api' in name))
            (Path(tmp)/'run.cpp').write_text(main)
            subprocess.run(['c++', '-std=c++20', '-O1', '-w', '-no-pie', '-I', tmp, '-I', str(Path(weight_prefetch.__file__).parents[1].joinpath('kernels')), '-DSTASH_MATRICES=1', '-DSTASH_GOES_ON=0', '-DSTASH_CB=0',
                            '-DSTASH_MOST=100', '-DSTASH_TOLD', f'{tmp}/run.cpp', '-o', f'{tmp}/run'], check=True)
            done = subprocess.run([f'{tmp}/run'], capture_output=True, text=True, timeout=60)
            self.assertEqual((done.returncode, done.stdout), (0, ''))


class Steps(unittest.TestCase):
    """In every step the weights that a program brings are those that the next products of the card take, and nobody else has circular buffers there meanwhile."""
    def test_place(self):
        found = Counter()
        self.assertLessEqual(weight_prefetch.BASE+weight_prefetch.ROOM, chunk_run.cb_guard())
        modes = [m for m in audit.MODES if m != 'quarter' or LAYOUT.shards == 4]        # only four cards share the search of a long context
        for mode in modes:
            for rank in range(LAYOUT.ranks):
                e = audit.hot_engine(rank, mode)
                for rows in (1, 5, 6, 7, 8):
                    step = audit.w.v.build_step(e, rows, True)
                    try:
                        for q in step.queues:
                            self.check(q, found, (mode, rank, q.card, rows))
                    finally:
                        step.close()
        print('stash: products that find weights in L1, on all cards:', {k: v//len(modes) for k, v in sorted(found.items(), key=str)}, flush=True)
        # On the owner's hub all four and those of the router, but in the first layer of a step, on the other cards three. Beside a compressor the hub's Q_b reads its own.
        # Where two cards share a matrix the hub has no room for its O_b. A card alone waits for nobody.
        first = {0}
        for rows in (5, 6, 7, 8) if LAYOUT.shards > 1 else ():
            for dims in NAMES:
                hub = MODEL.depth-len(first)-(dims == QB_CARD)*sum(parallel.with_compressor(layer, rows) for layer in set(MODEL.sources)-first)
                others = (dims not in (QKV[0], ROUTER))*(LAYOUT.shards-1)*MODEL.depth
                n = found.pop((rows, dims))
                if dims == OB_CARD and LAYOUT.shards == 2:
                    self.assertIn(n, range(others*len(modes), (others+hub)*len(modes)))
                else:
                    self.assertEqual(n, (others+hub)*len(modes), (rows, NAMES[dims]))
        # The first n-gram projection and the vocabulary, on every card. A card alone has time for the first one, while the host reads the n-gram rows. Where no leaf computes the second projection
        # ahead, the card without its rows waits for them.
        whole = 2*LAYOUT.shards+(LAYOUT.cards == 1) if LAYOUT.shards > 1 else 1
        for rows in (5, 6, 7, 8):
            self.assertEqual(sum(found.pop((rows, ('whole', layer)), 0) for layer in range(MODEL.depth+1)), whole*len(modes), rows)
        self.assertEqual(found.pop('alone', 0), 4*LAYOUT.cards*len(modes))
        # The leaf of the owner gets both programs of the shared expert, whatever the number of rows.
        for rows in (1, 5, 6, 7, 8) if LAYOUT.cards > 1 else ():
            self.assertEqual([found.pop((rows, ('shared', gate))) for gate in '10'], [MODEL.depth*len(modes)]*2, rows)
        self.assertFalse(found)

    def check(self, q, found, where):
        there = set()                   # the places in L1 that have weights
        for fn, _, desc in q.ops:
            if fn is not q.tt.generic_op:
                continue
            kernels = {audit.Path(k.kernel_source).stem: k for k in desc.kernels}
            defines = dict(desc.kernels[0].defines)
            name = audit.label(desc), where
            top = max(audit.stack(tuple(desc.cbs)), default=0) if desc.cbs else 0
            if 'v41_weight_prefetch_io' in kernels:
                k = kernels['v41_weight_prefetch_io']
                common, how = k.common_runtime_args[1:], dict(k.defines)
                if 'v41_direct_wait' in kernels:
                    self.assertEqual([how.get('STASH_TOLD'), 'WAIT_TELLS' in dict(kernels['v41_direct_wait'].defines)], ['1', True])
                else:                   # alone, while the host reads the n-gram rows
                    self.assertEqual((set(kernels), how.get('STASH_TOLD'), len(common)), ({'v41_weight_prefetch_io'}, None, 7))
                    found['alone'] += 1
                new = set(common[3:]) if 'STASH_SHARED' in how else {common[i+5] for i in range(0, len(common), 7)}
                other = {core for h in desc.kernels if h is not k and audit.Path(h.kernel_source).stem != 'v41_weight_prefetch_io'
                         for x, column in h.runtime_args.items() for core in ((x, y) for y in column)}
                self.assertFalse(other & {(x, y) for x, column in k.runtime_args.items() for y in column}, name)
                self.assertTrue(new == there & new if how['STASH_GOES_ON'] == '1' else not there, name)
                there |= new
                self.assertLessEqual(top, weight_prefetch.BASE+weight_prefetch.ROOM)
            elif any(name in defines for name in ('RAPIDTT_STASH', 'SHARED_STASH', 'VEC_STASH')):
                dims = ROUTER if 'VEC_STASH' in defines else ('shared', defines['POOL_GU']) if 'SHARED_STASH' in defines else ('whole', q.layer) if 'RAPIDTT_CRUSH_LINEAR' in defines else next(
                    d for d in BITS if (d[1]//256, d[3], d[2]) == tuple(desc.kernels[0].compile_time_args[1:4]))
                if dims == ROUTER:
                    self.assertTrue({f'{x},{y}' for x, y in weight_prefetch.ROUTER_CORES} <= {f'{x},{y}' for x, column in desc.kernels[0].runtime_args.items() for y in column})
                n, = [i for i, (_, _, formats) in enumerate(desc.cbs) if formats[0][0] == weight_stream.STASH_HEAD]
                there.remove(sum(size for size, cores, _ in desc.cbs[:n] if cores & desc.cbs[n][1])-weight_prefetch.BASE)
                found[where[3], dims] += 1
            elif there:
                self.assertLessEqual(top, weight_prefetch.BASE, name)
        self.assertFalse(there, where)


@unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'the simulator tells no time')
class Time(Case):
    def test_all(self):
        found = {}
        for dims, layer in CASES:
            name = NAMES[dims]+' of the owner'*(dims == QB_CARD and not layer)+' of the first layer'*(dims == QKV[0] and not layer)
            for rows in 6, 8:
                for part in 'none', 'half', 'all':
                    g, product, inputs, _ = self.made(dims, rows, layer)
                    for t in inputs:
                        self.put(t, np.random.default_rng(1))
                    if part != 'none':
                        some = {dims: (item := weight_prefetch.items(g, layer)[dims])}
                        self.fill(g, some, item.pages//(2 if part == 'half' else 1))
                        self.run_it(g)
                    product()
                    ops = list(g.ops)
                    step = measure.program(self.cards, f'{name}, {rows} rows, {part} there', lambda: [fn(t, d) for fn, t, d in ops], times=300)
                    found[name, rows, part] = round(sum(p.time[0] for p in getattr(step, 'programs', ())), 1)
                print(name, rows, {k[2]: v for k, v in found.items() if k[:2] == (name, rows)}, flush=True)
        g, *_ = self.made(OB_CARD, 6)
        every = weight_prefetch.items(g, 0)
        for name, some in dict(all=every, others={k: v for k, v in every.items() if k != QKV[0]}, first={QKV[0]: every[QKV[0]]}).items():
            _, desc = weight_prefetch.fill(g, some, most=1000, told=False)
            step = measure.program(self.cards, f'fill, {name}', lambda: self.tt.generic_op(self.keep[1:3], desc), times=300,
                                   reads=sum(sum(n for _, n in item.cores.values())*item.blocks*item.page for item in some.values()))
            print('fill', name, round(getattr(step, 'wall', 0), 1), flush=True)


@unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'the simulator tells no time')
class WholeTime(WholeCase):
    def test_all(self):
        for name in self.NAMES:
            for rows in 6, 8:
                for how, pages in dict(old=(), none=(), half=(24,), all=(100,)).items():
                    g, x, _, ahead = self.made(name, rows, pages, how == 'old')
                    self.put(x)
                    for fn, tensors, desc in g.ops[:ahead]:
                        fn(tensors, desc)
                    ops = g.ops[ahead:]
                    step = measure.program(self.cards, f'{name}, {rows} rows, {how} there', lambda: [fn(t, d) for fn, t, d in ops], times=100)
                    print('WHOLE', name, rows, how, round(sum(p.time[0] for p in getattr(step, 'programs', ())), 1), flush=True)
            g = Graph(self.storage, HUB, 6, [])
            self.addCleanup(g.close)
            g.layer, g.shares = 0, True
            item, = weight_prefetch.part(g, name).values()
            _, desc = weight_prefetch.fill(g, {item.dims: item}, most=item.pages, told=False)
            step = measure.program(self.cards, f'fill, {name}', lambda: self.tt.generic_op(self.keep[1:3], desc), times=100, reads=109*item.pages*item.page)
            print('WHOLE fill', name, item.pages, round(getattr(step, 'wall', 0), 1), flush=True)


@unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'the simulator tells no time')
class SharedTime(SharedCase):
    def test_all(self):
        for rows in 6, 8:
            for name, pages in (('none', 0), ('all of Gate and Up', 28), ('all', 100)):
                g, x, _, ahead = self.made(rows, pages)
                v41_small.write(x, np.full(rows*MODEL.hidden, 0x3e80, '<u2'))
                for fn, tensors, desc in g.ops[:ahead]:
                    fn(tensors, desc)
                ops = g.ops[ahead:]
                for part, some in (('both', ops), ('Gate and Up', ops[:1]), ('Down', ops[1:])):
                    step = measure.program(self.cards, f'shared, {part}, {rows} rows, {name} there', lambda some=some: [fn(t, d) for fn, t, d in some], times=300)
                    print(rows, name, part, round(getattr(step, 'wall', 0), 1), flush=True)


if __name__ == '__main__':
    unittest.main()
