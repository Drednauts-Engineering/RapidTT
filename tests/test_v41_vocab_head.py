"""The vocabulary head of a step that chooses the IDs first and gathers the logits later (rapidtt/v41/vocab_head.py), against the plain one, in
steps of 6, 7 and 8 rows. CPU only, and two tests on a card.

- Graph: the projections of the four cards, the seed of the draft and the gather of the logits are the same programs, with the same kernels,
  defines, circular buffers and arguments up to the names of the tensors, in the same order. New are only the first stage of the choice on
  every card, the transfers of its tables, and their merge on the hub of rank 1. This is compared with the draft's taps on the hub in both, as
  the plain head has them. A step of eight rows projects them on the leaf (test_v41_step_draft_work, test_v41_draft_features): there the cut is checked as well.
- Cut: the commands of rank 1 end at the merge. The seed and the gather have commands of their own.
- Transfers: the queues of the four cards with the IDs only, with the seed (serving) and with the gather (checking) get through, also with
  the draft model behind them, and no place is written while it is in use (tests/v41_transfers.py).
- Choice: a model of the kernels' addresses and of their scan and merge gives the IDs of the plain choice on hard rows (ties within a window
  and between cards, +-0, subnormals, NaN and +-Inf, and windows that overlap or lie on two pages).
- Reader: the kernel itself, compiled for this host, brings every window of every layout."""
from collections import Counter
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from contextlib import nullcontext

import numpy as np

from rapidtt.spec import LAYOUT, LEAF, MODEL
from rapidtt.spec.kernels import KERNELS
from rapidtt.v41 import vocab_head, parallel
from rapidtt.v41.draft import Draft
from rapidtt.v41.greedy import VOCAB
from tests import v41_draft
from tests import test_v41_step_transfers as f
from tests import test_v41_step_homes as x
from tests.v41_graph import Places
from tests.v41_transfers import check, programs

w = x.w
PARTS = vocab_head.PARTS
POISON = 0x7f800000              # a score that is not finite


def taps_on_the_hub():
    """No graph of the draft on the leaf: it projects its tapped layers on the hub, behind the IDs."""
    bind = Draft.bind
    return patch.object(Draft, 'bind', lambda self, target, *card: None if card == (LEAF,) else bind(self, target, *card))


def stem(path):
    return Path(path).stem


def moves(q, op):
    """An operation that only sends or waits."""
    fn, _, desc = op
    return fn is not q.tt.generic_op or stem(desc.kernels[0].kernel_source).startswith('v41_direct_')


def computes(q, step):
    """The programs of a card that compute, in order. Both kinds of head have the same ones up to their own, but not the same transfers."""
    return [op for g, i in step.order if g is q for op in [q.ops[i]] if not moves(q, op)]


def is_hf(q, op):
    """A program that only head-first adds."""
    k = op[2].kernels[0]
    return stem(k.kernel_source) == 'v41_greedy_io' and bool({'SAMPLE_PAGED', 'SAMPLE_QUAD'} & set(dict(k.defines)))


def plain_gather(q, op, group, rank):
    """Rank 1's plain gather step that head-first pieces drop: the v41_columns_join into the logits (rank 0's pair crosses unchanged)."""
    _, tensors, desc = op
    return rank == 1 and stem(desc.kernels[0].kernel_source) == 'v41_columns_join' and tensors[-1] is group.logits


def plain_choice(q, op):
    fn, _, desc = op
    if fn is not q.tt.generic_op or stem(desc.kernels[0].kernel_source) != 'v41_greedy_io':
        return False
    defs = dict(desc.kernels[0].defines)
    return defs.get('SAMPLE_WIDTH') == str(VOCAB) and 'SAMPLE_QUAD' not in defs


def state_mode(q, op):
    fn, _, desc = op
    if fn is not q.tt.generic_op or stem(desc.kernels[0].kernel_source) != 'v41_hyper_streams_io':
        return None
    return dict(desc.kernels[0].defines).get('RAPIDTT_STATE_MODE')


def head_fusion(q, ops, fused):
    """Split off the last residual and the collapse before the head: two programs, or one that does both."""
    modes = [state_mode(q, op) for op in ops]
    if fused:
        idx = [i for i, m in enumerate(modes) if m == 'ResidualHead']
        return [op for i, op in enumerate(ops) if i not in idx], [ops[i] for i in idx]
    heads = [i for i, m in enumerate(modes) if m == 'Head']
    idx = []
    for i in heads:
        j = max(k for k in range(i) if modes[k] == 'Residual')
        idx += [j, i]
    return [op for i, op in enumerate(ops) if i not in idx], [ops[i] for i in idx]


class Rename:
    """A consistent bijection between the tensors of two op lists."""
    def __init__(self):
        self.ab, self.ba = {}, {}

    def same(self, a, b):
        if id(a) in self.ab or id(b) in self.ba:
            return self.ab.get(id(a)) is b and self.ba.get(id(b)) is a
        sa, sb = getattr(a, 'shape', None), getattr(b, 'shape', None)
        if (None if sa is None else tuple(sa)) != (None if sb is None else tuple(sb)) or \
                getattr(a, 'dtype', None) != getattr(b, 'dtype', None) or type(a) is not type(b):
            return False
        self.ab[id(a)], self.ba[id(b)] = b, a
        return True


def describe(op, places):
    """Everything of an op. places: the Places of its step."""
    fn, tensors, desc = op
    buffers = [places(t.buffer_address()) for t in tensors if hasattr(t, 'buffer_address')]
    kernels = []
    for k in desc.kernels:
        rt = [(x, y, *map(places, row)) for x, col in sorted(k.runtime_args.items()) for y, row in sorted(col.items())]
        kernels.append((k.kernel_source, sorted(dict(k.defines).items()), tuple(getattr(k, 'compile_time_args', ())), rt))
    return buffers, kernels, sorted(repr(c) for c in desc.cbs)


class Steps:
    """Plain and head-first production steps (test_v41_step_transfers's B6/B7/B8 engines) for one geometry. 'hub': head-first, but with the taps on
    the hub, where a step of the production engine has them on the leaf."""
    cache = {}

    @classmethod
    def get(cls, mode, b):
        if (mode, b) not in cls.cache:
            out = {}
            for name, on in ((False, False), (True, True), ('hub', True)):
                # Without the fast kernel the head is the one of a step that has more than one microbatch.
                with patch.dict(KERNELS, {} if on else {'head': KERNELS['head'][1:]}), taps_on_the_hub() if name == 'hub' else nullcontext():
                    steps = []
                    for rank in (0, 1):
                        e = f.engine(rank, mode)
                        tt = e.storage.dev.tt
                        tt.experimental.send_async.__name__ = 'ttnn.experimental.send_async'
                        tt.experimental.recv_async.__name__ = 'ttnn.experimental.recv_async'
                        steps.append((e, w.v.build_step(e, b, True)))
                    out[name] = steps
            cls.cache[mode, b] = out
        return cls.cache[mode, b]


class HeadFirstGraph(unittest.TestCase):
    MODES = tuple(w.MODES)

    def test_the_same_programs(self):
        for mode in self.MODES:
            for b, kind in ((6, True), (8, 'hub'), (8, True), (7, True)):
                plain, new = Steps.get(mode, b)[False], Steps.get(mode, b)[kind]
                for rank in (0, 1):
                    (_, fs), (_, ns) = plain[rank], new[rank]
                    with self.subTest(mode=mode, b=b, rank=rank, taps=kind):
                        self.assertIsNone(getattr(fs, 'gather', None))
                        self.assertIsNotNone(ns.gather)
                        feats = ns.groups[0].features
                        seeded = rank == 1 and feats is not None and 'draft.features.mean.39' in feats.locals
                        leaf = ns.groups[0].tap_leaf is not None
                        self.assertIsNone(fs.groups[0].tap_leaf)
                        self.assertEqual(leaf, seeded and kind is True)
                        self.assertEqual((ns.taps is not None, ns.seed is not None), (seeded and not leaf, seeded))
                        early, same = (sum(len(part.order) for part in (s.early, s.entry) if part) for s in (ns, fs))
                        self.assertEqual(early, same)
                        cut = ns.order[early:]
                        draft = tuple(part.order if part else [] for part in (ns.taps, ns.seed))
                        self.assertEqual(ns.commands.order + draft[0] + draft[1] + ns.gather.order, cut)
                        rename, known = Rename(), (Places(), Places())
                        for card in (0, 1):
                            fq, nq = fs.queues[card], ns.queues[card]
                            fops, nops = computes(fq, fs), computes(nq, ns)
                            kept, fused = head_fusion(nq, [op for op in nops if not is_hf(nq, op)], True)
                            gone = [op for op in fops if plain_choice(fq, op)]
                            fgroup = fs.groups[0]
                            local = [op for op in fops if plain_gather(fq, op, fgroup, rank)]
                            self.assertEqual(len(local), int((rank, card) == (1, 0)))
                            fkeep, pair = head_fusion(fq, [op for op in fops if not plain_choice(fq, op)
                                                           and not plain_gather(fq, op, fgroup, rank)], False)
                            # The residual of the last layer and the collapse before the head are one program.
                            self.assertEqual(len(fused), int((rank, card) == (1, 0)))
                            self.assertEqual(len(pair), 2*len(fused))
                            if fused:
                                (_, rh, _), = fused
                                (_, res, _), (_, hd, _) = pair
                                self.assertEqual(len(rh), 5)
                                self.assertEqual([tuple(x.shape) for x in rh],
                                                 [tuple(x.shape) for x in list(res) + list(hd)[2:]])
                            self.assertEqual(len(gone), 2 if (rank, card) == (1, 0) else 0)
                            self.assertEqual([stem(op[2].kernels[0].kernel_source) for op in kept],
                                             [stem(op[2].kernels[0].kernel_source) for op in fkeep])
                            for a, c in () if leaf else zip(fkeep, kept):        # the leaf's means are more tensors of some
                                self.assertEqual(len(a[1]), len(c[1]))
                                for ta, tc in zip(a[1], c[1]):
                                    self.assertTrue(rename.same(ta, tc), (stem(a[2].kernels[0].kernel_source),))
                                self.assertEqual(describe(a, known[0]), describe(c, known[1]))
                            added = Counter('merge' if 'SAMPLE_QUAD' in dict(op[2].kernels[0].defines) else 'stage0'
                                            for op in nops if is_hf(nq, op))
                            self.assertEqual(added, Counter(stage0=1, merge=int((rank, card) == (1, 0))))
                        # the IDs come last in the commands trace on rank 1 (only a guard may follow)
                        g = ns.queues[0]
                        last = [g.ops[i] for q, i in ns.commands.order if q is g][-1]
                        if rank:
                            self.assertIn('SAMPLE_QUAD', dict(last[2].kernels[0].defines))
                            self.assertIs(ns.groups[0].ids, last[1][-1])
                            # the draft's parts: rank 1's card 0 only (target graph or the draft's feature graph on it)
                            self.assertTrue(all(q.card == 0 and q.rank == 1 for part in draft for q, _ in part))
                            self.assertEqual(len(draft[0]), len(MODEL.draft.taps) if seeded and not leaf else 0)
                        # the gather: the plain _collect programs only, after the seed
                        kinds = Counter(stem(q.ops[i][2].kernels[0].kernel_source) if q.ops[i][0] is q.tt.generic_op
                                        else q.ops[i][0].__name__ for q, i in ns.gather.order)
                        if rank == 1:
                            # rank 0's pair only; the host joins the pieces (headfirst.Pieces)
                            self.assertEqual(kinds, Counter({'ttnn.experimental.recv_async': 1}))
                            widths, _ = vocab_head.geometry()
                            self.assertEqual([n for *_, n in ns.groups[0].logit_pieces.parts], [sum(widths[:2]), *widths[2:]])
                        else:
                            self.assertEqual(kinds, Counter({'v41_direct_send': 1, 'v41_direct_wait': 1, 'v41_columns_join': 1, 'ttnn.experimental.send_async': 1}))

    def test_the_queues_get_through(self):
        draft = v41_draft.proposal()
        for mode in self.MODES:
            for b in (6, 8, 7):
                parts = {'ids': {}, 'serve': {}, 'verify': {}}
                for e, step in Steps.get(mode, b)[True]:
                    front = [step.early, step.entry, step.commands, step.taps]
                    for name, seg in dict(ids=front, serve=[*front, step.seed], verify=[*front, step.seed, step.gather]).items():
                        parts[name].update(programs(e, [o for s in seg if s is not None for o in s.order], step.transfers))
                for name, queues in parts.items():
                    with self.subTest(mode=mode, b=b, part=name):
                        check([queues, draft]*3)
                # one behind the other, too
                check([parts['serve'], parts['verify']]*2)


# ------------------------------------------------------------------------------- selection (kernel addressing model)
def key(u):
    """Monotone key of sign-magnitude words (the order of SFPSWAP)."""
    u = u.astype(np.uint64)
    mag = u & 0x7fffffff
    return np.where(u >> 31, 0x7fffffff - mag, 0x80000000 + mag)


def normalize(u):
    mag = u & 0x7fffffff
    u = np.where(mag == 0, 0, u)
    return np.where(mag >= POISON, POISON, u).astype(np.uint32)


def merge_pairs(scores, ids):
    """v41_greedy's merge: pair j sits in lane j % 32 of scan step j // 32.

    A lane keeps the ID of the first strictly greater score that it scans. Then the lanes with the highest score of all bid
    with their IDs, and the lowest wins. So two equal maxima in one lane resolve by their place in the table, which is why the
    tables are in the order of the IDs."""
    assert len(scores) % 32 == 0
    peak = np.full(32, 0xff800000, np.uint32)
    lane_id = np.zeros(32, np.int64)
    for i in range(len(scores)//32):
        x = scores[32*i:32*i+32].astype(np.uint32)
        better = key(x) > key(peak)
        lane_id = np.where(better, ids[32*i:32*i+32], lane_id)
        peak = np.where(better, x, peak)
    top = peak[np.argmax(key(peak))]
    if top == POISON:
        return 0xffffffff
    return lane_id[key(peak) == key(np.asarray([top], np.uint32))[0]].min()


def scan_window(bits, base, span, offset):
    """v41_greedy stage 0 on one window: (peak word, lowest global ID among the window's maxima)."""
    window = normalize(bits[base:base+span])
    k = key(window)
    best = int(np.flatnonzero(k == k.max())[0])
    return int(window[best]), base+best+offset


def windows(width):
    """Columns of a window, and the first one of each (kernels/v41_greedy.hpp)."""
    span = -(-width//(64*PARTS))*64
    return span, [min(part*(width//16)//PARTS*16, width-span) for part in range(PARTS)]


def stage0(buf, width, b, offset, paged):
    """SAMPLE_PAGED 1 (wire pages, rows contiguous at width*4 B) or 2 (row-major, one row per page) -> the
    card's wire table (linear 2 KiB pages, pair at row*1024 + part*8)."""
    span, bases = windows(width)
    raw = buf.view(np.uint8).reshape(-1)
    table = np.zeros(parallel.wire_pages(b, PARTS*8)*512, np.uint32)
    for row in range(b):
        for part, base in enumerate(bases):
            words = raw[row*width*4 + base*4: row*width*4 + base*4 + span*4].view(np.uint32)
            assert words.size == span
            peak, ident = scan_window(words, 0, span, base+offset)
            at = row*PARTS*8 + part*8
            table[at//4], table[at//4+1] = peak, ident
    return table


def quad(tables, b):
    out = []
    for row in range(b):
        pairs = np.concatenate([t[row*256:(row+1)*256] for t in tables]).reshape(-1, 2)
        out.append(merge_pairs(pairs[:, 0], pairs[:, 1].astype(np.int64)))
    return np.asarray(out, np.uint32)


def plain_ids(logits):
    """The plain one-card select: 128 windows over the whole 129,280-column row, then the 128-pair merge."""
    out = []
    width, parts = VOCAB, 128
    span = ((width//16+parts-1)//parts)*16
    for row in logits.view(np.uint32):
        pairs = np.asarray([scan_window(row, p*(width//16)//parts*16, span, 0) for p in range(parts)], np.int64)
        out.append(merge_pairs(pairs[:, 0].astype(np.uint32), pairs[:, 1]))
    return np.asarray(out, np.uint32)


def head_first_ids(logits):
    widths, first = vocab_head.geometry()
    b = logits.shape[0]
    tables = []
    for j, (n, c0) in enumerate(zip(widths, first)):
        part = np.ascontiguousarray(logits[:, c0:c0+n])
        leaf = j % LAYOUT.cards == LEAF
        if leaf:
            # tp_wire layout: rows contiguous, padded to whole 2 KiB pages
            buf = np.zeros(parallel.wire_pages(b, n*4)*512, np.float32)
            buf[:b*n] = part.reshape(-1)
        else:
            buf = part
        tables.append(stage0(buf, n, b, c0, leaf))
    return quad(tables, b)


def reference(logits):
    out = []
    for row in logits:
        if not np.isfinite(row).all():
            out.append(0xffffffff)
        else:
            out.append(int(np.flatnonzero(row == row.max())[0]))     # -0 == +0, lowest ID
    return np.asarray(out, np.uint32)


class PiecesJoin(unittest.TestCase):
    def test_join(self):
        """The host join of [rank 0's pair (v41_columns_join rows), r1c0's row-major quarter, r1c1's wire quarter] is the
        row-major logits v41_columns_join would have assembled on r1c0, for B1..B8 (odd rows end inside a page)."""
        rng = np.random.default_rng(7)
        widths, first = vocab_head.geometry()
        for b in range(1, 9):
            x = rng.standard_normal((b, VOCAB)).astype(np.float32)
            x[0, 5] = np.nan
            pair = np.zeros(parallel.wire_pages(b, (widths[0]+widths[1])*4)*512, np.uint32)
            pair.view(np.float32)[:b*(widths[0]+widths[1])] = x[:, :widths[0]+widths[1]].reshape(-1)
            own = np.ascontiguousarray(x[:, first[2]:first[2]+widths[2]]).view(np.uint32)
            leaf = np.zeros((parallel.wire_pages(b, widths[3]*4), 512), np.uint32)
            leaf.reshape(-1).view(np.float32)[:b*widths[3]] = x[:, first[3]:].reshape(-1)
            pieces = vocab_head.Pieces(b, [(None, None, True, 0, widths[0]+widths[1]),
                                          (None, None, False, first[2], widths[2]),
                                          (None, None, True, first[3], widths[3])])
            got = pieces.join([pair.reshape(-1, 512), own, leaf])
            np.testing.assert_array_equal(got.view(np.uint32), x.view(np.uint32))
        with self.assertRaises(ValueError):
            vocab_head.Pieces(6, [(None, None, True, 0, 100)])


class HeadFirstSelect(unittest.TestCase):
    def rows(self, rng, b):
        x = rng.standard_normal((b, VOCAB)).astype(np.float32)
        widths, first = vocab_head.geometry()
        top = np.float32(9.5)
        # 0: one maximum per quarter (cross-quarter tie: lowest ID = r0c0's)
        for c0, n in zip(first, widths):
            x[0, c0+int(rng.integers(n))] = top
        # 1: tie inside one window and across a window overlap / page boundary of a leaf quarter
        c0, n = first[1], widths[1]
        x[1, c0+511] = x[1, c0+512] = top
        x[1, c0+n-1] = top
        # 2: the maximum is +-0 (all others negative): -0 and +0 compare equal, lowest ID wins
        x[2] = -np.abs(x[2]) - 1
        x[2, 77777] = np.float32(-0.0)
        x[2, 12345] = np.float32(0.0)
        # 3: subnormal maxima
        x[3] = -np.abs(x[3]) - 1
        x[3, first[-1]+5] = np.float32(1e-41)
        x[3, first[-2]+9] = np.float32(1e-41)
        # 4: a NaN in the last quarter -> poison; 5: -inf in the first quarter -> poison
        if b > 4:
            x[4, first[-1]+100] = np.nan
        if b > 5:
            x[5, 3] = -np.inf
        # 6/7: maxima at the very first / last column
        if b > 6:
            x[6, 0] = top
        if b > 7:
            x[7, VOCAB-1] = top
        return x

    def test_ids(self):
        rng = np.random.default_rng(1214)
        for trial, b in enumerate((6, 8, 7, 6, 1)):
            logits = self.rows(rng, b) if b > 1 else rng.standard_normal((1, VOCAB)).astype(np.float32)
            got, plain, ref = head_first_ids(logits), plain_ids(logits), reference(logits)
            np.testing.assert_array_equal(got, plain)
            np.testing.assert_array_equal(got, ref)
        print('head-first selection == plain one-card select == lowest-ID argmax (ties, +-0, subnormal, NaN/Inf)',
              flush=True)

    def test_window_geometry(self):
        """On every layout the windows of a card reach over its columns, and those of a leaf lie in up to two pages, on 1x2 in three."""
        for (ranks, cards), stripes in parallel.VOCAB_SPLITS.items():
            self.assertEqual(sum(stripes)*32, VOCAB)
            for card, n in enumerate(32*s for s in stripes):
                with self.subTest(layout=f'{ranks}x{cards}', card=card):
                    span, bases = windows(n)
                    seen = 0
                    for base in bases:
                        self.assertLessEqual(base, seen)
                        seen = max(seen, base+span)
                    self.assertEqual(seen, n)
                    if card % cards:
                        self.assertEqual({(at % 512+span-1)//512+1 for at in (r*n+base for r in range(8) for base in bases)}, {2, 3} if ranks == 1 else {1, 2})

    def test_the_reader(self):
        """The kernel that brings the windows, for the columns that a leaf has on every layout: each gets its own words and no others, and no read goes beyond a page, for what stands there
        in the bank is another page. (One of 2,304 bytes was read as if it lay in two pages: 11 of 128 windows had up to 64 words of a later one, and could name a wrong token.)"""
        mock = r'''
#include <cstdint>
#include <cstdio>
#include <cstdlib>
struct Memory { uint64_t get_noc_addr(uint32_t page, uint32_t offset = 0) const { return uint64_t(page) << 32 | offset; } };
alignas(64) static uint32_t cb[17][1024];
static uint32_t first[ROWS], tasks;
static void expect(bool well, const char* what, uint32_t x) { if (!well) printf("task %u: %s %u\n", tasks, what, x), exit(1); }
inline Memory graph_mem(uint32_t, uint32_t) { return {}; }
inline uint32_t graph_first() { return 0; }
inline uint32_t graph_stride() { return 1; }
inline uint32_t graph_tasks() { return ROWS*SAMPLE_PARTS; }
inline uint32_t get_write_ptr(uint32_t i) { return uint32_t(uintptr_t(cb[i])); }
inline uint32_t get_read_ptr(uint32_t i) { return get_write_ptr(i); }
inline void cb_reserve_back(uint32_t, uint32_t) {}
inline void cb_wait_front(uint32_t, uint32_t) {}
inline void cb_pop_front(uint32_t, uint32_t) {}
inline void noc_async_write(uint32_t, uint64_t, uint32_t) {}
inline void noc_async_write_barrier() {}
inline void noc_async_read_barrier() {}
inline void noc_async_read(uint64_t from, uint32_t to, uint32_t bytes) {            // the words of the buffer are their numbers
    const uint32_t page = from >> 32, offset = uint32_t(from);
    expect(bytes && offset+bytes <= 2048 && offset%64 == to%64, "a read of", bytes);
    for (uint32_t i = 0; i < bytes; i += 4) *reinterpret_cast<uint32_t*>(uintptr_t(to+i)) = page*512+(offset+i)/4;
}
inline void cb_push_back(uint32_t, uint32_t);
#include "v41_greedy_io.cpp"
inline void cb_push_back(uint32_t i, uint32_t) {
    if (i) return;
    const uint32_t row = tasks/SAMPLE_PARTS, base = cb[9][0]-SAMPLE_OFFSET;
    for (uint32_t w = 0; w < sample::span; ++w) expect(cb[0][w] == row*SAMPLE_WIDTH+base+w, "word", w);
    expect(base <= first[row], "a gap before column", base);
    if (base+sample::span > first[row]) first[row] = base+sample::span;
    ++tasks;
}
int main() {
    kernel_main();
    expect(tasks == ROWS*SAMPLE_PARTS, "windows", tasks);
    for (uint32_t columns : first) expect(columns == SAMPLE_WIDTH, "columns", columns);
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            for name in 'v41_greedy_io.cpp', 'v41_greedy.hpp':
                shutil.copy(Path(vocab_head.__file__).parents[1].joinpath('kernels')/name, tmp)
            (Path(tmp)/'v41_graph.hpp').write_text('')                      # the kernel finds this one
            (Path(tmp)/'run.cpp').write_text(mock)
            for (ranks, cards), stripes in parallel.VOCAB_SPLITS.items():
                for card in range(1, len(stripes), 2) if cards > 1 else ():
                    defines = dict(SAMPLE_WIDTH=32*stripes[card], SAMPLE_OFFSET=32*sum(stripes[:card]), SAMPLE_PARTS=PARTS, SAMPLE_PAGED=1, SAMPLE_CHECK=0, SAMPLE_MERGE=0, GRAPH_SIDE=0, ROWS=8)
                    with self.subTest(layout=f'{ranks}x{cards}', card=card):
                        subprocess.run(['c++', '-std=c++20', '-O1', '-w', '-no-pie', *(f'-D{k}={v}' for k, v in defines.items()),
                                        f'{tmp}/run.cpp', '-o', f'{tmp}/run'], check=True)
                        done = subprocess.run([f'{tmp}/run'], capture_output=True, text=True)
                        self.assertEqual((done.returncode, done.stdout), (0, ''))


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device')
class StateFusionDevice(unittest.TestCase):
    """On one card: the residual with the collapse behind it is one program or two, with the same words. A graph of the draft model with
    five rows, and the head of the target with six."""
    def test_fused_state_bit_exact(self):
        import ttnn as tt
        from rapidtt.v41 import hyper_streams
        from rapidtt.v41.graph import Graph, Storage
        from rapidtt.v41.weight_stream import host_u32
        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        self.addCleanup(tt.close_mesh_device, card)
        rng = np.random.default_rng(1214)
        names = ('mtp.1.attn_norm.weight', 'mtp.2.norm.weight')
        scales = {k: rng.standard_normal(5120, dtype='f') for k in names}
        for b, expert_set in ((5, None), (6, SimpleNamespace())):
            dev = SimpleNamespace(tt=tt, cards=[card], weight=scales.__getitem__, expert_set=expert_set)
            storage = Storage(dev, 0, 32)
            self.addCleanup(storage.close)
            g = Graph(storage, 0, b, [])
            self.addCleanup(g.close)
            self.assertEqual(hyper_streams._split(g), 5 if b == 6 else 1)
            hs = [g.empty(b, 20480) for _ in range(4)]
            gates, y = g.empty(b, 32), g.empty(b, 5120)
            xs = [g.empty(b, 5120) for _ in range(4)]
            acts = [g.bf16(b, 5120) for _ in range(4)]
            hyper_streams.residual_collapse(g, hs[0], gates, y, names[0], xs[0], acts[0])
            hyper_streams.residual(g, hs[1], gates, y)
            hyper_streams.collapse(g, hs[1], gates, names[0], xs[1], activation=acts[1])
            hyper_streams.residual_head(g, hs[2], gates, y, names[1], xs[2], acts[2])
            hyper_streams.residual(g, hs[3], gates, y)
            hyper_streams.collapse(g, hs[3], gates, names[1], xs[3], head=True, activation=acts[3])
            # BF16 rows are read through uint32 copies (test_v41_hyper_streams's convention)
            packed = [g.empty(b, 2560) for _ in acts]
            for a, w in zip(acts, packed):
                g.copy(a, w)
            for fn, tensors, desc in g.ops:
                fn(tensors, desc)
            g.capture()
            for again in range(3):
                h = rng.standard_normal((b, 4, 5120), dtype='f')
                gg = rng.standard_normal((b, 32), dtype='f')
                yy = rng.standard_normal((b, 5120), dtype='f')
                gg[:, 24:] = np.nan
                h[0, :, 0] = [1-2**-13, -1+2**-13, 0, 0]
                gg[0, :2] = 1+2**-13
                h[1] *= 1.e-11
                yy[1] *= 1.e-11
                h[2] = 1
                if again:
                    h[3, 3, -1] = 32
                    yy[4] = -yy[4]*1e3
                flat = h.reshape(b, -1)
                for t in hs:
                    tt.copy_host_to_device_tensor(host_u32(tt, flat.view('I')), t)
                tt.copy_host_to_device_tensor(host_u32(tt, gg.view('I')), gates)
                tt.copy_host_to_device_tensor(host_u32(tt, yy.view('I')), y)
                tt.execute_trace(card, g.trace, blocking=True)
                words = [[np.asarray(t.cpu().to_numpy()) for t in ts] for ts in (hs, xs, packed)]
                with self.subTest(b=b, again=again):
                    for kind in words:
                        self.assertGreater(kind[0].size, 0)
                        self.assertNotEqual(kind[0].dtype, object)
                        np.testing.assert_array_equal(kind[0], kind[1])
                        np.testing.assert_array_equal(kind[2], kind[3])
                    # not vacuous: the update and the RMS-normalized collapse are live
                    comb = gg[:, 8:24].reshape(b, 4, 4)
                    state = np.einsum('bst,bsk->btk', comb, h.astype('d')) + gg[:, 4:8, None]*yy[:, None]
                    np.testing.assert_allclose(words[0][0].view('f').reshape(h.shape), state, rtol=3e-6, atol=3e-6)
                    self.assertTrue(np.isfinite(words[1][2].view('f')).all())
                    self.assertGreater(np.abs(words[1][0].view('f')).max(), 0)
        print('silicon: ResidualCollapse/ResidualHead bit-exact vs Residual+Collapse/Head, B5 + B6(TFMT), 3 replays',
              flush=True)


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN'), 'requires a free TT-NN device')
class HeadFirstDevice(unittest.TestCase):
    """On one card: the four quarters' SAMPLE_PAGED stage 0 (hub row-major, leaf wire pages) + the SAMPLE_QUAD
    merge give the plain one-card select's IDs on adversarial logits."""
    def test_quarters_and_quad_merge(self):
        import ttnn as tt
        from rapidtt.v41 import greedy
        from rapidtt.v41.graph import Graph, Storage
        from rapidtt.v41.weight_stream import host_u32
        card = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        self.addCleanup(tt.close_mesh_device, card)
        dev = SimpleNamespace(tt=tt, cards=[card])
        storage = Storage(dev, 0, 32)
        self.addCleanup(storage.close)
        widths, first = vocab_head.geometry()
        rng = np.random.default_rng(14)
        for b in (6, 8, 7, 1):
            g = Graph(storage, 0, b, [])
            self.addCleanup(g.close)
            logits = g.empty(b, VOCAB)
            ref = greedy.select(g, logits)
            parts, tables = [], []
            for j, (n, c0) in enumerate(zip(widths, first)):
                leaf = j % LAYOUT.cards == LEAF
                t = g.empty(parallel.wire_pages(b, n*4), 512) if leaf else g.empty(b, n)
                table = g.empty(parallel.wire_pages(b, PARTS*8), 512)
                vocab_head._stage0(g, t, table, n, c0, leaf)
                parts.append((t, leaf, n, c0))
                tables.append(table)
            ids = g.empty(1, b)
            vocab_head._merge(g, tables, ids)
            for fn, tensors, desc in g.ops:
                fn(tensors, desc)
            g.capture()
            for trial in range(3):
                x = HeadFirstSelect().rows(rng, b) if b > 1 else rng.standard_normal((1, VOCAB)).astype(np.float32)
                tt.copy_host_to_device_tensor(host_u32(tt, x.view('I')), logits)
                for t, leaf, n, c0 in parts:
                    q = np.ascontiguousarray(x[:, c0:c0+n])
                    if leaf:
                        buf = np.zeros((parallel.wire_pages(b, n*4), 512), np.float32)
                        buf.reshape(-1)[:b*n] = q.reshape(-1)
                        q = buf
                    tt.copy_host_to_device_tensor(host_u32(tt, q.view('I')), t)
                tt.execute_trace(card, g.trace, blocking=True)
                got = np.array(ids.cpu().to_numpy()).reshape(-1)[:b]
                want = np.array(ref.cpu().to_numpy()).reshape(-1)[:b]
                with self.subTest(b=b, trial=trial):
                    np.testing.assert_array_equal(got, want)
                    np.testing.assert_array_equal(got, reference(x))
            if b == 8:                              # the maximum at the begin and at the end of every page of the leaves
                peaks = [i+j for i in range(0, VOCAB, 512) for j in (0, 511) if i+j < VOCAB]
                peaks += [0]*(-len(peaks) % b)
                for some in np.asarray(peaks).reshape(-1, b):
                    x = np.zeros((b, VOCAB), np.float32)
                    x[np.arange(b), some] = 1
                    for t, leaf, n, c0 in parts:
                        q = np.zeros((parallel.wire_pages(b, n*4), 512) if leaf else (b, n), np.float32)
                        q.reshape(-1)[:b*n] = x[:, c0:c0+n].reshape(-1)
                        tt.copy_host_to_device_tensor(host_u32(tt, q.view('I')), t)
                    tt.execute_trace(card, g.trace, blocking=True)
                    np.testing.assert_array_equal(np.array(ids.cpu().to_numpy()).reshape(-1)[:b], some)
        print('silicon: head-first quarters + quad merge == one-card select (B6/B8/B7/B1, ties, +-0, NaN/Inf)', flush=True)
