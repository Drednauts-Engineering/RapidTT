"""What the experts compute in a chunk (Experts.pairs, compute and gather in nn/moe.py) against qwen4_reference, for choices that the test makes:
tools/sim 1 -m unittest tests.test_nn_experts_chunk.Chunks. And how long it takes: tests.test_nn_experts_chunk.Speed, on a card."""
from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nn import moe
from rapidtt.nn.launch import KERNELS, Launch, Marks
from rapidtt.nn.moe import Experts, Shape
from rapidtt.nn.rows import Rows, Run
from rapidtt.nn.weights import TILE_BYTES
from tests import nn_plain as plain, qwen4_reference as reference
from tests.test_nn_moe import MANY, MISTRAL, NANO, QWEN, Random, bf16
from tests.test_nn_moe import Cards as OnCards
from tools import measure                       # it has to see which line sends which program


def choice(rng, rows, s, lean=1.):
    """[rows, chosen] experts in rising order, and their weights. lean: how much the rows prefer the same ones. At 1 it is about as in a text: of 2,048
    rows with 10 of 512 experts one gets 900 rows, half of them less than 15, and 100 none."""
    rank = np.arange(s.experts)*512/s.experts
    liked = lean*(-.7*np.log(rank+5)-rank/170-(rank/420)**6)
    score = liked+rng.gumbel(size=(rows, s.experts))                # the largest ones are a choice without repetition
    ids = np.sort(rng.permutation(s.experts)[np.argpartition(-score, s.chosen, 1)[:, :s.chosen]], 1)
    weights = rng.random(ids.shape, 'f')+.1
    return ids, weights/weights.sum(1, keepdims=True)*s.scale


def tables_of(experts, most, live, ids, weights, shared=None):
    """What Experts.pairs() makes for a chunk whose parts have `most` rows, of which `live` are there (a number for each part), and these choices of the rows
    that are there. shared: how much the shared expert counts for them."""
    cards, rows, choices, at = experts.cards, [], [], 0
    for n in live:
        rows.append(Rows(cards, most))
        rows[-1].send([Run(0, 0, [0]*n)])
        choices.append(plain.choices_of(cards, most, ids[at:at+n], weights[at:at+n], shared if shared is None else shared[at:at+n]))
        at += n
    return experts.pairs(choices, rows)


class Cards(OnCards):
    def experts_of(self, s, expert, homes=None):
        weights, have = self.weights(s, expert)
        return Experts(self.cards, weights, 'layers.0.experts', s, 'layers.0.shared' if s.shared else None, homes=homes), have

    def numbers(self, s, live, most):
        """The input of the experts for every part, [most, width]."""
        return [bf16(self.rng.standard_normal((most, s.io), 'f')) for _ in live]

    def put_all(self, parts):
        return [self.cards.put(a[None, None], self.cards.tt.bfloat16) for a in parts]

    def want(self, s, z, live, ids, weights, have, shared=None):
        x = np.concatenate([a[:n] for a, n in zip(z, live)])
        y = reference.experts(s, x, ids, weights, have)
        return y if shared is None else y+shared[:, None]*reference.feed(x, have['shared_up'], have['shared_down'], s.activation, s.gated)

    def sums(self, experts, table, live):
        """The rows that are there in all parts, the sums of all cards."""
        out = []
        for i, n in enumerate(live):
            y = experts.gather(table, i)
            parts = self.read(self.cards.sum(y))[:1] if self.cards.hosts > 1 else self.read(y)
            out.append(sum(parts)[:n])
        return np.concatenate(out)


class Chunks(Cards):
    def check(self, s, most, live, expert, lean=1.):
        """Against the reference, and the same bits as part by part."""
        experts, have = self.experts_of(s, expert)
        ids, weights = choice(self.rng, sum(live), s, lean)
        shared, z = self.rng.random(sum(live), 'f') if s.shared else None, self.numbers(s, live, most)
        x = self.put_all(z)
        table = tables_of(experts, most, live, ids, weights, shared)
        experts.compute(x, table)
        got, want = self.sums(experts, table, live), self.want(s, z, live, ids, weights, have, shared)
        off = np.sqrt(np.square(got-want).mean()/np.square(want).mean())
        print(f'{s.activation} {expert}, {live} of {most} rows: off by {off:.1e} of it', flush=True)
        self.assertLess(off, .008)                      # the FPU takes only 7 bits of the inputs
        if len(live) > 1:
            at = 0
            for a, n in zip(x, live):
                one = tables_of(experts, most, [n], *(v[at:at+n] for v in (ids, weights)), shared if shared is None else shared[at:at+n])
                experts.compute([a], one)
                np.testing.assert_array_equal(self.sums(experts, one, [n]), got[at:at+n])
                at += n

    def test_apart(self):
        """The step's units of up and separate rows of down make the same bits in a chunk, including slices that start on another bank."""
        for width, inner, room in (1536, 896, 700000), (768, 1024, moe.ROOM):
            with self.subTest(width=width), patch.object(moe, 'ROOM', room):
                s = replace(MISTRAL, width=width, experts=32, inner=inner*self.cards.n)
                w = Random(self.rng)
                w.add('e.up', (s.experts*s.io, s.inner), 'mxfp4')
                w.add('e.down', (s.experts*s.inner, s.io), 'mxfp4')
                exp = w.have['e.down'][0].reshape(-1, 576)[:, :64]
                exp -= self.rng.integers(0, 5, exp.shape, np.uint8)
                live = [85]
                x = self.put_all(self.numbers(s, live, 256))
                picks = choice(self.rng, sum(live), s, 0)
                for apart in False, True:
                    with patch.object(moe, 'SPARSE', apart):
                        e = Experts(self.cards, w, 'e', s)
                        tables = tables_of(e, 256, live, *picks)
                        if apart:
                            with Marks(self.cards) as marks:
                                e.compute(x, tables)
                                if 'RAPIDTT_SIMULATED' not in os.environ:
                                    clocks = self.cards.read(marks.words)[0].reshape(-1, 5, 16)
                                    clocks = clocks[clocks[:, 0, 1] > 0]
                                    units = clocks[:, 0, 4].sum()
                                    one = (clocks[:, :2, 3]-clocks[:, :2, 0]).sum(0)//units
                                    turn = clocks[:, 2:, 12].sum(0)//units
                                    us = (clocks[:, :2, 2].max()-clocks[:, :2, 0].min())/1350
                                    print(f'{units} units in {us:.2f} us; clocks per unit turning down: movers {one}, unpack/math/pack {turn}', flush=True)
                        else:
                            e.compute(x, tables)
                        got = self.sums(e, tables, live)
                        if not apart:
                            want, slices = got, tables.room.slices
                            self.assertTrue(want.any())
                            continue
                        self.assertEqual(tables.room.slices, slices)
                        np.testing.assert_array_equal(got, want)
                        print(f'{width} outputs, slices={slices}, slots={tables.room.slots}: identical bits', flush=True)

    def test_formats(self):
        for s, expert in (QWEN, 'bfp4'), (MANY, 'bfp4'), (replace(MISTRAL, hidden=512), 'bfp4'), (NANO, 'mxfp4'):
            with self.subTest(shape=s, expert=expert):
                self.check(s, 256, [203], expert, 0)

    def test_compact(self):
        """BFP2 up remains available for a second page, including when a block needs several slices."""
        for width, inner, room in (1536, 896, 700000), (768, 1024, moe.ROOM):
            with self.subTest(width=width), patch.object(moe, 'ROOM', room):
                self.check(replace(MISTRAL, width=width, experts=32, chosen=2, inner=inner*self.cards.n), 128, [79, 19], 'bfp2_t')

    def test_parts(self):
        """Pages of an expert have rows of several parts, and one of the parts is not full."""
        for s, expert in (QWEN, 'bfp4'), (NANO, 'mxfp4'):
            with self.subTest(shape=s, expert=expert):
                self.check(s, 256, [256, 256, 100], expert)

    def test_slices(self):
        """Experts that are too large for a block."""
        with patch.object(moe, 'ROOM', 700000):
            s = replace(MISTRAL, width=1536, experts=32, inner=896)
            self.assertEqual(moe.chunk_room(s, ['mxfp4'], s.inner//32//s.columns, moe.blocks(self.cards)).slices, 2)
            self.check(s, 256, [256, 90], 'mxfp4')


# What copies of the kernels leave out, to see how long the rest takes
WITHOUT = dict(
    weights=('nn_experts_list.hpp', (
        '            noc_async_read_one_packet(nn::bank((e.turn+u+p) % nn::banks, e.address+u*unit+p/nn::banks*bytes), to+n*bytes, bytes);\n',
        '                    noc_async_read_one_packet(nn::bank((e.turn+u+p) % nn::banks, from), at+a*tile, (b-a)*tile);\n')),
    rows=('nn_experts_chunk_io.cpp', ('            noc_async_read_one_packet(row_of_x(from[2*r], i*line), at, line);\n',)),
    results=('nn_experts_chunk_io.cpp', (
        '                noc_async_write_one_packet(from+r*line, nn::page(to, 64*width, e.first_pair+32*now.p+r, i*line), line, noc_index, other_way);\n',)),
    exchange=('nn_experts_chunk_io.cpp', ('        if (bytes) mcast::write(from, all(from), bytes, size-1);\n',)),              # x and h: only the flags
    up=('nn_experts_chunk_compute.cpp', (
        '                for (uint32_t k = 0; k < width; k += 8) Format::times(cb_x, k, cb, (u-first)*up_tiles+k*outs+o, go_up, 8, outs);\n',)),
    down=('nn_experts_chunk_compute.cpp', ('        Format::times(cb_h, 0, cb, down_at+part*go_down, go_down, j.units*columns, piece);\n',)),
    act=('nn_experts_chunk_compute.cpp', ('                PACK((activate<some, Format::upper>(reinterpret_cast<const volatile uint32_t*>(j.weights), j.rows)));\n',)),
    make=('nn_experts_chunk_compute.cpp', ('        Format::prepare(cb, 0, slot);                   // it waits for them itself\n',)),
    tiles=('nn_experts_chunk_compute.cpp', ('    tilize_block(cb_rows, piece, cb_own_x, 0, i*piece);\n', '    tilize_init(cb_rows, piece, cb_own_x);\n',
                                            '    tilize_uninit(cb_rows, cb_own_x);\n')))


@unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'a simulator tells no time')
class Speed(Cards):
    trace_bytes = 64 << 20

    def without(self, *what):
        """A Launch whose kernels leave this out."""
        copies = {}
        for name, parts in (WITHOUT[w] for w in what):
            if name not in copies:
                copies[name] = (KERNELS/name).read_text()
            for part in parts:
                part, instead = part if isinstance(part, tuple) else (part, ';\n' if part[-1] == '\n' else '')
                self.assertEqual(copies[name].count(part), 1, part)
                copies[name] = copies[name].replace(part, instead)
        folder = Path(self.folder).resolve()/('_'.join(what) or 'all')
        folder.mkdir(exist_ok=True)
        # A kernel takes the headers that stand beside it before all others
        for name in ('nn_experts_chunk_io.cpp', 'nn_experts_chunk_compute.cpp', *copies) if copies else ():
            (folder/name).write_text(copies.get(name) or (KERNELS/name).read_text())
        return self.copies(folder)

    def copies(self, folder):
        """A Launch that takes the kernels of this folder in place of those with the same names."""
        class Other(Launch):
            def kernel(self, config, name, *more):
                super().kernel(config, str(folder/name) if folder and (folder/f'{name}.cpp').exists() else name, *more)
        return patch.object(moe, 'Launch', Other)

    def nano(self, inner):
        """What one of several cards has of Mistral 5 Nano, chunks of 2,048 and of 8,192 rows that choose as those of a text: experts.compute() of them, and what
        that has to read."""
        s = Shape(hidden=768, experts=512, chosen=10, inner=inner, gated=False, activation='relu2', score='sigmoid', bias='score')
        w = Random(self.rng)
        w.add('experts.up', (s.experts*s.io, inner), 'mxfp4')
        w.add('experts.down', (s.experts*inner, s.io), 'mxfp4')
        experts, z = Experts(self.cards, w, 'experts', s), self.put_all(self.numbers(s, [2048]*4, 2048))
        for parts in 1, 4:
            table = tables_of(experts, 2048, [2048]*parts, *choice(self.rng, 2048*parts, s))
            yield parts, experts, z[:parts], table, s.experts*TILE_BYTES['mxfp4']*2*inner//32*s.io//32

    def test_nano(self):
        """All that a chunk does with the experts."""
        for inner in 2048, 1024:
            for parts, experts, z, table, reads in self.nano(inner):
                def run():
                    experts.compute(z, table)
                    for i in range(parts):
                        y = experts.gather(table, i)
                    return y
                measure.program(self.cards, f'experts, inner {inner}, {parts} x 2,048 rows', run, 60, 8, reads=reads)

    # What a core notes in a step (kernels/nn_experts_io.cpp, nn_experts_compute.cpp)
    STAGES = {(0, 2): 'the inputs are there', **{(noc, 8+i): f'weights {i} on NoC {noc}' for i in (1, 2, 3) for noc in (0, 1)},
              (2, 1): 'those of up are ready', (4, 1): 'the inner values', (2, 2): 'those of down are ready', (4, 2): 'the outputs of a unit',
              (0, 5): 'of all units of a core', (0, 6): 'they are sent', (4, 3): 'the sums of all cores'}
    ways = [('', None)]                                 # of the kernels: a name, and where their copies are

    def test_steps(self):
        """The same experts in a step, on one of four cards and of two: one row, and more that choose as if each was alone."""
        for inner in 1024, 2048:
            s, w = replace(NANO, experts=320, chosen=10, inner=inner), Random(self.rng)
            w.add('experts.up', (s.experts*s.io, s.inner), 'mxfp4')
            w.add('experts.down', (s.experts*s.inner, s.io), 'mxfp4')
            experts = Experts(self.cards, w, 'experts', s)
            for most in 1, 8, 16, 32:
                rows, z = Rows(self.cards, most), self.put(bf16(self.rng.standard_normal((32 if most > 8 else 8, s.io), 'f')))
                ids = self.rng.permutation(s.experts)[:10*most].reshape(most, 10)
                table = self.table(s, experts, most, ids, self.rng.random((most, 10), 'f')+.1, None)
                for name, folder in self.ways:
                    with self.copies(folder):
                        with Marks(self.cards) as marks:
                            for _ in range(3):          # the first time the kernels have to come
                                experts.step(z, table, rows)
                            print(f'step, inner {inner}, {most} rows{name}: us, the first core, the middle one, the last\n{marks.table(self.STAGES)}', flush=True)
                        measure.program(self.cards, f'step, inner {inner}, {most} rows{name}', lambda: experts.step(z, table, rows), 100, 10,
                                        reads=ids.size*TILE_BYTES['mxfp4']*2*inner//32*24)

    def test_lines(self):
        """For tools.measure --passes time,lines: what the processors of a core wait for, also when there is nothing to compute."""
        for parts, experts, z, table, reads in self.nano(1024):
            for what in ((), self.MATH) if parts == 4 else ():
                with self.without(*what):
                    measure.program(self.cards, f'{parts} x 2,048 rows{", without " if what else ""}{", ".join(what)}', lambda: experts.compute(z, table), 24, 4, reads=reads)

    MATH = 'weights', 'make', 'act', 'up', 'down'       # nothing to compute, and no weights for that

    def test_parts(self):
        """Where the time goes: programs that leave something out."""
        math = self.MATH
        cases = [(), *(('weights', *more) for more in ((), ('make',), ('act',), ('tiles',), ('up',), ('down',))),
                 *((*math, *more) for more in ((), ('results',), ('rows',), ('exchange',), ('tiles',), ('results', 'rows', 'exchange', 'tiles')))]
        for inner in 2048, 1024:
            for parts, experts, z, table, reads in self.nano(inner):
                for what in cases if parts == 4 else cases[:2]:
                    with self.without(*what):
                        measure.program(self.cards, f'inner {inner}, {parts} x 2,048 rows{", without " if what else ""}{", ".join(what)}',
                                        lambda: experts.compute(z, table), 24, 4, reads=reads)


if __name__ == '__main__':
    unittest.main()
