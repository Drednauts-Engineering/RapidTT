"""The router and the experts (nn/moe.py) against qwen4_reference, on any number of cards: tools/sim 1|2|4 -m unittest tests.test_nn_moe"""
from dataclasses import replace
import os
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nn import moe, push
from rapidtt.nn.ahead import Ahead
from rapidtt.nn.cards import Recording
from rapidtt.nn.launch import Launch, Marks
from rapidtt.nn.matrix import Block, Matrix
from rapidtt.nn.moe import ROOM, Experts, Held, Router, Shape, Whole, chunk_room, room, sum_room
from rapidtt.nn.rows import NONE, Rows, Run, everywhere, line
from rapidtt.nn.weights import TILE_BYTES, Weights, Writer, pack, unpack
from tests import nn_plain as plain, qwen4_reference as reference
from tests.on_cards import Late, bring, cards, soil
from tests.test_nn_matrix import on_host
from tests.test_nn_speed import Random as Tiles
from tools import measure                       # it has to see which line sends which program

QWEN = Shape(hidden=512, experts=32, chosen=4, inner=512, shared=True)          # units of 4 columns
MANY = replace(QWEN, experts=64, inner=1024)                                    # 520 units, several for a core
MISTRAL = Shape(hidden=768, width=512, experts=32, chosen=5, inner=256, gated=False, activation='relu2', score='sigmoid', bias='score',
                scale=3.16)
NANO = replace(MISTRAL, width=768, inner=1024)                                  # units like those of Mistral 5 Nano, a quarter of them
ROUTER = replace(QWEN, experts=256, chosen=8, inner=128)                        # to test it nobody needs large experts
BIASED = replace(MISTRAL, experts=512, chosen=10, inner=64)


def dealt(whole, count):
    """Which card computes each expert, if so many rows of a chunk take it: of the two that have it (Whole.homes) the one that has less to do so far"""
    homes, pages, load = whole.homes(len(count)), -(-count//32), np.zeros(whole.n, int)
    card, two = homes[:, 0].copy(), homes[:, 0] != homes[:, 1]
    np.add.at(load, card[~two], pages[~two])
    for e in sorted(np.flatnonzero(two), key=lambda e: -pages[e]):
        card[e] = min(homes[e], key=lambda c: load[c])
        load[card[e]] += pages[e]
    return card


def bf16(x):
    u = np.ascontiguousarray(x, '<f4').view('<u4')
    return ((u+0x7fff+(u >> 16 & 1)) & 0xffff0000).view('<f4')


class Buffers(unittest.TestCase):
    """Without cards"""
    def test_every_step_fits(self):
        """What a program takes of L1 leaves the last 192 KB to the tables and lines that stay there. A line is 1 tile a core up to 110."""
        two = dict(gated=False, activation='relu2')
        shapes = {'Qwen4': (Shape(hidden=2048, experts=256, chosen=8, inner=512, shared=True), ('bfp4', 'bfp8'))}
        for name, s in (('Nano', Shape(hidden=3072, width=768, experts=512, chosen=10, inner=4096, **two)),
                        ('Flash', Shape(hidden=5632, width=1536, experts=512, chosen=10, inner=7168, **two))):
            shapes |= {f'{name}, {format}': (s, (format,)) for format in ('bfp4', 'mxfp4')}
        for width in 512, 1024:
            s = Shape(hidden=3072, width=width, experts=512, chosen=10, inner=4096, shared=True, **two)
            shapes |= {f'width {width}, {formats}': (s, formats) for formats in (('bfp4', 'bfp8'), ('bfp8', 'bfp8'))}
        for name, (s, formats) in shapes.items():
            for most in 1, 8, 16, 32:
                buffers = room(s, formats, most, 1, 110)
                taken = sum(bytes for bytes, _ in buffers)
                ring = next(bytes for bytes, views in buffers if views[0][0] == 1)
                units = ring//(s.io//32*s.columns*(2+s.gated)*TILE_BYTES[formats[0]])
                print(f'{name}, {most} rows: {taken} of {ROOM} bytes, {units} units ahead')
                self.assertLessEqual(taken, ROOM)
                for bytes, views in buffers:
                    self.assertFalse(any(bytes % size for _, _, size, _ in views), views)


    def test_every_chunk_fits(self):
        """So do those of a chunk, on one, two and four cards. x and h have room for two pages of pairs where that is possible."""
        two = dict(gated=False, activation='relu2')
        nano, flash = (Shape(hidden=hidden, width=width, experts=512, chosen=10, inner=inner, **two)
                       for hidden, width, inner in ((3072, 768, 4096), (5632, 1536, 7168)))
        for name, s, formats, cards in (('Qwen4', Shape(hidden=2048, experts=256, chosen=8, inner=512, shared=True), ('bfp4', 'bfp8'), (1, 2, 4)),
                                        *((name, s, (format,), cards) for name, s, cards in (('Nano', nano, (1, 2, 4)), ('Flash', flash, (2, 4)))
                                          for format in ('bfp4', 'mxfp4'))):
            for n in cards:
                units = s.inner//n//32//s.columns
                buffers, depth, slot, slots, slices = chunk_room(s, formats, units, 13)
                taken = sum(bytes for bytes, _ in buffers)
                print(f'{name}, {n} cards, {formats[0]}: {units} units in {slices} slices, {taken} of {ROOM} bytes, {depth} pages of pairs, weights of '
                      f'{slots} experts')
                self.assertLessEqual(taken, ROOM)
                for bytes, views in buffers:
                    self.assertFalse(any(bytes % size for _, _, size in views), views)
        # Weights in mxfp4 are made ready 8 tiles at a time: with fewer in the last page the kernel would go beyond the end of the buffer.
        for inner in 64, 128, 256, 1024:
            small = Shape(hidden=512, width=512, experts=32, chosen=5, inner=inner, **two)
            self.assertEqual(chunk_room(small, ('mxfp4',), inner//32//small.columns, 13).slot % 8, 0)
        # Qwen4 in two programs: beside x, and beside the sums, there is room for h of all pairs, or of nearly all that one of four cards has.
        s, formats, all = Shape(hidden=2048, experts=256, chosen=8, inner=512, shared=True), ('bfp4', 'bfp8'), 110
        for n, rows in (1, 4096), (4, 8192):
            up, down = chunk_room(s, formats, 16, 13, False).buffers, sum_room(s, formats, 16, rows, 13)[0]
            for bytes, views in *up, *down:
                self.assertFalse(any(bytes % view[2] for view in views), views)
            taken = [sum(bytes for bytes, _ in up)-(-rows//all)*4096, sum(bytes for bytes, _ in down)]
            near, most = (ROOM-max(taken))//32768*all, (rows*9//32+128)//n      # pages. Half of the last page of every expert is empty
            print(f'Qwen4, one of {n} cards, {rows} rows: {taken} of {ROOM} bytes, {near} pages of h in L1 of {most}')
            self.assertGreater(near, .95*most)


class Random:
    """Weights in memory, of the size of a model, without any rounding: random tiles whose exponents are all the same."""
    def __init__(self, rng):
        self.rng, self.have = rng, {}

    def add(self, name, shape, format):
        down, size = -(-shape[0]//32), TILE_BYTES[format]
        n = down*-(-shape[1]//32)
        if format == 'bf16':
            a = self.rng.standard_normal((n, size//2), 'f')*2/np.sqrt(shape[0])
            tiles = ((np.ascontiguousarray(bf16(a)).view('<u4') >> 16).astype('<u2')).view(np.uint8)
        elif format == 'fp32':
            tiles = self.rng.standard_normal((n, size//4), '<f4').view(np.uint8)
        else:
            tiles = self.rng.integers(0, 256, (n, size), np.uint8)
            for code, sign in ((0x0f, 0x08), (0xf0, 0x80)) if TILE_BYTES[format] == TILE_BYTES['bfp4'] else ((0xff, 0x80),):
                tiles[tiles & code == sign] &= 0xff ^ sign      # there is no negative zero
            tiles[:, :64] = 120                         # about 1/128
        self.have[name] = tiles.reshape(down, -1, size), format, shape

    def tiles(self, name):
        return self.have[name][0]

    def format(self, name):
        return self.have[name][1]

    def shape(self, name):
        return self.have[name][2]

    def inner(self, i, n):
        return i, n

    def forget(self, name):
        pass

    def value(self, name, rows=None):
        tiles, format, shape = self.have[name]
        rows = slice(None) if rows is None else rows
        part = tiles[rows]
        return unpack(part.reshape(-1, part.shape[-1]), format, (len(part)*32, shape[1]))


class Cards(unittest.TestCase):
    def setUp(self):
        self.cards = cards(trace_bytes=self.trace_bytes)
        self.addCleanup(self.cards.close)
        soil(self.cards)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder, self.rng, self.sets = folder.name, np.random.default_rng(0), 0

    def weights(self, s, expert='bfp4', shared='bfp8', router='bf16', dead=None):
        """A set with a router and experts of shape s, random. Returns it, and its values as the cards have them, for qwen4_reference. dead: [experts, inner],
        the inner values that do nothing."""
        self.sets += 1
        folder, normal = f'{self.folder}/{self.sets}', self.rng.standard_normal
        w = Writer(folder, {})
        w.add('layers.0.moe.router', normal((s.hidden, s.experts+s.shared), 'f')*2/np.sqrt(s.hidden), router)
        if s.bias:
            w.add('layers.0.moe.bias', normal((1, s.experts), 'f')*.2, 'fp32')
        for name, count, format in ('experts', s.experts, expert), *([('shared', 1, shared)] if s.shared else []):
            w.add(f'layers.0.{name}.up', normal((count*s.io, s.inner*(1+s.gated)), 'f')/np.sqrt(s.io), format)
            down = normal((count*s.inner, s.io), 'f')/np.sqrt(s.inner)
            w.add(f'layers.0.{name}.down', down if dead is None else np.where(dead.reshape(-1, 1), np.float32(0), down),
                  'mxfp4' if format == 'bfp2_t' else format)
        w.close()
        w = Weights(folder)

        def value(name):
            tiles = w.tiles(f'layers.0.{name}')
            return unpack(tiles.reshape(-1, tiles.shape[-1]), w.format(f'layers.0.{name}'), w.shape(f'layers.0.{name}'))
        matrix = value('moe.router')
        have = dict(router=matrix[:, :s.experts], up=value('experts.up').reshape(s.experts, s.io, -1),
                    down=value('experts.down').reshape(s.experts, s.inner, s.io))
        if s.bias:
            have['bias'] = value('moe.bias')
        if s.shared:
            have |= dict(shared_gate=matrix[:, s.experts:], shared_up=value('shared.up'), shared_down=value('shared.down'))
        return w, have

    trace_bytes = 16 << 20

    def blocks(self):
        """The numbers of the cores of each block (kernels/nn_experts_blocks.hpp), [blocks, 8]"""
        wide, high = self.cards.grid.x, self.cards.grid.y
        return np.array([[wide*(b//wide*8+i)+b % wide for i in range(8)] for b in range(high//8*wide)]
                        +[[wide*y+8*k+i for i in range(8)] for y in range(high//8*8, high) for k in range(wide//8)])

    def taken(self, experts, z, t, rows, live, times):
        """Computes a chunk so often, while Marks are open. Returns how many entries the list has, how often they were not all taken exactly
        once by the blocks in the first program and by the cores of a part in the second one, how often y had other bits than the first time, and by
        how much at most."""
        work, blocks = self.read(t.list)[0][0], self.blocks()
        n = int(work[0])
        there = work[8:8*n+8].reshape(-1, 8)[:, 5] > 0                      # some parts of the shared expert can have no pages

        def wrong(words):
            """words: of the cores that share a list, what note_taken() in kernels/nn_experts_list.hpp has left"""
            bits = np.unpackbits(np.ascontiguousarray(words[:, :11]).astype('<u4').view(np.uint8).reshape(len(words), -1), 1, bitorder='little')
            return bits[:, :n].sum(0).tolist() != there.astype(int).tolist() or words[:, 11].sum() != there.sum()
        up = down = others = 0
        first, most_off = None, 0.
        for _ in range(times):
            y = np.stack([a[0, 0, :live] for a in self.cards.read(experts.chunk(z, t, rows))])
            words = self.cards.read(self.open_marks.words)[0].reshape(-1, 5, 16)
            up += wrong(words[blocks[:, 0], 1, 4:])
            down += any(wrong(words[blocks[:, i], 0, 4:]) for i in range(8))
            first = y if first is None else first
            others += not np.array_equal(y, first)
            most_off = max(most_off, float(np.abs(y-first).max()))
        return n, up, down, others, most_off

    def runs(self, live):
        """Rows of some sequences. The others of the step are not there."""
        runs, at = [], 0
        while at < live:
            n = min(live-at, int(self.rng.integers(1, 6)))
            runs.append(Run(len(runs) % 8, int(self.rng.integers(0, 5000)), [1]*n))
            at += n
        return runs

    def line(self, a):
        tt, (rows, width) = self.cards.tt, a.shape
        x = tt.Tensor(np.ascontiguousarray(a, 'f').reshape(1, 1, rows, width), tt.bfloat16, layout=tt.TILE_LAYOUT, tile=tt.Tile((rows, 32)))
        return x

    def put(self, a):
        return self.cards.tt.to_device(self.line(a), self.cards.mesh, memory_config=line(self.cards, a.shape[1], a.shape[0]))

    def read(self, x):
        """[rows, columns] of every card of this host."""
        tt = self.cards.tt
        host = x.cpu().to(tt.ROW_MAJOR_LAYOUT).host_buffer()
        got = [np.asarray(host.get_shard(tt.MeshCoordinate(*divmod(i, self.cards.shape[1]))).__array__())
               for i in range(self.cards.first, self.cards.first+self.cards.per_host)]
        number = {tt.uint32: '<u4', tt.float32: '<f4'}.get(x.dtype)
        words = [a.view(number) if number else (a.view('<u2').astype('<u4') << 16).view('<f4') for a in got]
        return [w.reshape(-1, x.shape[-1]) for w in words]

    def chosen(self, s, x):
        """What a router's chunk has chosen, [rows, words] of every card of this host, as the pages stand in the GDDR."""
        host = x.cpu().host_buffer()
        return [np.asarray(host.get_shard(self.cards.tt.MeshCoordinate(*divmod(i, self.cards.shape[1]))).__array__()).view('<u4').reshape(-1, s.choice//4)
                for i in range(self.cards.first, self.cards.first+self.cards.per_host)]

    def table(self, s, experts, most, ids, weight, shared):
        """What the router would give: ids and weight [rows, chosen], shared [rows]."""
        places = self.read(experts.places)[0].reshape(-1, 2)
        used = ([s.experts] if s.shared else [])+sorted(set(ids.ravel().tolist()))
        words = np.zeros(-(-(4+(min(most*s.chosen, s.experts)+s.shared)*(4+most))//16)*16, '<u4')
        words[:2] = len(used), most
        for i, e in enumerate(used):
            entry = words[4+i*(4+most):][:4+most]
            entry[:3] = places[e, 0], e, places[e, 1]
            entry[4:4+len(ids)] = (shared if e == s.experts else (weight*(ids == e)).sum(1)).astype('<f4').view('<u4')
        table = everywhere(self.cards, len(words))
        everywhere(self.cards, words, table)
        return table

    def near(self, y, want, say, added=False):
        """The parts of all cards add up to it. added: y is their sum."""
        if added:
            y = self.read(y)[:1]
        elif self.cards.hosts > 1:
            y = self.read(self.cards.sum(y))[:1]
        else:
            y = [sum(self.read(y))]
        off = np.sqrt(np.square(y[0][:len(want)]-want).mean()/np.square(want).mean())
        print(f'{say}: off by {off:.2e} of it')
        self.assertLess(off, .005)
        return off


    def choices(self, s, table, most):
        """What every row takes, [rows, chosen]: -1 where a table has fewer."""
        entries = table[4:4+int(table[0])*(4+most)].reshape(-1, 4+most)[s.shared:]
        ids = np.full((most, s.chosen), -1)
        for r, share in enumerate(entries[:, 4:].T.copy().view('<f4')):
            mine = entries[share > 0, 1][:s.chosen]
            ids[r, :len(mine)] = mine
        return ids

    def right_table(self, s, x, have, rows, tables, places):
        most = rows.most
        alive = rows.words[4+most:][:most] != NONE
        x = x[:most][alive]
        chosen = self.choices(s, tables[0][0], most)[alive]
        ids, weight = reference.route(s, x, have, chosen if (chosen >= 0).all() else None)
        for t in tables:
            count, wide = int(t[0, 0]), 4+most
            self.assertEqual(t[0, 1:4].tolist(), [most, 0, 0])
            self.assertTrue((t[:, :4+count*wide] == t[0, :4+count*wide]).all(), 'not all cores have the same')
            entries = t[0, 4:4+count*wide].reshape(count, wide)
            names, takers = np.unique(ids, return_counts=True)
            self.assertEqual(entries[:, 1].tolist(), [s.experts]*s.shared+[*names[takers > 1], *names[takers == 1]])
            np.testing.assert_array_equal(entries[:, [0, 2]], places[entries[:, 1]])
            share = entries[:, 4:].copy().view('<f4')
            self.assertFalse(share[:, ~alive].any() or entries[:, 3].any())
            share, number = share[:, alive], entries[s.shared:, 1]
            if s.shared:
                np.testing.assert_allclose(share[0], reference.sigmoid(x @ have['shared_gate'])[:, 0], atol=1e-3)
            want, place = np.zeros((len(number), len(x)), 'f'), {e: i for i, e in enumerate(number.tolist())}
            for r in range(len(x)):
                want[[place[e] for e in ids[r].tolist()], r] = weight[r]
            np.testing.assert_array_equal(share[s.shared:] > 0, want > 0)
            np.testing.assert_allclose(share[s.shared:], want, atol=1e-3)
            print(f'{s.score} {s.bias} {most} rows ({len(x)}): {count} experts, weights off by {np.abs(share[s.shared:]-want).max():.1e}')


class Moe(Cards):
    def check_router(self, s, most, live, **formats):
        weights, have = self.weights(s, **formats)
        router = Router(self.cards, weights, 'layers.0.moe', s)
        places = self.rng.integers(0, 1 << 32, (s.experts+s.shared, 2), dtype='<u4')
        experts = SimpleNamespace(places=self.cards.put(places.reshape(1, -1), self.cards.tt.uint32, layout=self.cards.tt.ROW_MAJOR_LAYOUT))
        rows = Rows(self.cards, most)
        x = bf16(self.rng.standard_normal((rows.tile, s.hidden), 'f'))
        rows.send(self.runs(live))
        self.right_table(s, x, have, rows, self.read(router.step(self.put(x), rows, experts)), places)

    def test_router(self):
        for s, most, live in ((ROUTER, 1, 1), (ROUTER, 8, 5), (ROUTER, 16, 13), (ROUTER, 32, 27), (replace(ROUTER, shared=False), 32, 32), (BIASED, 1, 1),
                              (BIASED, 8, 3), (BIASED, 32, 32), (replace(BIASED, bias='logit'), 32, 30)):
            with self.subTest(shape=s, rows=most):
                self.check_router(s, most, live)

    def right_choices(self, s, x, have, live, choices):
        """What a router's chunk has chosen (kernels/nn_route_chunk.hpp) against the reference. The FPU aligns products to the largest of them
        and keeps 10 bits, so of two experts whose scores are that close it can take the other one. Returns the experts of every row, the
        weights that the reference gives them, and that of the shared expert."""
        logits = x[:live] @ have['router']
        value = logits if s.score == 'softmax' else reference.sigmoid(logits)
        score = {None: value, 'score': value+have.get('bias', 0), 'logit': logits+have.get('bias', 0)}[s.bias]
        right = np.sort(np.argsort(-score, 1, kind='stable')[:, :s.chosen], 1)
        last = -np.sort(-score, 1)[:, s.chosen-1]
        near = 1e-3*max(1, np.sqrt(np.square(x[:live]).mean()))             # what the FPU leaves open in a logit
        shared, off = reference.sigmoid(x[:live] @ have['shared_gate'])[:, 0] if s.shared else None, 0
        for page in self.chosen(s, choices):
            page = page[:live]
            got, ids = page[:, :s.chosen].copy().view('<f4'), page[:, s.chosen:].copy().view('<u2')[:, :s.chosen].astype(int)
            self.assertTrue((np.diff(ids, axis=1) > 0).all())
            other = (ids != right).any(1)
            for r in np.flatnonzero(other):
                self.assertLess(np.abs(score[r, np.setxor1d(ids[r], right[r])]-last[r]).max(), 3*near)
            v = np.take_along_axis(value, ids, 1).astype('d')
            weight = np.exp(v-v.max(1, keepdims=True)) if s.score == 'softmax' else v
            weight = (weight/weight.sum(1, keepdims=True)*s.scale).astype('f')
            np.testing.assert_allclose(got, weight, atol=2*near)
            off = max(off, np.abs(got-weight).max())
            if s.shared:
                np.testing.assert_allclose(page[:, s.chosen+(s.chosen+1)//2].copy().view('<f4'), shared, atol=2*near)
        print(f'{s.score} {s.bias} chunk of {len(x)} rows ({live}): weights off by {off:.1e}, {other.sum()} rows with another expert that is as good',
              flush=True)
        return ids, weight, shared

    def right_tables(self, s, ids, live, choices, places, t, homes=None):
        """The tables of a chunk (kernels/nn_experts_table.hpp). choices: what the router has given for each part of it. ids: the experts of the first
        `live` rows. places [cards, experts and what is behind them, 2]. homes: a Whole that has two cards for some experts"""
        some = s.experts+s.shared
        pages_ = [np.concatenate(parts) for parts in zip(*(plain.rows_of(self.cards, c, t.part, s.chosen, s.shared) for c in choices))]
        for page, pairs, lines, work, counted, place in zip(pages_, *map(self.read, (t.pairs, t.lines, t.list, t.counts)), places):
            pairs, most, (c, n) = pairs.reshape(-1, 2), t.part*len(choices), place[some].astype(int)      # larger chunks use the same memory
            here, rows = place[:s.experts, 1] > 0, np.bincount(ids.ravel(), minlength=s.experts)
            if homes:
                here &= dealt(homes, rows) == c
            count = np.where(here, rows, 0)
            tiles = -(-count//32)
            first, first_page = np.cumsum(count)-count, np.cumsum(tiles)-tiles
            part = np.arange(most//32*c//n*32, most//32*(c+1)//n*32)            # the rows whose shared expert is here
            total, whole = count.sum(), tiles.sum()
            # What there is to do: the shared expert in a few parts, and then those with the most pages first, large ones in parts, too
            shares, want = s.shared*min(t.blocks, 3), []
            for i in range(shares):
                a, b = i*(len(part)//32)//shares, (i+1)*(len(part)//32)//shares
                want.append([whole+a, 32*(b-a), total+32*a, *place[s.experts], b-a, 1, s.experts])
            cap, parts = 3*(whole+len(part)//32*s.shared)//(4*t.blocks)+1, []
            for e in np.flatnonzero(count):
                n = -(-tiles[e]//cap)
                for a, b in ((i*tiles[e]//n, (i+1)*tiles[e]//n) for i in range(n)):
                    parts.append([first_page[e]+a, min(32*b, count[e])-32*a, first[e]+32*a, *place[e], b-a, 0, e])
            want += sorted(parts, key=lambda p: -p[5])
            all_ = np.stack([first_page, count, first, rows], 1)
            np.testing.assert_array_equal(counted[0].reshape(-1, 4)[:some], [*all_, *([[whole, len(part), total, most]] if s.shared else [])])
            for copy in work:
                self.assertEqual(copy[0], len(want))
                np.testing.assert_array_equal(copy[8:8*len(want)+8].reshape(-1, 8), np.array(want, '<u4'))
            if s.shared:
                rest = pairs[32*whole:][:len(part)]
                np.testing.assert_array_equal(rest[:, 0], part)
                np.testing.assert_array_equal(rest[:, 1], np.where(part < live, page[part, s.chosen+(s.chosen+1)//2], 0))
            seen = np.zeros(s.experts, int)
            for r in range(most):
                want = []
                for k, e in enumerate(ids[r] if r < live else ()):
                    if here[e]:
                        want.append(first[e]+seen[e])
                        self.assertEqual(pairs[32*first_page[e]+seen[e]].tolist(), [r, page[r, k]])
                        seen[e] += 1
                if s.shared and r < live and r in part:
                    want.append(total+r-part[0])
                self.assertEqual(lines[r].tolist(), want+[NONE]*(16-len(want)))

    def test_router_chunk(self):
        """And the tables that the experts make of its choices, with some experts that are on other cards."""
        self.cards.wired = True
        for s, most, live, lean, workers, few in ((ROUTER, 256, 203, 0, 109, 64), (ROUTER, 512, 512, 3, 109, 8), (BIASED, 256, 256, 0, 109, 64),
                                                  (BIASED, 512, 401, 0, 5, 4), (replace(BIASED, bias='logit'), 256, 97, 0, 109, 64), (ROUTER, 768, 700, 1, 12, 64)):
            with self.subTest(shape=s, rows=most, workers=workers), patch.multiple('rapidtt.nn.moe', WORKERS=workers, FEW=few):
                weights, have = self.weights(s)
                router, rows, tt = Router(self.cards, weights, 'layers.0.moe', s), Rows(self.cards, most), self.cards.tt
                x = bf16(self.rng.standard_normal((most, s.hidden), 'f')+lean*self.rng.standard_normal((1, s.hidden), 'f'))
                rows.send([Run(3, 64, list(range(live)))])
                choices = [router.chunk(self.cards.put(x[None, None], tt.bfloat16), rows)]
                ids, _, _ = self.right_choices(s, x, have, live, choices[0])
                if self.cards.n > 1 and not most//32 % self.cards.n:            # every card chooses for its own rows, also beside the wire
                    own = self.cards.put(x[None, None], tt.bfloat16, split=2)
                    words = s.chosen+(s.chosen+1)//2+s.shared               # of a page: behind them stands anything
                    for _ in range(2):
                        z, beside = router.chunk(own, rows, whole=True)
                        for all in self.cards.read(z):
                            np.testing.assert_array_equal(all[0, 0], x)
                        for some in beside, router.chunk(own, rows):
                            for a, b in zip(self.chosen(s, some), self.chosen(s, choices[0])):
                                np.testing.assert_array_equal(a[:live, :words], b[:live, :words])
                    t = moe.tables(self.cards, most, s)
                    print(f'{most} rows: {t.top} rows of the grid for the wire {"beside" if t.top and t.wire.fits(own) else "before"} {t.few} cores of the router', flush=True)
                places = self.rng.integers(0, 1 << 16, (self.cards.n, s.experts+s.shared+1, 2), dtype='<u4')
                places[:, :s.experts, 1] *= self.rng.random((self.cards.n, s.experts)) < .7
                places[:, -1] = [[3, 4]] if most > 256 else [[0, 1]]
                there = self.cards.put(places.reshape(self.cards.n, 1, 1, -1), tt.uint32, split=0, layout=tt.ROW_MAJOR_LAYOUT)
                t = Experts.pairs(SimpleNamespace(cards=self.cards, shape=s, of_chunk=Held(there, [], 0)), choices, [rows])
                self.right_tables(s, ids, live, choices, places[self.cards.first:], t)

    def test_router_parts(self):
        """A chunk of several parts, all of them full but the last one: the tables are those of one chunk with all rows. On several cards each has chosen
        for its own rows, a page of the choices at least."""
        least = 64*self.cards.n if self.cards.n > 1 else 32
        for s, most, live in (BIASED, 256, [256, 256, 100]), (ROUTER, 1024, [1024, 1024, 1024, 333]), (BIASED, least, [least, 20]):
            with self.subTest(shape=s, rows=most, parts=len(live)):
                weights, have = self.weights(s)
                router, rows, tt = Router(self.cards, weights, 'layers.0.moe', s), [Rows(self.cards, most) for _ in live], self.cards.tt
                x = [bf16(self.rng.standard_normal((most, s.hidden), 'f')+self.rng.standard_normal((1, s.hidden), 'f')) for _ in live]
                for r, n in zip(rows, live):
                    r.send([Run(3, 64, list(range(n)))])
                choices = [router.chunk(self.cards.put(a[None, None], tt.bfloat16, split=2 if self.cards.n > 1 else None), r) for a, r in zip(x, rows)]
                ids = np.concatenate([plain.chosen_of(self.cards, c, r, s.chosen).ids for c, r in zip(choices, rows)])
                places = self.rng.integers(1, 1 << 16, (self.cards.n, s.experts+s.shared+1, 2), dtype='<u4')
                places[:, -1] = [[0, 1]]
                there = self.cards.put(places.reshape(self.cards.n, 1, 1, -1), tt.uint32, split=0, layout=tt.ROW_MAJOR_LAYOUT)
                t = Experts.pairs(SimpleNamespace(cards=self.cards, shape=s, of_chunk=Held(there, [], 0)), choices, rows)
                self.right_tables(s, ids, sum(live), choices, places[self.cards.first:], t)

    def test_chunk(self):
        """Router and experts of a chunk against the reference, and the same bits when it is done again."""
        # Those with more inner values than outputs, or with weights in mxfp4, take one program for up and down, the others two.
        plain = replace(MISTRAL, hidden=512)
        shapes = [(QWEN, 256, 203, 0, 'bfp4', False, 109), (MANY, 512, 512, 3, 'bfp4', False, 109), (plain, 256, 256, 0, 'bfp4', False, 109),
                  (replace(QWEN, inner=128*self.cards.n), 128, 128, 0, 'bfp4', False, 109), (MANY, 512, 377, 0, 'bfp4', False, 5),
                  (replace(plain, inner=1024*self.cards.n), 256, 170, 3, 'bfp4', False, 109),
                  (replace(QWEN, experts=64), 1024, 1000, 3, 'bfp4', False, 109), (plain, 256, 256, 0, 'mxfp4', False, 109),
                  (NANO, 512, 500, 3, 'mxfp4', False, 109),
                  # in the format of the shared expert, whose weights take the memory of all others: these must not come before it is done
                  (replace(QWEN, experts=64), 1024, 1000, 3, 'bfp8', False, 109), (plain, 256, 256, 0, 'bfp8', False, 109)]
        if self.cards.n > 1:
            shapes += [(MANY, 512, 477, 3, 'bfp4', True, 109), (plain, 256, 256, 0, 'bfp4', True, 4),
                       (replace(QWEN, experts=64), 1024, 777, 3, 'bfp4', True, 109)]
        for s, most, live, lean, expert, whole, workers in shapes:
            with (self.subTest(shape=s, rows=most, expert=expert, whole=whole, workers=workers), patch('rapidtt.nn.moe.WORKERS', workers)):
                weights, have = self.weights(s, expert)
                router = Router(self.cards, weights, 'layers.0.moe', s)
                experts = Experts(self.cards, weights, 'layers.0.experts', s, 'layers.0.shared' if s.shared else None,
                                  whole=Whole(self.cards) if whole else None)
                rows, tt = Rows(self.cards, most), self.cards.tt
                x = bf16(self.rng.standard_normal((most, s.hidden), 'f')+lean*self.rng.standard_normal((1, s.hidden), 'f'))
                rows.send([Run(3, 64, list(range(live)))])
                z = self.cards.put(x[None, None], tt.bfloat16)
                if whole or workers < 109:                      # in BFP8 as well: these are the values that the reference gets
                    z = tt.typecast(z, tt.bfloat8_b)
                    x = self.cards.read(z)[0][0, 0]
                got = []
                for _ in range(2):
                    choices = router.chunk(z, rows)
                    got.append([a[0, 0, :live] for a in self.cards.read(experts.chunk(z, choices, rows, 'bfp8' if whole or workers < 109 else 'bf16'))])
                ids, weight, shared = self.right_choices(s, x, have, live, choices)
                for a, b in zip(*got):
                    other = a != b
                    self.assertFalse(other.any(), f'not the same bits twice: {other.sum()} values in {other.any(1).sum()} rows, {np.flatnonzero(other.any(1))[:8]}.., '
                                                  f'by {np.abs(a-b).max():.1e} at most')
                want = reference.experts(s, x[:live], ids, weight, have)
                if s.shared:
                    want += shared[:, None]*reference.feed(x[:live], have['shared_up'], have['shared_down'], s.activation, s.gated)
                y = got[0]
                if self.cards.hosts == 1:
                    y = [sum(y)]
                off, size = y[0]-want, np.sqrt(np.square(want).mean())
                print(f'{s.activation} chunk of {most} rows ({live}), {expert}: off by {np.sqrt(np.square(off).mean())/size:.1e} of it', flush=True)
                # With BFP4 the FPU takes only 7 bits of the inputs. BFP8 as well has an error of nearly 1 % of what is not so large.
                self.assertLess(np.sqrt(np.square(off).mean()), (.013 if whole or workers < 109 else .008)*size)

    def test_taken(self):
        """Each entry of the list of a chunk is computed exactly once, and y has the same bits, however often it runs. A wrong answer of the counter
        (kernels/nn_experts_blocks.hpp) would give a block what another one has, or let it wait forever."""
        times = 2 if 'RAPIDTT_SIMULATED' in os.environ else 300
        for s, most, live in (replace(MISTRAL, hidden=512), 256, 256), (replace(QWEN, experts=64), 1024, 1000):
            with self.subTest(shape=s, rows=most), Marks(self.cards) as self.open_marks:
                weights, _ = self.weights(s)
                router, rows = Router(self.cards, weights, 'layers.0.moe', s), Rows(self.cards, most)
                experts = Experts(self.cards, weights, 'layers.0.experts', s, 'layers.0.shared' if s.shared else None)
                self.assertTrue(experts.halves)
                x = bf16(self.rng.standard_normal((most, s.hidden), 'f')+3*self.rng.standard_normal((1, s.hidden), 'f'))
                rows.send([Run(3, 64, list(range(live)))])
                z = self.cards.put(x[None, None], self.cards.tt.bfloat16)
                t = experts.pairs([router.chunk(z, rows)], [rows])
                n, up, down, others, most_off = self.taken(experts, z, t, rows, live, times)
                print(f'{s.activation}, {most} rows, {n} entries, {times} times: wrong tickets in up {up}, in down {down} times; '
                      f'other bits than the first time {others} times, by {most_off:.1e} at most', flush=True)
                self.assertEqual((up, down, others), (0, 0, 0))

    def test_dealt(self):
        """Some experts are on two cards, and each card finds by itself which of them it computes: as the reference finds it, also in a replayed trace, and all
        parts together are y. If there is one card, it is each of four. A chunk with few rows, and one whose rows all take the same experts."""
        s, tt, mesh = replace(QWEN, experts=64), self.cards.tt, self.cards.mesh
        weights, have = self.weights(s)
        router, n = Router(self.cards, weights, 'layers.0.moe', s), self.cards.n if self.cards.n > 1 else 4
        experts, times = Experts(self.cards, weights, 'layers.0.experts', s, 'layers.0.shared'), 2 if 'RAPIDTT_SIMULATED' in os.environ else 100
        noise, common = self.rng.standard_normal((1024, s.hidden), 'f'), self.rng.standard_normal((1, s.hidden), 'f')
        for most, cases in (1024, ((1000, 1, 1), (1024, 0, 1), (3, 1, 0), (1, 1, 0))), (256, ((256, 1, 3), (77, 1, 0))):
            rows, z = Rows(self.cards, most), self.cards.put(np.zeros((1, 1, most, s.hidden), 'f'), tt.bfloat8_b)
            parts, wants, wrong = [[] for _ in cases], [], 0
            for card in range(n) if self.cards.n == 1 else [0]:
                whole = Whole(self.cards, n, 8*n, card)
                experts.divide(whole)
                rows.send([Run(3, 64, [0])])

                def run():
                    choices = router.chunk(z, rows)
                    t = experts.pairs([choices], [rows])
                    return choices, t, experts.chunk(z, choices, rows, 'bfp8')
                run()
                trace = tt.begin_trace_capture(mesh, cq_id=0)
                choices, t, y = run()
                tt.end_trace_capture(mesh, trace, cq_id=0)
                for case, (live, alone, lean) in enumerate(cases):
                    x = self.cards.put(bf16(alone*noise[:most]+lean*common)[None, None], tt.bfloat8_b)
                    tt.copy(x, z)
                    rows.send([Run(3, 64, list(range(live)))])
                    seen = None
                    for _ in range(times):
                        tt.execute_trace(mesh, trace, cq_id=0, blocking=True)
                        got = [a[0, 0, :live] for a in self.cards.read(y)]
                        seen = seen or got
                        wrong += any((a != b).any() for a, b in zip(got, seen))
                    x = self.cards.read(x)[0][0, 0]
                    ids, weight, shared = self.right_choices(s, x, have, live, choices)
                    places = [a.reshape(-1, 2) for a in self.read(experts.of_chunk.places)]
                    self.right_tables(s, ids, live, [choices], places, t, whole)
                    parts[case] += got
                    if not card:
                        wants.append(reference.experts(s, x[:live], ids, weight, have)+shared[:, None]*reference.feed(
                            x[:live], have['shared_up'], have['shared_down'], s.activation, s.gated))
                tt.release_trace(mesh, trace)
            for (live, alone, lean), got, want in zip(cases, parts, wants):
                if self.cards.hosts == 1:
                    off = np.sqrt(np.square(sum(got)-want).mean()/np.square(want).mean())
                    print(f'{n} cards, {most} rows ({live}){"" if alone else ", all the same"}: off by {off:.1e} of it', flush=True)
                    self.assertLess(off, .013)
            self.assertEqual(wrong, 0, 'not the same bits every time')

    def check_experts(self, s, most, live, same=False, made=None, **formats):
        weights, have = made or self.weights(s, **formats)
        experts = Experts(self.cards, weights, 'layers.0.experts', s, 'layers.0.shared' if s.shared else None)
        rows = Rows(self.cards, most)
        z = bf16(self.rng.standard_normal((rows.tile, s.io), 'f'))
        ids = np.stack([self.rng.permutation(s.experts)[:s.chosen] for _ in range(1 if same else live)])
        ids = np.broadcast_to(ids, (live, s.chosen))
        weight, shared = self.rng.random((live, s.chosen), 'f')+.1, self.rng.random(live, 'f')
        y = experts.step(self.put(z), self.table(s, experts, most, ids, weight, shared), rows)
        want = reference.experts(s, z[:live], ids, weight, have)
        if s.shared:
            want += shared[:, None]*reference.feed(z[:live], have['shared_up'], have['shared_down'], s.activation, s.gated)
        return self.near(y, want, f'{s.activation} {most} rows ({live}), {len(set(ids.ravel()))} experts of {experts.units} units{formats or ""}')

    def test_experts(self):
        for s, most, live, more in ((QWEN, 1, 1, {}), (QWEN, 8, 5, {}), (QWEN, 32, 20, {}), (QWEN, 8, 8, dict(same=True, expert='bfp8')),
                                    (QWEN, 16, 13, {}), (MANY, 32, 32, {}), (MISTRAL, 1, 1, {}), (MISTRAL, 8, 6, dict(expert='bfp8')), (MISTRAL, 32, 32, {}),
                                    (MISTRAL, 8, 8, dict(expert='mxfp4')), (NANO, 1, 1, dict(expert='mxfp4')),
                                    (NANO, 8, 6, dict(expert='mxfp4')), (NANO, 32, 32, dict(expert='mxfp4'))):
            with self.subTest(shape=s, rows=most, **more):
                self.check_experts(s, most, live, **more)

    @patch.object(moe, 'SPARSE', True)
    def test_sparse(self):
        """The same bits alone and beside other users of a different set of rows of down, including a row with no products."""
        self.sparse('mxfp4')

    def test_compact(self):
        self.sparse('bfp2_t')

    def test_compact_odd_units(self):
        """With 47 workers the last tile of the 16-row sum has an unused half where some rows of down arrive."""
        s = replace(NANO, width=1536, experts=1, chosen=1, inner=47*64*self.cards.n)
        w, _ = self.weights(s, 'bfp2_t')
        e = Experts(self.cards, w, 'layers.0.experts', s)
        self.assertEqual(e.units, 47)
        x = bf16(self.rng.standard_normal((8, s.io), 'f'))
        x[0] = 0
        answers = {}
        for most in (8, 16, 32):
            rows = Rows(self.cards, most)
            ids = np.zeros((most, 1), int)
            table = self.table(s, e, most, ids, np.ones_like(ids, 'f'), None)
            y = e.step(self.put(np.tile(x, (rows.tile//8, 1))), table, rows)
            answers[most] = np.stack(self.read(y))[:, :most].view('<u4')
        for most in (16, 32):
            np.testing.assert_array_equal(answers[most], np.tile(answers[8], (1, most//8, 1)))

    def sparse(self, up):
        for width, slots in (768, 128), (1536, 64):
            s = replace(NANO, width=width, chosen=2, inner=slots*2*self.cards.n)
            w, have = self.weights(s, up)
            e = Experts(self.cards, w, 'layers.0.experts', s)
            ids = np.array([[2, 3], [1, 2], [0, 3], [2, 3]])
            weights = self.rng.random(ids.shape, 'f')+.1
            x = bf16(self.rng.standard_normal((len(ids), width), 'f'))
            x[-1] = 0
            want = reference.experts(s, x, ids, weights, have)
            seen = {}
            for most, order in (1, [0]), (8, [0, 1, 3]), (16, [2, 1, 0]), (32, [3, 2, 1, 0]):
                rows = Rows(self.cards, most)
                z = np.zeros((rows.tile, width), 'f')
                z[:len(order)] = x[order]
                table = self.table(s, e, most, ids[order], weights[order], None)
                y = e.step(self.put(z), table, rows)
                got = np.stack(self.read(y))
                self.near(y, want[order], f'{width} outputs, {most} rows')
                for i, r in enumerate(order):
                    word = got[:, i].view('<u4')
                    np.testing.assert_array_equal(seen.setdefault(r, word.copy()), word)
                    if r == 3:
                        self.assertFalse(got[:, i].any())

    def test_brought(self):
        """The memory brings the first unit of every core while other programs run (nn_push.hpp: Letter). There is no such processor in the simulator, so the cores do
        here what its senders do with the letter of the router (tests/nn_push_read.cpp): the same bits as if they read all. An expert has 8 units on four cards, and 16 on two.
        Here all of it is there before the program begins. Every change of the letters, of what they bring and of who takes it must also pass test_brought_late, and on real cards
        test_brought_on_cards here and in test_nn_early, and test_nn_expert_push."""
        self.brought({8: ((1, 1), (8, 2), (8, 7), (32, 13)), 16: ((8, 1), (8, 3))})

    def test_brought_late(self):
        """The same when the memory takes its time: all cores that have a second unit have it before the first one comes (Late of on_cards.py). They may not compute with it yet, and the
        flags are right for the next step."""
        self.brought({8: ((8, 7), (8, 2), (8, 7), (32, 13)), 16: ((8, 3), (8, 1), (8, 3))}, late=True)

    def test_brought_compact(self):
        """The start of a two-bit tile stream in L1 is not that of its buffer, for either sender."""
        self.brought({8: ((1, 1), (8, 7), (16, 13)), 16: ((8, 3), (16, 9))}, up='bfp2_t')
        self.brought({8: ((8, 7), (16, 13)), 16: ((8, 3),)}, late=True, up='bfp2_t')

    def brought(self, shapes, late=False, up='mxfp4'):
        """shapes: {units of an expert on a card: ((rows of a step at most, rows), ...)}"""
        from tests.nn_ring import Quiet
        cards, tt = self.cards, self.cards.tt
        quiet = Quiet(cards)
        cores, wide = cards.grid.x*cards.grid.y, cards.grid.x
        where = [xy for i in range(cores) for xy in [cards.mesh.worker_core_from_logical_core(tt.CoreCoord(i % wide, i//wide))]]
        letters, flag = everywhere(cards, 64), everywhere(cards, 16)
        self.addCleanup(setattr, cards, 'ahead', None)
        for units in 8, 16:
            s = replace(NANO, hidden=512, experts=64, chosen=10, inner=128*units*cards.n)
            w = Random(self.rng)
            for name, shape, format in (('experts.up', (s.experts*s.io, s.inner), up), ('experts.down', (s.experts*s.inner, s.io), 'mxfp4'),
                                        ('moe.router', (s.hidden, s.experts), 'bf16'), ('moe.bias', (1, s.experts), 'fp32')):
                w.add(name, shape, format)
            w.have['moe.bias'][0][:] = 0                                    # otherwise all rows take the same few
            router, experts = Router(cards, w, 'moe', s), Experts(cards, w, 'experts', s)
            self.assertEqual(experts.facts()[2:], [where[i].y << 6 | where[i].x for i in moe.spread(Launch(cards), cores)])
            ahead = SimpleNamespace(mail=push.Mail(letters.buffer_address(), [xy.x | xy.y << 16 for xy in where[:16]], flag, experts.kind), wake=lambda *_, **__: [],
                                    give=lambda: [], needed=lambda matrix: 7)
            cards.ahead = ahead
            self.assertEqual(bool(experts.expect(Rows(cards, 1))), units == 8)              # otherwise some cores would have a second unit, and read that alone
            experts.area = None
            for most, live in shapes[units]:
                with self.subTest(units=units, rows=most, live=live):
                    rows = Rows(cards, most)
                    rows.send(self.runs(live))
                    x, z = (self.put(bf16(self.rng.standard_normal((rows.tile, n), 'f'))) for n in (s.hidden, s.io))
                    cards.ahead = None
                    want = self.read(experts.step(z, router.step(x, rows, experts), rows))
                    cards.ahead = ahead
                    everywhere(cards, np.zeros(64, '<u4'), letters)
                    chosen = router.step(x, rows, experts)
                    count = int(self.read(chosen)[0][0, 0])
                    for letter in self.read(letters):
                        self.assertTrue((letter[:16] == letter[0]).all())
                        self.assertFalse(letter[16:].any())
                        self.assertEqual(letter[0, 0], 1+16*7)
                    soil(cards, most)                               # nothing of what was read before may help
                    for came in bring(cards, letters, flag, experts):
                        np.testing.assert_array_equal(came, 8*(np.arange(cores) < units*count))
                    slow = Late(cards, flag, experts) if late else None
                    quiet.units = 8156 if most > 1 else 544
                    before = quiet.told()
                    with patch.object(ahead, 'give', quiet.give):
                        y = experts.step(z, chosen, rows)
                        if late:                                    # each core whose second unit was there, and nobody else
                            self.assertEqual(slow.give(), [min(units*count-cores, cores)]*cards.per_host)
                        got = self.read(y)
                    self.assertEqual(quiet.told()-before, quiet.cores*quiet.units)
                    print(f'{live} rows of {most}: {count} experts, {min(units*count, cores)} of {units*count} units', flush=True)
                    np.testing.assert_array_equal(got, want)
                    self.assertGreater(np.abs(want).max(), 0)
                    self.assertFalse(np.any(self.read(flag)), 'the flags are not down again')

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'there are no cores in the memory')
    def test_brought_on_cards(self):
        """The same from the memory of cards, in a trace of three layers, with a product from the ring before the router and one between it and the experts."""
        cards, s = self.cards, replace(NANO, hidden=3072, experts=128, chosen=10, inner=2048)        # an expert has 16 units on one card, and 8 on two
        w = Random(self.rng)
        for name, shape, format in (('experts.up', (s.experts*s.io, s.inner), 'mxfp4'), ('experts.down', (s.experts*s.inner, s.io), 'mxfp4'),
                                    ('moe.router', (s.hidden, s.experts), 'bf16'), ('moe.bias', (1, s.experts), 'fp32')):
            w.add(name, shape, format)
        w.have['moe.bias'][0][:] = 0
        router, experts = Router(cards, w, 'moe', s), Experts(cards, w, 'experts', s)
        up = Matrix(cards, Tiles(dict(up=(96, 32, 'bfp8'))), Block('up', None), deep=True, cores=96)
        ring = Ahead(cards, [(up, 100.)]*6, room=140 << 10, experts=experts)
        self.assertTrue(ring.mail, 'the memory does not bring them')
        for most, live in (1, 1), (8, 3), (8, 8), (32, 20):
            with self.subTest(rows=most, live=live):
                rows, brought, read, mail = Rows(cards, most), [], [], ring.mail
                rows.send([Run(i % 8, 100*i, [1]) for i in range(live)])
                x, z = (self.put(np.zeros((rows.tile, n), 'f')) for n in (s.hidden, s.io))

                def step():
                    ring.begin()
                    for _ in range(3):
                        brought.clear()                 # one after the other in the same place
                        up.step(x)
                        chosen = router.step(x, rows, experts)
                        up.step(x)
                        brought.append(experts.step(z, chosen, rows))

                def plain():
                    ring.mail = None
                    read[:] = [experts.step(z, router.step(x, rows, experts), rows)]
                    ring.mail = mail
                step(), plain()
                both = [Recording(cards, f) for f in (step, plain)]
                for _ in range(20):
                    for tensor, n in (x, s.hidden), (z, s.io):
                        cards.tt.copy_host_to_device_tensor(on_host(cards, [bf16(self.rng.standard_normal((rows.tile, n), 'f'))]*cards.n), tensor)
                    for recording in both:
                        recording.run(blocking=True)
                    got = self.read(brought[0])
                    self.assertTrue(np.any(got[0]))
                    np.testing.assert_array_equal(got, self.read(read[0]))
                for recording in both:
                    recording.close()
        ring.close()

    def test_less_room(self):
        """As little L1 as 32 rows can do with: the heaps take all of the place of the weights, also that of the shared expert (room())."""
        for s, more in (QWEN, {}), (MANY, {}), (QWEN, dict(expert='bfp8')), (MISTRAL, {}):
            formats = more.get('expert', 'bfp4'), *(['bfp8'] if s.shared else [])
            least, all_ = min(room for room in range(0, moe.ROOM, 64) if self.fits(s, formats, room)), moe.ROOM
            with self.subTest(shape=s, **more), patch.object(moe, 'free', lambda cards: least):
                print(f'{s.activation}, {formats}: 32 rows with {least} of {all_} bytes', flush=True)
                self.check_experts(s, 32, 32, **more)

    def fits(self, s, formats, limit):
        try:
            return bool(moe.room(s, formats, 32, -(-s.io//32//(self.cards.grid.x*self.cards.grid.y)), self.cards.grid.x*self.cards.grid.y, limit))
        except ValueError:
            return False

    def test_routed(self):
        """One fourth of Qwen4: the same bits as a separate choice and step, also for the rows beside a draft."""
        s = Shape(hidden=2048, experts=256, chosen=8, inner=128*self.cards.n, shared=True)
        w = Random(self.rng)
        for name, count, format in ('experts', s.experts, 'bfp4'), ('shared', 1, 'bfp8'):
            w.add(f'{name}.up', (count*s.io, 2*s.inner), format)
            w.add(f'{name}.down', (count*s.inner, s.io), format)
        w.add('moe.router', (s.hidden, s.experts+1), 'bf16')
        router, experts = Router(self.cards, w, 'moe', s), Experts(self.cards, w, 'experts', s, 'shared')
        a = bf16(self.rng.standard_normal((32, s.io), 'f')*.5)

        def check(most, live, a):
            with self.subTest(most=most):
                rows = Rows(self.cards, most)
                rows.send(self.runs(live))
                x = self.put(a[:rows.tile])
                chosen = router.step(x, rows, experts)
                y = experts.step(x, chosen, rows)
                table = moe.empty_table(self.cards, chosen.shape[-1])
                got = experts.step(x, table, rows, router)
                old, new = np.stack(self.read(chosen)), np.stack(self.read(table))
                np.testing.assert_array_equal(self.read(got), self.read(y))
                # The router on its own puts those first that several rows take. For the sums that makes no difference
                n = int(old[0, 0, 0])
                np.testing.assert_array_equal(old[..., :4], new[..., :4])
                old_, new_ = (t[..., 4:4+n*(4+most)].reshape(*t.shape[:-1], n, 4+most) for t in (old, new))
                np.testing.assert_array_equal(*(np.take_along_axis(t, t[..., 1].argsort(-1)[..., None], -2) for t in (old_, new_)))
                return new[0, 0]

        for most, live in (1, 1), (8, 8), (16, 9), (16, 13), (16, 16), (32, 32):
            check(most, live, a)

        # Nine tied scores in one column, across both halves, and one in another. The smaller expert numbers must win both merges.
        scores = np.zeros((1, s.experts+1), 'f')
        scores[0, [1, 8, 14, 15, 16, 21, 23, 28, 31, 32]] = 1
        scores[0, 255] = 2
        w.tiles('moe.router')[0] = pack(scores, 'bf16')
        router = Router(self.cards, w, 'moe', s)
        tied = check(1, 1, np.eye(8, s.hidden, dtype='f'))
        np.testing.assert_array_equal(self.choices(s, tied, 1), [[1, 8, 14, 15, 16, 21, 23, 255]])

    def test_company(self):
        """A row gets the same bits alone and with others, wherever it stands among them."""
        for s, format in (QWEN, 'bfp4'), (MANY, 'bfp4'), (replace(MISTRAL, hidden=512), 'bfp8'), (NANO, 'mxfp4'):
            with self.subTest(shape=s, format=format):
                weights, have = self.weights(s, expert=format)
                router = Router(self.cards, weights, 'layers.0.moe', s)
                experts = Experts(self.cards, weights, 'layers.0.experts', s, 'layers.0.shared' if s.shared else None)
                x, seen, wrong = bf16(self.rng.standard_normal((32, s.hidden), 'f')), {}, []
                order = [self.rng.permutation(32) for _ in range(2)]
                for some in [0], [9], [31], [9, 31], range(8), [31, 0, 9], order[0][:8], order[1][:13], range(16), range(32), order[0], order[1][:27]:
                    rows, some = Rows(self.cards, next(n for n in (1, 2, 8, 16, 32) if len(some) <= n)), list(some)
                    a = np.zeros((rows.tile, s.hidden), 'f')
                    a[:len(some)] = x[some]
                    rows.send(self.runs(len(some)))
                    z = self.put(a)
                    chosen = router.step(z, rows, experts)
                    y, table = np.stack(self.read(experts.step(z, chosen, rows))), self.read(chosen)[0][0]
                    if s.shared:
                        np.testing.assert_array_equal(self.read(experts.route(z, router, rows)), y)
                    entries = table[4:4+table[0]*(4+rows.most)].reshape(-1, 4+rows.most)
                    share = np.zeros((rows.most, s.experts+1), '<u4')
                    share[:, entries[:, 1]] = entries[:, 4:].T
                    for i, r in enumerate(some):
                        for part, got in ('weights', share[i]), ('y', y[:, i]):
                            was, before = seen.setdefault((part, r), (got.copy(), f'{i} of {rows.most}'))
                            if n := np.count_nonzero(was != got):
                                wrong.append(f'{part} of row {r}, {i} of {rows.most} and {before}: {n} of {got.size} are not the same')
                print(f'{s.activation} {format}: {len(seen)} parts, {len(wrong)} times with other bits, the largest |y| '
                      f'{max(np.abs(v).max() for (part, _), (v, _) in seen.items() if part == "y"):.1f}', flush=True)
                self.assertFalse(wrong, '\n'.join(wrong[:20]))

    def test_released(self):
        """The FP4 of the official releases next to the same values in BFP8."""
        weights, have = self.weights(NANO, expert='mxfp4')
        w = Writer(f'{self.folder}/same', {})
        for name, a in ('up', have['up']), ('down', have['down']):
            a = a.reshape(-1, a.shape[-1])
            np.testing.assert_array_equal(unpack(pack(a, 'bfp8'), 'bfp8', a.shape), a)
            w.add(f'layers.0.experts.{name}', a, 'bfp8')
        w.close()
        for most, live in (1, 1), (8, 6), (32, 32):
            with self.subTest(rows=most):
                off = []
                for made in (weights, have), (Weights(f'{self.folder}/same'), have):
                    self.rng = np.random.default_rng(most)              # the same rows and experts
                    off.append(self.check_experts(NANO, most, live, made=made))
                self.assertLess(off[0], 1.1*off[1])

    def test_recorded(self):
        """Both in a trace, which is only replayed: with other rows and other values in the same places."""
        tt, mesh = self.cards.tt, self.cards.mesh
        for s, most in (QWEN, 8), (replace(MISTRAL, hidden=512), 32):
            with self.subTest(shape=s, rows=most):
                weights, have = self.weights(s)
                router = Router(self.cards, weights, 'layers.0.moe', s)
                experts = Experts(self.cards, weights, 'layers.0.experts', s, 'layers.0.shared' if s.shared else None)
                places, rows = self.read(experts.places), Rows(self.cards, most)
                x = self.put(np.zeros((rows.tile, s.hidden), 'f'))

                def run():
                    chosen = router.step(x, rows, experts)
                    return chosen, experts.step(x, chosen, rows)
                rows.send(self.runs(1))
                run()
                trace = tt.begin_trace_capture(mesh, cq_id=0)
                chosen, y = run()
                tt.end_trace_capture(mesh, trace, cq_id=0)
                for live in 1, most, 3:
                    a = bf16(self.rng.standard_normal((rows.tile, s.hidden), 'f'))
                    rows.send(self.runs(live))
                    tt.copy_host_to_device_tensor(tt.from_host_shards([self.line(a)]*self.cards.n, tt.MeshShape(*self.cards.shape)), x)
                    tt.execute_trace(mesh, trace, cq_id=0, blocking=True)
                    self.right_table(s, a, have, rows, self.read(chosen), places[0].reshape(-1, 2))
                    alive = rows.words[4+most:][:most] != NONE
                    want = np.zeros((most, s.io), 'f')
                    if s.shared:
                        want[alive] = reference.mixture(s, a[:most][alive], have)
                    else:
                        want[alive] = reference.experts(s, a[:most][alive], *reference.route(s, a[:most][alive], have), have)
                    self.near(y, want, f'replayed {most} rows ({live})')
                tt.release_trace(mesh, trace)


@unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'a simulator tells no time')
class Speed(Cards):
    """Qwen4 on one card, and what one of two and of four cards has of it. The programs run 50 times in a trace."""
    trace_bytes = 64 << 20

    def timed(self, run, times=50, again=5):
        tt, mesh = self.cards.tt, self.cards.mesh
        out = run()
        trace = tt.begin_trace_capture(mesh, cq_id=0)
        for _ in range(times):
            out = run()
        tt.end_trace_capture(mesh, trace, cq_id=0)
        tt.execute_trace(mesh, trace, cq_id=0, blocking=True)
        start = time.monotonic()
        for _ in range(again):
            tt.execute_trace(mesh, trace, cq_id=0, blocking=True)
        us = 1e6*(time.monotonic()-start)/times/again
        tt.release_trace(mesh, trace)
        return us, out

    def test_router(self):
        s = Shape(hidden=2048, experts=256, chosen=8, inner=512, shared=True)
        w = Random(self.rng)
        w.add('moe.router', (s.hidden, s.experts+1), 'bf16')
        router = Router(self.cards, w, 'moe', s)
        places = self.rng.integers(0, 1 << 32, (s.experts+1, 2), dtype='<u4')
        experts = SimpleNamespace(places=self.cards.put(places.reshape(1, -1), self.cards.tt.uint32, layout=self.cards.tt.ROW_MAJOR_LAYOUT))
        matrix = w.value('moe.router')
        for most in 1, 8, 16, 32:
            rows = Rows(self.cards, most)
            a = bf16(self.rng.standard_normal((rows.tile, s.hidden), 'f'))
            x = self.put(a)
            rows.send(self.runs(most))
            us, chosen = self.timed(lambda: router.step(x, rows, experts))
            print(f'router, {most} rows: {us:.1f} us')
            self.right_table(s, a, dict(router=matrix[:, :-1], shared_gate=matrix[:, -1:]), rows, self.read(chosen), places)

    def test_router_beside(self):
        """The router of a chunk on several cards, and the exchange of x, one after the other and at the same time: --cards 2 or all"""
        if self.cards.n == 1:
            self.skipTest('one card')
        self.cards.wired = True
        s, tt = Shape(hidden=2048, experts=256, chosen=8, inner=512, shared=True), self.cards.tt
        w = Random(self.rng)
        w.add('moe.router', (s.hidden, s.experts+1), 'bf16')
        router = Router(self.cards, w, 'moe', s)
        for most in 512, 2048, 8192:
            rows, a = Rows(self.cards, most), bf16(self.rng.standard_normal((most, s.hidden), 'f'))
            rows.send([Run(0, 0, list(range(most)))])
            x = tt.typecast(self.cards.put(a[None, None], tt.bfloat16, split=2), tt.bfloat8_b)
            t = moe.tables(self.cards, most, s)
            words, same = s.chosen+(s.chosen+1)//2+s.shared, []
            for z, choices in (self.cards.gather(x, 2), router.chunk(x, rows)), router.chunk(x, rows, whole=True):
                same.append((self.cards.read(z), [c[:, :words] for c in self.chosen(s, choices)]))
            for a, b in zip(*same):
                np.testing.assert_array_equal(np.stack(a), np.stack(b))
            print(f'{most} rows: {t.top} rows of the grid for the wire {"beside" if t.top and t.wire.fits(x) else "before"} {t.few} cores of the router', flush=True)
            for name, run in (('x to all cards', lambda: self.cards.gather(x, 2)), ('router', lambda: router.chunk(x, rows)),
                              ('both', lambda: router.chunk(x, rows, whole=True))):
                measure.program(self.cards, f'{name}, {most} rows', run, 50, 10)

    def test_experts(self):
        for inner in 512, 256, 128:
            s = Shape(hidden=2048, experts=256, chosen=8, inner=inner, shared=True)
            w = Random(self.rng)
            for name, count, format in ('experts', s.experts, 'bfp4'), ('shared', 1, 'bfp8'):
                w.add(f'{name}.up', (count*s.io, 2*inner), format)
                w.add(f'{name}.down', (count*inner, s.io), format)
            experts = Experts(self.cards, w, 'experts', s, 'shared')
            for most, same in (1, True), (8, True), (8, False), (32, True), (32, False):
                rows = Rows(self.cards, most)
                a = bf16(self.rng.standard_normal((rows.tile, s.io), 'f'))
                z = self.put(a)
                ids = np.broadcast_to(self.rng.permutation(s.experts)[:8*(1 if same else most)].reshape(-1, 8), (most, 8))
                weight, shared = self.rng.random((most, 8), 'f')+.1, self.rng.random(most, 'f')
                table = self.table(s, experts, most, ids, weight, shared)
                us, y = self.timed(lambda: experts.step(z, table, rows))
                n = len(set(ids.ravel()))
                read = (n*TILE_BYTES['bfp4']+TILE_BYTES['bfp8'])*3*inner//32*s.io//32
                print(f'experts, inner {inner}, {most} rows that take {"the same" if same else "others"}: {us:.1f} us, '
                      f'{(n+1)*experts.units} units, {read/us/1e3:.0f} GB/s')
                have = dict(up={e: w.value('experts.up', slice(e*64, e*64+64)) for e in set(ids.ravel())},
                            down={e: w.value('experts.down', slice(e*inner//32, (e+1)*inner//32)) for e in set(ids.ravel())})
                want = reference.experts(s, a[:most], ids, weight, have)
                want += shared[:, None]*reference.feed(a[:most], w.value('shared.up'), w.value('shared.down'), 'silu', True)
                self.near(y, want, 'they')

    def clocks(self, marks, names):
        """What nn_clocks.hpp has added up: for each thread and kind of work the us of a core, its share of the thread's time, and the clocks of one."""
        words = self.cards.read(marks.words)[0].reshape(-1, 5, 16)[:, 2:, 4:].astype(float)
        for thread, name in enumerate(('unpacker', 'math', 'packer')):
            us, many = words[:, thread, ::2].mean(0)/1350, words[:, thread, 1::2].mean(0)
            print(f'{name:9s}', ', '.join(f'{what} {us[k]:.0f} us ({us[k]/us.sum():.0%}; {many[k]:.1f} of {1350*us[k]/max(many[k], .01):.0f})'
                                          for k, what in enumerate(names) if what and us[k] > .5), flush=True)

    def marks(self, router, experts, x, rows):
        """When the cores of the programs of a chunk get where, us from the start of each"""
        with Marks(self.cards) as marks:
            def clean():
                everywhere(self.cards, np.zeros(80, '<u4'), marks.words)
            choices = router.chunk(x, rows)
            print('router\n'+marks.table({(0, 1): 'x is here', (1, 1): 'the matrix is here', (4, 1): 'logits', (4, 2): 'that of the shared expert',
                                          (1, 2): 'scores', (0, 3): 'chosen, by the movers', (1, 3): '', (4, 3): 'and by those that compute', (0, 4): 'weights',
                                          (0, 5): 'end', (1, 5): ''}))
            clean()
            t = experts.pairs([choices], [rows])
            print('tables\n'+marks.table({(0, 1): 'counted and sent', (1, 1): '', (0, 2): 'all counts are here', (0, 3): 'added up and numbered',
                                          (0, 4): 'made', (1, 4): '', (0, 5): 'end', (1, 5): ''}))
            clocks = self.cards.read(marks.words)[0].reshape(-1, 5, 16)[-1, 0]
            print('the list: counts are here, added up, made, sent', *(f'{(int(clocks[i])-int(clocks[0])) % 2**32/1350:.1f}' for i in range(1, 5)), 'us')
            blocks = self.blocks()
            h, near = experts._between(t, rows)
            z = experts._begin(x, t, rows)
            clean()
            experts._give([z], t, h, near)
            del z
            print('experts, up\n'+marks.table({(0, 1): 'the list is here', (4, 1): 'the first page begins', (4, 2): 'the last one ends', (0, 2): 'end', (1, 2): 'end'}))
            clocks = self.cards.read(marks.words)[0].reshape(-1, 5, 16)
            self.clocks(marks, ('waits', 'tiles of x', 'pages', 'pages of the shared one', '', ''))
            print('the blocks end at', *(f'{np.max([(int(clocks[c, 0, 2])-int(clocks[c, 0, 0])) % 2**32 for c in block])/1350:.0f}' for block in blocks), 'us', flush=True)
            clean()
            experts._sum(h, near, t, rows)
            print('experts, down\n'+marks.table({(0, 1): 'the list is here', (1, 1): 'the sums are 0', (4, 1): 'the first work begins', (0, 2): 'all pages are here',
                                                 (1, 2): 'all runs are fetched', (4, 2): 'all is added up', (4, 3): 'tiles', (0, 3): 'end', (1, 3): ''}))
            clocks = self.cards.read(marks.words)[0].reshape(-1, 5, 16)
            self.clocks(marks, ('waits', 'pages', 'pages of the shared one', 'pairs', 'other kinds', 'rows of tiles'))
            print('the cores of a part end adding at', *(f'{(int(clocks[block[0], 4, 2])-int(clocks[block[0], 0, 0])) % 2**32/1350:.0f}' for block in blocks), 'us', flush=True)

    def test_chunks(self):
        """Rows of one sequence: python3 -B -m tools.measure --cards 1 --test tests.test_nn_moe.Speed.test_chunks
        All experts, and 64 of them, as one of four cards has them. lean: how much the rows have in common. With 1 half of them take the same
        expert, as in real texts, and with 0 all experts have as much to do."""
        inner = 512
        for n, most, lean, twice in (1, 2048, 0, 0), (1, 4096, 1, 0), (4, 8192, 0, 0), (4, 8192, 1, 0), (4, 8192, 1, 128):
            s = Shape(hidden=2048, experts=256, chosen=8, inner=inner, shared=True)
            w = Random(self.rng)
            w.add('moe.router', (s.hidden, s.experts+1), 'bf16')
            for name, count, format in ('experts', s.experts, 'bfp4'), ('shared', 1, 'bfp8'):
                w.add(f'{name}.up', (count*s.io, 2*inner), format)
                w.add(f'{name}.down', (count*inner, s.io), format)
            router, rows = Router(self.cards, w, 'moe', s), Rows(self.cards, most)
            whole = Whole(self.cards, n, twice)
            experts = Experts(self.cards, w, 'experts', s, 'shared', whole=whole if n > 1 else None)
            rows.send([Run(0, 0, list(range(rows.most)))])
            a = bf16(self.rng.standard_normal((rows.most, s.hidden), 'f')+lean*self.rng.standard_normal((1, s.hidden), 'f'))
            x = self.cards.put(a[None, None], self.cards.tt.bfloat16)
            if most > 2048:                                                     # as the streams give it
                x = self.cards.tt.typecast(x, self.cards.tt.bfloat8_b)
                a = self.cards.read(x)[0][0, 0]
            chosen = router.chunk(x, rows)
            taken = np.sort(self.read(experts.pairs([chosen], [rows]).counts)[0].reshape(-1, 4)[:s.experts, 1])[::-1]
            print(f'lean {lean}: {(taken > 0).sum()} experts on the card, the first ones have {taken[:4]} of {rows.most} rows')
            y = self.cards.read(experts.chunk(x, chosen, rows))[0][0, 0]
            few, matrix = slice(rows.most//n-1020, rows.most//n-980) if n == 1 else slice(rows.most//n-20, rows.most//n+20), w.value('moe.router')
            have = dict(router=matrix[:, :-1], shared_gate=matrix[:, -1:], shared_up=w.value('shared.up'), shared_down=w.value('shared.down'))
            # What the router has chosen: of two experts that are as good it can take the other one (right_choices).
            ids = self.chosen(s, chosen)[0][:, s.chosen:].copy().view('<u2')[:, :s.chosen].astype(int)
            here = dealt(whole, np.bincount(ids.ravel(), minlength=s.experts)) == 0
            ids = ids[few]
            v = np.take_along_axis(a[few] @ have['router'], ids, 1).astype('d')
            weight = np.exp(v-v.max(1, keepdims=True))
            weight = (weight/weight.sum(1, keepdims=True)).astype('f')
            have |= dict(up={e: w.value('experts.up', slice(e*64, e*64+64)) for e in set(ids.ravel())},
                         down={e: w.value('experts.down', slice(e*inner//32, (e+1)*inner//32)) for e in set(ids.ravel())})
            want = reference.experts(s, a[few], ids, weight*here[ids], have)
            mine = np.arange(rows.most)[few] < rows.most//n                     # the rows whose shared expert is here
            want[mine] += (reference.sigmoid(a[few] @ have['shared_gate'])*reference.feed(a[few], have['shared_up'], have['shared_down'], 'silu', True))[mine]
            off = np.sqrt(np.square(y[few]-want).mean()/np.square(want).mean())
            what = f'one of {n} card{"s"*(n > 1)}, {most} rows, lean {lean}{f", {twice} experts on two cards" if twice else ""}'
            print(f'chunk, {what}: off by {off:.1e} of it', flush=True)
            self.marks(router, experts, x, rows)
            read = (s.experts//n*TILE_BYTES['bfp4']+TILE_BYTES['bfp8'])*3*inner//32*s.io//32
            if not lean:
                measure.program(self.cards, f'router, {most} rows', lambda: router.chunk(x, rows), 50, 10, reads=matrix.size*2)
            measure.program(self.cards, f'experts, {what}', lambda: experts.chunk(x, chosen, rows), 50, 10, reads=read)
            if n > 1 and lean:
                measure.program(self.cards, f'experts, {what}, y in BFP8', lambda: experts.chunk(x, chosen, rows, 'bfp8'), 50, 10, reads=read)
            self.assertLess(off, .008)
            del experts

    def chunk(self, name, s, expert):
        """2,048 rows of one sequence, against the reference and with the time"""
        w, counts = Random(self.rng), [('experts', s.experts, expert), *([('shared', 1, 'bfp8')] if s.shared else [])]
        w.add('moe.router', (s.hidden, s.experts+s.shared), 'bf16')
        for part, count, format in counts:
            w.add(f'{part}.up', (count*s.io, s.inner*(1+s.gated)), format)
            w.add(f'{part}.down', (count*s.inner, s.io), format)
        router, rows = Router(self.cards, w, 'moe', s), Rows(self.cards, 2048)
        experts = Experts(self.cards, w, 'experts', s, 'shared' if s.shared else None)
        rows.send([Run(0, 0, list(range(rows.most)))])
        a = bf16(self.rng.standard_normal((rows.most, s.hidden), 'f'))
        x = self.cards.put(a[None, None], self.cards.tt.bfloat16)
        chosen = router.chunk(x, rows)
        y = self.cards.read(experts.chunk(x, chosen, rows))[0][0, 0]
        few, matrix, t = slice(1000, 1040), w.value('moe.router'), 32
        have = dict(router=matrix[:, :s.experts])
        if s.shared:
            have |= dict(shared_gate=matrix[:, -1:], shared_up=w.value('shared.up'), shared_down=w.value('shared.down'))
        ids, weight = reference.route(s, a[few], have)
        have |= dict(up={e: w.value('experts.up', slice(e*s.io//t, (e+1)*s.io//t)) for e in set(ids.ravel())},
                     down={e: w.value('experts.down', slice(e*s.inner//t, (e+1)*s.inner//t)) for e in set(ids.ravel())})
        want = reference.mixture(s, a[few], have) if s.shared else reference.experts(s, a[few], ids, weight, have)
        off = np.sort(np.sqrt(np.square(y[few]-want).mean(1)/np.square(want).mean()))      # a row can have another expert that is as good
        print(f'chunk, {name}, {expert}: rows off by {np.median(off):.1e} of it, the last ones {off[-3:]}', flush=True)
        read = sum(count*TILE_BYTES[format] for _, count, format in counts)*(2+s.gated)*s.inner//32*s.io//32
        measure.program(self.cards, f'experts, {name}, {expert}, 2,048 rows', lambda: experts.chunk(x, chosen, rows), 100, 10, reads=read)
        self.assertLess(np.median(off), .008)

    def test_chunks_of_nano(self):
        """What a card of four and of two has of Mistral 5 Nano, but for its router. The FPU multiplies twice with mxfp4."""
        for inner in 1024, 2048:
            for expert in 'bfp4', 'mxfp4':
                self.chunk(f'inner {inner}', Shape(hidden=768, experts=512, chosen=10, inner=inner, gated=False, activation='relu2'), expert)

    def test_choices_of_nano(self):
        """The router of Mistral 5 Nano in a chunk of 2,048 rows, and the tables of the experts: on one card, and what one of two and of four cards has to
        do. The tables are for all rows, of one part and of four."""
        s = Shape(hidden=3072, width=768, experts=512, chosen=10, inner=128, gated=False, activation='relu2', score='sigmoid', bias='score')
        w, tt = Random(self.rng), self.cards.tt
        for name, shape, format in (('moe.router', (s.hidden, s.experts), 'bfp8'), ('moe.bias', (1, s.experts), 'fp32'),
                                    ('experts.up', (s.experts*s.io, s.inner), 'bfp4'), ('experts.down', (s.experts*s.inner, s.io), 'bfp4')):
            w.add(name, shape, format)
        router, experts = Router(self.cards, w, 'moe', s), Experts(self.cards, w, 'experts', s)
        for own in 2048, 1024, 512:
            x, rows = self.cards.put(bf16(self.rng.standard_normal((1, 1, own, s.hidden), 'f')), tt.bfloat16), Rows(self.cards, 2048)
            rows.send([Run(0, 0, list(range(2048)))])
            measure.program(self.cards, f'router of Nano, {own:,} rows on the card', lambda: router.chunk(x, rows), 100, 10)
            if own == 2048:
                for n in 1, 4:
                    choices = [router.chunk(x, rows)]*n
                    measure.program(self.cards, f'tables of Nano, {n} parts', lambda: experts.pairs(choices, [rows]*n), 100, 10)

    @patch.object(moe, 'SPARSE', True)
    def test_compact_step(self):
        self.sparse_steps('bfp2_t', [(1536, 64, 24, 9)])

    def test_sparse_steps(self):
        self.sparse_steps('mxfp4', [(1536, 64, 24, 9), (768, 128, 8, 14)])

    def sparse_steps(self, format, sizes):
        """One card of four, eight users. 64 different experts among 80 choices. Give each unit about as many nonzero products as in a step."""
        stages = {(0, 2): 'input', (0, 3): 'up and exponents', (2, 1): 'up prepared', (4, 1): 'hidden',
                  (0, 9): 'pick', (0, 10): 'rows sent for', (0, 11): 'rows here', (2, 2): 'rows from both movers',
                  (4, 2): 'first sum', (4, 4): 'last hidden', (2, 5): 'last rows', (4, 5): 'last sum',
                  (0, 6): 'sent', (4, 3): 'all sums added'}
        if format == 'bfp2_t':
            stages.update({(2, 8): 'begin format', (2, 10): 'format ready', (3, 1): 'begin products', (3, 2): 'products issued'})
        for width, slots, units, take in sizes:
            s = replace(NANO, width=width, chosen=10, experts=64, inner=units*slots*self.cards.n)
            w = Random(self.rng)
            w.add('e.up', (s.experts*width, s.inner), format)
            w.add('e.down', (s.experts*s.inner, width), 'mxfp4')
            # All users have a single 32 in their input. Choose the sign of the corresponding weight of each inner value.
            active = self.rng.random((s.experts, s.inner)) < take/slots
            up = w.tiles('e.up')[::width//32]
            a = np.where(active, 1., -1.).astype('f')
            up[:] = pack(np.pad(a[:, None], ((0, 0), (0, 31), (0, 0))).reshape(-1, s.inner)/32, format).reshape(up.shape)
            e = Experts(self.cards, w, 'e', s)
            rows = Rows(self.cards, 8)
            x = np.zeros((8, width), 'f')
            x[:, 0] = 32
            if format == 'bfp2_t':
                x[0, 0] += .25                         # the bottom bit: a single phase would miss it
            z = self.put(x)
            ids = self.rng.permutation(64).reshape(8, 8)
            ids = np.concatenate([ids, np.roll(ids[:, :2], 1, 0)], 1)
            weight = self.rng.random(ids.shape, 'f')*.2
            table = self.table(s, e, 8, ids, weight, None)
            with Marks(self.cards) as marks:
                y = e.step(z, table, rows)
                print(f'{width} outputs, {64*units} units, {active.sum()/s.experts/units/self.cards.n:.2f} rows per unit, us:\n'
                      f'{marks.table(stages)}', flush=True)
                clocks = self.cards.read(marks.words)[0].reshape(-1, 5, 16)
                if format == 'bfp2_t':
                    print('clocks, median: first/last format, first/last products',
                          np.median(np.column_stack([clocks[:, t, b]-clocks[:, t, a] for t, a, b in ((2, 8, 10), (2, 9, 11), (3, 1, 2), (3, 4, 5))]), 0))
                wait, issue = (clocks[:, 2:4, 7]-clocks[:, 2:4, 0]).sum(0)/(64*units)
                print(f'clocks a unit: up to the rows {wait:.0f}, giving the SFPU its products {issue:.0f}', flush=True)
            # Compare a row of the sum against the FP32 reference using only its own ten experts.
            have = {m: {i: w.value('e.'+m, slice(i*k, (i+1)*k)) for i in ids[0]} for m, k in (('up', width//32), ('down', s.inner//32))}
            self.near(y, reference.experts(s, x[:1], ids[:1], weight[:1], have), 'first row')

    def test_nano(self):
        """Mistral 5 Nano on one card, and what one of two and of four cards has of it: its FP4 as it is, next to BFP4."""
        for inner in 4096, 2048, 1024:
            s = Shape(hidden=768, experts=320, chosen=10, inner=inner, gated=False, activation='relu2')
            took = {}
            for format in 'bfp4', 'mxfp4':
                w = Random(self.rng)
                w.add('experts.up', (s.experts*s.io, inner), format)
                w.add('experts.down', (s.experts*inner, s.io), format)
                experts = Experts(self.cards, w, 'experts', s)
                for most, same in (1, True), (8, True), (8, False), (32, True), (32, False):
                    rows = Rows(self.cards, most)
                    a = bf16(self.rng.standard_normal((rows.tile, s.io), 'f'))
                    z = self.put(a)
                    ids = np.broadcast_to(self.rng.permutation(s.experts)[:10*(1 if same else most)].reshape(-1, 10), (most, 10))
                    weight = self.rng.random((most, 10), 'f')+.1
                    table = self.table(s, experts, most, ids, weight, None)
                    us, y = self.timed(lambda: experts.step(z, table, rows))
                    n = len(set(ids.ravel()))
                    read = 2*n*TILE_BYTES[format]*inner//32*s.io//32
                    took[most, same, format] = us
                    print(f'Nano, inner {inner}, {format}, {most} rows that take {"the same" if same else "others"}: {us:.1f} us, '
                          f'{n*experts.units} units, {read/us/1e3:.0f} GB/s'
                          +(f', {100*us/took[most, same, "bfp4"]-100:+.1f} %' if format == 'mxfp4' else ''), flush=True)
                    if same:                            # the values of the others would take gigabytes
                        have = {m: {e: w.value(f'experts.{m}', slice(e*k, e*k+k)) for e in set(ids.ravel())} for m, k in (('up', 24), ('down', inner//32))}
                        self.near(y, reference.experts(s, a[:most], ids, weight, have), 'they')


if __name__ == '__main__':
    unittest.main()
