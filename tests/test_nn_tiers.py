"""Experts in the RAM of the host (nn/tiers.py). The first card of a host reads it:
bin/rapidtt python -m tests.on_cards tests.test_nn_tiers"""
from dataclasses import replace
import os
import time
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nn import dense, moe
from rapidtt.nn.launch import together
from rapidtt.nn.matrix import Matrix
from rapidtt.nn.moe import Experts, Router
from rapidtt.nn.rows import NONE, Rows, Run
from rapidtt.nn.weights import TILE_BYTES, Live, Part, pack
from tests import nn_plain as plain, qwen4_reference as reference
from tests.on_cards import Late, bring
from tests.test_nn_experts_chunk import Cards, choice, tables_of
from tests.test_nn_moe import BIASED, MISTRAL, QWEN, Random, bf16
from tools import measure
from tools.convert import live, tiles


class Plan(unittest.TestCase):
    def test_most_used(self):
        from rapidtt.nn.tiers import plan
        self.assertEqual(plan(np.array([[5, 0, 9], [1, 7, 6]]), 3), [[2], [1, 2]])


class InGDDR:
    """The RAM of the host for a simulator, which has none: DMASegments, but it is in pages of the GDDR. kernels/nn_carry.cpp knows it."""
    def __init__(self, tt, card, lengths, xy):
        self.table, self.data = np.zeros((len(lengths), 16), '<u4'), [np.zeros(n, np.uint8) for n in lengths]
        self.table[:, 0], self.table[:, 3] = np.cumsum([0, *lengths])[:-1], lengths

    def room(self, i, offset, size):
        return self.data[i][offset:offset+size]

    def add(self, i, offset, data):
        if i+1 == len(self.data) and offset+data.nbytes == len(self.data[i]):
            data, tt = np.concatenate(self.data), self.cards.tt
            pages = np.pad(data, (0, -len(data) % 4096)).reshape(-1, 4096).view('<u4')
            self.pages = self.cards.put(pages, tt.uint32, layout=tt.ROW_MAJOR_LAYOUT)
            self.table[:, 1] = self.pages.buffer_address()

    def also(self, card):
        return self.table

    def close(self):
        pass


def at_address(memory, address, size):
    """So many bytes of the RAM, at the address that a card has for them: of DMASegments or InGDDR. All of them are in one segment."""
    for i, (low, high, _, length) in enumerate(memory.table[:, :4].tolist()):
        offset = address-(high << 32 | low)
        if 0 <= offset <= length-size:
            return memory.room(i, offset, size)
    raise AssertionError(f'no segment has {size} bytes at {address:#x}')


class Often:
    """weights.Often with random marks, as many as it takes for this format of `up`. units: [layers, experts], if some experts have fewer"""
    def __init__(self, rng, shape, shares, up, units=None):
        self.rng, self.shape, self.shares, self.units, self.have, self.kept = rng, shape, shares, units, {}, moe.kept(shape, up)

    def marks(self, name, share):
        if (name, share) not in self.have:
            s = self.shape
            slots = s.columns*32
            bits = np.packbits(np.argsort(self.rng.random((s.experts, s.inner//self.shares//slots, slots)), -1) < self.kept, -1, 'little')
            self.have[name, share] = {e: x if self.units is None else x[:self.units[int(name.split('.')[1]), e]] for e, x in enumerate(bits)}
        return self.have[name, share]


class Matrices(Random):
    """And the cards divide the outputs of a matrix between them: for nn/matrix.py"""
    def part(self, name, split=None, i=0, n=1):
        (inputs, outputs), tiles = self.shape(name), self.tiles(name)
        return Part((inputs, outputs//n), np.ascontiguousarray(np.split(tiles, n, 1)[i]).reshape(-1))


class Carry(Cards):
    readers = None                                      # of Homes
    up = 'mxfp4'                                        # the format of that matrix, if the experts have no gate

    def homes(self, stay, places, most, spare=0, never=None, **sizes):
        from rapidtt.nn import tiers
        from rapidtt.nn.tiers import Homes
        if 'RAPIDTT_SIMULATED' in os.environ:
            self.enterContext(patch.object(tiers, 'DMASegments', type('InGDDR', (InGDDR,), dict(cards=self.cards))))
        homes = Homes(self.cards, stay, places, most, self.who_reads(), spare, never, **sizes)
        self.addCleanup(homes.close)
        return homes

    def who_reads(self):
        return self.readers or (tuple(0 if i == 0 else None for i in range(self.cards.n)) if self.cards.n < 3 else (0, None, 1, None))

    def lender(self, homes, pages):
        """What lends the experts pages of a KV and takes some back, as many as it likes. It says how many that was, and has looked whether all pages that the KV has are 0:
        nobody has written there since they came back, or ever. The KV has two parts, and its pages are not equally large there."""
        tt, planes, there = self.cards.tt, [], []
        for size in 1024, 2048:
            planes.append(self.cards.put(np.zeros(((32 if pages < 100 else 8)*pages, size), '<u4'), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT))
        homes.borrow(planes, pages)
        homes.start()

        def lend():
            count = int(self.rng.integers(1, pages))
            homes.lend(count := count+(count >= homes.pages_of_kv))         # another number than before, so there is a post for it
            for x in planes:
                for card in self.cards.read(x):
                    card = card.reshape(pages, -1)
                    self.assertFalse(card[:count].any(), f'somebody is in the {count} pages of the KV')
                    there.append(card[count:].any(1).sum())
            return sum(there)
        return lend

    def layers(self, s, count, rooms=None):
        """The weights of so many layers, as weights() gives them, and what Homes has to know besides. rooms: of the experts some have inner values that do nothing. The
        places have room for so many units."""
        if not rooms:
            return [self.weights(s, 'bfp4' if s.gated else self.up) for _ in range(count)], {}
        parts, whole = len([r for r in self.who_reads() if r is not None]), s.inner//32//s.columns
        each, layers, units, arrays = whole//parts, [], [], dict(shares=np.array(parts), whole=np.array(whole//parts))
        mine = replace(s, inner=s.inner//parts)
        for layer in range(count):
            dead = self.rng.random((s.experts, s.inner)) < self.rng.choice([0, .2, .4, .6, .8], (s.experts, 1))
            w, have = self.weights(s, self.up, dead=dead)
            w.tensors = {name.replace('layers.0.', f'layers.{layer}.'): t for name, t in w.tensors.items()}
            up, down = (w.tiles(f'layers.{layer}.experts.{m}').reshape(s.experts, -1, n, TILE_BYTES[format])
                        for m, n, format in (('up', s.inner//32, self.up), ('down', s.io//32, 'mxfp4')))
            alive = (~dead).reshape(s.experts, parts, -1).sum(2).max(1)
            units.append(np.minimum(each, np.maximum(1, -(-alive//(32*s.columns)))))
            for part in range(parts):
                here, slots = slice(part*mine.inner//32, (part+1)*mine.inner//32), []
                for e in np.flatnonzero(units[-1] < each):
                    slots.append(live.order(down[e][here], units[-1][e], s.columns)[0])
                    # The reference takes what the cards have: some values of down are others
                    values = tiles.slot_values(moe.fewer_units(up[e][:, here], down[e][here], mine, slots[-1]), s.io//32, self.up)
                    for name, x in zip(('up', 'down'), (values[0].T, values[1].T)):
                        have[name][e][(slice(None), slice(part*mine.inner, (part+1)*mine.inner))[::1 if name == 'up' else -1]] = np.pad(
                            x, [(0, 0), (0, mine.inner-x.shape[1])] if name == 'up' else [(0, mine.inner-len(x)), (0, 0)])
                arrays[f'layers.{layer}.experts.slots.{part}'] = np.concatenate(slots)
            arrays[f'layers.{layer}.experts.units'] = units[-1].astype(np.uint8)
            layers.append((w, have))
        return layers, dict(units=np.array(units), rooms=rooms, live=Live(arrays))

    def check(self, s, stay, places, steps, most=8, live=5, never=None, again=0, rooms=None, soon=False, kv=0, often=False):
        """Some layers, a step after the other. What the experts give is the same as when all of them are on the cards, whoever was there before. again: after so
        many steps through all layers the first rows come again; 0: never. rooms: of layers(). soon: while the experts of a layer come, the router of the next one has
        something to read that is nearly what it will read. kv: they have places in so many pages of a KV, too, which has more or fewer of them in every second step. often: whoever
        comes to the ring leaves some rows of `down` in the RAM.
        Returns how many came from RAM for each step, how many of all the slow card has brought, and how many experts have been exchanged."""
        layers, sizes = self.layers(s, len(stay), rooms)
        homes = self.homes(stay, places, min(most*s.chosen, s.experts), never=never, often=Often(self.rng, s, self.parts(), self.up, sizes.get('units')) if often else None,
                           **sizes)
        names = [f'layers.{i if rooms else 0}' for i in range(len(stay))]
        routers = [Router(self.cards, w, f'{name}.moe', s) for name, (w, _) in zip(names, layers)]
        experts = [Experts(self.cards, w, f'{name}.experts', s, f'{name}.shared' if s.shared else None, homes=homes) for name, (w, _) in zip(names, layers)]
        homes.ready(start=not kv)
        lend, lent = self.lender(homes, kv) if kv else None, 0
        rows, counts, inputs, first, came, posts = Rows(self.cards, most), np.zeros((len(stay), s.experts), '<u4'), {}, {}, [], 0
        if soon:                                                    # as in Mistral 5 the router that looks ahead has cores beside a product
            other = Matrices(self.rng)
            other.add('up', (s.hidden, 32*20*self.cards.n), 'bfp8')
            up = Matrix(self.cards, other, 'up')

        def numbers(step):
            key = step % len(stay), step//len(stay) % (again or steps)
            if key not in inputs:
                inputs[key] = [bf16(self.rng.standard_normal((rows.tile, n), 'f')) for n in (s.hidden, s.io)]
            return key, inputs[key]
        for step in range(steps):
            layer, (key, (a, z)) = step % len(stay), numbers(step)
            if kv and step % 2:
                lent, posts = lend(), posts+1
            have = layers[layer][1]
            z = a if s.shared else z
            rows.send(self.runs(live))
            chosen = routers[layer].step(self.put(a), rows, experts[layer])
            posts += 1
            number = posts
            if soon and layer+1 < len(stay):
                b, x = numbers(step+1)[1][0], self.put(a)
                b = self.put(bf16(b+.2*self.rng.standard_normal(b.shape, 'f')))
                with together(self.cards):
                    wide = up.step(x, narrow=True)
                    routers[layer+1].step(b, rows, experts[layer+1], up.spare(routers[layer+1].cores(rows)), soon=True)
                np.testing.assert_array_equal(self.read(wide), self.read(up.step(x)))
                posts += live >= moe.LEAST
            y = experts[layer].step(self.put(z), chosen, rows)
            if homes.seats:                                         # not one bit of the sum of all cards depends on who is where
                y = self.cards.sum(y, rows)
                bits = self.read(y)[0][:live]
                np.testing.assert_array_equal(bits, first.setdefault(key, bits))
            table = self.read(chosen)[0][0]
            entries = table[4:4+int(table[0])*(4+most)].reshape(-1, 4+most)
            self.assertEqual(table[2], number, 'the number of the table')
            if homes.seats:                                         # one of the cards of a host has each of them
                heads, all_ = zip(*((t[0][:4], t[0][4:4+int(table[0])*(4+most)].reshape(-1, 4+most)) for t in self.read(chosen)))
                for head, x in zip(heads, all_):
                    self.assertEqual(sorted(x[:, 1].tolist()), sorted(entries[:, 1].tolist()))
                    self.assertTrue((x[len(x)-head[3]:, 2] > 0).all(), 'who comes to a card is computed there')
                units = [{int(e): int(n) for e, n in x[:, 1:3]} for x in all_]
                for reader, beside in zip(units[::2], units[1::2]):
                    self.assertTrue(all((reader[e] > 0) != (beside[e] > 0) for e in reader), 'each is on one of the cards')
                late = [e for e in entries[:, 1].tolist() if units[0][e]]
            else:
                late = [e for e in entries[:, 1].tolist() if e < s.experts and e not in stay[layer]]
            self.assertEqual(entries[len(entries)-table[3]:, 1].tolist(), late if homes.readers[self.cards.first] is not None else [])
            there = rows.words[4+most:][:most] != NONE
            given = self.choices(s, table, most)[there]             # rounding decides between two experts that are nearly as good
            ids, weight = reference.route(s, a[:most][there], have, given)
            counts[layer, np.unique(ids)] += 1
            want = np.zeros((most, s.io), 'f')
            want[there] = (reference.mixture(s, a[:most][there], have, given) if s.shared
                           else reference.experts(s, z[:most][there], ids, weight, have))
            came.append(homes.copied()-sum(came))
            self.near(y, want, f'step {step}: {len(late)} of {len(entries)} experts live in RAM, {came[-1]} came', bool(homes.seats))
        np.testing.assert_array_equal(homes.counts(), counts)
        beside, exchanged, volume = homes.beside(), homes.exchanged(), homes.volume()
        if kv:
            print(f'experts have been in {lent} pages of the KV', flush=True)
            self.assertGreater(lent, steps//2)
        if soon:
            print(f'{sum(came)} experts came for {steps} steps, {homes.guessed()} of them before their layer', flush=True)
            (self.assertGreater if live >= moe.LEAST else self.assertEqual)(homes.guessed(), steps//4 if live >= moe.LEAST else 0)
        homes.close()
        if rooms:
            print(f'{sum(came)} experts came for a step, and {exchanged} were exchanged: as many bytes as {volume:.1f} that have all of their inner values', flush=True)
            self.assertLess(volume, .8*(sum(came)+exchanged))
        else:
            self.assertEqual(volume, sum(came)+exchanged)
        return came, beside, exchanged

    def test_smaller_experts(self):
        """Some of the inner values of the experts do nothing: those have fewer units, and there are places of three sizes."""
        s = replace(MISTRAL, experts=32, chosen=4, inner=512*self.parts())
        self.check(s, [[1, 2, 3], list(range(0, 32, 3)), []], places=[14, 20, 34], steps=12, rooms=[3, 5, 8])
        if self.cards.n > 1:                            # the cards exchange experts of every size, and the slow one brings some
            came, beside, exchanged = self.check(replace(s, experts=64), [list(range(18))]*6, 0, 48, live=8, again=2, rooms=[4, 8])
            self.assertGreater(min(beside, exchanged), 3)

    def parts(self):
        return len([r for r in self.who_reads() if r is not None])

    def test_soon(self):
        """Experts come before their layer: most of them are wanted there, and the places of the others go to those who are, maybe while something still comes there. For
        that there are hardly more places than a step needs."""
        s = replace(MISTRAL, experts=64, chosen=4, inner=128*self.parts())
        self.check(s, [[], [1, 2, 3], []], places=44, steps=18, live=8, soon=True)
        self.check(s, [[], [1, 2, 3], []], places=[9, 34], steps=12, live=8, soon=True, rooms=[1, 2])
        self.check(s, [[], [1, 2, 3], []], places=44, steps=6, live=3, soon=True)
        if self.cards.n > 1:
            self.check(s, [list(range(9))]*12, 0, 48, live=8, again=2, soon=True)

    def test_apart_chunk(self):
        """Rebuild the same tiles as the full experts, except for unused rows of down in RAM when one page suffices."""
        from rapidtt.nn.launch import Marks
        for width, units, limit in (1536, 14, 700000), (1536, 13, moe.ROOM), (768, 5, moe.ROOM):
            with self.subTest(width=width, units=units), patch.object(moe, 'ROOM', limit):
                s = replace(MISTRAL, experts=32, chosen=4, width=width, inner=units*98304//width*self.parts())
                weights, most, live = Matrices(self.rng), 256, [81]
                weights.add('e.up', (s.experts*s.io, s.inner), self.up)
                weights.add('e.down', (s.experts*s.inner, s.io), 'mxfp4')
                z = self.numbers(s, live, most)
                picks = choice(self.rng, sum(live), s, 0)
                if units == 13:
                    # On both sides of the page boundary, with one or two units per core. For expert 9 only the last row counts.
                    # Some others have nothing to read from RAM, or all their rows are the same. The unused rows still have random x.
                    z[0][:31] = 0
                    z[0][65:80] = z[0][65]
                    ids = np.arange(81)[:, None]//9+[0, 13, 22]
                    picks[0][:] = np.sort(np.column_stack([ids, np.repeat([9, 10, 11, 12], [32, 33, 15, 1])]), 1)
                x = self.put_all(z)
                for apart in False, True:
                    with patch.object(moe, 'SPARSE', apart or self.up != 'mxfp4'):
                        homes = self.homes([list(range(9))], 48, 16, often=Often(self.rng, s, self.parts(), self.up) if apart else None)
                        e = Experts(self.cards, weights, 'e', s, homes=homes)
                        e.make_room(most)
                        homes.ready()
                        for step in range(2 if apart else 1):
                            table = tables_of(e, most, live, *picks)
                            if apart and not step:
                                with Marks(self.cards) as marks:
                                    e.compute(x, table)
                                    clocks = self.cards.read(marks.words)[0].reshape(-1, 5, 16)[self.blocks()].reshape(-1, 5, 16)
                                    if width == 1536:
                                        trimmed, choosing, a, b = map(int, clocks[:, 0, 5:9].sum(0))
                                        self.assertGreater(trimmed, 0)
                                        if units == 13:
                                            self.assertGreater(a+b, 0)
                                            self.assertLess(a+b, 32*trimmed)
                                        print(f'{a+b} of {32*trimmed} rows from RAM, {choosing//trimmed} clocks choosing per unit', flush=True)
                                    if 'RAPIDTT_SIMULATED' not in os.environ:
                                        count = clocks[:, 0, 4].sum()
                                        one = (clocks[:, :2, 3]-clocks[:, :2, 0]).sum(0)//count
                                        turn = clocks[:, 2:, 12].sum(0)//count
                                        us = (clocks[:, :2, 2].max()-clocks[:, :2, 0].min())/1350
                                        print(f'{count} units in {us:.2f} us; clocks per unit turning down: movers {one}, unpack/math/pack {turn}', flush=True)
                            else:
                                e.compute(x, table)
                            got = self.sums(e, table, live)
                            if not apart:
                                want = got
                                self.assertTrue(want.any())
                                continue
                            np.testing.assert_array_equal(got, want)
                            work = self.read(table.list)[0][0]
                            entries = work[8:8*int(work[0])+8].reshape(-1, 8)
                            ring = entries[:, 3] & 1 != 0
                            if width == 1536 and not step:
                                self.assertEqual(trimmed, int((entries[ring & (entries[:, 5] == 1), 4] & 0xffff).sum()))
                            self.assertTrue(ring.any())
                            if self.cards.n == 1:
                                self.assertTrue((~ring).any())
                            if step:
                                self.assertTrue((ring & (entries[:, 4] < 65536)).any())
                            print(f'{width} outputs, slices={table.room.slices}, in ring {ring.sum()} of {len(ring)}: identical bits', flush=True)
                        homes.end_chunk()
                        homes.close()

    def test_first_part(self):
        """Whoever comes to the ring leaves the rows of `down` in the RAM that are seldom needed (weights.Often), so the ring has more places. The cores of a step learn where they are there.
        Whoever comes to a seat is there as a whole."""
        parts, n = self.parts(), self.cards.n
        s = replace(MISTRAL, experts=64, chosen=4, width=768, inner=3*128*parts)
        per, layers, often = s.columns*4, [list(range(5))]*3 if n == 1 else [list(range(9))]*12, Often(self.rng, s, parts, self.up)
        self.enterContext(patch.object(moe, 'SPARSE', True))
        weights = Matrices(self.rng)
        for l in range(len(layers)):
            for name, shape, format in ((f'{l}.router', (s.hidden, s.experts), 'bf16'), (f'{l}.bias', (1, s.experts), 'fp32'), (f'{l}.e.up', (s.experts*768, s.inner), self.up),
                                        (f'{l}.e.down', (s.experts*s.inner, 768), 'mxfp4')):
                weights.add(name, shape, format)
        homes = self.homes(layers, 40 if n == 1 else 0, 32, often=often)
        routers, experts = [Router(self.cards, weights, str(l), s) for l in range(len(layers))], [Experts(self.cards, weights, f'{l}.e', s, homes=homes) for l in range(len(layers))]
        homes.ready()
        page = 4*(TILE_BYTES[self.up]+576)
        self.assertEqual((homes.unit, homes.near), (3*page, 3*page-(3072 if self.up == 'mxfp4' else 1536)))
        whole, first = 3*homes.unit, 3*homes.near
        self.assertEqual(len(homes.spots), 40*whole//first if n == 1 else sum(9*whole//first for _ in layers))
        rows, by_bank = Rows(self.cards, 8), lambda pages: pages.reshape(-1, 8, page).transpose(1, 0, 2).reshape(8, -1)

        def expert(layer, e, part):
            pages = []
            moe.Load(weights, f'{layer}.e', s.experts, s).each([e], part, parts, lambda _, x: pages.append(x), often=often)
            return by_bank(pages[0])
        for layer, x in enumerate(self.read(homes.marks[1])):
            part = homes.readers[layer] if homes.readers[layer] is not None else homes.keepers.index(layer)
            np.testing.assert_array_equal(x.view(np.uint8)[7, :3*per], often.marks('1.e', part)[7].reshape(-1))
        rest = seated = 0
        for step in range(2*len(layers)):
            layer = step % len(layers)
            rows.send(self.runs(8))
            chosen = routers[layer].step(self.put(bf16(self.rng.standard_normal((8, s.hidden), 'f'))), rows, experts[layer])
            tables = [t[0] for t in self.read(chosen)]
            for _ in range(400):
                late = [x[0].reshape(-1, 4) for x in self.read(homes.late)]
                if all((x[:t[3], 0] == t[2]).all() for x, t in zip(late, tables)):
                    break
            stores = [x for x in ([homes.room] if n == 1 else [e.stores[0] for e in experts])]
            memory = [(t.buffer_address(), [by_bank(np.ascontiguousarray(x).view(np.uint8)) for x in self.cards.read(t)]) for t in stores]
            for card, (x, t) in enumerate(zip(late, tables)):
                part = homes.readers[card] if homes.readers[card] is not None else homes.keepers.index(card)
                entries = t[4:4+t[0]*12].reshape(-1, 12)[t[0]-t[3]:]
                for (_, address, low, high), e in zip(x, entries[:, 1]):
                    want = expert(layer, int(e), part)
                    reads = homes.readers[card] is not None
                    base, banks = next((base, b[card]) for base, b in memory if base <= address < base+b[card].shape[1])
                    np.testing.assert_array_equal(banks[:, address-base:][:, :first if reads else whole], want[:, :first if reads else whole])
                    if reads:
                        np.testing.assert_array_equal(at_address(homes.memory[card], int(high) << 32 | int(low), 8*whole), want.reshape(-1))
                    else:
                        self.assertEqual((low, high), (0, 0))
                    rest, seated = rest+reads, seated+(not reads)
            self.cards.tt.synchronize_device(self.cards.mesh)
        homes.close()
        print(f'{rest} times an expert had its first part in the ring, {seated} times one came to a seat as a whole', flush=True)
        self.assertGreater(rest, 20)
        if n > 1:
            self.assertGreater(seated, 3)

    def test_rows_apart(self):
        """Experts as wide as those of Mistral 5, whose steps read only some rows of `down`, and chunks all of them, while others come and go."""
        self.enterContext(patch.object(moe, 'SPARSE', True))
        s = replace(MISTRAL, width=768, experts=32, chosen=4, inner=256*self.parts())
        plan = (1, 0, False), (0, 0, False), (3, 1, False), (0, 1, False), None, *[(0, layer, False) for layer in (0, 1)*2], (1, 0, False)
        if self.cards.n == 1:
            self.check(s, [[], [1, 2, 3], []], places=34, steps=9, live=8, soon=True)
            self.check(replace(s, inner=1024), [[], [1, 2, 3], []], places=[14, 20, 34], steps=6, live=3, rooms=[2, 4, 8])
            self.check_chunks(s, [[], [0, 1]], 24, plan)
        else:
            self.check(s, [list(range(9))]*4, 0, 24, live=8, again=2, soon=True)
            self.check_chunks(s, [list(range(12))]*4, 12, plan)

    def test_rows_in_ram(self):
        """Steps whose experts have left half of the rows of `down` in the RAM when they came to the ring: the cores read there what they need, while chunks come and the KV
        lends its pages."""
        self.enterContext(patch.object(moe, 'SPARSE', True))
        s = replace(MISTRAL, width=768, experts=32, chosen=4, inner=256*self.parts())
        plan = (1, 0, False), (0, 0, False), (3, 1, False), (0, 1, False), None, *[(0, layer, False) for layer in (0, 1)*3], (1, 0, False)
        if self.cards.n == 1:
            self.check(s, [[], [1, 2, 3], []], places=34, steps=15, live=8, soon=True, often=True, kv=9)
            for most, live in (16, 13), (32, 20):
                self.check(s, [[], [1, 2, 3], []], places=34, steps=3, most=most, live=live, often=True)
            self.check(replace(s, inner=1024), [[], [1, 2, 3], []], places=[14, 20, 34], steps=6, live=3, rooms=[2, 4, 8], often=True)
            self.check_chunks(s, [[], [0, 1]], 24, plan, often=True, kv=9)
        else:
            self.check(s, [list(range(9))]*4, 0, 24, live=8, again=2, soon=True, often=True)
            self.check(s, [list(range(18))]*4, 0, 12, live=1, again=1, often=True)
            self.check(s, [list(range(18))]*4, 0, 12, live=13, most=16, again=1, often=True)
            self.check(s, [list(range(9))]*4, 0, 24, live=8, again=2, soon=True, often=True, kv=9)
            self.check_chunks(s, [list(range(12))]*4, 12, plan, often=True, kv=9)

    def test_two_bits(self):
        """With `up` in bfp2_t everybody takes 7/9 of the RAM and of a seat, and 6/7 of a place in the ring, where he has 3/4 of the rows of `down`."""
        self.up = 'bfp2_t'
        self.test_rows_in_ram()

    def test_two_bits_first_part(self):
        self.up = 'bfp2_t'
        self.test_first_part()

    def test_two_bits_apart_chunk(self):
        self.up = 'bfp2_t'
        self.test_apart_chunk()

    @unittest.skipUnless(os.environ.get('RAPIDTT_SIMULATED') == '2', 'two simulated cards of one host')
    def test_two_bits_late(self):
        self.up = 'bfp2_t'
        self.test_pushed_late()
        self.test_pushed_late_again()

    def test_images(self):
        """Borrow the actual streams of a Mistral encoder. A step that no longer fits while it runs comes between the pieces of the image. Both give the same bits."""
        from pathlib import Path
        from types import SimpleNamespace
        from rapidtt import vision
        from rapidtt.engine import complete
        from rapidtt.images import Grid
        from rapidtt.nn import tiers
        from tests.test_vision import described, picture
        from tests.vision_reference import Release
        from tools.convert.vision import convert
        cards = self.cards
        v = self.enterContext(described('mistral', cards.n, {96*cards.n: 9}))
        folder = Path(self.folder)
        convert(folder/vision.Converted.name, v, Release.random(v, v.projection[-1][0]), {})
        encoder = vision.Converted(cards, SimpleNamespace(folder=folder/'standard'))
        self.addCleanup(encoder.close)
        grid = Grid(4, 14)
        pixels = picture(grid)
        want = complete(encoder.rows(grid, pixels))
        s = replace(MISTRAL, experts=64, chosen=4, inner=128*self.parts())
        homes = self.homes([[] if cards.n == 1 else [0, 1]]*4, 34, 32)
        weights = [self.weights(s, 'mxfp4')[0] for _ in range(4)]
        layers = [(Router(cards, w, 'layers.0.moe', s), Experts(cards, w, 'layers.0.experts', s, homes=homes)) for w in weights]
        homes.ready(start=False)
        encoder.lend(homes, 1)
        self.assertIsNone(encoder.borrower)
        encoder.lend(homes, 1 << 30)
        self.assertIn(tiers.PICTURES, [t for k, a, t in homes.spots])
        lend = self.lender(homes, 2)
        pages = [x.pages for x in (encoder.embed, *encoder.layers, encoder.join)]
        original = cards.read_all(pages)
        rows, got = Rows(cards, 8), {}
        x, z = [self.put(bf16(self.rng.standard_normal((rows.tile, n), 'f'))) for n in (s.hidden, s.io)]

        def step():
            rows.send(self.runs(8))
            for i, (router, experts) in enumerate(layers):
                y = experts.step(z, router.step(x, rows, experts), rows)
                bits = self.read(cards.sum(y, rows) if homes.seats else y)[0][:8]
                np.testing.assert_array_equal(bits, got.setdefault(i, bits))
            homes.step()

        step()
        self.assertTrue(any(not np.array_equal(x, y) for t, u in zip(cards.read_all(pages), original) for x, y in zip(t, u)))
        aborted = encoder.rows(grid, pixels)
        next(aborted)
        aborted.close()
        self.assertFalse(homes.pictures)
        work = encoder.rows(grid, pixels)
        next(work)
        lend()
        step()
        self.assertTrue(homes.pictures)
        np.testing.assert_array_equal(complete(work), want)
        for t, u in zip(cards.read_all(pages), original):
            for a, b in zip(t, u):
                np.testing.assert_array_equal(a, b)
        with patch.object(homes, '_restore', side_effect=AssertionError('twice')):
            np.testing.assert_array_equal(complete(encoder.rows(grid, pixels)), want)
        for _ in range(tiers.KEEP-1):
            homes.step()
        self.assertTrue(homes.pictures)
        homes.step()
        self.assertFalse(homes.pictures)
        step()
        np.testing.assert_array_equal(complete(encoder.rows(grid, pixels)), want)

    def test_lent(self):
        """The KV lends experts its pages and takes them back, between steps and between chunks: they leave in time, and nothing of them is left there."""
        s = replace(MISTRAL, experts=64, chosen=4, inner=128*self.parts())
        self.check(s, [[], [1, 2, 3], []], places=44, steps=18, live=8, soon=True, kv=9)
        self.check(s, [[], [1, 2, 3], []], places=[9, 34], steps=12, live=8, rooms=[1, 2], kv=9)
        self.check(s, [[], [1, 2, 3], []], places=44, steps=9, live=8, kv=300)          # more pages than the cores that carry have numbers for
        plan = (1, 0, False), (0, 0, False), (3, 1, False), (0, 1, False), (2, 0, False), (1, 1, False), None, *[(0, layer, False) for layer in (0, 1)*2], (1, 0, False)
        if self.cards.n == 1:
            self.check_chunks(replace(s, experts=128), [list(range(0, 128, 4)), []], 28, plan, kv=9)
        else:
            self.check(s, [list(range(9))]*12, 0, 48, live=8, again=2, soon=True, kv=9)
            self.check_chunks(replace(s, experts=32), [list(range(8))]*4, 12, [*[(0, layer, again > 0) for again in range(4) for layer in range(4)], *plan], kv=9)

    @unittest.skipUnless(os.environ.get('RAPIDTT_SIMULATED') == '2', 'two simulated cards of one host')
    def test_pushed(self):
        """A small Flash. Copies, exchanges between cards, and places in the KV which are given back. Each core stands in for the sender of its own pages."""
        s = replace(MISTRAL, experts=32, chosen=4, inner=256)
        came, exchanges, seen = self.pushed(s, 5, 50, rooms=[4], kv=9)
        print(f'{sum(came)} copies, {exchanges} exchanges. Units brought to each card: {np.sum(seen, 0)}', flush=True)
        self.assertGreater(exchanges, 0)
        self.assertTrue(np.all(np.sum(seen, 0) > 0))

    @unittest.skipUnless(os.environ.get('RAPIDTT_SIMULATED') == '2', 'two simulated cards of one host')
    def test_pushed_late(self):
        """The same with experts of Flash, of whose `down` a step reads only some rows, half of them in the RAM: the first unit of a core comes when it has the second one (Late of on_cards.py)."""
        s = replace(MISTRAL, width=1536, experts=32, chosen=4, inner=1536*self.parts())           # 24 units on a card
        _, _, seen = self.pushed(s, 4, 6, late=True, often=True)
        print(f'cores of each card that had the second unit first: {np.sum(self.early, 0)}, units brought: {np.sum(seen, 0)}', flush=True)
        self.assertTrue(np.all(np.sum(self.early, 0) > 0))

    @unittest.skipUnless(os.environ.get('RAPIDTT_SIMULATED') == '2', 'two simulated cards of one host')
    def test_pushed_late_again(self):
        """One set of Flash weights, four layers with separate places. On revisiting the first two, even the card that read RAM gets second units first."""
        s = replace(MISTRAL, width=1536, experts=32, chosen=4, inner=1536*self.parts())
        layer, sizes = self.layers(s, 1)
        with patch.object(self, 'layers', return_value=(layer*4, sizes)):
            came, _, _ = self.pushed(s, 4, 6, late=True, often=True)
        self.assertGreater(min(came[:4]), 0)
        self.assertEqual(came[4:], [0, 0])
        self.assertTrue(np.all(np.sum(self.early[4:], 0) > 0), self.early)

    def pushed(self, s, layers, steps, late=False, **options):
        """check() with a memory that brings the first units. Returns what it says, without the copies of the slow card, and how many units each card got in each step."""
        from types import SimpleNamespace
        from rapidtt.nn import push
        from rapidtt.nn.rows import everywhere
        cards, step, seen, self.early = self.cards, Experts.step, [], []
        words = -(-push.LETTER//64)*16
        letters, flag, stale = (everywhere(cards, n) for n in (words, 16, 4*32))
        senders = [xy.x | xy.y << 16 for i in range(16) for xy in [cards.mesh.worker_core_from_logical_core(cards.tt.CoreCoord(i % 11, i//11))]]

        def brought(experts, z, chosen, rows):
            ahead = SimpleNamespace(mail=push.Mail(letters.buffer_address(), senders, flag, experts.kind), give=lambda: [])
            everywhere(cards, np.zeros(words, '<u4'), letters)
            with patch.object(cards, 'ahead', ahead):
                # Sometimes the last core has not heard of ANY of the arrivals yet, though all appear before the experts start.
                missing = len(seen) % 3 == 0
                with patch.object(experts.homes, 'late', stale if missing else experts.homes.late):
                    experts.post(chosen, rows)
                came = bring(cards, letters, flag, experts)
                both = self.read(flag)
                for table, units in zip(both, came):
                    np.testing.assert_array_equal(units, 8*np.unpackbits(table[0, 4:8].view('u1'), bitorder='little')[:110])
                seen.append([int(f[:, 0].sum()//8) for f in both])
                if missing:
                    self.assertEqual(seen[-1][0], 0, 'a late address from another step')
                slow = Late(cards, flag, experts) if late else None
                got = step(experts, z, chosen, rows)
                if late:
                    self.early.append(slow.give())
            np.testing.assert_array_equal(self.read(got), self.read(step(experts, z, chosen, rows)))
            self.assertFalse(np.any([f[:, 0] for f in self.read(flag)]), 'the flags are not down again')
            return got

        with patch.object(Experts, 'step', brought):
            came, _, exchanges = self.check(s, [list(range(9))]*layers, 0, steps, live=8, again=1, **options)
        return came, exchanges, seen

    def test_slow_card(self):
        """Steps that need more experts than there are places: always some are missing, and the card with the seats brings an eighth of them. The rows come again
        and again, and what the experts give has the same bits, whichever card has computed them."""
        if self.cards.n == 1:
            self.skipTest('two cards of a host share this')
        s = replace(MISTRAL, experts=64, chosen=4, inner=128*self.cards.n)
        came, beside, exchanged = self.check(s, [list(range(9))]*12, 0, 72, live=8, again=3)
        print(f'{sum(came)} experts came in 72 steps, {beside} of them to the slow card, and {exchanged} were exchanged', flush=True)
        self.assertGreater(beside, 10)

    def test_exchanges(self):
        """Steps that need the same experts again and again, a few more than the ring has places for: some of those that came from RAM get the seats on the other card that nobody
        needs, so fewer come. Then the same with a RAM that has no copies of some of those that are there from the beginning: these never leave."""
        if self.cards.n == 1:
            self.skipTest('two cards of a host exchange experts')
        s = replace(MISTRAL, experts=32, chosen=4, inner=128*self.cards.n)
        for never in None, [[0, 3, 6]]*4:
            came, _, exchanged = self.check(s, [list(range(n)) for n in (9, 8, 8, 8)], 0, 64, live=8, never=never, again=1)
            came = [sum(came[i:i+4]) for i in range(0, 64, 4)]
            print(f'{exchanged} exchanges. Of 16 steps of four layers these came: {came}', flush=True)
            self.assertGreater(exchanged, 5)
            self.assertLess(came[-1], .6*came[1])

    def test_experts(self):
        s = replace(MISTRAL, experts=64)
        self.check(s, [list(range(0, 64, 4)), [1, 2, 3]], places=70, steps=14)
        self.check(s, [list(range(0, 64, 4)), [1, 2, 3]], places=70, steps=6, most=1, live=1)

    def test_shared(self):
        self.check(replace(QWEN, experts=64), [[], list(range(40))], places=70, steps=6, most=32, live=20)

    def check_chunks(self, s, stay, spare, plan, most=256, room=moe.ROOM, rooms=None, kv=0, often=False):
        """Chunks and steps, as `plan` says: (parts of a chunk, or 0 for a step; layer; whether the rows are those of the last one there), or None if the last
        chunk is over. What the experts give is as if all of them were on the cards. There are as few places as there can be: a chunk keeps all experts of
        a layer, and a step comes meanwhile. rooms: of layers(). kv, often: of check()"""
        self.enterContext(patch.object(moe, 'ROOM', room))
        (layers, sizes), step_needs = self.layers(s, len(stay), rooms), min(8*s.chosen, s.experts)
        there = 0 if self.cards.n == 1 or rooms else sum(map(len, stay))        # places in the memory of what stays on other cards
        homes = self.homes(stay, max(0, s.experts+step_needs+spare-there), step_needs, spare,
                           often=Often(self.rng, s, self.parts(), self.up, sizes.get('units')) if often else None, **sizes)
        names = [f'layers.{i if rooms else 0}' for i in range(len(stay))]
        routers = [Router(self.cards, w, f'{name}.moe', s) for name, (w, _) in zip(names, layers)]
        experts = [Experts(self.cards, w, f'{name}.experts', s, homes=homes) for name, (w, _) in zip(names, layers)]
        experts[0].make_room(most*max(what[0] for what in plan if what))        # then experts have places there, too, while there are no chunks
        homes.ready(start=not kv)
        lend, lent = self.lender(homes, kv) if kv else None, 0
        step, counts, last, read, before = Rows(self.cards, 8), np.zeros((len(stay), s.experts), '<u4'), {}, {}, np.zeros(2, int)
        since, left, calm = 0, None, 0                          # steps behind a chunk, what that has left where it computes, and how much of it others have written over

        def results():
            return [x.reshape(-1, 2*s.io//4) for x in self.cards.read(homes.results)]
        for what in plan:
            if kv:
                lent = lend()
            since = since+1 if what and not what[0] else 0
            if since == 2*len(stay):
                left = results()
            elif left and not since:
                calm, left = calm+sum(np.count_nonzero((a != b).any(1)) for a, b in zip(results(), left)), None
            if what is None:
                homes.end_chunk()
                continue
            parts, layer, again = what
            have, some = layers[layer][1], experts[layer]
            if parts:
                if not again:
                    live = [most]*(parts-1)+[int(self.rng.integers(most//2, most))]
                    last[layer] = live, *choice(self.rng, sum(live), s), self.numbers(s, live, most)
                live, ids, weights, z = last[layer]
                table = tables_of(some, most, live, ids, weights)
                some.compute(self.put_all(z), table)
                got, want = self.sums(some, table, live), self.want(s, z, live, ids, weights, have)
                counts[layer] += np.bincount(ids.ravel(), minlength=s.experts).astype('<u4')
            else:
                if not again:
                    read[layer] = [bf16(self.rng.standard_normal((8, n), 'f')) for n in (s.hidden, s.io)]
                live, (x, z) = [5], read[layer]
                step.send([Run(3, 64, [1]*5)])
                chosen = routers[layer].step(self.put(x), step, some)
                y = some.step(self.put(z), chosen, step)
                got = sum(self.read(self.cards.sum(y))[:1] if self.cards.hosts > 1 else self.read(y))[:5]
                ids, weights = reference.route(s, x[:5], have, self.choices(s, self.read(chosen)[0][0], 8)[:5])
                want = reference.experts(s, z[:5], ids, weights, have)
                counts[layer, np.unique(ids)] += 1
            used = np.unique(ids).tolist()
            far = [e for e in used if e not in stay[layer]]
            now = np.array([homes.copied(), homes.guessed()])
            (new, ahead), before = now-before, now
            new -= ahead                                # they come for the next layer
            off = np.sqrt(np.square(got-want).mean()/np.square(want).mean())
            print(f'{f"chunk of {parts} parts" if parts else "step"} at layer {layer}, rows {live}: {len(used)} experts, {len(far)} live in RAM, {new} came, '
                  f'and {ahead} for the next layer: off by {off:.1e} of it', flush=True)
            self.assertLess(off, .008 if parts else .005)
            if self.cards.first == 0 and not homes.seats:
                self.assertLessEqual(new, len(far))
                if again:
                    self.assertEqual(new, 0, 'all have been there')
        np.testing.assert_array_equal(homes.counts(), counts)
        beside, exchanged = homes.beside(), homes.exchanged()
        if kv:
            print(f'experts have been in {lent} pages of the KV', flush=True)
            self.assertGreater(lent, 0)
        print(f'experts have written over {calm} results of chunks that were over', flush=True)
        homes.close()
        return before[1], beside, exchanged, calm

    def test_chunks(self):
        """128 experts at a layer, and 196 places for those of both layers: whoever comes drives out what the last chunk has brought. Behind the first chunks
        some come for the next layer, and it wants them, or it does not come. In the last shape the experts are computed in slices, and DST has not room for
        all outputs of a core."""
        plan = ((1, 0, False), (1, 0, True), (0, 0, False), (3, 1, False), (3, 1, True), (0, 1, False), (2, 0, False), (1, 1, False), (1, 0, False),
                (0, 1, False), (1, 0, False), None, *[(0, layer, False) for layer in (0, 1)*3], (3, 1, False))
        s = replace(MISTRAL, experts=128)
        ahead, *_ = self.check_chunks(s, [list(range(0, 128, 4)), []], 28, plan)
        if self.cards.first == 0:
            self.assertGreater(ahead, 0, 'nobody came for the next layer')
        self.check_chunks(replace(s, width=1536, experts=32, inner=896), [[1, 2, 3], []], 20, (*plan[:4], *plan[6:8]), room=700000)

    def test_between_chunks(self):
        """Steps that need more experts than there are places, for so long that these also come to where the chunks put their results, and then chunks again."""
        if self.cards.n == 1:
            s, stay = replace(MISTRAL, experts=128, inner=128), [[1, 2, 3], [], [], []]
        else:                                           # with so many seats that some of the results are on the slow card
            s, stay = replace(MISTRAL, experts=64, chosen=4, inner=128*self.cards.n), [list(range(n)) for n in (20, 5, 45, 45, 0, 0)]
        steps, layers = [(0, layer, False) for layer in range(len(stay))], range(len(stay))
        plan = *((3, layer, False) for layer in layers), None, *5*steps, *((1, layer, False) for layer in layers), *4*steps, (2, 1, False), (0, 0, False), (1, 2, False)
        *_, calm = self.check_chunks(s, stay, 12, plan)
        if self.cards.first == 0:
            self.assertGreater(calm, 100, 'hardly anybody was there')

    def test_chunks_of_smaller_experts(self):
        """Chunks and steps with experts of several sizes: in one piece, and in slices, of which the smallest experts have one unit each."""
        s = replace(MISTRAL, experts=32, chosen=4, inner=512*self.parts())
        plan = (1, 0, False), (1, 0, True), (0, 0, False), (2, 1, False), (0, 1, False), (1, 2, False), (0, 2, False), None, (0, 0, False), (1, 1, False)
        self.check_chunks(s, [[1, 2, 3], list(range(0, 32, 3)), []], 12, plan, rooms=[3, 5, 8])
        self.check_chunks(replace(s, width=1536, inner=896*self.parts()), [[1, 2, 3], []], 20, (*plan[:5], (1, 0, False)), room=700000, rooms=[5, 9, 14])

    def test_chunks_and_exchanges(self):
        """Chunks and steps in turns, at four layers, while experts go to the other card and come back. Then the same with layers whose experts are all on the
        other card at the beginning, or all in RAM. In the end there are so many experts and seats that the other card brings some, too."""
        if self.cards.n == 1:
            self.skipTest('two cards of a host exchange experts')
        s = replace(MISTRAL, experts=32, chosen=4, inner=128*self.cards.n)
        chunks = [(parts, layer, False) for parts in (1, 2) for layer in range(4)]
        for experts, stay, times in (32, [list(range(8))]*4, 12), (32, [list(range(32)), []]*2, 6), (64, [list(range(n)) for n in (5, 5, 45, 45)], 6):
            steps = [(0, layer, again > 0) for again in range(times) for layer in range(4)]
            ahead, beside, exchanged, _ = self.check_chunks(replace(s, experts=experts), stay, 12, [*steps, *chunks[:4], None, *steps, *chunks[4:]])
            print(f'{exchanged} exchanges, {ahead} came for the next layer, and {beside} to the slow card', flush=True)
            self.assertGreater(exchanged, times//4)
            self.assertEqual(beside > 0, experts > 32)

    def test_all_read(self):
        """Every card reads its own part of the experts, as where nearly all of them fit on the cards (homes()): steps, and chunks between them."""
        if self.cards.n == 1:
            self.skipTest('the only card always does')
        self.readers, s = tuple(range(self.cards.n)), replace(MISTRAL, experts=64)
        self.check(s, [[], []], places=100, steps=12)
        self.check(s, [list(range(0, 64, 4)), [1, 2, 3]], places=80, steps=8)       # with little RAM some stay for good
        self.check_chunks(s, [[], []], 28, ((1, 0, False), (0, 0, False), (1, 1, False), (3, 0, False), (0, 1, False), (3, 1, False), None, (0, 0, False)))

    def test_layers_in_one_place(self):
        """All experts of one layer stay, as those of the first layers do if nobody has counted who is used, and all of the other one live in RAM. So of
        several cards some have nothing of a layer."""
        plan = (1, 0, False), (0, 0, False), (1, 1, False), (0, 1, False), (3, 0, False), (3, 1, False)
        self.check_chunks(replace(MISTRAL, experts=64), [list(range(64)), []], 28, plan)

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'it takes the RAM of a host')
    def test_same_bits(self):
        """Experts of Nano at three layers, one chunk right behind the other, so that those of the next layer are still on their way when it wants them:
        what it gives is the same, bit by bit, as if all had been there."""
        s, weights, want = replace(BIASED, hidden=3072, width=768, inner=4096, experts=512), Random(self.rng), []
        for name, shape in ('experts.up', (512*768, 4096)), ('experts.down', (512*4096, 768)):
            weights.add(name, shape, 'mxfp4')
        z, made = self.put_all(self.numbers(s, [2048], 2048)), []
        for _ in range(3):
            ids, share = choice(self.rng, 2048, replace(s, experts=240))
            made.append((self.rng.permutation(512)[:240][ids], share))
        for places in 3*512+256, 3*110+256:
            homes = self.homes([[]]*3, places, 320, 256)
            experts = [Experts(self.cards, weights, 'experts', s, homes=homes) for _ in range(3)]
            homes.ready()
            rows = Rows(self.cards, 2048)
            rows.send([Run(0, 0, [0]*2048)])
            choices = [plain.choices_of(self.cards, 2048, ids, share) for ids, share in made]
            for again in range(4):
                before, given = (homes.copied(), homes.guessed()), []
                for e, c in zip(experts, choices):
                    table = e.pairs([c], [rows])
                    e.compute(z, table)
                    given.append(e.gather(table))
                given = [self.read(y) for y in given]
                want = want or given
                print(f'{places} places: {homes.copied()-before[0]} experts came for three layers, {homes.guessed()-before[1]} of them ahead', flush=True)
                for layer, (got, right) in enumerate(zip(given, want)):
                    for x, y in zip(got, right):
                        np.testing.assert_array_equal(x, y, f'layer {layer}, time {again}')
            homes.close()

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'a simulator tells no time')
    def test_image_time(self):
        """A single transfer of the image encoder of Nano, and the same bits from it. On the slow card of the host: how long others wait at a time."""
        from types import SimpleNamespace
        from rapidtt import vision
        from rapidtt.engine import complete
        from rapidtt.images import Grid
        from rapidtt.spec import MACHINE
        from tests.test_vision import described, picture
        cards = self.cards
        folder = MACHINE.weights/'mistral-5-nano'
        if not (folder/vision.Converted.name).exists():
            self.skipTest(f'no {folder}/{vision.Converted.name}')
        self.enterContext(described('mistral', cards.n, {2048: 20}, small=False, layers=None))
        encoder = vision.Converted(cards, SimpleNamespace(folder=folder/'standard'))
        self.addCleanup(encoder.close)
        pixels = picture(grid := Grid(18, 22))
        want = complete(encoder.rows(grid, pixels))
        s, weights = replace(MISTRAL, hidden=3072, width=768, inner=4096), Random(self.rng)
        for name, shape in ('experts.up', (32*768, 4096)), ('experts.down', (32*4096, 768)):
            weights.add(name, shape, 'mxfp4')
        homes = self.homes([[]], 64, 32)
        Experts(cards, weights, 'experts', s, homes=homes)
        homes.ready(start=False)
        encoder.lend(homes, 3 << 30)
        homes.start()
        work = homes.image(iter(()))
        times = []
        for _ in work:
            cards.tt.synchronize_device(cards.mesh)
            times.append(time.perf_counter())
        cards.tt.synchronize_device(cards.mesh)
        took = np.diff([*times, time.perf_counter()])*1e3
        size = homes.memory['images'].table[:, 3].astype(int).sum()
        print(f'{size/1e6:.0f} MB in {took.sum():.1f} ms ({size/1e6/took.sum():.1f} GB/s), {len(took)} pieces of at most {took.max():.1f} ms', flush=True)
        np.testing.assert_array_equal(complete(encoder.rows(grid, pixels)), want)

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'a simulator tells no time')
    def test_lend_time(self):
        """How long the programs behind it wait until the KV of Mistral 5 Flash, 66 pages of 41 MB on a card, has got some pages back in which there are experts of Nano."""
        s, tt, mesh, pages = replace(BIASED, hidden=3072, width=768, inner=4096, experts=512), self.cards.tt, self.cards.mesh, 66
        weights = Random(self.rng)
        for name, shape in ('experts.up', (512*768, 4096)), ('experts.down', (512*4096, 768)):
            weights.add(name, shape, 'mxfp4')
        homes = self.homes([[]]*3, 512+320+256, 320, 256)
        experts = [Experts(self.cards, weights, 'experts', s, homes=homes) for _ in range(3)]
        homes.ready(start=False)
        planes = [tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((pages*776, 1024)), tt.uint32, tt.ROW_MAJOR_LAYOUT, buffer_type=tt.BufferType.DRAM), mesh)
                  for _ in range(13)]
        homes.borrow(planes, pages)
        homes.start()
        rows, z = Rows(self.cards, 2048), self.put_all(self.numbers(s, [2048], 2048))
        rows.send([Run(0, 0, [0]*2048)])

        def lend(count):
            tt.synchronize_device(mesh)
            start = time.perf_counter()
            homes.lend(count)
            tt.synchronize_device(mesh)
            return 1e3*(time.perf_counter()-start)
        for steps in range(8, pages+1, 4), (pages,), range(8, pages+1, 4):
            first = lend(4)
            for e in experts:                           # they fill what is lent
                e.compute(z, e.pairs([plain.choices_of(self.cards, 2048, *choice(self.rng, 2048, s))], [rows]))
            homes.end_chunk()
            tt.synchronize_device(mesh)
            took = [lend(count) for count in steps]
            print(f'the KV has given its pages in {first:.2f} ms. Then it has got {steps[0]-4} pages at a time in {", ".join(f"{t:.2f}" for t in took)} ms', flush=True)

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'a simulator tells no time')
    def test_time(self):
        """Experts of Nano on one card, 3.54 MB, in a trace: a step whose experts are all there, and one that has to wait for each of them."""
        s, tt, mesh = replace(BIASED, hidden=3072, width=768, inner=4096, experts=512), self.cards.tt, self.cards.mesh
        weights = Random(self.rng)
        for name, shape in ('experts.up', (512*768, 4096)), ('experts.down', (512*4096, 768)):
            weights.add(f'layers.0.{name}', shape, 'mxfp4')
        weights.add('layers.0.moe.router', (3072, 512), 'bf16')
        weights.have['layers.0.moe.bias'] = pack(np.zeros((1, 512), 'f'), 'fp32')[None], 'fp32', (1, 512)
        homes = self.homes([[]], 400, 320)
        router, experts, rows = Router(self.cards, weights, 'layers.0.moe', s), Experts(self.cards, weights, 'layers.0.experts', s, homes=homes), Rows(self.cards, 1)
        homes.ready()
        rows.send(self.runs(1))
        x, z = (self.put(bf16(self.rng.standard_normal((8, n), 'f'))) for n in (3072, 768))
        for _ in range(2):
            y = experts.step(z, router.step(x, rows, experts), rows)
        trace = tt.begin_trace_capture(mesh, cq_id=0)
        experts.step(z, router.step(x, rows, experts), rows)
        tt.end_trace_capture(mesh, trace, cq_id=0)
        took = {}
        for name, times in ('there', 20), ('missing', 30):
            took[name] = []
            for _ in range(times):
                if name == 'missing':                   # another row, other experts
                    a = bf16(self.rng.standard_normal((8, 3072), 'f'))
                    tt.copy_host_to_device_tensor(tt.from_host_shards([self.line(a)]*self.cards.n, tt.MeshShape(*self.cards.shape)), x)
                tt.synchronize_device(mesh)
                start = time.perf_counter()
                tt.execute_trace(mesh, trace, cq_id=0, blocking=False)
                tt.synchronize_device(mesh)
                took[name].append(1e6*(time.perf_counter()-start))
            print(f'router and experts of one row, {name}: {np.median(took[name]):.0f} us, {min(took[name]):.0f} to {max(took[name]):.0f}', flush=True)
        tt.release_trace(mesh, trace)
        self.near(y, np.array(sum(self.read(y))[:1]), 'nothing')

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'a simulator has no DRISCs')
    def test_push_time(self):
        self.push_time((1, 8))

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'a simulator has no DRISCs')
    def test_push_long(self):
        self.push_time((16, 32))

    def push_time(self, sizes):
        """One card of Flash, the experts already there: five experts of 47 units for one row. Include the real state and projection reads, and the 17 us of
        sums and residuals on four cards as a delay. Compare the bits with the same card doing all its reads itself. The clock is read in the trace only."""
        from rapidtt.nn.ahead import Ahead
        from rapidtt.nn.cards import Recording
        from rapidtt.nn.delta import Delta, Shape
        from rapidtt.nn.engine import State
        from rapidtt.nn.launch import Launch, Marks
        cards, w = self.cards, Matrices(self.rng)
        if cards.n != 1:
            self.skipTest('the shape is for one card')
        s = replace(BIASED, hidden=5632, width=1536, inner=47*64, experts=64, chosen=5)
        d = Shape(5632, 10, value=64, updates=3, gate='silu', norm_first=False, floor=-20.)
        for m, n in zip('qkvzab', (d.q, d.k, d.v, d.out, d.values, d.values*d.updates)):
            w.add('layers.0.mixer.'+m, (d.hidden, n), 'bfp4')
        w.add('layers.0.mixer.out', (d.out, d.hidden), 'bfp8')
        constants = dict(taps=np.ones((4, d.channels), 'f'), decay=np.zeros((2, d.values), 'f'), norm=np.ones((1, d.out), 'f'))
        w.values = lambda name: constants[name.split('.')[-1]]
        m = Delta(cards, w, 'layers.0.mixer', d, State(cards, 8, 16, 4096), loose=True, last=True)
        w.add('up', (s.hidden, 1792), 'bfp8')
        w.add('experts.up', (s.experts*s.io, s.inner), 'mxfp4')
        w.add('experts.down', (s.experts*s.inner, s.io), 'mxfp4')
        w.add('moe.router', (s.hidden, s.experts), 'bfp8')
        w.have['moe.bias'] = pack(np.zeros((1, s.experts), 'f'), 'fp32')[None], 'fp32', (1, s.experts)
        homes = self.homes([[]], 96, s.experts)
        router, up = Router(cards, w, 'moe', s), Matrix(cards, w, 'up', loose=True)
        experts = Experts(cards, w, 'experts', s, homes=homes)
        ahead = Ahead(cards, [], experts=experts)
        self.assertTrue(ahead.mail)
        self.addCleanup(ahead.close)
        homes.ready()
        for most in sizes:
            rows, marks, result = Rows(cards, most), Marks(cards), []
            rows.send([Run(i, 0, [0]*max(most//8, 1)) for i in range(min(most, 8))])
            x, z = (self.put(bf16(self.rng.standard_normal((rows.tile, n), 'f'))) for n in (s.hidden, s.io))
            want = self.read(experts.step(z, router.step(x, rows, experts), rows))

            def run():
                chosen = router.step(x, rows, experts)
                p = m.mix.step(x)
                with together(cards):
                    y = m.recur(p, rows)
                    if most <= 8:
                        experts.post(chosen, rows)
                m.out.step(y)
                del p, y
                if most > 8:
                    experts.post(chosen, rows)
                delay = Launch(cards)
                delay.move('../../tests/nn_delay', [0], common=[cards.number.buffer_address()], late=0, clocks=17*1350)
                delay.run(x, x)
                up.step(x)
                with marks:
                    result[:] = [experts.step(z, chosen, rows), chosen]

            run()
            np.testing.assert_array_equal(self.read(result[0]), want)
            result.clear()                              # its output is below the 540 KiB of the weights: it must go before the recording
            recording = Recording(cards, run)
            with measure.programs.Listener(cards) as heard:
                recording.run(blocking=True)
            recording.close()
            np.testing.assert_array_equal(self.read(result[0]), want)
            mask = self.read(ahead.mail.flag)[0]
            self.assertFalse(mask[:, 0].any())
            n = int(np.unpackbits(mask[0, 4:8].view('u1')).sum())
            self.assertGreater(n, 0)
            (seen,), kernels = heard.rows()
            print(f'{most} rows, {n} of {experts.units*int(self.read(result[1])[0][0, 0])} units brought: identical bits. Times in us from router start:', flush=True)
            for number, begin, end in seen:
                print(f'  {(begin-seen[0, 1])/1350:7.2f} to {(end-seen[0, 1])/1350:7.2f} ({(end-begin)/1350:6.2f}) {kernels[number][0]}', flush=True)
            print(marks.table({(0, 3): 'first unit', (0, 4): 'all reads, NoC 0', (1, 4): 'all reads, NoC 1', (0, 5): 'all parts computed'}), flush=True)
            result.clear()

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'a simulator tells no time')
    def test_soon_time(self):
        """Six layers of what one of four cards has of Mistral 5 Flash, for eight people, by the clock of the card: the router, a product as long as the mixer, `up`, the
        experts, of which some come from the RAM, and `down`. One of the eight rows is another one in every step, and the others are all the same, for one card has to compute
        what two have in that model. The router of the next layer does not look ahead, or in a program of its own, or beside `up`. The input of the products comes in pieces
        of 8 tiles or in four, while the experts come on the same NoC."""
        s, tt, mesh, layers = replace(BIASED, hidden=5632, width=1536, inner=1792, experts=512, chosen=10), self.cards.tt, self.cards.mesh, 6
        weights = Matrices(self.rng)
        for name, shape, format in (('experts.up', (64*1536, 1792), 'mxfp4'), ('experts.down', (64*1792, 1536), 'mxfp4'), ('moe.router', (5632, 512), 'bfp8'),
                                    ('mix', (5632, 7712), 'bfp4'), ('up', (5632, 1792), 'bfp8'), ('down', (2176, 5632), 'bfp8')):
            weights.add(name, shape, format)
            if name.startswith('experts'):                          # 64 of them again and again, for there is not much time
                weights.have[name] = np.tile(weights.have[name][0], (8, 1, 1)), format, (8*shape[0], shape[1])
        weights.have['moe.bias'] = pack(np.zeros((1, 512), 'f'), 'fp32')[None], 'fp32', (1, 512)
        homes = self.homes([[]]*layers, 900, 320)
        router, (mix, up, down) = Router(self.cards, weights, 'moe', s), (Matrix(self.cards, weights, n, loose=True) for n in ('mix', 'up', 'down'))
        experts, rows = [Experts(self.cards, weights, 'experts', s, homes=homes) for _ in range(layers)], Rows(self.cards, 8)
        homes.ready()
        rows.send(self.runs(8))
        a = bf16(self.rng.standard_normal((8, 5632), 'f'))
        a[1:] = a[1]
        x, z, w = (self.put(bf16(self.rng.standard_normal((8, n), 'f'))) for n in (5632, 1536, 2176))
        apart = up.spare(router.cores(rows))

        def step(way):
            for e, after in zip(experts, [*experts[1:], None]):
                chosen = router.step(x, rows, e)
                mix.step(x), mix.step(x)
                if after and way == 'in a program of its own':
                    router.step(x, rows, after, soon=True)
                with together(self.cards):
                    up.step(x, narrow=way == 'beside up')
                    if after and way == 'beside up':
                        router.step(x, rows, after, apart, soon=True)
                e.step(z, chosen, rows)
                down.step(w)

        def new():
            a[0] = bf16(self.rng.standard_normal(5632, 'f'))
            tt.copy_host_to_device_tensor(tt.from_host_shards([self.line(a)]*self.cards.n, tt.MeshShape(*self.cards.shape)), x)
        for way, portion in ('not', 8), ('not', 44), ('in a program of its own', 8), ('beside up', 8), ('beside up', 44):
            self.enterContext(patch.object(dense, 'PORTION', portion))
            for _ in range(2):
                step(way)
            trace = tt.begin_trace_capture(mesh, cq_id=0)
            step(way)
            tt.end_trace_capture(mesh, trace, cq_id=0)
            for i in range(20):
                new()
                tt.execute_trace(mesh, trace, cq_id=0, blocking=True)
            came, steps = homes.copied(), 40
            with measure.programs.Listener(self.cards) as heard:
                for i in range(steps):
                    new()
                    tt.execute_trace(mesh, trace, cq_id=0, blocking=True)
            came = (homes.copied()-came)/steps/layers
            tt.release_trace(mesh, trace)
            (seen, *_), kernels = heard.rows()
            names, n = ['router', 'mix', 'mix', *(['ahead'] if way[:2] == 'in' else []), 'up', 'experts', 'down'], len(seen)//steps
            t = np.mean([programs[:, 1:]-programs[0, 1] for programs in seen[:n*steps].reshape(steps, n, 3)], 0)/1350
            each = [t[len(names)*l:][:len(names)]-t[len(names)*l, 0] for l in range(1, layers-1)]         # the last layer has nothing to look ahead for
            print(f'the router looks ahead {way}, pieces of {portion}: {np.diff(t[::len(names), 0])[1:].mean():.0f} us a layer, {came:.1f} experts came for it, {t[-1, 1]:.0f} us for '
                  f'all six. '+', '.join(f'{name} {begin:.0f} to {end:.0f} ({end-begin:.0f})' for name, (begin, end) in zip(names, np.mean(each, 0))), flush=True)

    @unittest.skipIf('RAPIDTT_SIMULATED' in os.environ, 'a simulator tells no time')
    def test_chunk_time(self):
        """2,048 and 8,192 rows at three layers of Nano on one card: with places for all experts, and for as many of them as in the whole model. By the
        clock of the host. And with fewer experts that are wanted, and time between the layers, in which those of the next one come."""
        s, tt, mesh = replace(BIASED, hidden=3072, width=768, inner=4096, experts=512), self.cards.tt, self.cards.mesh
        weights = Random(self.rng)
        for name, shape in ('experts.up', (512*768, 4096)), ('experts.down', (512*4096, 768)):
            weights.add(name, shape, 'mxfp4')
        z = self.put_all(self.numbers(s, [2048]*4, 2048))
        for places, wanted, plan, what in ((3*512+256, 512, ((1, 0), (4, 0)), 'all are there'), (3*237+256, 512, ((1, 0), (4, 0)), 'a ring for 46 %'),
                                           (3*110+256, 240, ((1, 0), (1, .004), (1, .008), (1, .016)), '240 are wanted, a ring for 110')):
            homes = self.homes([[]]*3, places, 320, 256)
            experts = [Experts(self.cards, weights, 'experts', s, homes=homes) for _ in range(3)]
            homes.ready()
            for parts, pause in plan:
                made = []
                for _ in range(3):
                    ids, share = choice(self.rng, 2048*parts, replace(s, experts=wanted))
                    made.append((self.rng.permutation(512)[:wanted][ids], share))
                for again in range(4):
                    took, before, guessed = [], homes.copied(), homes.guessed()
                    for e, (ids, share) in zip(experts, made):
                        rows = [Rows(self.cards, 2048) for _ in range(parts)]
                        for r in rows:
                            r.send([Run(0, 0, [0]*2048)])
                        choices = [plain.choices_of(self.cards, 2048, i, w) for i, w in zip(np.split(ids, parts), np.split(share, parts))]
                        tt.synchronize_device(mesh)
                        time.sleep(pause)
                        start = time.perf_counter()
                        e.compute(z[:parts], e.pairs(choices, rows))
                        tt.synchronize_device(mesh)
                        took.append(1e3*(time.perf_counter()-start))
                    print(f'{what}, {parts} x 2,048 rows, {1e3*pause:.0f} ms before each layer: {homes.copied()-before} experts came for three layers, '
                          f'{homes.guessed()-guessed} of them before the layer began, {", ".join(f"{t:.2f}" for t in took)} ms', flush=True)
            homes.close()


if __name__ == '__main__':
    unittest.main()
