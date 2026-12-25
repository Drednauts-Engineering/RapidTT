"""Attend.pick() past what the L1 holds of the scores: the positions in every list of 32 rows, against NumPy. Index only, one card.

    Near  up to the edge: all scores are in L1.
    Far   past the edge: those that have no room there wait in GDDR.
edge = room*cores*32*every positions. room: what Attend._teams() gives for all positions of the model. For the simulator: KVFAR_PICKED=48.

The keys are all zero but one value, the "level", in a dimension that does not turn. The queries are made positive there, so the score
of a row is c_r*level with c_r > 0: levels order the scores, far apart compared with rounding, and equal levels give equal scores.
"""
import os
import time

from tests.test_nn_lookup import FLASH, PAGE, QWEN4, Sparse, cards, lookup, mock, np, pack, reference, replace, unittest

MOST, ROWS = 64, 32
FULL = 1 << 20
PICKED = int(os.environ.get('KVFAR_PICKED', 216))           # Flash: 216 -> room 200 on a card
PICKED_Q = int(os.environ.get('KVFAR_PICKED_QWEN', 48))     # Qwen4: the edge comes before 262,144
FLASH1 = replace(FLASH, heads=4)
QWEN1 = replace(QWEN4, heads=4, kv=1)


class Base(unittest.TestCase):
    def setUp(self):
        self.cards = cards(trace_bytes=32 << 20)
        self.addCleanup(self.cards.close)
        picked = PICKED_Q if 'qwen' in self._testMethodName else PICKED
        patch = mock.patch.object(lookup, 'PICKED', picked)
        patch.start()
        self.addCleanup(patch.stop)

    def room(self, shape):
        """Tiles of scores on a core, and the edge in positions."""
        net = Sparse(self.cards, shape, [[0]*4])
        net.state.context = FULL
        cores = net.net.cores
        room = net.net._teams(net.of(MOST).rows)[0]
        edge = room*cores*32*shape.every
        print(f'every={shape.every}: room {room}, {cores} cores, edge {edge:,}', flush=True)
        return room, cores, edge

    def tail_of_cores(self, shape, end, room, cores):
        """For every group in front of the block: whether its score is behind the `room` first pages of its core (the shares of the cores are
        as in Pass::size, one block)."""
        groups = np.arange((end-ROWS)//shape.every)
        piece = max(1, -(-(((end-1)//shape.every)//32+1)//cores))
        return (groups//32) % piece >= room

    def pick(self, name, shape, end, edge, answers, context=None, block=2.0):
        """answers: [(groups, levels)]. All other groups have levels up to .25, the groups of the block itself `block` if it is not None."""
        t0, every, start = time.time(), shape.every, end-ROWS
        context = context or (end if end <= edge else max(FULL, end))
        npages = -(-context//PAGE)
        per = PAGE//every
        rng = np.random.default_rng(end)
        level = np.tile(rng.integers(1, 17, per)/64, npages).astype('f')
        for groups, values in answers:
            level[groups] = values
        if block is not None:
            level[start//every:end//every] = block
        pages, table = np.unique(level.reshape(npages, per), axis=0, return_inverse=True)
        net = Sparse(self.cards, shape, [table.ravel().tolist()])
        net.state.context = context
        dim = 0 if not shape.rope else shape.rope               # the first one that does not turn
        keys = np.zeros((pages.size, 128), 'f')
        keys[:, dim] = pages.ravel()
        net.write(net.net.index, [pack(keys, 'bfp8')]*self.cards.per_host)

        inputs = net.of(MOST)
        x = net.rng.standard_normal((ROWS, net.hidden), 'f')
        iq_at = net.w['iq'].columns.start
        x[:, iq_at+dim:iq_at+shape.index_heads*128:128] = 6
        if shape.share:
            at = net.w['share'].columns.start
            x[:, at:at+shape.index_heads] = 1
        # c_r of the reference
        if shape.index_norm == 'layer':
            iq = reference.layer_norm(x, *net.w['iq_norm'], shape.eps) @ net.w['iq']
            iq = iq.reshape(ROWS, shape.index_heads, 128)
        else:
            iq = reference.rms((x @ net.w['iq']).reshape(ROWS, shape.index_heads, 128), net.w['iq_norm'], shape.eps)
        share = x @ net.w['share'] if shape.share else np.ones((ROWS, shape.index_heads))
        c = (np.maximum(iq[:, :, dim], 0)*share).sum(1).astype('f')
        self.assertTrue((c > .1).all(), c)

        net.give(inputs, [(0, start, ROWS)], x)
        lists = net.net._lists(inputs.rows)
        print(f'{name}: end {end:,}, context {context:,}, {len(pages)} pages in GDDR, pick ...', flush=True)
        net.net.pick(inputs.p, inputs.rows, net.at, inputs.x, lists)
        self.cards.settle()
        got = net.chosen({'_lists': [lists]}, [[(r, 0, start+r) for r in range(ROWS)]]*self.cards.per_host)
        t1, best, bad = time.time(), shape.budget//every, []
        for r in range(ROWS):
            whole = (start+r+1)//every
            want = np.sort(np.argsort(-(c[r]*level[:whole]), kind='stable')[:best])
            have = got[r]
            if have is None or not np.array_equal(have, want):
                have = np.zeros(0, int) if have is None else have
                missing, extra = np.setdiff1d(want, have), np.setdiff1d(have, want)
                bad.append(f'row {r}: {len(have)} groups, want {len(want)}; {len(missing)} missing {missing[:10].tolist()}; '
                           f'{len(extra)} extra {extra[:10].tolist()}')
        first = f'{len(bad)}/{ROWS} rows differ; group*{every} = position, edge {edge:,}' if bad else f'{ROWS} rows the same'
        print(f'{name}: end {end:,}: {first} ({time.time()-t0:.1f} s, pick {t1-t0:.1f})', flush=True)
        if bad:
            print('\n'.join(bad[:4]), flush=True)
            self.fail(f'{name}, end {end:,}: {first}\n'+'\n'.join(bad[:4]))

    def spread(self, shape, end, edge, seed=1):
        """A budget of answers in front of the block, in windows at the head, the middle, both sides of the edge and the end. 32 levels."""
        every, last, best = shape.every, (end-ROWS)//shape.every, shape.budget//shape.every
        rng = np.random.default_rng(seed)
        wide = min(PAGE//every, last//4)
        windows = [(0, wide), (last//2, last//2+wide), (last-wide, last)]
        if last > edge//every:
            windows += [(edge//every-wide//2, min(last, edge//every+wide//2)), (edge//every, last)][:1]
        here = np.unique(np.concatenate([np.arange(max(a, 0), b) for a, b in windows]))
        groups = np.sort(rng.choice(here, best, replace=False))
        return [(groups, 1+rng.integers(0, 32, best)/32)]

    def split(self, shape, end, room, cores, edge, where):
        """A budget of answers that are only in the loaded part, only in the tail that is not, or half in each."""
        every, best = shape.every, shape.budget//shape.every
        tail = self.tail_of_cores(shape, end, room, cores)
        rng = np.random.default_rng(end+len(where))
        loaded = np.flatnonzero(~tail[:edge//every])
        rest = np.flatnonzero(tail)
        if (rest >= edge//every).sum() >= best:             # then it is also the tail of the whole sequence
            rest = rest[rest >= edge//every]
        self.assertGreaterEqual(len(rest), best, 'the tail is too short')
        some = {'loaded': (best, 0), 'tail': (0, best), 'half': (best//2, best//2)}[where]
        groups = np.concatenate([rng.choice(a, n, replace=False) for a, n in zip((loaded, rest), some)])
        print(f'{where}: answers {groups.min()*every:,}..{groups.max()*every:,}, {(groups >= edge//every).sum()} behind the edge, '
              f'{tail[groups].sum()} behind the room of their core', flush=True)
        return [(groups, 1+rng.integers(0, 32, best)/32)]

    def tie(self, shape, end, edge, boundary):
        """Half a budget of better ones, and equal ones on both sides of `boundary`: of those the smaller numbers are taken."""
        every, best = shape.every, shape.budget//shape.every
        b, last = boundary//every, (end-ROWS)//every
        rng = np.random.default_rng(end)
        high = rng.choice(b//2, best//2, replace=False)
        low = np.sort(rng.choice(np.arange(b//2, b), best//4, replace=False))
        above = np.arange(b, min(last, b+best*5//4))
        self.assertGreater(len(above), best//4)
        self.pick(f'tie across {boundary:,}', shape, end, edge, [(high, 1.5), (np.concatenate([low, above]), 1.0)], block=None)


class Near(Base):
    """Up to the edge"""
    def test_flash_lengths(self):
        room, cores, edge = self.room(FLASH1)
        for end in [n for n in (262144,) if n < edge-32]+[edge-32, edge]:
            self.pick('flash', FLASH1, end, edge, self.spread(FLASH1, end, edge))

    def test_flash_tie(self):
        room, cores, edge = self.room(FLASH1)
        self.tie(FLASH1, edge, edge, edge//2)

    def test_qwen4(self):
        room, cores, edge = self.room(QWEN1)
        for end in (edge-32, edge):
            self.pick('qwen4', QWEN1, end, edge, self.spread(QWEN1, end, edge))


class Far(Base):
    """Past the edge"""
    def test_flash_lengths(self):
        room, cores, edge = self.room(FLASH1)
        ends = [edge+32, edge+4096, max(FULL, edge+8192)]
        if 262144 >= edge-32:
            ends.append(262144)
        for end in ends:
            with self.subTest(end=end):
                self.pick('flash', FLASH1, end, edge, self.spread(FLASH1, end, edge))

    def split_at(self, end_of):
        room, cores, edge = self.room(FLASH1)
        for where in 'loaded', 'tail', 'half':
            with self.subTest(where=where):
                end = end_of(edge)
                self.pick(f'flash, {where}', FLASH1, end, edge, self.split(FLASH1, end, room, cores, edge, where), block=None)

    def test_flash_split_past(self):
        self.split_at(lambda edge: edge+4096)

    def test_flash_split_full(self):
        self.split_at(lambda edge: max(FULL, edge+8192))

    def test_flash_tie(self):
        room, cores, edge = self.room(FLASH1)
        self.tie(FLASH1, edge+4096, edge, edge)

    def test_qwen4(self):
        room, cores, edge = self.room(QWEN1)
        for end in (edge+32, edge+4096, max(262144, edge+8192)):
            with self.subTest(end=end):
                self.pick('qwen4', QWEN1, end, edge, self.spread(QWEN1, end, edge))


if __name__ == '__main__':
    unittest.main()
