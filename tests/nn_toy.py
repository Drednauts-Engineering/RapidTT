"""A Net without weights whose rows are hashes of everything that they read, so that one wrong position changes all later tokens.

A layer reads all positions of its sequence, in pages. A second one reads a window of the last ones, in a ring. toy.py is
the same for the engine of DeepSeek V4.1."""
import hashlib

import numpy as np

from rapidtt.nn.copies import Copies
from rapidtt.nn.engine import Net
from rapidtt.nn.rows import NONE, STEP
from rapidtt.spec.state import LATEST, PAGES, RING, Plane, State
from rapidtt.v41.toy_hash import GOLD, easy_next, fold, mix, u

PAGE, WINDOW, REWIND, EOS = 4096, 100, 32, 1


def keys(token, position):
    return mix(np.asarray(token, np.uint64)*np.uint64(1 << 20)+np.asarray(position, np.uint64))


class Poor(Copies):
    """What the copy for a position does not need to have (Copies._rows) is junk in the slot that gets it."""
    junk = 0

    def restore(self, saved, slot, pages=(), n=None, back=0):
        super().restore(saved, slot, pages, n, back)
        if n is None:
            return
        for name, x in self.state.planes.items():
            plane, rows = self.kinds[name], x.shape[1]
            keep = np.zeros(rows, bool)
            if plane.kind == PAGES and pages and n % rows:
                unit, keep[:n % rows] = pages[-1], True
            elif plane.kind == RING:
                unit, keep[np.arange(max(0, n-back-plane.reads, n-rows), n) % rows] = slot, True
            else:
                continue
            Poor.junk += 1
            for part in x.parts:
                part[unit, ~keep] = mix(np.arange((~keep).sum(), dtype=np.uint64)+np.uint64(Poor.junk << 20))


class Encoder:
    """A row of an image is two numbers. A layer takes them for a token behind the vocabulary."""
    hidden, tokens, beside = 2, 1024, 0

    def __init__(self, cards, weights):
        pass

    @staticmethod
    def bytes(cards, weights):
        return 0

    def rows(self, grid, pixels):
        for _ in range(2):
            yield 40
        seed = np.frombuffer(hashlib.sha256(repr(grid).encode()+pixels.tobytes()).digest(), np.uint64, 1)
        return mix(seed+np.arange(grid.tokens, dtype=np.uint64)).view('<u2').reshape(-1, 4)[:, :2]

    @staticmethod
    def token(row):
        return (1 << 40)+int(row[0])+(int(row[1]) << 16)

    def close(self):
        pass


def seen(token, rows):
    """The tokens of a chunk, and for its images what their rows are. rows: as rows.Rows.given has them."""
    token = token.astype(np.uint64)
    where = np.flatnonzero(token >= Toy.vocab)
    if len(where):
        bits = rows[0].view('<u4') >> 16
        token[where] = [Encoder.token(bits[t-Toy.vocab]) for t in token[where].astype(int)]
    return token


def after(all_keys, position):
    """What the head gets for a position. all_keys: of the positions 0..position at least."""
    whole = fold(all_keys[:position+1])
    near = fold(mix(all_keys[max(0, position-WINDOW+1):position+1]), 5)
    return fold([whole, near, position], 11)


def following(h, token, vocab):
    """The most likely token, and the scores that the logits of a row have besides."""
    r = int(mix(u(h)))
    return EOS if r % 97 == 0 else easy_next(token) % vocab if r % 4 else 100+r % (vocab-100), r


def place(table, slot, positions):
    """Of these positions of a slot in all pages behind each other."""
    return table[0].reshape(-1, 256)[slot, positions//PAGE]*np.int64(PAGE)+positions % PAGE


def as_line(tt, logits):
    """Its tiles have 8 rows or 32."""
    return tt.op(lambda z: np.pad(z, ((0, 0), (0, 0), (0, (8 if z.shape[2] <= 8 else 32)-z.shape[2]), (0, 0))), 'bfloat16', logits)


class Toy(Net):
    widths, chunks, block = (1, 4, 16), (64, 1024), 7       # DeepSeek V4.1 drafts 5
    vocab, context = 129280, 1 << 20
    ring = WINDOW+REWIND+max(chunks)
    tails = True

    @classmethod
    def planes(cls):
        return State({'toy.global': Plane('toy.global', PAGES), 'toy.window': Plane('toy.window', RING, rows=cls.ring, reads=WINDOW)})

    def __init__(self, cards, weights, state):
        self.cards, self.tt, self.table = cards, cards.tt, state.table
        self.pages = state.keep('toy.global', self._empty(state.pages, PAGE))
        self.rings = state.keep('toy.window', self._empty(state.slots, self.ring))
        self.carry = {n: self._empty(n) for n in self.chunks}

    def _empty(self, *shape):
        return self.cards.put(np.zeros(shape, np.uint64), 'uint64')

    @staticmethod
    def first(table, token, *given_and_carry):
        """The keys of a chunk. They are written when its second part runs."""
        *given, carry = given_and_carry
        n = table[0, 0]
        carry[:] = 0
        carry[:n] = keys(seen(token[0, :n], *given) if given else token[0, :n], table[0, 3]+np.arange(n, dtype=np.uint64))

    def step(self, rows):
        x = self.tt.op(lambda table: np.zeros(rows.most, np.uint64), 'uint32', rows.table)

        def run(table, where, pages, rings, out):
            """Write the KV of every row and leave what the head gets."""
            token, position, slot = (table[0, rows.at[f]:][:rows.most] for f in ('token', 'position', 'slot'))
            for i, (p, s) in enumerate(zip(position.tolist(), slot)):
                if p == NONE:
                    continue
                at, key = place(where, s, np.arange(p+1)), keys(token[i], p)
                pages.ravel()[at[p]] = key
                rings[s, p % self.ring] = mix(key)
                near = rings[s, np.arange(max(0, p-WINDOW+1), p+1) % self.ring]
                out[i] = fold([fold(pages.ravel()[at]), fold(near, 5), p], 11)
        self.tt.write(run, rows.table, self.table, self.pages, self.rings, x)
        return x, rows.tensor('token')

    def logits(self, x):
        def run(h, token):
            z = np.zeros((1, 1, len(h[0]), self.vocab), 'f')
            for row, h, t in zip(z[0, 0], h[0], token[0][0]):
                best, r = following(h, t, self.vocab)
                row[[100+int(mix(u(r+i))) % 120000 for i in range(3)]] = 9, 8, 7
                row[best] = 12
            return np.split(z, self.cards.n, -1)
        return self.tt.op(run, 'bfloat16', *x, together=True)

    def scores(self, x):
        return as_line(self.tt, self.logits(x))

    def prefill(self, rows):
        """Two parts. The first one leaves the keys, the second one writes them."""
        carry = self.carry[rows.most]

        self.tt.write(self.first, rows.table, rows.token, *([rows.given] if rows.given else []), carry)
        yield

        def second(table, where, carry, pages, rings):
            n, _, slot, start = table[0, :4]
            p = np.arange(start, start+n)
            pages.ravel()[place(where, slot, p)] = carry[:n]
            rings[slot, p % self.ring] = mix(carry[:n])
        self.tt.write(second, rows.table, self.table, carry, self.pages, self.rings)

    def tail(self, rows, chunk):
        """Of the last row that prefill() has written, where the table of the chunk says."""
        x = self.tt.op(lambda table: np.zeros(rows.most, np.uint64), 'uint32', rows.table)

        def run(table, where, pages, rings, out):
            n, _, slot, start = table[0, :4].astype(int)
            p = start+n-1
            near = rings[slot, np.arange(max(0, p-WINDOW+1), p+1) % self.ring]
            out[0] = fold([fold(pages.ravel()[place(where, slot, np.arange(p+1))]), fold(near, 5), p], 11)
        self.tt.write(run, chunk.table, self.table, self.pages, self.rings, x)
        return x, rows.tensor('token')

    def draft(self, rows, depth):
        def run(token):
            out = np.zeros((1, 1, token.shape[1], depth), 'u4')
            for row, t in zip(out[0, 0], token[0]):
                for i in range(depth):
                    row[i] = t = easy_next(t) % self.vocab
            return out
        return self.tt.op(run, 'uint32', rows.tensor('token'))


class Lender(Toy):
    """Something else lives in the pages of the KV that nobody uses, and it leaves them when the engine says so."""
    given = 0                                               # how often pages have come back

    def settle(self, state):
        self.lends, self.state, self.has = True, state, state.pages

    def lend(self, count):
        def run(*planes):
            for x in planes:
                x[count:] = mix(np.arange(x[count:].size, dtype=np.uint64)+np.uint64(count << 20)).reshape(x[count:].shape)
                x[self.has:count] = 0
        self.tt.write(run, *(plane.tensor for plane in self.state.paged()))
        Lender.given += count > self.has
        self.has = count


class Linear(Toy):
    """Gives the same tokens, but its first layer has a state instead of rows: what its last step left behind each of its rows, or a chunk before its last
    tile and behind each row of that. The second one finds the window in the pages."""
    back = True

    @classmethod
    def planes(cls):
        return State({'toy.near': Plane('toy.near', PAGES), 'toy.state': Plane('toy.state', LATEST)})

    def __init__(self, cards, weights, state):
        self.cards, self.tt, self.table = cards, cards.tt, state.table
        self.pages = state.keep('toy.near', self._empty(state.pages, PAGE))
        self.states = state.keep('toy.state', self._empty(state.slots, 2*STEP+2))       # (positions so far, their sum)
        self.carry = {n: self._empty(n) for n in self.chunks}

    @staticmethod
    def add(left, slot, start, new):
        """The sums of toy_hash.fold() before these keys, which stand behind `start` others, and after each of them."""
        before = 0
        if start:
            before, = [s for n, s in left.reshape(-1, 2) if n == start] or [None]
            assert before is not None, f'slot {slot} has no state after {start} positions, but {left[::2]}'
        with np.errstate(over='ignore'):
            factors = np.arange(start+1, start+1+len(new), dtype=np.uint64)*GOLD | np.uint64(1)
            return np.uint64(before)+np.cumsum(np.concatenate([np.zeros(1, np.uint64), mix(new)*factors]), dtype=np.uint64)

    def step(self, rows):
        x = self.tt.op(lambda table: np.zeros(rows.most, np.uint64), 'uint32', rows.table)

        def run(table, where, pages, states, out):
            token, position, slot, first = (table[0, rows.at[f]:][:rows.most].astype(int) for f in ('token', 'position', 'slot', 'first'))
            there = position != NONE
            for i in np.unique(first[there]):
                run = np.flatnonzero(there & (first == i))
                s, p = slot[i], position[run]
                new = keys(token[run], p)
                sums = self.add(states[s].copy(), s, p[0], new)[1:]
                states[s] = 0
                states[s, :2*len(run)] = np.stack([p.astype(np.uint64)+np.uint64(1), sums], 1).ravel()
                pages.ravel()[place(where, s, p)] = new
                for j, p, total in zip(run, p, sums):
                    near = pages.ravel()[place(where, s, np.arange(max(0, p-WINDOW+1), p+1))]
                    with np.errstate(over='ignore'):
                        whole = int(mix(np.asarray([total], np.uint64)+np.uint64(p+1))[0])
                    out[j] = fold([whole, fold(mix(near), 5), p], 11)
        self.tt.write(run, rows.table, self.table, self.pages, self.states, x)
        return x, rows.tensor('token')

    def prefill(self, rows):
        carry = self.carry[rows.most]

        self.tt.write(self.first, rows.table, rows.token, *([rows.given] if rows.given else []), carry)
        yield

        def second(table, where, carry, pages, states):
            n, _, slot, start = table[0, :4].astype(int)
            sums, kept = self.add(states[slot].copy(), slot, start, carry[:n]), np.arange((n-1)//STEP*STEP if self.back else n, n+1)
            states[slot] = 0
            states[slot, :2*len(kept)] = np.stack([(start+kept).astype(np.uint64), sums[kept]], 1).ravel()
            pages.ravel()[place(where, slot, np.arange(start, start+n))] = carry[:n]
        self.tt.write(second, rows.table, self.table, carry, self.pages, self.states)

    def tail(self, rows, chunk):
        x = self.tt.op(lambda table: np.zeros(rows.most, np.uint64), 'uint32', rows.table)

        def run(table, where, pages, states, out):
            n, _, slot, start = table[0, :4].astype(int)
            end = np.uint64(start+n)
            total, = [s for p, s in states[slot].reshape(-1, 2) if p == end]            # or it is not that of the end of the chunk
            near = pages.ravel()[place(where, slot, np.arange(max(0, start+n-WINDOW), start+n))]
            with np.errstate(over='ignore'):
                whole = int(mix(np.asarray([total+end], np.uint64))[0])
            out[0] = fold([whole, fold(mix(near), 5), start+n-1], 11)
        self.tt.write(run, chunk.table, self.table, self.pages, self.states, x)
        return x, rows.tensor('token')


class Stiff(Linear):
    """A chunk leaves only the state at its end."""
    back = False


class Spoilt(Linear):
    """As long as the cards are `sick` the state behind the token BAD is no number. From then on it stays so, and so are the logits that come of it."""
    BAD, NAN, sick = 4321, np.uint64(2**64-1), True

    @staticmethod
    def add(left, slot, start, new):
        sums, bad = Linear.add(left, slot, start, new), np.flatnonzero(new == keys(Spoilt.BAD, start+np.arange(len(new))))
        before = [s for n, s in left.reshape(-1, 2) if n == start] if start else []
        sums[0 if Spoilt.NAN in before else bad[0]+1 if Spoilt.sick and len(bad) else len(sums):] = Spoilt.NAN
        return sums

    @staticmethod
    def lost(states, slot, end):
        """Whether that is the state behind `end` positions"""
        return any(n == end and total == Spoilt.NAN for n, total in states[slot].reshape(-1, 2))

    def step(self, rows):
        x, token = super().step(rows)

        def run(table, states, out):
            for i, (p, s) in enumerate(zip(*(table[0, rows.at[f]:][:rows.most].astype(int) for f in ('position', 'slot')))):
                if p != NONE and self.lost(states, s, p+1):
                    out[i] = self.NAN
        self.tt.write(run, rows.table, self.states, x)
        return x, token

    def tail(self, rows, chunk):
        x, token = super().tail(rows, chunk)

        def run(table, states, out):
            n, _, slot, start = table[0, :4].astype(int)
            if self.lost(states, slot, start+n):
                out[0] = self.NAN
        self.tt.write(run, chunk.table, self.states, x)
        return x, token

    def logits(self, x):
        return self.tt.op(lambda z, h: np.where((h == self.NAN)[:, None], np.float32(np.nan), z), 'bfloat16', super().logits(x), x[0])
