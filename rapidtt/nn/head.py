"""From the activations of the last layer to a token.

    head = Head(cards, weights, 'head')
    token = head.pick(x)                # x: a line (rows.py)
    tokens, logits = head.top(x, 16)

The memory needs a long time for this matrix. With a copy of it in BFP4 pick() reads half as much, and gives the same words (again.py):

    head.copy = Head(cards, weights, 'draft.head')
"""
from contextlib import ExitStack, contextmanager

import numpy as np

from .again import again
from .best import Best
from .dense import product
from .launch import Launch
from .matrix import Block, Matrix
from .moe import empty_table
from .near import Near
from .weights import TILE_BYTES, Weights


class Words(Weights):
    """Of matrices [inputs, words] just these columns, before they are divided among the cards. Do not unpack and round them again."""
    def __init__(self, weights, first=0, more=None, rows=None, words=None):
        """first: only the first so many words, more: and those in [start, end). rows: {name: tiles of inputs}, only the first ones. words: how many the matrix seems to have: an Order takes some twice."""
        self.whole, self.format, self.first, self.more, self.rows, self.words, self.made = weights, weights.format, first, more, rows or {}, words, {}

    def shape(self, name):
        inputs, total = self.whole.shape(name)
        if self.more:
            start, end = self.more
            if not (0 < self.first <= start < end <= total and self.first % 32 == start % 32 == 0):
                raise ValueError(f'cannot take the first {self.first} words and {self.more} of {total} in whole tiles')
        words = min(total, self.first+(self.more[1]-self.more[0] if self.more else 0)) if self.first else total
        return min(inputs, 32*self.rows.get(name, inputs)), self.words or words

    def tiles(self, name):
        if name not in self.made:
            tiles = self.whole.tiles(name)[:self.rows.get(name)]
            if self.first:
                parts = [tiles[:, :-(-self.first//32)], *([tiles[:, self.more[0]//32:-(-self.more[1]//32)]] if self.more else [])]
                tiles = np.concatenate(parts, 1) if self.more else parts[0]
            self.made[name] = tiles
        return self.made[name]


class Head(Matrix):
    """The matrix whose outputs are the words. Card i has those from i*self.words on, and step() gives their logits as a line.
    copy: the same Head in fewer bits. Of the `many` words of a card that it likes best pick() looks again at those whose logits are not more than
    `reach` behind that of the first one."""
    copy, many, reach = None, 16, 4.
    asks = 16, 4.                   # what these two are for a copy like this one
    shared = False                  # a step can read from the table, too
    near = None                     # while the engine records the drafts and the steps that leave their weights alone
    theirs = None                   # for dense.product(): what a copy finds in the table of a draft (Turned)
    order = None                    # an Order, if the words do not stand in theirs. So the logits of scores() do not, either

    def __init__(self, cards, weights, name, first=0, more=None, order=None):
        """For a draft: keep only the first `first` words and, optionally, those in [start, end) = more. pick() and top() return the original ids. order: where they stand, for a draft Order.draft."""
        if first or more or order:
            weights = Words(weights, first, more, words=order.tiles*32 if order else None)
        self.first, self.gap, self.order = 0 if order else first, more[0]-first if more and not order else 0, order
        block = Block(name)
        super().__init__(cards, weights, block)
        self.words, self.vocabulary = 32*self._tiles_of(weights, block), weights.shape(name)[1]

    def use(self, copy):
        """From now on pick() finds the words that can be the best ones with this copy."""
        self.copy, (self.many, self.reach) = copy, copy.asks

    @classmethod
    def for_steps(cls, cards, weights, name, draft):
        """The copy in fewer bits. On four cards a whole quarter of it can be outside the ranges of the draft."""
        if (cards.n == 4 and draft and draft.each == 9 and -(-1940//(cards.grid.x*cards.grid.y)) == 18 and
                weights.shape(name)[1] == 248320 and weights.format(name) == 'bfp4' and
                (draft.first, draft.gap, draft.vocabulary) == (104 << 10, 40 << 10, 120 << 10)):
            return Divided(cards, weights, name, draft)
        return cls(cards, weights, name)

    def fitting(self, beside):
        """Rows of tiles of the draft head to keep in L1. With four cards all fit, with fewer the same amount per card. Each page of
        the matrix has one row of the columns of a core, and the two movers take alternate pages of their core."""
        tt = self.cards.tt
        return self.fits(tt.get_memory_view(self.cards.mesh, tt.BufferType.L1).largest_contiguous_bytes_free_per_bank-beside)

    def fits(self, room):
        """So many rows go into so many bytes on every core."""
        if self.piece[0] != 1:
            return 0
        return next((n for n in range(self.most(sum(self.runs[0].rows))//2*2, 0, -2) if self._bytes(n) <= room), 0)

    def most(self, rows):
        """Of so many rows of tiles how many can be in L1"""
        return rows*self.cards.n//4

    @property
    def own(self):
        """Columns of a core that its table has"""
        return self.each

    def _bytes(self, rows):
        """Of the first rows of tiles on a core"""
        (run,), sizes = self.runs, [self.own*TILE_BYTES[f] for f in self.runs[0].formats]
        upper = min(rows, run.rows[0])
        return upper*sizes[0]+(rows-upper)*sizes[-1]

    @contextmanager
    def keep(self, rows):
        """Only while the engine makes these programs. A chunk needs all the room back."""
        table = empty_table(self.cards, self._bytes(rows)//4)
        self.near = rows, table
        try:
            yield self.where()
        finally:
            self.near = None
            table.deallocate(True)

    def where(self):
        """The address that the programs of keep() know"""
        return self.near[1].buffer_address()

    def refill(self):
        """After a chunk or a wide step has taken their place: bring the weights for the drafts to come."""
        (rows, table), (run,), p = self.near, self.runs, Launch(self.cards)
        upper, sizes, skips = min(rows, run.rows[0]), *([n*TILE_BYTES[f] for f in run.formats] for n in (self.own, self.each-self.own))
        for noc in 0, 1:
            p.move('nn_dense_io', range(run.cores), noc, common=[table.buffer_address(), *(m.buffer_address() for m in run.matrices)],
                   refill=upper, refill1=rows-upper, span=run.cores, bytes=sizes[0], bytes1=sizes[-1], skip=skips[0], skip1=skips[-1])
        p.run(*run.matrices, table)
        return ()

    def scores(self, x):
        """The logits with all their digits, for draw.py: a line in FP32. What pick() chooses is the largest."""
        return product(self.cards, [x], self.parts, self.runs, self.each, self.width//32, out='fp32')

    def _tiles(self, weights, row, format, cores):
        if not self.order:
            return super()._tiles(weights, row, format, cores)
        (block, _), = row
        tiles, mine = weights.tiles(block.name), []
        for places in self.order.places[self.cards.first:self.cards.first+self.cards.per_host]:
            if len(places) != cores*self.columns:
                raise ValueError(f'{block.name}: {cores} cores have {self.columns} columns each, not as in {self.order.constants}')
            part = np.zeros((len(tiles), len(places), tiles.shape[-1]), np.uint8)
            part[:, places >= 0] = tiles[:, places[places >= 0]]
            mine.append(part)
        return mine, weights.shape(block.name)[0]

    def pick(self, x, rows=None):
        """The most likely word of every row, the first of equal ones: uint32 [1, 1, rows, 1] in rows, the same on all cards."""
        if self.order or self.copy and not self.many:       # all words that can be the best ones. Without a copy those are nearly only the best ones themselves
            copy, best = self.copy or self, Best(self.cards, 1, self.words, self.vocabulary)
            near = Near(self.cards, copy.words, copy.vocabulary, self.reach if self.copy else 2**-10, rows)
            lists = near.again(x, copy._run(x, near), self)
        elif self.copy and (x.shape[-2] == 8 or not isinstance(self.copy, Divided)):
            best, lists = Best(self.cards, 1, self.words, self.vocabulary), self.copy._best(x, self.many, self.reach, rows)[1]
            lists = again(self.cards, x, lists, self.many, self, self.reach, rows)
        else:
            best, lists = self._best(x, 1)
        return lists if self.cards.n == 1 else best.of_all(lists)[0]

    def top(self, x, k):
        """The k most likely words of every row, k > 1, the best one first, and of equal ones the first: uint32 [1, 1, rows, k] in rows. And
        their logits, in FP32."""
        if k < 2:
            raise ValueError('for one word there is pick()')
        best, lists = self._best(x, k)
        return best.of_all(lists)

    def _best(self, x, k, reach=0., rows=None):
        best = Best(self.cards, k, self.words, self.vocabulary, self.first, self.gap, reach, rows)
        return best, self._run(x, best)

    def _run(self, x, best):
        return product(self.cards, [x], self.parts, self.runs, self.each, self.width//32, best=best, near=self.near, theirs=self.theirs)


class Turned(Head):
    """A copy of the head for inputs that are turned first, so that the few directions of which the logits depend most come first. The rows of the matrix for these have four bits (`head.first`), all
    others two (`head.rest`), and the words that count are as near the first one as they were (tools/convert/turned.py says how it was made and what it finds). `head.turn` [inputs, inputs] turns them."""
    draft = None

    def __init__(self, cards, weights, first=0, more=None, rows=0, order=None, draft=None):
        """first, more: the words of a draft, as Head has them, but the lists that _best() gives number these from 0 on. rows: tiles of the turned inputs, only the first ones. With half of them a
        draft still finds the words that it would. order: an Order, that of the head, for one of all words. draft: the Turned of the draft with that Order: steps read its words from its table in L1."""
        # Of 25,392 rows of texts for which it was not made (Mistral 5 Nano), and of 83,853 (Qwen4), the word that the head likes best was 4.8 behind the first one at most. How many others are before it
        # says nothing: where the model has no idea there were 138, all within .8 (measured). So nobody counts them (0). A draft that uses half of the directions loses .1 % of the tokens of a step within
        # that, and .2 % within 4 (Nano, computed). A core has two columns to look at again then, and not one and a half.
        self.asks = 0, 5.5
        upper, names = -(-weights.shape('head.first')[0]//32), ('head.first', 'head.rest')
        some = Words(weights, first, more, {names[1]: rows-upper} if rows else None, order.tiles*32 if order else None)
        self.turn, self.taken = Matrix(cards, Words(weights, 32*rows) if rows else weights, Block('head.turn', None), deep=not rows and cards.n > 1), None
        self.order, self.draft = order, draft if order else None
        Matrix.__init__(self, cards, some, [[Block(name)] for name in names])
        self.first = self.gap = 0
        self.words, self.vocabulary = 32*self._tiles_of(some, Block(names[0])), some.shape(names[0])[1]

    @staticmethod
    def of(weights):
        """Whether the set has what it takes. Those that were made before 12/25 do not."""
        return 'head.turn' in weights.tensors

    @staticmethod
    def bytes(weights, n):
        """What a copy of all words takes on each of n cards, with the holes before the first two: there the words of each have waited for their place (cards.tiles())"""
        return 2*weights.size('head.turn')+(2*weights.size('head.first')+weights.size('head.rest'))//n

    @property
    def own(self):
        return self.each-self.draft.each if self.draft else self.each

    @property
    def theirs(self):
        return (self.draft.each, self.order.constants['their_tiles'], *(self.draft.near or (0, None))) if self.draft and (self.near or self.draft.near) else None

    def most(self, rows):
        return rows

    def take(self, x):
        """Turn what the head reads. For a step, right behind its last block, whether somebody wants to know its words or not: the memory brings the weights for it in every step (ahead.py). None: forget it"""
        self.taken = None if x is None else (x, self.turn.step(x))

    def _run(self, x, best):
        taken, self.taken = self.taken, None
        return super()._run(taken[1] if taken and taken[0] is x else self.turn.step(x, ahead=False), best)


class Order:
    """Which column of tiles of a head stands where, if the words of a draft come first on the cores that have them in the head of the draft: then steps can read these from the table of the draft in L1. They go
    round the cards and the cores: of the words that are near the best one, which are looked at again, most are among the first ones of the vocabulary (kernels/nn_order.hpp)."""
    def __init__(self, n, **constants):
        """constants: what nn_order.hpp has to know. places: for every column of every core of a card the column of the matrix, as order::tile() says it, or -1. For a draft, of its matrix with its words."""
        self.constants = constants
        columns, cores, theirs, tiles, first, gap, every, words, doubles = (
            constants[k] for k in ('columns', 'holders', 'theirs', 'their_tiles', 'their_first', 'their_gap', 'their_all', 'words', 'doubles'))
        core, there = np.divmod(np.arange(cores*columns), columns)
        draft, others, card = there*cores+core, words//32-tiles, np.arange(n)[:, None]
        if doubles:
            self.places = np.where(draft < tiles, draft, draft-tiles)*n+card
            return
        a = draft*n+card
        b = np.where(there < theirs, draft-tiles, cores*theirs-tiles+core*(columns-theirs)+there-theirs)
        self.places = np.where((there < theirs) & (draft < tiles), a+gap*(a >= first), np.where(b < others, card*others+b+np.where(card*others+b < gap, first, every), -1))
        self.words = 32*self.places[:, :words//32]      # the first word of every column with words, by card
        self.draft = Order(n, **dict(constants, columns=theirs, words=32*cores*theirs, doubles=1))

    @classmethod
    def of(cls, cards, vocabulary, first, more=None):
        """first, more: the words of the draft, as Head has them. None, if they do not fit so."""
        n, grid, start, end = cards.n, cards.grid.x*cards.grid.y, *(more or (first, first))
        every, tiles = (first+end-start)//32, -(-vocabulary//(32*n))
        theirs, columns = -(-every//n), -(-tiles//grid)
        each, cores = -(-theirs//grid), -(-tiles//columns)
        whole = vocabulary == 32*n*tiles and every == n*theirs and not first % 32 and not start % 32 and not end % 32
        # With fewer than eight columns a draft has no table. And its matrices have to come out with as many columns on as many cores
        if not whole or each < 8 or each >= columns or not cores*(each-1) < theirs <= cores*each or -(-cores*each//grid) != each or cores*columns-tiles >= columns-each:
            return None
        return cls(n, columns=columns, holders=cores, theirs=each, their_tiles=theirs, their_first=first//32, their_gap=(start-first)//32, their_all=every, words=32*tiles, vocabulary=vocabulary, doubles=0)

    @property
    def tiles(self):
        """Columns of all cards together that a matrix seems to have, for its division among them: without what stands behind the last one"""
        n, c = len(self.places), self.constants
        return n*(c['holders']*c['theirs'] if c['doubles'] else c['words']//32)

    def arrange(self, line, card, out):
        """Puts the logits of the words of a card, as scores() has them, into their places in those of a row."""
        out[(self.words[card][:, None]+np.arange(32)).reshape(-1)] = line[:32*self.words.shape[1]]


class Tables:
    """The rows of several heads that stay in L1 at the same time, for the engine as those of one: first as many as there is room for of the first one, then of the next."""
    shared = True                   # steps read from them, too

    def __init__(self, *heads):
        self.heads, self.here = heads, ()

    def fitting(self, beside):
        """The rows of each. Nothing, if there is no room for any"""
        tt, found = self.heads[0].cards.tt, []
        room = tt.get_memory_view(self.heads[0].cards.mesh, tt.BufferType.L1).largest_contiguous_bytes_free_per_bank-beside
        for head in self.heads:
            found.append(head.fits(room))
            room -= head._bytes(found[-1])
        return found if any(found) else 0

    @contextmanager
    def keep(self, rows):
        with ExitStack() as stack:
            self.here = [head for head, n in zip(self.heads, rows) if n]
            for head, n in zip(self.heads, rows):
                if n:
                    stack.enter_context(head.keep(n))
            yield self.where()

    def where(self):
        return [head.where() for head in self.here]

    def refill(self):
        for head in self.here:
            head.refill()
        return ()


class Pairs(Best):
    """Two lists of every row: one for each of two quarters of the vocabulary."""
    def _tensor(self, rows, columns):
        return super()._tensor(2*rows, columns)


class Divided(Head):
    """The copy of Qwen4 for the first choice of 16 words. Give every card half a quarter that it has in L1 for the drafts,
    and half that it has not. So each reads about as much from GDDR. Then put the candidates back on the cards that have
    these words in more bits, for again(). The part in L1 of card 3 includes the middle of quarter 2: split around it."""
    # Of each quarter, card c has 54 whole cores (972 columns) from `start` on. Its neighbour has the rest, in order.
    cuts = ((0, 0), (2, 0), (3, (144 << 10)//32-2*1940), (1, 0))
    front = 54*18

    def __init__(self, cards, weights, name, draft):
        self.draft, draft.shared = draft, True
        n = weights.shape(name)[1]//(32*cards.n)
        self.parted = np.empty((cards.n, n), int)
        for i, (c, start) in enumerate(self.cuts):
            cols = i*n+np.arange(n)
            self.parted[c, :self.front] = cols[start:start+self.front]
            self.parted[c^1, self.front:] = np.concatenate([cols[:start], cols[start+self.front:]])
        super().__init__(cards, weights, name)
        # Of every core the first column in the L1 of this card, or -1 unless all are there.
        columns = np.arange(draft.vocabulary//32)
        columns[columns >= draft.first//32] += draft.gap//32
        self.sources = []
        for order, have in zip(self.parted, np.split(columns, cards.n)):
            where = np.full(cards.n*n, -1)
            where[have] = np.arange(len(have))
            cores = np.pad(where[order], (0, self.width//32-n), constant_values=-1).reshape(-1, self.each)
            self.sources.append(np.where((cores[:, 0] >= 0) & (np.diff(cores) == 1).all(1), cores[:, 0], -1))
        self.sources = np.stack(self.sources, 1)

    def _tiles(self, weights, row, format, cores):
        (block, _), = row
        tiles, cards = weights.tiles(block.name), self.cards
        mine = []
        for c in range(cards.first, cards.first+cards.per_host):
            part = np.zeros((len(tiles), cores*self.columns, tiles.shape[-1]), np.uint8)
            part[:, :self.parted.shape[1]] = tiles[:, self.parted[c]]
            mine.append(part)
        return mine, weights.shape(block.name)[0]

    def _best(self, x, k, reach=0., rows=None):
        cards, rows = self.cards, x.shape[-2]
        assert k == 16 and rows == 8
        best = Best(cards, k, self.words, self.vocabulary)
        pairs = Pairs(cards, k, self.words, self.vocabulary)
        both = product(cards, [x], self.parts, self.runs, self.each, self.width//32, best=pairs, near=self.draft.near, split=self)
        lists, p = best._tensor(rows, 2*k), Launch(cards)
        # Two pairs of lists per core: one tile for the exchange. The two reunited lists follow it in L1.
        p.buffer(4, p.all, 'uint32', 1, page=512+2*128)
        common = [both.buffer_address(), lists.buffer_address(), *(v for c, start in self.cuts for v in (c, 32*start))]
        cards.exchange.bring(p, rows//2, 1, 'nn_pick_all', common, line_in=4, shared=4, rows=2*rows, k=k, front=32*self.front, words=self.words)
        p.run(both, lists)
        return best, lists


def pick(cards, logits):
    """The most likely token of every row, the first of equal ones: uint32 [1, 1, rows, 1] in rows, the same on all cards.
    logits: [1, 1, rows, vocab of this card] in tiles."""
    tt = cards.tt
    rows = tt.to_layout(logits, tt.ROW_MAJOR_LAYOUT)
    best = tt.argmax(rows, dim=3, keepdim=True)
    if cards.n == 1:
        return best
    # The best of each card side by side, its value and its number. Then the best of these.
    values = cards.gather(tt.max(rows, dim=3, keepdim=True), 3)
    tokens = cards.gather(best, 3)
    winner = tt.argmax(tt.to_layout(values, tt.ROW_MAJOR_LAYOUT), dim=3, keepdim=True)
    of_card = tt.gather(tt.to_layout(tokens, tt.TILE_LAYOUT), 3, tt.to_layout(winner, tt.TILE_LAYOUT))
    first = tt.multiply(tt.to_layout(winner, tt.TILE_LAYOUT), logits.shape[-1])
    return tt.to_layout(tt.add(of_card, first), tt.ROW_MAJOR_LAYOUT)
