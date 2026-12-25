"""The embeddings of tokens: of a step as a line (rows.py), of a chunk in GDDR. The table is in BF16, on every card or divided over them. It does not
stand in tiles: a page of the GDDR is the row of a token, so that one read gets it.

A step needs hardly anything of it. So where the GDDR is short, it stays in the RAM of the host, and the cards read the rows there by themselves (nn/mail.py)."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..weight_dma import HUGE
from .launch import Launch
from .moe import spread
from .rows import everywhere, line

SEGMENT = 1 << 30                   # bytes of the RAM that are pinned together at most


class Embed:
    def __init__(self, cards, weights, name='embed', table=None, divided=False, ram=False):
        """name: [tokens, hidden]. table: instead of it a tensor [1, 1, tokens, hidden], BF16 in rows. divided: every card has a part of the
        columns. That leaves room for other things, and every step has one more sum over the cards. ram: the table stays in the RAM of the host, if the cards can read
        that: simulated ones cannot."""
        if table is None and weights.format(name) != 'bf16':
            raise ValueError(f'{name} is in {weights.format(name)}, not in bf16')
        self.cards, self.divided = cards, divided and cards.n > 1
        if ram and hasattr(cards.mail, 'pin'):
            self.table, self.host = self._pinned(weights.tiles(name))
            self.count = weights.shape(name)[0]
        else:
            if table is None:
                table = cards.tt.to_layout(cards.load(weights, name, 'outputs' if self.divided else None), cards.tt.ROW_MAJOR_LAYOUT)
            self.table, self.host = table, {}                           # host: what the kernels have to know if it is there
            self.count, self.mine = table.shape[-2], table.shape[-1]//32          # the tokens, and the tiles of a row of a card
        self.columns = self.mine*(cards.n if self.divided else 1)

    def _pinned(self, tiles):
        """The table [down, across, bytes of a tile] goes to the RAM of this host, row after row: for each of its cards the columns of that one. Returns where the
        card finds every 2**shift-th row, 64 bits for each in the L1 of all cores, and {shift}."""
        cards, (down, across, _), tall = self.cards, tiles.shape, 64    # tall: rows of tiles that a thread puts in place at a time
        self.mine = -(-across//(cards.n if self.divided else 1))
        row = 64*self.mine                                              # bytes
        shift = max(5, min((SEGMENT//row).bit_length()-1, (32*down).bit_length()))
        each = (1 << shift)//32                                         # rows of tiles that are pinned together

        def fill(job):
            room, card, first, end = job
            left = card*self.mine*self.divided
            some = tiles[first:end, left:left+self.mine].reshape(end-first, -1, 2, 2, 512)
            to = room[first % each*32*row:][:(end-first)*32*row].view('<u2').reshape(end-first, 2, 16, self.mine, 2, 16)
            to[:, :, :, :some.shape[1]] = some.view('<u2').reshape(*some.shape[:-1], 16, 16).transpose(0, 2, 4, 1, 3, 5)
        found = []
        with ThreadPoolExecutor() as threads:                           # NumPy and the disk work without the lock of Python
            for begin in range(0, down, each):
                end = min(begin+each, down)
                rooms, addresses = cards.mail.pin(-(-(end-begin)*32*row//HUGE)*HUGE)
                found.append([(at & 0xffffffff, at >> 32) for at in addresses])
                list(threads.map(fill, [(room, card, first, min(first+tall, end)) for card, room in enumerate(rooms, cards.first) for first in range(begin, end, tall)]))
        words = np.array(found, '<u4').transpose(1, 0, 2).reshape(cards.per_host, -1)
        where = everywhere(cards, words.shape[1])
        cards.fill(where, *(np.broadcast_to(x, where.shape) for x in words))
        return where, dict(shift=shift)

    def _tensor(self, rows, columns, *place):
        tt = self.cards.tt
        spec = tt.TensorSpec(tt.Shape((1, 1, rows, 32*columns)), tt.bfloat16, tt.TILE_LAYOUT, *place)
        return tt.allocate_tensor_on_device(spec, self.cards.mesh)

    def step(self, rows):
        p, memory = Launch(self.cards), line(self.cards, 32*self.columns, rows.tile)
        x, each = self._tensor(rows.tile, self.columns, memory, self.cards.tt.Tile((rows.tile, 32))), memory.shard_spec.shape[1]//32
        cores = range(self.columns//each)
        p.shard(16, x)
        p.buffer(0, cores, 'uint32', 1, page=64*each*rows.most)
        read = [self.table, self.cards.number, rows.table]
        p.move('nn_embed', cores, common=[t.buffer_address() for t in read], height=rows.tile, each=each, mine=self.mine, columns=self.columns,
               field=rows.at['token'], **self.host)
        p.run(*read, x)
        return self.cards.sum(x, rows) if self.divided else x

    def tokens(self, rows):
        """Room for the tokens of a chunk, as rows.Rows.token."""
        return self.cards.put(np.zeros((1, rows), '<u4'), self.cards.tt.uint32, layout=self.cards.tt.ROW_MAJOR_LAYOUT)

    def send(self, room, tokens):
        a = np.zeros((1, room.shape[-1]), '<u4')
        a[0, :len(tokens)] = tokens
        self.cards.fill(room, a)

    def chunk(self, tokens, given=None, own=False):
        """tokens: uint32 [1, rows]. given: rows.Rows.given, where the tokens behind the end of the table have their rows, those of images.
        own: every card makes only its own rows (Cards.share)."""
        if own and self.divided:
            raise ValueError('a card with some of the columns cannot make whole rows')
        shares = self.cards.n if own else 1
        p, tall = Launch(self.cards), tokens.shape[-1]//shares//32
        x, cores = self._tensor(32*tall, self.mine, self.cards.tt.DRAM_MEMORY_CONFIG), spread(p, min(tall, len(p.all)))
        some = {core: (i*tall//len(cores), (i+1)*tall//len(cores)) for i, core in enumerate(cores)}             # rows of tiles
        piece = next(n for n in range(8, 0, -1) if self.mine % n == 0)                      # tiles that go to GDDR together
        p.buffer(0, cores, 'bf16', self.mine), p.buffer(1, cores, 'uint32', 1, page=128), p.buffer(16, cores, 'bf16', 2*piece)
        read = [self.table, self.cards.number, tokens, *([] if given is None else [given])]
        for noc in (0, 1):
            p.move('nn_embed_chunk', cores, noc, args=some.get, common=[t.buffer_address() for t in (*read[:3], x, *read[3:])], tall=tall, shares=shares,
                   mine=self.mine, columns=self.columns, piece=piece, end=0 if given is None else self.count, **self.host)
        p.compute('nn_embed_tiles', cores, args=lambda i: [some[i][1]-some[i][0]], fp32=False, mine=self.mine, piece=piece)
        p.run(*read, x)
        return self.cards.gather(x, 3) if self.divided else x
