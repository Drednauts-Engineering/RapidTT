"""Memory of the host for copies of what its cards keep (copies.py).

The cards write a copy there and take it back by themselves, as programs among the others. So nobody waits: what the host starts behind it finds the planes
as they were, and a copy that is given back can become the next one at once. No core of the host touches the bytes. With TT-NN a copy of 130 MB took 16 ms
on PCIe Gen5 x16 and 50 on Gen4 x4, while the host waited, and with it whoever wanted his next token (docs/engine.md, 4).

    copy = vault.save(parts)            # parts: [(plane, first page, pages, first byte in each of them, bytes)]
    vault.restore(copy, parts)          # to as many others of the same sizes

A copy takes blocks of BLOCK bytes, wherever some are free, so copies of different sizes do not get into each other's way. When nobody has it any more, its
blocks are free again. A thread pins more, one segment after the other, whenever fewer than READY blocks are free or on their way: that takes .2 to .6 s for one
where the memory of the host is full of files, and somebody who waits for his next token would wait for it. The copies of a prompt of 16,000 tokens take
150 blocks of each of two cards, and 90 more go when its slot has to make room."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import sys
import time

import numpy as np

from ..weight_dma import HUGE
from .launch import Launch

BLOCK, SEGMENT = HUGE, 128          # bytes. No request of a card goes from one block to another. Blocks that are pinned together
READY = 4*SEGMENT                   # blocks that wait for the next copies
MOVES, PAGE = 256, 4096             # moves of a program, 64 bytes each, and the bytes of a page of their table
ROOM = 64 << 10                     # bytes in the L1 of a core for the pages under way


class Room:
    """The blocks of a copy."""
    def __init__(self, vault, count):
        self.vault, self.blocks = vault, [vault.free.pop() for _ in range(count)]

    def __del__(self):
        self.vault.free += self.blocks


class Vault:
    def __init__(self, mail):
        self.mail, self.cards, tt = mail, mail.cards, mail.cards.tt
        self.table = self.cards.put(np.zeros((MOVES*64//PAGE, PAGE//4), '<u4'), tt.uint32, layout=tt.ROW_MAJOR_LAYOUT)
        self.at = np.empty((mail.cards.per_host, 0), '<u8')     # of every block: where each card finds it
        self.free, self.coming, self.thread = [], deque(), ThreadPoolExecutor(1, thread_name_prefix='vault')
        self._more()

    def _segment(self):
        return np.array(self.mail.pin(SEGMENT*BLOCK)[1], '<u8')[:, None]+np.arange(SEGMENT, dtype='<u8')*BLOCK

    def _more(self, blocks=READY):
        """The thread pins segments until so many blocks are free."""
        while len(self.free)+SEGMENT*len(self.coming) < blocks:
            self.coming.append(self.thread.submit(self._segment))

    def _take(self, count):
        begin = time.monotonic()
        self._more(count)
        # A segment that could not be pinned is only missed when there is no other room
        while len(self.free) < count or self.coming and self.coming[0].done() and not self.coming[0].exception():
            more = self.coming.popleft().result()
            self.free += range(self.at.shape[1], self.at.shape[1]+SEGMENT)
            self.at = np.concatenate([self.at, more], 1)
        if (waited := time.monotonic()-begin) > .02:
            print(f'a copy of {count*BLOCK >> 20} MB has waited for {1e3*waited:.0f} ms until there was memory for it', file=sys.stderr, flush=True)
        room = Room(self, count)
        self._more()
        return room

    @staticmethod
    def plan(parts):
        """Divides them over blocks: [(plane, first byte in a page, bytes, first page, pages, block, first byte in it)]"""
        moves, block, used = [], 0, 0
        for x, first, n, at, size in parts:
            while n:
                k = min(n, (BLOCK-used)//size)
                if k:
                    moves.append((x, at, size, first, k, block, used))
                    first, n, used = first+k, n-k, used+k*size
                else:
                    block, used = block+1, 0
        return moves

    def _run(self, moves, room, save):
        cards = self.cards
        for some in (moves[i:i+MOVES] for i in range(0, len(moves), MOVES)):
            words = np.zeros((cards.per_host, MOVES, 16), '<u4')
            for i, (x, at, size, first, pages, _, _) in enumerate(some):
                words[:, i, :5] = x.buffer_address()+at, size, first, pages, x.buffer_aligned_page_size()
            where = self.at[:, [room.blocks[block] for *_, block, _ in some]]+np.array([used for *_, used in some], '<u8')
            words[:, :len(some), 5:7] = where[..., None].view('<u4')
            cards.fill(self.table, *words.reshape(cards.per_host, -1, PAGE//4))
            p = Launch(cards)
            p.buffer(0, p.all, 'uint32', 1, page=64*MOVES+ROOM)
            p.move('nn_vault', p.all, common=[self.table.buffer_address(), len(some)], moves=MOVES, page=PAGE, room=ROOM, count=len(p.all), save=save)
            p.run(cards.number, self.table)             # not the planes: it is the same program whichever they are

    def save(self, parts):
        moves = self.plan(parts)
        room = self._take(moves[-1][-2]+1 if moves else 0)          # a Net without planes has nothing to save
        self._run(moves, room, True)
        return room

    def restore(self, room, parts):
        self._run(self.plan(parts), room, False)

    def close(self):
        """Before the memory is unpinned."""
        self.thread.shutdown(cancel_futures=True)
