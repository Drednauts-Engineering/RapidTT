"""Experts from the RAM of the host to compact homes on the card, beside all programs: aside.py has the cores, kernels/v41_expert_fetch.cpp copies, and
kernels/v41_expert_fetch.hpp is the queue between them and the kernels that ask."""
import time

import numpy as np

from ..aside import Aside

# Of the queue: its places for records, and the bytes before its counts and behind them.
RECORDS = 2048
POSTED, DONE, BOX = 16*RECORDS, 16*RECORDS+64, 16*RECORDS+128
BURST = 8*1792+1024                 # kernels/v41_expert_fetch.cpp: bytes of a request to the RAM
CORES, LOADS, TOGETHER = 3, 8, 1    # that copy; and what each of them has under way at most: loads of so many requests


class Fetch:
    """Brings experts from the RAM of the host to compact homes beside all programs (kernels/v41_expert_fetch.hpp).

        fetch = Fetch(tt, card, pages.meta, segments)   # pages: WeightPages, with matrices as rocket.NativeStore.wire_matrices gives them
        fetch.queue, fetch.arrivals, fetch.places       # for the kernels that ask and wait: the address of the aside::Box, that of its `done`, and
                                                        # (x, y) of the cores
        fetch.post([(segment, offset, home, blocks), ...])      # or the host asks. One of the two at a time
        fetch.wait()
        fetch.close()                                   # before the pages go, and before the card is closed

    The copies do not wait for the programs that are in the queue of the card. So whoever posts knows that nobody reads or writes the homes any
    more."""
    def __init__(self, tt, device, meta, segments, cores=CORES, loads=LOADS, together=TOGETHER, first=0, at=(0, 0)):
        """meta: the table of the segments, a row of 64 bytes for each. first: the number of the first record. at: the card in the mesh."""
        self.aside = aside = Aside(tt, device, cores, at)
        try:
            self.places, self.queue = aside.places, aside.room(BOX)
            self.arrivals, table, buffer = self.queue+DONE, aside.room(64*segments), aside.room(loads*together*BURST)
            for i in range(cores):
                aside.write(i, self.queue+POSTED, [first])
                aside.write(i, self.arrivals, [first]*cores)
            (x, y), *_ = self.places
            common = aside.stop, self.queue, table, meta.buffer_address(), x | y << 16, buffer
            aside.start([aside.kernel('v41_expert_fetch', 0, args=lambda i: [i], common=common, segments=segments, loads=loads, together=together)])
        except BaseException:
            aside.close()
            raise

    def posted(self):
        """The number behind the last record that somebody has posted."""
        return int(self.aside.read(0, self.queue+POSTED)[0])

    def left(self):
        """So many of the matrices that have been posted are not there yet."""
        posted, *done = self.posted(), *map(int, self.aside.read(0, self.arrivals, len(self.places)))
        return max(posted-d & 0xffffffff for d in done)

    def post(self, records):
        """[(segment, counted from 1, offset, home, blocks of K)]: aside::Record."""
        records, first = np.array(records, '<u4').reshape(-1, 4), self.posted()
        if self.left()+len(records) > RECORDS:
            raise ValueError(f'the queue has no room for {len(records)} more matrices')
        place = first % RECORDS
        for i in range(len(self.places)):
            for at, part in (place, records[:RECORDS-place]), (0, records[RECORDS-place:]):
                if len(part):
                    self.aside.write(i, self.queue+16*at, part)
            self.aside.read(i, self.queue)              # now they are there, and their number may come
        for i in range(len(self.places)):
            self.aside.write(i, self.queue+POSTED, [first+len(records) & 0xffffffff])

    def wait(self, left=0, seconds=10):
        """Until no more than so many are left."""
        end = time.monotonic()+seconds
        while (n := self.left()) > left:
            if time.monotonic() > end:
                raise RuntimeError(f'{n} matrices are not there after {seconds} s')
        if self.aside.read(0, self.arrivals+12)[0]:
            raise RuntimeError('a matrix was asked for that is not in the RAM of the host, or for a home that cannot be')

    def close(self):
        """What is on its way arrives. What has not begun does not come any more."""
        self.aside.close()
