"""Where the rows of a sequence are for a RoPE that sees images (spec/model.py, ImageRope): in time, in rows and in columns.

In a text the three are one number, which counts the tokens. An image stays at the time at which it begins, and its rows and columns
count from there, too. The text behind it goes on after the largest of all. So the number is the position in the sequence up to the end
of the first image, and from there on the position with a shift: for every image before it the longer one of its sides less its tokens.
"""
import numpy as np

from ..images import FIRST


class Turns:
    def __init__(self):
        self.cells = {}                 # base of an image -> rows and columns of its tokens. The text behind it needs them for good
        self.bases = np.zeros(0, int)   # of all, sorted
        self.known = {}                 # slot -> (a position, the shift there, the end of the last image before it)

    def add(self, base, grid):
        self.cells[base] = grid.cells
        self.bases = np.array(sorted(self.cells))

    def forget(self, slot):
        """The slot gets another sequence."""
        self.known.pop(slot, None)

    def rows(self, slot, start, n, text):
        """[3, n] for the positions from start on: time, row and column. text: the IDs of the sequence from position 0 on. What it does not
        have, a draft, is text."""
        if not self.cells:
            return np.broadcast_to(np.arange(start, start+n), (3, n))
        at, shift, end = self.known.get(slot, (0, 0, 0))
        if start < end:                 # rows were taken back, an image among them
            at = shift = end = 0
        at = min(at, start)
        ids, places = np.asarray(text[at:start+n], int), np.tile(np.arange(at, start+n)+shift, (3, 1))
        where, begun = np.flatnonzero(ids >= FIRST), None
        while len(where):
            i = where[0]                # here an image begins
            base = int(self.bases[np.searchsorted(self.bases, ids[i], 'right')-1])
            down, right = self.cells[base]
            row, column = np.divmod(ids[i:i+down*right]-base, right)
            here = slice(i, i+len(row))
            places[:, here] = places[0, i]+np.stack([0*row, row, column])
            if len(row) < down*right:   # the next rows begin in it. Then we look at all of it again
                begun = at+int(i), shift, end
                break
            end = at+int(i)+down*right
            more = max(down, right)-down*right
            shift += more
            places[:, end-at:] += more
            where = where[where >= end-at]
        self.known[slot] = begun or (at+len(ids), shift, end)
        return places[:, start-at:]
