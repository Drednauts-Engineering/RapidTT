"""The rows of embeddings of the images that the frontend keeps on a rank, and their pixels until the encoder has run.

A prompt names an image by the IDs of its positions (images.py), here by the first of them, its base. Every rank computes
the rows on its own card."""
import sys
import time

import numpy as np

from .images import FIRST
from .spec import MODEL


class ImageRows:
    def __init__(self, encoder):
        self.encoder = encoder
        self.waiting = {}               # base -> grid and pixels, not computed yet
        self.ready = {}                 # base -> BF16 bits, uint16 [grid.tokens, hidden]

    def add(self, base, grid, pixels):
        self.waiting[base] = grid, pixels

    def drop(self, base):
        del (self.waiting if base in self.waiting else self.ready)[base]

    def _parts(self, ids):
        """(base, places in ids) for every image that has some of them. The base is 0 where there is no such image."""
        bases = np.array([0, *sorted([*self.waiting, *self.ready])])
        where = np.flatnonzero(ids >= FIRST)
        image = np.searchsorted(bases, ids[where], 'right')-1
        for i in np.unique(image):
            yield int(bases[i]), where[image == i]

    def encode(self, ids):
        """Compute the images that have these IDs, those that are not there yet. A generator: engine.py says what it yields."""
        for base, _ in self._parts(np.asarray(ids)):
            if base in self.waiting:
                (grid, pixels), start = self.waiting[base], time.monotonic()
                self.ready[base] = yield from self.encoder.rows(grid, pixels)
                del self.waiting[base]
                print(f'image={base} patches={grid.rows}x{grid.columns} tokens={grid.tokens} '
                      f'ms={1e3*(time.monotonic()-start):.1f}', file=sys.stderr, flush=True)

    def embed(self, ids, text):
        """The embeddings as FP32 words, [len(ids), hidden]. text: gives those of a list of tokens. The prefill asks for
        them on a thread of its own, while images may come and go."""
        ids = np.asarray(ids)
        out, tokens = np.empty((len(ids), MODEL.hidden), np.uint32), np.flatnonzero(ids < FIRST)
        if len(tokens):
            out[tokens] = text(ids[tokens].tolist()).view(np.uint32)
        for base, where in self._parts(ids):
            out[where] = self.ready[base][ids[where]-base].astype(np.uint32) << 16
        return out

    def behind(self, ids):
        """The IDs for a table that goes on behind the vocabulary with the rows of just these images: instead of those of images FIRST,
        FIRST+1... And the rows, BF16 bits [n, hidden], None if there are none."""
        if max(ids) < FIRST:
            return ids, None
        ids = np.array(ids)
        where = np.flatnonzero(ids >= FIRST)
        rows = np.empty((len(where), self.encoder.hidden), '<u2')
        for base, at in self._parts(ids):
            rows[np.searchsorted(where, at)] = self.ready[base][ids[at]-base]
        ids[where] = FIRST+np.arange(len(where))
        return ids.tolist(), rows

    def close(self):
        self.waiting.clear()
        self.ready.clear()
        self.encoder.close()
