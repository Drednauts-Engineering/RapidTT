"""The images of the weights that the chunked prefill needs on every card for its rows (chunk_weights.py), 27 MB for a layer: they come from the RAM of the
host beside all programs, a layer ahead. aside.py has the cores, kernels/v41_chunk_weight_feed.cpp copies.

The RAM has the images of all layers, once for every card, because each reads what is pinned for it. On the card they go to one of two banks, that of the
even layers or that of the odd ones (Chunk.banks in chunk_layer_four.py). The copies do not wait for the programs that are in the queue of the card, so the host
keeps the order (chunk_run.apply):

  * it asks for the images of layer l+1 when it knows that layer l-1 is over, the last one that has read their bank;
  * it queues layer l+1 when they are there. A Stage knows what is in every tensor: if nobody has asked for these images that is an error, and no wrong
    answer.

The hub also gets experts from the RAM of the host, from the end of the experts of a layer until the next ones begin (chunk_expert_fetch.py). Together both would
take longer, and the programs of a short chunk wait for the experts. So the images come behind all experts that have been asked for until then, while the
programs compute with these: 0.6 ms. The leaf has no such experts, and needs 4 ms over its narrow link."""
import time
from typing import NamedTuple

import numpy as np

from ..aside import Aside
from ..spec import HUB
from ..weight_dma import DMASegments
from .host_pages import segments

SEGMENT = 1 << 30                   # bytes that are pinned together at most
# Of kernels/v41_chunk_weight_feed.cpp: bytes that it asks the RAM for at once, the most images of a lot, and where in its Box the count and the lot begin.
BURST, IMAGES = 16384, 24
DONE, LOT = 64, 128
CORES, LOADS = 2, 4                 # that copy; and so many requests each of them has under way at most, from the RAM or to GDDR


class Image(NamedTuple):
    """Words in the RAM, for a tensor with a page for every row. segment, offset: where they are, on every card's side of it."""
    shape: tuple
    segment: int
    offset: int

    @property
    def bytes(self):
        return 4*self.shape[0]*self.shape[1]


class Lot(NamedTuple):
    """What a layer needs on a card."""
    rows: np.ndarray                # of the table in kernels/v41_chunk_weight_feed.cpp, an Image in each
    homes: dict                     # address of a tensor: (segment, offset) of what belongs there


def lot(images):
    """images: [(Image, tensor), ...]. In the table the large ones come first: the cores look for every piece from its start."""
    if len(images) > IMAGES:
        raise ValueError(f'{len(images)} images, a lot has at most {IMAGES}')
    rows, homes, pieces = [], {}, 0
    for image, t in sorted(images, key=lambda some: -some[0].bytes):
        home, page = t.buffer_address(), t.buffer_page_size()
        if tuple(t.shape) != image.shape or page != 4*image.shape[1] or page % 64:
            raise ValueError(f'an image of {image.shape} words for a tensor of {tuple(t.shape)} with pages of {page} bytes')
        if home in homes:
            raise ValueError('two images for one tensor')
        pieces += -(-image.bytes//BURST)
        rows.append((image.segment, image.offset, home, page, image.bytes, pieces))
        homes[home] = image.segment, image.offset
    return Lot(np.array(rows, '<u4').reshape(-1, 6), homes)


class Stage:
    """The images in the RAM for one card, and the borrowed cores that bring them there.

        stage = Stage(tt, card, arrays)                             # words, in rows. stage.images says where they are now
        stage.ask(some := lot([(stage.images[3], tensor), ...]))    # if the lot before is not there yet, it waits for that
        stage.wait(some)
        stage.close()                                               # before the tensors go, and before the card is closed"""
    def __init__(self, tt, card, arrays, cores=CORES, loads=LOADS):
        self.aside = self.memory = None
        self.asked = self.there = 0             # jobs of the cores
        self.homes = {}                         # as in a Lot: what is in the tensors, or on its way there
        try:
            lengths, _, places = segments((a.nbytes for a in arrays), SEGMENT)
            self.memory = memory = DMASegments(tt, card, lengths, 0)            # the cores know the place of PCIe
            for a, (segment, offset, _) in zip(arrays, places, strict=True):
                memory.add(segment, offset, a)
            self.images = [Image(a.shape, segment, offset) for a, (segment, offset, _) in zip(arrays, places)]
            self.aside = aside = Aside(tt, card, cores)
            self.box, table, line, buffer = (aside.room(n) for n in (LOT+24+24*IMAGES, 64*len(lengths), 64, loads*BURST))
            for i in range(cores):
                aside.write(i, table, memory.table.ravel())
            aside.start([aside.kernel('v41_chunk_weight_feed', 0, args=lambda i: [i], common=[aside.stop, self.box, table, line, buffer], segments=len(lengths),
                                      loads=loads, burst=BURST, images=IMAGES)])
        except BaseException:
            self.close()
            raise

    def has(self, lot):
        """Whether these images are in their tensors, or on their way there."""
        return lot.homes.items() <= self.homes.items()

    def ask(self, lot, behind=None):
        """These images go to their tensors, in which nobody may read any more, unless all of them are there already. behind: an expert_fetch.Fetch of the
        same card. What it has been asked for until now comes before."""
        if self.has(lot):
            return
        self._arrive()
        self.homes.update(lot.homes)
        first, cores, pieces = (0,)*4, len(self.aside.cores), int(lot.rows[-1, 5])
        if behind and pieces > cores:           # the few that a card without rows needs are in nobody's way
            (x, y), *_ = behind.places
            first = x | y << 16, behind.arrivals, len(behind.places), behind.posted()
        for i in range(cores):
            self.aside.write(i, self.box+LOT, [self.asked, len(lot.rows), *first, *lot.rows.ravel()])
            self.aside.read(i, self.box+LOT)    # now it is there, and the new number may come
        self.asked = self.asked+-(-pieces//cores) & 0xffffffff
        for i in range(cores):
            self.aside.write(i, self.box, [self.asked])

    def wait(self, lot):
        """Until these images are there."""
        if not self.has(lot):
            raise RuntimeError(f'card {self.aside.metal.chip}: nobody has asked for these images, and their tensors have others')
        if lot.homes:
            self._arrive()

    def _arrive(self, seconds=10):
        """Until all is there that has been asked for."""
        end = time.monotonic()+seconds
        for i in range(len(self.aside.cores)) if self.there != self.asked else ():
            while (done := int(self.aside.read(i, self.box+DONE)[0])) != self.asked:
                if time.monotonic() > end:
                    raise RuntimeError(f'card {self.aside.metal.chip}: the images are not there after {seconds} s, core {i} is at job {done} of {self.asked}')
        self.there = self.asked

    def close(self):
        """What is on its way arrives. What has not begun does not come any more."""
        try:
            if self.aside:
                self.aside.close()
        finally:
            memory, self.memory = self.memory, None
            if memory:
                memory.close()


class Stages:
    """The images for all cards of a rank. p: the plan of a layer (chunk_layer_four.Rows), whose p.lots has a lot for every card."""
    def __init__(self, tt, cards, arrays):
        self.each = []
        try:
            for card in cards:
                self.each.append(Stage(tt, card, arrays))
        except BaseException:
            self.close()
            raise
        self.images = self.each[0].images       # the same for all cards

    def ask(self, p, fetch=None):
        """The images of a layer go to their bank. The layer that has read there last is over. fetch: brings experts to the hub, and those that it has
        been asked for come first. None: the programs wait for the images already."""
        for card, (stage, some) in enumerate(zip(self.each, p.lots, strict=True)):
            stage.ask(some, fetch if card == HUB else None)

    def wait(self, p):
        """Until the images of a layer are there."""
        for stage, some in zip(self.each, p.lots, strict=True):
            stage.wait(some)

    def close(self):
        """The cores end on all cards, even if something is wrong on one of them."""
        wrong = []
        for stage in self.each:
            try:
                stage.close()
            except Exception as e:
                wrong.append(e)
        if wrong:
            raise wrong[0]
