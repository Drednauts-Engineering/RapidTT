"""Images in a prompt: their tokens, and how the parts of the engine tell them from text.

An image becomes a grid of patches for the encoder (vision.py) and a coarser grid of cells, each a token of the model. The encoder
makes a row of embeddings for every cell. In the prompts of DeepSeek it also has rows for the places around them:

    START, (a CELL for every column, NEWLINE) for every row, END

Other models have tokens of their text there, or nothing (Vision.marks).

In the official code all that gets a row is the same token. Here every such position has an ID of its own, from the end of the
vocabulary on: those of an image are consecutive from its base. The frontend gives another base to every other image, and the same
one whenever an image comes again. So the list of the IDs of a prompt says everything that depends on images:

- which row of embeddings a position has (the rows of its image, by ID-base),
- which rows the router of DeepSeek weighs with its bias for images,
- where n-grams end: a position of an image has none, and no n-gram reaches over one,
- whether the KV of another prompt fits: equal IDs are equal images.
"""
from dataclasses import dataclass
from itertools import product
import math

import numpy as np

from .spec import MODEL

VISION = MODEL.vision
FIRST = MODEL.vocab             # the first ID of an image, and what tells an image from text
LIMIT = 1 << 30                 # no base from here on: IDs stay int32
START, CELL, NEWLINE, END = range(4)


def bf16(x):
    """The bits of the nearest BF16 values, halves to the even one."""
    u = np.ascontiguousarray(x, '<f4').view('<u4')
    return ((u+0x7fff+(u >> 16 & 1)) >> 16).astype('<u2')


@dataclass(frozen=True)
class Grid:
    """The patches of an image in rows and columns."""
    rows: int
    columns: int

    @property
    def size(self):
        """Height and width in pixels."""
        return self.rows*VISION.patch, self.columns*VISION.patch

    @property
    def cells(self):
        """Rows and columns of tokens. The encoder adds patches of zeros where a cell is not full."""
        return -(-self.rows//VISION.merge), -(-self.columns//VISION.merge)

    @property
    def tokens(self):
        """The IDs of the image, and its rows of embeddings."""
        rows, columns = self.cells
        return rows*columns if VISION.marks else rows*(columns+1)+2

    def kinds(self):
        """START, CELL, NEWLINE or END for every row of embeddings. The cells come in reading order."""
        rows, columns = self.cells
        return np.array([CELL]*self.tokens if VISION.marks else [START, *([CELL]*columns+[NEWLINE])*rows, END], np.uint8)

    def ids(self, base):
        """What stands for the image in a prompt: its IDs, and the tokens of the text around them."""
        (rows, columns), (start, newline, end) = self.cells, VISION.marks or (None,)*3
        ids = list(range(base, base+self.tokens))
        if newline is not None:
            ids = [i for r in range(rows) for i in (*([newline] if r else ()), *ids[r*columns:(r+1)*columns])]
        return [*(() if start is None else (start,)), *ids, *(() if end is None else (end,))]


def pixels(data, grid, at=0):
    """The pixels of an image from the bytes of a message: [height, width, 3], of what pixel_type() says."""
    height, width = grid.size
    return np.frombuffer(data, pixel_type(), height*width*3, at).reshape(height, width, 3)


def pixel_type():
    """Numbers from 0 to 255, which the encoder spreads from -1 to 1. Or BF16 bits of what it takes, where the release scales in FP32
    and rounds nothing before."""
    return np.dtype('<u2' if VISION.scaling == 'mistral' else 'u1')


# ---- the grid of an image with so many pixels, as each release plans it --------------------------------------------------

def plan(width, height):
    """ValueError: the release takes no such image."""
    return PLANS[VISION.scaling](width, height)


def _deepseek(width, height):
    """image_processor.py: enlarged to the smallest size, then rounded up to whole patches, then shrunk to the most tokens. The image
    is scaled to fit and padded with gray."""
    p, cell, most = VISION.patch, VISION.patch*VISION.merge, VISION.tokens-2
    if VISION.ratio is not None and width > height*VISION.ratio:
        width = height*VISION.ratio
    if 0 < width*height < VISION.pixels:
        scale = (VISION.pixels/(width*height))**.5
        width, height = int(width*scale), int(height*scale)
    grid = Grid(math.ceil(height/p), math.ceil(width/p))
    if grid.tokens <= VISION.tokens:
        return grid
    slope = height/width
    columns = math.sqrt(most/slope+.25)-.5
    rows = columns*slope
    if columns < 1:                             # very tall: one column
        return Grid(most//2*VISION.merge, VISION.merge)
    if rows < 1:                                # very wide: one row
        return Grid(VISION.merge, (most-1)*VISION.merge)
    scale = min(math.floor(columns)*cell/width, math.floor(rows)*cell/height)
    return Grid(math.floor(height*scale/p), math.floor(width*scale/p))


def _qwen(width, height):
    """smart_resize() of Transformers for Qwen2-VL: the nearest whole cells, or what keeps the shape within the fewest and the most pixels."""
    cell, sides = VISION.patch*VISION.merge, (height, width)
    if max(sides) > 200*min(sides):
        raise ValueError('is more than 200 times as long as it is wide')
    cells, most = [round(n/cell) for n in sides], VISION.tokens*cell**2
    if math.prod(cells)*cell**2 > most:
        shrink = math.sqrt(height*width/most)
        cells = [max(1, math.floor(n/shrink/cell)) for n in sides]
    elif math.prod(cells)*cell**2 < VISION.pixels:
        enlarge = math.sqrt(VISION.pixels/(height*width))
        cells = [math.ceil(n*enlarge/cell) for n in sides]
    return Grid(*(n*VISION.merge for n in cells))


def _mistral(width, height):
    """ImageEncoder of mistral_common: shrunk until the longer side fits, then rounded up to whole cells."""
    cell, shrink = VISION.patch*VISION.merge, max(height/VISION.side, width/VISION.side)
    if shrink > 1:
        height, width = (max(round(n/shrink), 1) for n in (height, width))
    return Grid(*(((n-1)//cell+1)*VISION.merge for n in (height, width)))


def _muse(width, height):
    """smart_resize() of Transformers for Muse Glimmer: of the whole cells next to the size, or next to the largest size with this
    shape, those whose shape is closest."""
    rows, columns = (n/(VISION.patch*VISION.merge) for n in (height, width))
    shape = columns/rows
    if rows*columns > VISION.tokens:
        rows = (VISION.tokens/shape)**.5
        columns = rows*shape
    near = [(r, c) for r, c in set(product((math.floor(rows), math.ceil(rows)), (math.floor(columns), math.ceil(columns))))
            if r >= 1 and c >= 1 and r*c <= VISION.tokens] or [(max(1, round(rows)), max(1, round(columns)))]
    # Between equal ones the order of a set of pairs decides, here as there.
    return Grid(*(n*VISION.merge for n in min(near, key=lambda cells: abs(cells[0]/cells[1]-height/width))))


PLANS = dict(deepseek=_deepseek, qwen=_qwen, mistral=_mistral, muse=_muse)
