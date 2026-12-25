"""What the parts of a model remember between steps.

Every buffer that outlives a step is declared as a Plane. Allocation, prefix reuse, snapshots, host offload and
speculation work from the declaration alone. A part that keeps something and does not declare it is lost on the first
prefix hit.

A plane holds records. Record i covers the positions i*ratio .. i*ratio+ratio-1 and is written by the last of them. A plane of
the kind LATEST has none: it holds what all positions so far have made of it.

In the models on nn/ a plane is a tensor on every card, of all pages or of all slots, one behind the other. Its graph (Net)
decides how large each is and how the cards divide it, so nothing here says so.
"""
from dataclasses import dataclass
from functools import cached_property
from math import lcm

from .model import Attention, GroupedAttention, ModelSpec, NextToken

PAGES, RING, LATEST = 'pages', 'ring', 'latest'
STEP = 32                           # rows of the largest step that can be taken back
CHUNK = 2048                        # rows of the largest chunk of a prompt in the models on nn/
ANY = 1 << 62                       # more positions than any sequence has

# Words of one row. The formats are the official ones: a record is 512 FP4 codes and their scales, an index key is FP4
# (exact in FP32 and in BFP8 tiles), a window row is FP8 (exact in FP32).
RECORD = 384//4
TILE = 1088//4


@dataclass(frozen=True)
class Plane:
    name: str                       # key in Storage.pages
    # PAGES: every record, in pages of the shared pool. RING: the newest `rows` per slot. LATEST: what the last position left, per
    # slot. A step leaves one for every row, and the next step goes on from that of the last row that its sequence kept.
    kind: str
    words: int = 0                  # of one row, 32 bits each. 0: see above
    ratio: int = 1                  # positions per record
    rows: int = 0                   # of the ring
    reads: int = 0                  # newest records of the ring that a step may read
    panel: tuple[int, int] = (1, 1)     # so many records take so many rows
    carry: bool = False             # holds the records that still miss positions, not the finished ones
    hub: bool = False               # only on the hub of the owning rank; otherwise every card has a copy
    layer: int | None = None        # that writes it; None: a layer of the draft model

    @property
    def paneled(self):
        """The rows follow from another plane, a panel at a time: a record is not moved, its panel is built again."""
        return self.panel != (1, 1)

    def rows_of(self, records):
        per, rows = self.panel
        return (records+per-1)//per*rows

    def live(self, n):
        """Rows of a slot that the next step may read, once positions 0..n-1 are written."""
        if self.kind == LATEST:
            return self.rows if n else 0
        if self.carry:
            return self.rows if n % self.ratio else 0
        rows = self.rows_of(n//self.ratio)
        return rows if self.kind == PAGES else min(rows, self.rows)

    def record(self, position):
        """The record that a position writes, or None."""
        if self.kind == LATEST:
            return None
        finished = (position+1) % self.ratio == 0
        return None if finished == self.carry else position//self.ratio

    def row(self, position):
        """The row of a slot that a position writes, or None. Planes of panels are rewritten as a whole."""
        i = self.record(position)
        return i if i is None or self.kind == PAGES else i % self.rows

    @property
    def addressing(self):
        """What row() depends on: planes that agree in this put every position into the same row."""
        return self.kind, self.rows, self.ratio, self.carry

    @property
    def rewind(self):
        """Positions that can be taken back and written again; None: any number."""
        if self.kind == PAGES:
            return None
        if self.kind == LATEST:
            return 0
        return self.rows*self.ratio-1 if self.carry else (self.rows-self.reads)*self.ratio


@dataclass(frozen=True)
class State:
    planes: dict[str, Plane]

    def __getitem__(self, name):
        return self.planes[name]

    def __contains__(self, name):
        return name in self.planes

    def __iter__(self):
        return iter(self.planes.values())

    @cached_property
    def rewind(self):
        return min((p.rewind for p in self if p.rewind is not None), default=ANY)

    @cached_property
    def latest(self):
        """A sequence can go on only where it ended, or where a copy was made: its state has no positions."""
        return any(p.kind == LATEST for p in self)

    @cached_property
    def grain(self):
        """No record is unfinished after a multiple of this many positions: a prefix cut there needs no carry."""
        return lcm(*(p.ratio for p in self))


def declare(model: ModelSpec):
    if not isinstance(model.layers[0].mixer, Attention):
        planes = [p for l, layer in enumerate(model.layers) for p in _parts(layer, '{}.%d' % l, l)]
        if model.draft:
            planes += [p for i, layer in enumerate(model.draft.layers) for p in _parts(layer, 'draft.{}.%d' % i, None)]
        if isinstance(model.draft, NextToken):
            planes.append(Plane('draft.hidden', LATEST))        # what the last layer gave: the draft goes on from it
        return State({p.name: p for p in planes})
    a, planes = model.attention, []
    window = dict(kind=RING, words=a.kv_dim, rows=a.window+STEP, reads=a.window)
    for l in range(model.depth):
        planes.append(Plane(f'attn.window.{l}', layer=l, **window))
    for s in model.sources:
        k = model.layers[s].mixer.lookup
        planes += [Plane(f'attn.global.{s}', PAGES, RECORD, k.ratio, layer=s),
                   # Index keys: tiles for the scan, and the newest keys in FP32 to rebuild the tiles from. A step
                   # writes up to 16 keys and so needs fewer than 64 back from any of them; prefill writes 256 at once.
                   Plane(f'attn.tiles.{s}', PAGES, TILE, k.ratio, panel=(32, k.dim//32), hub=True, layer=s),
                   Plane(f'attn.keys.{s}', RING, k.dim, k.ratio, rows=256, reads=32, hub=True, layer=s)]
        if k.ratio > 1:
            # Value and gate of the positions whose record is not finished.
            planes.append(Plane(f'attn.partial.{s}', RING, 2*a.kv_dim, k.ratio, rows=STEP//k.ratio+1, carry=True,
                                layer=s))
    if model.draft:
        # The draft reads them on both cards. The hub has the valid rows; the draft renews the leaf's copy itself.
        planes += [Plane(f'draft.kv.{i}', hub=True, **window) for i in range(len(model.draft.layers))]
    return State({p.name: p for p in planes})


def _parts(layer, name, owner):
    """What a layer of a model on nn/ keeps. name: gives the names of its planes."""
    m = layer.mixer
    if isinstance(m, GroupedAttention):
        # A chunk reads the window before its first row, and its own rows.
        kv = dict(kind=RING, rows=m.window+CHUNK, reads=m.window) if m.window else dict(kind=PAGES)
        yield Plane(name.format('keys'), layer=owner, **kv)
        yield Plane(name.format('values'), layer=owner, **kv)
        if m.index:
            yield Plane(name.format('index'), PAGES, ratio=m.index.block, layer=owner)
            if m.index.block > 1:       # the keys of the single positions, for the mean of a block that is not full
                yield Plane(name.format('block'), RING, rows=2*STEP, reads=m.index.block-1, layer=owner)
    else:
        yield Plane(name.format('matrix'), LATEST, layer=owner)
        yield Plane(name.format('conv'), LATEST, layer=owner)       # the inputs of the convolution at the last positions
    if layer.ngram:
        yield Plane(name.format('ngram'), LATEST, layer=owner)      # likewise
