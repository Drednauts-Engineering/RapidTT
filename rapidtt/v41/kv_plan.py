"""Which rows of the keys and values, records and index lie where: slots, pages and rings. Without TT-NN."""
from dataclasses import dataclass

from ..paged_kv import PAGE_TOKENS, parse_kv_pool
from ..spec import LAYOUT, MODEL, STATE
from ..spec.state import PAGES, RECORD, RING, TILE


LONG_CONTEXT = MODEL.context
# Card 1 retains <77 MiB of HC weights and tables and <20 MiB per 32-row step.
PEER_RESERVE_BYTES = 224 << 20
# The FP32 index keys only rebuild the tiles of the 32-key panels
# a step touches. No scan reads them, so a ring of the newest is enough.
KEY_RING = STATE[f'attn.keys.{MODEL.sources[0]}'].rows
# Bytes per compressed-KV record (64 FP4 code words + a BF16 E4M3-scale image,
# tests/kv_formats.py) and per BFP8_b tile.
RECORD_BYTES = 4*RECORD
BFP8_TILE = 4*TILE

# The graph holds N = SLOTS independent sequences of at most S = SLOT_CONTEXT positions each (N*S may be below or above
# 1M, bounded only by DRAM). Every kernel keeps the 1M geometry (RAPIDTT_ATTN_CONTEXT/PREFIX, two-level index, short
# index) and only addresses a slot's rows at a fixed stride: slot k owns records [k*S/ratio, (k+1)*S/ratio) of each
# plane and rows [k*R, (k+1)*R) of a ring of R rows (spec/state.py). Without configure() there is one slot of 1M.
SLOTS = 1
SLOT_CONTEXT = LONG_CONTEXT
PAGED_KV = False
KV_POOL_TOKENS = MAX_SEQ_CONTEXT = LONG_CONTEXT
TOTAL_PHYS_PAGES = LONG_CONTEXT // PAGE_TOKENS
SLOT_GRAIN = 16384              # S granularity: whole 2048-key score pages and 32-key tiles on paired layers
# The rings of a slot (windows, carries, FP32 keys) take 6.25 to 6.91 MiB on a card for its own layers, and as much for
# those of the other rank. For so many bytes of each kind nothing is taken from the experts: a card keeps more than twice
# as much free for recorded steps. 49 MiB are the rings of seven more slots, so the experts lie in the same places with
# one slot and with eight.
SLOT_ALLOWANCE = 49 << 20


def configure_paged(slots=8, pool_tokens=LONG_CONTEXT):
    """Select a shared physical pool."""
    global PAGED_KV, SLOTS, SLOT_CONTEXT, KV_POOL_TOKENS, MAX_SEQ_CONTEXT, TOTAL_PHYS_PAGES
    if type(slots) is not int or not 1 <= slots <= 32:
        raise ValueError('kv slots must be 1..32')
    pool_tokens = parse_kv_pool(pool_tokens)
    PAGED_KV, SLOTS, KV_POOL_TOKENS = True, slots, pool_tokens
    TOTAL_PHYS_PAGES = pool_tokens // PAGE_TOKENS
    MAX_SEQ_CONTEXT = SLOT_CONTEXT = min(LONG_CONTEXT, pool_tokens)


def configure(slots=1, slot_context=None):
    """Set (N, S) for every graph built afterwards in this process (both ranks must agree)."""
    global PAGED_KV, SLOTS, SLOT_CONTEXT, KV_POOL_TOKENS, MAX_SEQ_CONTEXT, TOTAL_PHYS_PAGES
    if type(slots) is not int or not 1 <= slots <= 32:
        raise ValueError('kv slots must be 1..32')
    if slot_context is None:            # the user's default: the 1M graph context split evenly (8 -> 8 x 128K)
        slot_context = LONG_CONTEXT//slots//SLOT_GRAIN*SLOT_GRAIN
    if (type(slots) is not int or type(slot_context) is not int or not 1 <= slots <= 32 or
            not SLOT_GRAIN <= slot_context <= LONG_CONTEXT or slot_context % SLOT_GRAIN):
        raise ValueError(f'kv slots must be 1..32 and the slot context a multiple of {SLOT_GRAIN} up to {LONG_CONTEXT}')
    SLOTS, SLOT_CONTEXT = slots, slot_context
    PAGED_KV = False
    KV_POOL_TOKENS, MAX_SEQ_CONTEXT = slots * slot_context, slot_context
    TOTAL_PHYS_PAGES = KV_POOL_TOKENS // PAGE_TOKENS


def multi():
    """Whether the graph has anything but one slot of 1M."""
    return PAGED_KV or SLOTS != 1 or SLOT_CONTEXT != LONG_CONTEXT


def slot_defines():
    """Kernel defines of N slots of S positions; none for one slot of 1M."""
    if PAGED_KV:
        return {'RAPIDTT_PAGED_KV': '1', 'RAPIDTT_KV_PAGE_TOKENS': str(PAGE_TOKENS),
                'RAPIDTT_KV_PHYS_PAGES': str(TOTAL_PHYS_PAGES),
                'RAPIDTT_SLOT_CONTEXT': str(MAX_SEQ_CONTEXT), 'RAPIDTT_SLOTS': str(SLOTS)}
    if not multi():
        return {}
    return {'RAPIDTT_SLOT_CONTEXT': str(SLOT_CONTEXT), 'RAPIDTT_SLOTS': str(SLOTS)}


def slot_count(context):
    # The physical rows of a causal prefill all refer to the same live slot.
    return SLOTS if context == LONG_CONTEXT else 32


def slot_positions(context):
    """Positions one slot holds: SLOT_CONTEXT at 1M, else the whole context."""
    return SLOT_CONTEXT if context == LONG_CONTEXT else context


def plane_rows(capacity):
    """Rows of the records of all slots, for a source that has so many for the whole context."""
    ratio = LONG_CONTEXT//capacity
    return TOTAL_PHYS_PAGES*(PAGE_TOKENS//ratio) if PAGED_KV else SLOTS*(SLOT_CONTEXT//ratio)


def _page_rows(plane):
    panels, rest = divmod(PAGE_TOKENS, plane.ratio*plane.panel[0])
    if rest:
        raise ValueError(f'{plane.name}: a page of {PAGE_TOKENS} positions must hold whole records and panels')
    return panels*plane.panel[1]


# Rows of one physical page, for every plane that is kept in pages.
PAGE_ROWS = {p.name: _page_rows(p) for p in STATE if p.kind == PAGES}


def plane_shape(plane, slots):
    """Rows and 32-bit words of a declared plane (spec/state.py) that serves so many slots."""
    if plane.kind == RING:
        rows = slots*plane.rows
    elif plane.kind != PAGES:
        raise ValueError(f'no allocation for {plane.name}, a plane of kind {plane.kind}')
    elif PAGED_KV:
        rows = TOTAL_PHYS_PAGES*PAGE_ROWS[plane.name]
    else:
        rows = slots*plane.rows_of(SLOT_CONTEXT//plane.ratio)
    return rows, plane.words


def page_table_shape():
    return SLOTS, LONG_CONTEXT // PAGE_TOKENS


def page_table(g):
    if not PAGED_KV or g.slots != SLOTS:
        raise ValueError('paged KV requires matching graph slots')
    return g.cache('attn.page_table', *page_table_shape())


def _table_bytes():
    return _bytes([page_table_shape()]) if PAGED_KV else 0


def reserve_bytes(rank, context, *, direct=False, width=8, kvfmt=False):
    """Card 0 DRAM for the largest causal group, before expert placement."""
    if type(width) is not int or not 1 <= width <= 32:
        raise ValueError('DSA group width must be in 1..32')
    if context != LONG_CONTEXT:
        if kvfmt:
            raise ValueError('the official KV formats need the 1M layout')
        return 2304 << 20
    if multi() and not kvfmt:
        raise ValueError('several 1M KV slots (or a shorter slot) need the official KV formats')
    # Of the first and of the second half of the layers. The only rank has both.
    stages = [s for s in range(LAYOUT.stages) if s*LAYOUT.ranks//LAYOUT.stages == rank]
    # FP32 KV everywhere. Rank 1 keeps FP32 keys for L20 and its four
    # rerankers. The three paired sources on rank 0 keep only hi/lo BF16
    # tiles (128 words per key); their FP32 keys live in a KEY_RING-row ring
    # that the workspace covers, as it does the windows and pair carries.
    plane_words = sum((3 * (context // 2) * (512+128), context * (512+128))[s] for s in stages)
    workspace = 2816
    if direct:
        # 320 MiB covers the remaining fixed pages and tables. Round the
        # step up to eight DRAM banks. Leave one step's worth of holes
        # around persistent buffers when replacing the sole live plan.
        # card_budgets keeps another 256 MiB. Trace storage is separate.
        rows = (width+7)//8*8
        workspace = max(768, 320 + 2*rows*sum((6, 8)[s] for s in stages))
    if kvfmt:
        # Records for the global KV and BFP8_b key tiles; the FP32 keys are a ring
        # on both ranks. Retained plans each add B MiB of decoded rows (dsa.rows).
        return _pool(rank, True) + ((workspace + 128) << 20) + _charge(_rings(rank, True)) + _table_bytes()
    return plane_words*4 + (workspace << 20)


@dataclass(frozen=True)
class Row:
    """Physical pages and producer indices for one query, all zero-based."""
    window: int
    local: int
    visible: int
    selection: tuple[int, int] | None  # lookup layer and group row, only above top-k
    append: int | None  # same page in the global KV and index key planes
    origin: int | None  # RoPE position of the appended pair or token
    previous: int | None  # immutable projection row, not a cache page
    read_partial: int | None
    write_partial: int | None

    @property
    def n(self):
        return self.local + min(self.visible, MODEL.index.keep)


@dataclass(frozen=True)
class DSAPlan:
    layer: int
    batch: int
    source: int | None
    selector: int | None

    @property
    def lookup(self):
        return self.layer == self.selector

    @property
    def ratio(self):
        """Positions per record of the source."""
        return MODEL.layers[self.layer].mixer.lookup.ratio

    @property
    def paired(self):
        return self.source is not None and self.ratio == 2

    @property
    def packed_keys(self):
        """This layer produces the tiles of the index keys (MXFP4 keys and queries make the FPU product exact)."""
        return self.source is not None and self.layer == self.source

    @property
    def capacity(self):
        """Records of the source for the whole context."""
        return 0 if self.source is None else LONG_CONTEXT//self.ratio

    @property
    def slot_capacity(self):
        """Logical key limit of one slot. Only static layouts use it as a physical stride."""
        return 0 if self.source is None else SLOT_CONTEXT//self.ratio

    def plane(self, kind):
        """The window of this layer, or another plane of its source."""
        return STATE[f'attn.{kind}.{self.layer if kind == "window" else self.source}']

    @property
    def tiles_shape(self):
        return plane_shape(self.plane('tiles'), SLOTS)

    @property
    def value_words(self):
        return self.plane('global').words

    @property
    def key_words(self):
        """FP32 words per stored key row (official keys are exact in FP32)."""
        return self.plane('keys').words

    @property
    def key_rows(self):
        """Rows of the FP32 index keys. Only the refresh of the tiles reads them, so a short ring is enough."""
        return 0 if self.source is None else plane_shape(self.plane('keys'), SLOTS)[0]

    @property
    def key_config(self):
        """Producer and tile-reader defines for the FP32 index keys."""
        return {**self.config, 'RAPIDTT_KEY_RING': str(KEY_RING)}

    @property
    def config(self):
        # Each program may add its own defines without changing the plan.
        return {'RAPIDTT_ATTN_CONTEXT': str(LONG_CONTEXT), 'RAPIDTT_ATTN_PREFIX': str(self.capacity),
                'RAPIDTT_KVFMT': '1', **slot_defines()}

    def pages(self):
        """Persistent planes touched by this layer, in rows and 32-bit words."""
        pages = {}

        def add(kind):
            plane = self.plane(kind)
            pages[plane.name] = plane_shape(plane, SLOTS)

        add('window')
        if self.source is not None:
            if PAGED_KV:
                pages['attn.page_table'] = page_table_shape()
            add('global')
        if self.lookup:
            add('keys')
            add('tiles')
            if self.paired:
                add('partial')
        return pages

    def check_pages(self, pages, temps):
        """Check Graph.pages and Graph.locals by shape, never by reading a device row."""
        def check(pool, name, shape):
            if name not in pool or tuple(pool[name].shape) != shape:
                raise ValueError(f'DSA requires {name} with shape {shape}')

        for name, shape in self.pages().items():
            check(pages, name, shape)
        if self.selector is not None:
            check(temps, 'attn.selected', (self.batch, MODEL.index.keep))

    def rows(self, ctrl):
        """Inspect a host executor.controls array before upload, outside trace replay."""
        if tuple(ctrl.shape) != (self.batch, 256) or ctrl.dtype != 'uint32':
            raise ValueError('invalid DSA controls')
        window, carry = self.plane('window'), self.plane('partial') if self.paired else None
        last, rows = {}, []
        for i, meta in enumerate(ctrl):
            pos, slot, prev = map(int, meta[:3])
            if not 0 <= pos < SLOT_CONTEXT or not 0 <= slot < SLOTS:
                raise ValueError('invalid DSA position or slot')
            if prev != last.get(slot, 0) or (prev and (
                    int(ctrl[prev-1, 0])+1 != pos or ctrl[prev-1, 3] != i+1)):
                raise ValueError('broken DSA causal link')
            last[slot] = i+1

            visible = (pos+1)*self.capacity//LONG_CONTEXT
            selection = (self.selector, i) if visible > MODEL.index.keep else None
            append = origin = previous = read = write = None
            # Ranking may be bypassed, but source rows always maintain both planes.
            if self.layer == self.source:
                if self.paired:
                    partial = slot*carry.rows + carry.row(pos-pos%2)
                    if not pos%2:
                        write = partial
                    elif prev:
                        previous = prev-1
                    else:
                        read = partial
                if not self.paired or pos%2:
                    # Paged appends are logical key IDs. The device resolves the slot's mapping.
                    append = (0 if PAGED_KV else slot*self.slot_capacity) + visible-1
                    origin = pos-1 if self.paired else pos
            rows.append(Row(slot*window.rows + window.row(pos), min(pos+1, window.reads), visible, selection,
                            append, origin, previous, read, write))
        if any(ctrl[end-1, 3] for end in last.values()):
            raise ValueError('dangling DSA causal link')
        return tuple(rows)


def plan(layer, batch):
    if any(type(n) is not int for n in (layer, batch)) or not 0 <= layer < MODEL.depth or not 1 <= batch <= 32:
        raise ValueError(f'DSA requires layer 0..{MODEL.depth-1} and batch 1..32')
    lookup = MODEL.layers[layer].mixer.lookup
    source, selector = (lookup.source, lookup.selector) if lookup else (None, None)
    return DSAPlan(layer, batch, source, selector)


def replica_pages(rank):
    """Persistent 1M consumer planes, not producer-only learned key state."""
    pages = {}
    for layer in LAYOUT.layers(rank):
        spec = plan(layer, 1)
        # Every card also has the page table, which belongs to the pool and is no plane of the state.
        pages.update((name, shape) for name, shape in spec.pages().items()
                     if name not in STATE or not STATE[name].hub)
    return pages


def _bytes(shapes):
    # DRAM is interleaved across 8 banks. All pitches are multiples of 64.
    return sum((rows+7)//8*8*width*4 for rows, width in shapes)


def _planes(owner, producer):
    """Planes that the layers of rank `owner` write: all of them on the producer, its hub, else those on every card."""
    return [p for p in STATE if p.layer is not None and LAYOUT.plane_rank(p) == owner and (producer or not p.hub)]


def _pool(owner, producer):
    """Prefix bytes of all slots: records, plus the index tiles on the producer."""
    return _bytes(plane_shape(p, SLOTS) for p in _planes(owner, producer) if p.kind == PAGES)


def replica_bytes(rank):
    """The copy of `rank`'s planes on another card: the records of all N slots, the rings (windows, carries) of one slot,
    and what the rings of the other slots take beyond the allowance."""
    rings = _rings(rank, False)
    return _pool(rank, False) + rings + _charge(rings) + _table_bytes()


def _rings(owner, producer):
    """What each slot has for itself: windows and carries, plus the FP32 key rings on the producer."""
    return _bytes(plane_shape(p, 1) for p in _planes(owner, producer) if p.kind != PAGES)


def _charge(per_slot):
    """What the rings of the slots 1..N-1 take beyond the allowance (0 for N <= 8)."""
    return max(0, (SLOTS-1)*per_slot - SLOT_ALLOWANCE)


def kv_bytes(card_rank, card):
    """The bytes of all keys and values on one card (planes, tiles, rings), without the rings of the draft model."""
    return _bytes(plane_shape(p, SLOTS) for p in STATE
                  if p.layer is not None and LAYOUT.has_plane(card_rank, card, p)) + _table_bytes()


def scan_bytes(rank, card):
    # The producer retains all original keys for early decoding and reranks.
    # Each other card adds just its chronological quarter of packed panels.
    # Only a single slot of 1M takes the quarter scan (execution: scan4). Its reserve is kept anyway: so the experts lie in
    # the same places with eight slots of 128K, whose rings use it.
    # run.py adds a self-contained reserve for each rank (owner + replica, or two replicas)
    # and this headroom on each card. They share one table, so remove the duplicate here.
    # With fewer than four cards the hub scans alone.
    tiles = [p for p in STATE if p.paneled and not LAYOUT.has_plane(rank, card, p)] if LAYOUT.shards == 4 else []
    return sum(p.rows_of(LONG_CONTEXT//p.ratio)*p.words*4 for p in tiles)//LAYOUT.shards - (LAYOUT.ranks-1)*_table_bytes()
