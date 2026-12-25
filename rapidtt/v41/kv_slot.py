"""What a copy of a slot has to hold: the rows of the declared planes (spec/state.py) that a later step may read."""
import numpy as np

from . import kv_plan
from ..spec import HUB, LAYOUT, MODEL, STATE
from .kv_plan import PAGE_ROWS

PLANES = STATE.planes
SNAPSHOT_STEP = 16 << 20


def declared(name):
    """Whether a buffer of a card is a plane. The page table is the pool's; other KV buffers would be lost in a copy."""
    if name in PLANES:
        return True
    if str(name).startswith('attn.') and name != 'attn.page_table':
        raise ValueError(f'spec/state.py does not declare the KV plane {name}')
    return False


def planes(pages):
    return {n: buf for n, buf in pages.items() if declared(n)}


def slot_planes(pages):
    """The planes that each slot has for itself. Slots share the others page by page."""
    return {n: buf for n, buf in pages.items() if n not in PAGE_ROWS and declared(n)}


def live_rows(name, buf, slots, n):
    """(rows per slot, live rows) of a plane after n prefix positions."""
    plane, stride, page = PLANES[name], buf.shape[0]//slots, buf.buffer_page_size()
    live = plane.live(n)
    if live > stride or page > 4096:                # a copy moves pages of up to 4 KiB
        raise ValueError(f'invalid prefix plane {name}')
    return stride, live


def fork_records(pages, slots, n):
    """(plane, rows per slot, live rows) that a child slot copies from its parent after n prefix positions."""
    if kv_plan.PAGED_KV and any(name in pages for name in PAGE_ROWS):
        raise ValueError('paged prefixes need physical page IDs, not a per-slot stride')
    records = [(buf, *live_rows(name, buf, slots, n)) for name, buf in pages.items() if declared(name)]
    return [r for r in records if r[2]]


def run_fork(storage, card, records, src, dst, dummy_key):
    """Copy the fork_records of a slot to another one on a card, and wait for it."""
    from .graph import Graph
    if not records:
        return
    tt = storage.dev.tt
    desc = np.zeros((2 + len(records), 16), np.uint32)
    desc[0, 0] = int(src)
    desc[0, 1] = int(dst)
    desc[2:, :4] = [
        (buf.buffer_address(), buf.buffer_page_size(), int(stride), int(live))
        for buf, stride, live in records
    ]
    g = Graph(storage, card, 1, [])
    plan = None
    try:
        plan = g.const(desc)
        dummy = storage.pages[card].get(dummy_key, records[0][0])
        g.op(
            'v41_fork',
            [plan, dummy],
            args=[len(records), 1],
            work=max(int(r[2]) for r in records),
            scratch=4352,
        )
        for fn, data, prog in g.ops:
            fn(data, prog)
        tt.synchronize_device(storage.dev.cards[card])
    finally:
        g.close()
        if plan is not None and hasattr(plan, 'deallocate'):
            try:
                plan.deallocate()
            except Exception:
                pass
        del plan


def snapshot_bytes():
    """Host RAM charged for one snapshot of a slot (kv_copies.collect_boundary_records), in steps of 16 MiB.

    The ranks save different planes but must keep and drop the same snapshots, so both charge the larger size."""
    size = max(sum(p.live(MODEL.context)*p.words*4 for p in STATE
                   if p.name not in PAGE_ROWS and LAYOUT.has_plane(rank, HUB, p)) for rank in range(LAYOUT.ranks))
    return -(-size//SNAPSHOT_STEP)*SNAPSHOT_STEP
