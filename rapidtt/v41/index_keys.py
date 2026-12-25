"""The keys of the learned indexer as persistent BFP8_b panels, the format that the scans read. The FP32 keys
that they are made of are in a ring of KEY_RING rows, so a launch takes no more new keys than that: 512 rows, or 256 where
every row makes a record.
"""
from ..spec import MODEL
from .index import program
from .kv_plan import BFP8_TILE, LONG_CONTEXT


def append(g, keys, tiles, config, *, contiguous=False):
    """Refresh the panels of completed keys after compressor.key. Key i comes from row i % RAPIDTT_KEY_RING of the
    slot's ring of FP32 keys."""
    from .kv_plan import PAGED_KV, SLOTS, page_table, plane_rows
    tt = g.tt
    context, capacity = int(config['RAPIDTT_ATTN_CONTEXT']), int(config['RAPIDTT_ATTN_PREFIX'])
    ratio, ring = context // capacity, int(config['RAPIDTT_KEY_RING'])
    if contiguous:
        if not PAGED_KV or g.batch not in (256, 512):
            raise ValueError('contiguous refresh requires a 256/512-token paged block')
        config = {**config, 'RAPIDTT_KEY_CONTIG': 1}
    # The rows of several sequences may be mixed, unless the caller knows better.
    mixed = SLOTS > 1 and not contiguous
    max_batch = 32 if mixed and PAGED_KV else min(512, ring * ratio)
    if (context != LONG_CONTEXT or capacity not in (context//2, context) or 'RAPIDTT_KVFMT' not in config or
            PAGED_KV != ('RAPIDTT_PAGED_KV' in config) or ring < 64 or ring & (ring-1) or
            g.slots != SLOTS or not 1 <= g.batch <= max_batch or
            tuple(keys.shape) != (g.slots*ring, MODEL.index.dim) or keys.dtype not in (tt.uint32, tt.float32) or
            tuple(tiles.shape) != (plane_rows(capacity)//8, BFP8_TILE//4) or tiles.dtype != tt.uint32):
        raise ValueError('invalid DSA key tile geometry')

    # A contiguous group of B tokens publishes at most B//ratio keys (spanning
    # ceil((B//ratio)/32) + 1 panels if misaligned). Four depth workers own the
    # four disjoint depth tiles of each 32-key panel.
    if mixed:
        # Several sequences share one group (v41_index_keys_io). Each row's eight tasks cover the two panels
        # that the rows of its sequence may have touched, and only the last of these rows refreshes them.
        panels = 2 * g.batch
    elif g.batch <= 32:
        panels = 1 + (g.batch > ratio)
    else:
        panels = (g.batch // ratio + 31) // 32 + 1
    dual = mixed or g.batch <= 32       # Dual-NoC aliases CB0->CB1
    tensors = [g.ctrl, keys, tiles]
    if PAGED_KV:
        tensors.append(page_table(g))
    program(g, 'v41_index_keys', tensors, work=4*panels, unpack=(0,),
            config={**config, 'RAPIDTT_KEY_BATCH': g.batch, **({'RAPIDTT_DUAL_NOC': 1} if dual else {})},
            buffers={0: (tt.float32, 4096, 2), 8: (tt.uint32, 64, 2), 9: (tt.uint32, 64, 2),
                     **({10: (tt.uint32, 64, 1)} if PAGED_KV else {}),
                     16: (tt.bfloat8_b, BFP8_TILE, 2)},
            alias={0: 1} if dual else None)
