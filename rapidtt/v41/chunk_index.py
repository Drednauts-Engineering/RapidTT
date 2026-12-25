"""Owner-hub KV publication and learned selection for the panels of a chunk.

Paged chunks project on four cards and return the queries to c0. Native panel
passes use a single bounded score slab. L20 also saves per-row block
candidates for subsequent full-width 32-row subset passes.
"""
from .chunk_views import Panel
from .kv_plan import plane_rows
from .index_top import top512
from ..spec import LAYOUT, MODEL


def prefix_block(groups, chunk, spec):
    """Batched owner-hub prefix publication + query rotation (called by chunk_attention.prefix())."""
    from . import compressor, index_keys

    batch, tp2 = chunk.chunk_ranking, chunk.chunk_shares
    n = len(groups)
    g0 = groups[0].g
    look = MODEL.layers[spec.layer].mixer.lookup
    ctrl_blk = Panel(batch.ctrl, chunk.block, 8)
    q_panels = n//LAYOUT.shards         # that the hub ranks itself, four for each of its parts
    if (n != 16 or spec.source is None or 'RAPIDTT_PAGED_KV' not in spec.config or
            any(a.g.batch != 32 or a.g.ctrl.buffer_address() != Panel(ctrl_blk, i, n).buffer_address() or
                spec.layer == spec.source and 'attn.key' not in a.g.locals for i, a in enumerate(groups)) or
            any(a.g.temp('attn.query', 32, look.heads*look.dim).buffer_address() != Panel(tp2.query, i, n).buffer_address() or
                a.g.temp('dsa.rotated', 32*look.heads, look.dim).buffer_address() != Panel(batch.rotated, i, n).buffer_address()
                for i, a in enumerate(groups[:q_panels]))):
        raise ValueError('a block has 16 panels of queries on the owner')

    # 1. Populate all per-panel caches, locals, chunk_index descriptors, and leader state.
    values = g0.cache(f'attn.global.{spec.source}', plane_rows(spec.capacity), spec.value_words)
    keys = g0.cache(f'attn.keys.{spec.source}', spec.key_rows, spec.key_words)
    packed = g0.cache(f'attn.tiles.{spec.source}', *spec.tiles_shape)
    for a in groups:
        q = a.g
        q.cache(f'attn.window.{q.layer}', q.slots * 160, 512)
        q.cache(f'attn.global.{spec.source}', plane_rows(spec.capacity), spec.value_words)
        q.cache(f'attn.keys.{spec.source}', spec.key_rows, spec.key_words)
        q.cache(f'attn.tiles.{spec.source}', *spec.tiles_shape)
        selected = q.temp('attn.selected', q.batch, look.keep)
        rotated = q.temp('dsa.rotated', q.batch * look.heads, look.dim)
        weights = q.temp('attn.weights', q.batch, look.heads)
        q.temp('attn.query', q.batch, look.heads*look.dim)
        q.chunk_ranking = (rotated, weights, packed, selected)
        spec.check_pages(q.pages, q.locals)
        a.chunk_hist = [values, selected]

    # 2. Source layers: batched key normalization + key-tile refresh (KEY_RING=256 safe!).
    if spec.layer == spec.source:
        key_projs = [a.g.locals['attn.key'] for a in groups]
        # At first % 64 == 32 a paired refresh must retain the earlier
        # half-tile. A 512-token publication would overwrite it in KEY_RING.
        # Two 256-token halves preserve every key needed by the first tile.
        for half in (0, 1):
            big256 = chunk.make(0, 256)
            big256.in_panels = True; big256.panel_shared = chunk.g.locals
            big256.ctrl = Panel(ctrl_blk, half, 2)
            compressor.key_block(big256, key_projs[8*half:8*(half+1)], keys, spec.key_config)
            if spec.packed_keys:
                index_keys.append(big256, keys, packed, spec.key_config, contiguous=True)

    # 3. Owner hub query rotation: 1x 128-row launch for a part (instead of 4x 32-row!).
    index_start, parts = look.ranked_from, LAYOUT.parts
    for k in range(q_panels*parts//n):
        big128 = chunk.make(0, 32*n//parts)
        big128.in_panels = True; big128.panel_shared = chunk.g.locals
        big128.ctrl = Panel(batch.ctrl, parts*chunk.block+k, 8*parts)
        compressor.query(big128, Panel(tp2.query, k, parts), Panel(batch.rotated, k, parts),
                           spec.config, index_start=index_start)


def rank(panels, chunk, spec, batch):
    """The score and reduction slabs are views into dead EP scratch."""
    from . import chunk_index_score, chunk_index_top
    from .chunk_attention import _contiguous
    n = len(panels)
    first = panels[0].chunk_panel_number
    if n != batch.panels or first % n:
        raise ValueError('batched selection needs aligned panel groups')
    calls = [a.g.chunk_ranking for a in panels]
    for i, (rot, wts, packed, sel) in enumerate(calls):
        if (rot.buffer_address() != Panel(batch.rotated, first+i, 16).buffer_address() or
                sel.buffer_address() != Panel(batch.selection, 16*chunk.block+first+i, 128).buffer_address() or
                wts.buffer_address() != Panel(batch.weights, 16*chunk.block+first+i, 128).buffer_address() or
                packed is not calls[0][2]):
            raise ValueError('batched selection inputs are not contiguous panel views')
    packed = calls[0][2]
    wide=not MODEL.layers[spec.layer].mixer.lookup.candidates
    g = getattr(chunk, 'rank_graph', None)
    if g is None:
        chunk.rank_graph = g = chunk.make(0, 64 if wide else 32)
        g.in_panels = True
        g.panel_shared = chunk.g.locals
    if wide:
        if len(panels)%2: raise ValueError('unpaired score panels')
        def pair(a,b):
            result=_contiguous([a,b])
            if result is None: raise ValueError('noncontiguous score panels')
            return result
        for a,b in zip(panels[::2],panels[1::2],strict=True):
            g.ctrl=pair(a.g.ctrl,b.g.ctrl)
            x,y=a.g.chunk_ranking,b.g.chunk_ranking
            chunk_index_top.windows(g,spec,pair(x[0],y[0]),pair(x[1],y[1]),packed,pair(x[3],y[3]),
                               pair(a.l20_blocks,b.l20_blocks) if spec.layer in MODEL.nominators else None)
        return
    for a in panels:
        query, gates, _, out = a.g.chunk_ranking
        g.ctrl = a.g.ctrl
        scores = g.temp('attn.subscores', 256, 2048)
        chunk_index_score.paged(g, query, gates, packed, scores, spec, blocks=a.l20_blocks)
        top512(g, scores, out, spec.config, 'subset', remap=a.l20_blocks)
