"""Learned index scores. One worker owns a stripe of 32-key panels."""
from ..spec import LAYOUT, MODEL
from ..spec.kernels import choose
from .index import program
from .kv_plan import BFP8_TILE, LONG_CONTEXT


def _bind_table(g, config, tensors, buffers):
    """All address tensors precede slots/stripes, including MCAST's signal tensor."""
    if 'RAPIDTT_PAGED_KV' in config:
        from .kv_plan import page_table
        config['RAPIDTT_PT_TENSOR_IDX'] = len(tensors)
        tensors.append(page_table(g))
        buffers[12] = buffers[13] = (g.tt.uint32, 1024, 1)


def score(g, query, weights, tiles, scores, config, records, *, blocks=None):
    """Score the records of every row into 2,048-word DRAM pages.

    records: 'full' are all of the prefix, or with RAPIDTT_QUARTER in config those of one card; 'short' the first
    2,048; 'subset' those of the nominated blocks, which v41_index_blocks_keys has put together. The official MXFP4 keys arrive
    as four BFP8_b tiles per 32 keys. The producer must publish the last panel as well.
    """
    from .kv_plan import PAGED_KV, SLOTS, plane_rows
    context, capacity = int(config['RAPIDTT_ATTN_CONTEXT']), int(config['RAPIDTT_ATTN_PREFIX'])
    quarter, subset = config.get('RAPIDTT_QUARTER'), records == 'subset'
    if (context != LONG_CONTEXT or capacity not in (context//2, context) or 'RAPIDTT_KVFMT' not in config or
            PAGED_KV != ('RAPIDTT_PAGED_KV' in config) or subset != (blocks is not None) or
            (subset and capacity != context) or
            (quarter is not None and (records != 'full' or PAGED_KV or not 0 <= int(quarter) < LAYOUT.shards))):
        raise ValueError('invalid DSA score request')
    width = {'full': capacity, 'short': 2048, 'subset': MODEL.candidates.records}[records]
    held = plane_rows(capacity)                 # keys in the tiles
    if quarter is not None:
        width //= LAYOUT.shards
        if int(quarter):                        # the owner reads its own quarter from its whole plane
            held = width
    elif subset:
        held = g.batch*width
        config = {**config, 'RAPIDTT_COMPACT': 1}
        config.pop('RAPIDTT_PAGED_KV', None)    # v41_index_blocks_keys already translated the tiles
    pages = width//2048
    heads, dim = MODEL.index.heads, MODEL.index.dim
    if (g.slots != SLOTS or tiles.dtype != g.tt.uint32 or
            tuple(tiles.shape) != (held//8, BFP8_TILE//4) or
            (subset and tuple(blocks.shape) != (g.batch, MODEL.candidates.blocks)) or
            tuple(query.shape) != (g.batch*heads, dim) or tuple(weights.shape) != (g.batch, heads) or
            tuple(scores.shape) != (g.batch*pages, 2048)):
        raise ValueError('invalid DSA score geometry')
    # Rows of one sequence share its keys: all of them in a graph for a single slot, or
    # slot_group consecutive ones. Untagged paged callers must accept mixed rows on replay.
    slot_group = int(getattr(g, 'slot_group', 0) or 0)
    if slot_group >= 2 and (slot_group > 6 or g.batch % slot_group or g.batch//slot_group > 8):
        raise ValueError(f'invalid slot_group={slot_group} for batch={g.batch}')
    solo = SLOTS == 1 or bool(getattr(g, 'solo_slot', False))
    if slot_group < 2 or (PAGED_KV and not solo and g.batch == slot_group):
        slot_group = 0
    group = slot_group or (g.batch if solo else 1)
    kernel = choose('index.score', records=records, rows=g.batch, group=group, solo=solo and not slot_group)
    tt, grid = g.tt, g.device.compute_with_storage_grid_size()
    tensors = [g.ctrl, query, weights, tiles, scores]
    # The compact panels are already in block order. The workers of a row
    # need a mailbox to share Q, not a second copy of the candidate IDs.
    if kernel == 'cast' or subset:
        from .attention_heads import signals
        tensors.append(signals(g))
        config = {**config, 'RAPIDTT_SCORE_GX': grid.x}
    # Two FP32 destination tiles for products and two for signed gates.
    if kernel == 'cast':
        rows, panels = group, 1
        stripes = work = grid.x*grid.y
        buffers = {
            0: (tt.float32, 4096, 4),          # raw Q on workers lw < rows
            1: (tt.float32, 4096, 1),          # group rows' gates packed in one tile (DST[3])
            8: (tt.uint32, 64*rows, 1),        # controls, then per-row counts & holes for writer
            9: (tt.uint32, 64, 1),             # per-row live panels + tilize flag for compute
            10: (tt.uint32, 64, 1),            # PACK -> NCRISC ack after local Q tilize
            11: (tt.uint32, 128*rows, 2),      # BRISC double-buffered linear write staging
            24: (tt.float32, 4096, 4*rows),    # tiled hi Q for group rows (multicast per group)
            25: (tt.bfloat8_b, BFP8_TILE, 16), # 4-panel Dual-NoC K ring (aliased to CB 26)
            27: (tt.float32, 4096, 4),         # row-major hi scratch for Q tilize
            16: (tt.float32, 4096, 6),         # 2 halves x 3 score tiles
        }
    else:
        # Two queries share K, or one query takes two K panels.
        rows, panels = (2, 1) if kernel == 'pairs' else (1, 2)
        stripes = min(width//32, max(1, grid.x*grid.y//g.batch))
        work = g.batch*stripes
        buffers = {
            0: (tt.float32, 4096, 8),         # Q
            1: (tt.float32, 4096, rows),      # signed gates repeated across four rows
            8: (tt.uint32, 64*rows, 1),       # controls, then visible counts for writer
            9: (tt.uint32, 64, 1),            # live panels per query for compute
            24: (tt.float32, 4096, 8*rows),   # tiled Q: four hi tiles then four lo, per query
            # Direct K DMA buffers four groups for deep Dual-NoC read/write overlap.
            25: (tt.bfloat8_b, BFP8_TILE, 16*panels),
            27: (tt.float32, 4096, 4*rows),   # row-major hi
            28: (tt.float32, 4096, 4*rows),   # row-major lo
            16: (tt.float32, 4096, 4),        # scores in the first tile column
        }
    config = {**config, 'RAPIDTT_SCORE_PACKED': 1, 'RAPIDTT_SCORE_FP32': 0, 'RAPIDTT_SCORE_SUBSET': int(subset),
              'RAPIDTT_SCORE_PAGES': pages, 'RAPIDTT_SCORE_BATCH': g.batch, 'RAPIDTT_SCORE_ROWS': rows,
              'RAPIDTT_SCORE_PANELS': panels, 'RAPIDTT_DUAL_NOC': 1}
    if kernel == 'cast':
        config['RAPIDTT_SCORE_MCAST'] = 1
    if records == 'full':
        config['RAPIDTT_BFP_PHASE'] = 2
    if kernel == 'cast' and g.batch > group:
        config['RAPIDTT_SCORE_GROUPS'] = g.batch//group
    config['RAPIDTT_EXACT_Q'] = 1
    if SLOTS > 1 and solo and rows > 1:
        config['RAPIDTT_SOLO_SLOT'] = 1
    _bind_table(g, config, tensors, buffers)
    program(g, 'v41_index_score', tensors, work=work, buffers=buffers, config=config, args=(g.slots, stripes), unpack=(0, 1),
            alias={25: 26})
