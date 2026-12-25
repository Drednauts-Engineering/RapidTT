"""The blocks of keys that the index of layer 20 nominates for the later layers. Their IDs stay on the cards."""
from ..spec import MODEL
from .index import program
from .kv_plan import LONG_CONTEXT


_PAGE = 2048                    # scores of a DRAM page
_BLOCKS = MODEL.candidates.blocks
_BLOCK = MODEL.candidates.block
_TOP = MODEL.index.keep         # winners of one tree


def _check(g, config):
    # The nominated blocks of a row are those of its own sequence, whatever the slots of the others.
    from .kv_plan import SLOTS
    if (not 1 <= g.batch <= 32 or g.slots != SLOTS or
            int(config['RAPIDTT_ATTN_CONTEXT']) != LONG_CONTEXT or
            int(config['RAPIDTT_ATTN_PREFIX']) != LONG_CONTEXT):
        raise ValueError('candidate blocks need one prefix of full length')


def block_maxima(g, scores, maxima, config):
    """Reduce one Q8 score slab before its workspace is overwritten."""
    _check(g, config)
    pages = g.batch * (LONG_CONTEXT // _PAGE)
    if tuple(scores.shape) != (pages, _PAGE) or tuple(maxima.shape) != (pages//_BLOCK, _PAGE):
        raise ValueError('invalid candidate reduction geometry')
    u32 = g.tt.uint32
    program(g, 'v41_index_blocks', [g.ctrl, scores, maxima], work=pages, unpack=(0,),
            buffers={0: (u32, 4096, 2), 8: (u32, 64, 1), 9: (u32, 64, 1), 16: (u32, 4096, 2)},
            config={**config, 'RAPIDTT_BLOCK_SORT': 0})


def candidates(g, scores, config, *, maxima=None):
    """Return [batch, 2048] chronological block IDs. Bypassed rows are untouched."""
    _check(g, config)
    pages = g.batch * (LONG_CONTEXT // _PAGE)
    if maxima is None and tuple(scores.shape) != (pages, _PAGE):
        raise ValueError('invalid candidate score pages')
    from .index_top import top512
    if maxima is not None and tuple(maxima.shape) != (pages//_BLOCK,_PAGE):
        raise ValueError('invalid distributed maxima')
    blocks = g.temp('attn.blocks', g.batch, _BLOCKS)
    u32 = g.tt.uint32
    buffers = {0: (u32, 4096, 2), 8: (u32, 64, 1), 9: (u32, 64, 1)}
    if maxima is None:
        maxima = g.temp('dsa.blocks.maxima',pages//_BLOCK,_PAGE)
        block_maxima(g, scores, maxima, config)

    if g.batch <= 8:
        from .attention_heads import signals
        grid = g.device.compute_with_storage_grid_size()
        assert (grid.x, grid.y) == (11, 10)
        scratch = 72 << 10
        cores = min(32, 110//g.batch)
        program(g, 'v41_index_top_blocks', [g.ctrl, maxima, blocks, signals(g)], work=g.batch*cores, unpack=(0,),
                buffers={0: (u32, 4096, 2), 8: (u32, 128, 1), 9: (u32, 64, 1),
                         16: (u32, 4096, 2), 20: (u32, scratch*2, 1)},
                config={**config, 'RAPIDTT_BLOCK_WORKERS': 2*cores, 'RAPIDTT_BLOCK_SCRATCH': scratch})
        return blocks

    # Each pass sees the same FP32 scores except for the preceding winners.
    # Keep four result rows so the final pass needs neither a scatter nor a copy.
    groups = []
    for i in range(_BLOCKS // _TOP):
        ids = g.temp(('dsa.blocks.ids', i), g.batch, _TOP)
        top512(g, maxima, ids, config, 'blocks')
        groups.append(ids)
        if i + 1 < _BLOCKS // _TOP:
            g.op('v41_index_blocks_map', [g.ctrl, ids, maxima], work=g.batch * (_TOP // 16),
                 scratch=192, defines={**config, 'RAPIDTT_BLOCK_SCATTER': 1})

    program(g, 'v41_index_blocks', [g.ctrl, *groups, blocks], work=g.batch, unpack=(0,),
            buffers={**buffers, 16: (u32, 4096, 4)}, config={**config, 'RAPIDTT_BLOCK_SORT': 1})
    return blocks


def remap(g, selected, blocks, config):
    """Change compact token IDs to absolute prefix IDs in place above 16K."""
    _check(g, config)
    if tuple(selected.shape) != (g.batch, _TOP) or tuple(blocks.shape) != (g.batch, _BLOCKS):
        raise ValueError('invalid candidate remap geometry')
    g.op('v41_index_blocks_map', [g.ctrl, selected, blocks], work=g.batch,
         scratch=64 + 4 * (_TOP + _BLOCKS), defines={**config, 'RAPIDTT_BLOCK_SCATTER': 0})
