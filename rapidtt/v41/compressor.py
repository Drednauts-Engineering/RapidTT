"""The compressor of the attention: projected rows become records, and the records get keys and queries of the learned index.
All edges are FP32. compress_block() and key_block() do for the 512 rows of a block in one launch or two what compress() and
key() do for a step.
"""
from .index import program
from . import kv_plan
from .l1_gammas import gamma
from ..spec import HUB, MODEL


def _paired(config):
    return 2*int(config['RAPIDTT_ATTN_PREFIX']) == int(config['RAPIDTT_ATTN_CONTEXT'])


def _append(g, tensors, width, config, extra_args=(), *, work=None, panels=0):
    # Key fits in one tile. A latent uses a second for gamma/phase and,
    # on paired layers, a third for the preceding latent and gate.
    # Double-buffer CBs so NCRISC/TRISC/BRISC overlap across rows on each core.
    tt = g.tt
    tiles = 1 if width == 128 else 2 + _paired(config)
    paired_batched = bool(panels) and _paired(config) and width == 512
    key_batched = bool(panels) and width == 128
    cb0_mult = 4 if (paired_batched or key_batched) else (2 if panels else 1)
    cb8_mult = 4 if (paired_batched or key_batched) else (2 if panels else 1)
    buf_mult = 2 if panels else 1
    buffers = {
        0: (tt.float32, 4096, tiles * cb0_mult),
        8: (tt.uint32, 64, cb8_mult),
        16: (tt.float32, 4096, buf_mult),
    }
    if paired_batched or key_batched:
        buffers[10] = (tt.float32, 4096, 1)
    if width == 512:
        # kv_formats: the cache record leaves as raw code words and a BF16 scale image.
        buffers[17] = (tt.uint32, 4096, buf_mult)
        buffers[18] = (tt.bfloat16, 2048, buf_mult)
    cfg = {**config, 'RAPIDTT_DSA_COMPRESS_WIDTH': width}
    if 'RAPIDTT_PAGED_KV' in cfg:
        if width == 512:
            if panels:
                if len(tensors) != panels + (6 if paired_batched else 4):
                    raise ValueError('invalid batched compressor tensor count')
                buffers[12] = (tt.uint32, 1024, 1)
            cfg['RAPIDTT_PT_TENSOR_IDX'] = len(tensors)
            tensors = [*tensors, kv_plan.page_table(g)]
        else:
            # The 128-wide key path writes only the fixed FP32 ring.
            del cfg['RAPIDTT_PAGED_KV']
    if panels:
        cfg['RAPIDTT_DSA_PANELS'] = panels
    unpack_cbs = (0, 10) if (paired_batched or key_batched) else (0,)
    program(g, 'v41_compressor', tensors, work=g.batch if work is None else work,
            args=(g.slots, *extra_args), unpack=unpack_cbs, buffers=buffers, config=cfg)


def compress(g, latent, values, config):
    """Append complete 512-wide rows and return a distinct pre-RoPE projection input. On paired layers the rows of the
    gate follow those of the latent in the same tensor (linear2)."""
    rows = kv_plan.plane_rows(int(config['RAPIDTT_ATTN_PREFIX']))
    if 'RAPIDTT_KVFMT' not in config or tuple(values.shape) != (rows, kv_plan.RECORD_BYTES // 4):
        raise ValueError('invalid DSA record geometry')
    normalized = g.temp('dsa.latent', g.batch, MODEL.attention.kv_dim)
    norm = gamma(g, f'blk.{g.layer}.attn_compressor_norm.weight')
    tensors = [g.ctrl, latent, norm, values, normalized]
    extra = ()
    if _paired(config):
        tensors.extend([latent, g.cache(f'attn.partial.{g.layer}', g.slots*17, 1024)])
        extra = (g.batch,)
    _append(g, tensors, 512, config, extra)
    return normalized


def compress_block(groups, chunk, spec, raw):
    """Batched 16-panel (512-row) compress + direct per-panel pf.carry emit (0 parallel.copy!).

    Called by chunk_attention.build_prefix() on source layers (L02/L08/L14/L20).
    """
    plane_rows = kv_plan.plane_rows(spec.capacity)
    batch = chunk.chunk_ranking
    n = len(groups)
    from .chunk_views import Panel
    ctrl_blk = Panel(batch.ctrl, chunk.block, 8)
    if (n != 16 or len(raw) != n or any(a.g.batch != 32 for a in groups) or
            any(a.g.ctrl.buffer_address() != Panel(ctrl_blk, i, n).buffer_address() for i, a in enumerate(groups))):
        raise ValueError('a block needs 16 panels behind each other')

    g0 = groups[0].g
    g512 = chunk.make(HUB, 512)
    g512.in_panels = True; g512.panel_shared = chunk.g.locals
    g512.ctrl = ctrl_blk
    values = g0.cache(f'attn.global.{spec.source}', plane_rows, spec.value_words)
    for a in groups[1:]:
        a.g.cache(f'attn.global.{spec.source}', plane_rows, spec.value_words)
    norm = gamma(g512, f'blk.{g512.layer}.attn_compressor_norm.weight')
    latent_blk = chunk.g.temp('ranking.dsa.latent.blk', 512, MODEL.attention.kv_dim)
    latent = []
    for i, a in enumerate(groups):
        p_lat = Panel(latent_blk, i, n)
        a.g.locals['dsa.latent'] = p_lat
        latent.append(p_lat)

    if spec.paired:
        partial = g0.cache(f'attn.partial.{g512.layer}', g0.slots * 17, 1024)
        for a in groups[1:]:
            a.g.cache(f'attn.partial.{g512.layer}', a.g.slots * 17, 1024)
        # The carries of all panels in one buffer, 24 rows of whole banks for each: v41_kv_delta takes those of a panel
        # (Panel(carry_blk, i, n)), and delta_tx_batch takes all (carry_stride=24).
        carry_blk = chunk.g.temp('panels.carry.blk', n * 24, 1024)
        for i, a in enumerate(groups):
            a.g.locals['panels.carry'] = Panel(carry_blk, i, n)
        tensors = [ctrl_blk, norm, values, latent_blk, partial, carry_blk, *raw]
        _append(g512, tensors, 512, spec.config, extra_args=(32,), work=256, panels=n)
    else:
        tensors = [ctrl_blk, norm, values, latent_blk, *raw]
        _append(g512, tensors, 512, spec.config, work=512, panels=n)
    return latent


def _ring(g, keys, config):
    """Rows of the ring of FP32 keys that every slot has: key i lands on row i % ring (slot k: rows [k*ring, (k+1)*ring)).
    Only the tile refresh reads them."""
    ring = int(config['RAPIDTT_KEY_RING'])
    if (g.slots != kv_plan.SLOTS or ring < 64 or ring & (ring-1) or 'RAPIDTT_KVFMT' not in config or
            tuple(keys.shape) != (g.slots*ring, MODEL.index.dim)):
        raise ValueError('invalid DSA key ring geometry')
    return ring


def key(g, projected, keys, config):
    """Normalize projected 128-wide keys and append at the same origins as values."""
    _ring(g, keys, config)
    norm = gamma(g, f'blk.{g.layer}.indexer.k_norm.weight')
    _append(g, [g.ctrl, projected, norm, keys], 128, config)


def key_block(g, projected_list, keys, config):
    """Batched P-panel (P*32 rows, P in {8, 16}) key normalization across all 110 cores."""
    n = len(projected_list)
    if n not in (8, 16) or g.batch != 32 * n or g.batch // (1+_paired(config)) > _ring(g, keys, config):
        raise ValueError('invalid batched DSA key_block geometry')
    norm = gamma(g, f'blk.{g.layer}.indexer.k_norm.weight')
    _append(g, [g.ctrl, norm, keys, *projected_list], 128, config, work=g.batch, panels=n)


def query(g, projected, rotated, config, *, index_start):
    """Rotate [B,4096] into [B*32,128] at the current token's compressed phase."""
    grid = g.device.compute_with_storage_grid_size()
    heads = next(h for h in (4, 2, 1) if h == 1 or g.batch*32 >= h*grid.x*grid.y)
    fast = g.batch > 32
    tile = (g.tt.float32, 4096, 4 if fast else 2)
    buffers = {0: tile, 16: tile}
    cfg = {**config, 'RAPIDTT_DSA_Q_HEADS': heads}
    if fast:
        cfg['RAPIDTT_DSA_Q_FAST'] = 1
    cfg['RAPIDTT_INDEX_FIRST'] = index_start
    buffers[8] = buffers[9] = (g.tt.uint32, 64, 1)
    program(g, 'v41_index_query', [g.ctrl, projected, rotated], work=g.batch*32//heads,
            buffers=buffers, unpack=(0,), config=cfg)
