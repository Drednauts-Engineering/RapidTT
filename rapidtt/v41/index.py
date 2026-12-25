"""Records, keys and the ranking, on the hub of the rank that has the layer.

parallel.py sends the results to the other cards and computes the heads. TT traces own
the row controls, KV and selection state. Projection edges are FP32 row pages;
the records and the keys of the index are stored in the official formats.
"""
from ..kernel_files import KERNELS
from ..spec import MODEL
from .graph import _source, _backing, _panel_args
from .kv_plan import page_table, plane_rows

# The scans of the chunked prefill include kernels of the steps. Their versions are among its defines.
INCLUDES = {'v41_chunk_index_score': ('v41_chunk_index_score_fused', 'v41_index_score_compute'),
            'v41_chunk_index_top': ('v41_chunk_index_cutoff', 'v41_index_top_io', 'v41_index_top_compute', 'v41_index_select_compute'),
            'v41_chunk_index_best': ('v41_index_select_compute',)}


def program(g, name, tensors, *, work, buffers, config=None, args=(), unpack=(), alias=None, cells=None):
    """One reader, compute kernel and writer on the same round-robin tasks. cells: the cores for it, one for each task or fewer. Then this gives what append() takes, for a launch with
    something else."""
    tt = g.tt
    if not 0 < work <= 0x7fffffff or not tensors or not buffers or not set(unpack) <= buffers.keys():
        raise ValueError(f'invalid work or circular buffers for {name}')
    cfg_map = dict(config or {})
    if name in INCLUDES:
        for i, source in enumerate(('v41_chunk_index_panel', *INCLUDES[name])):
            cfg_map[f'INDEX_DEP_{i}'] = _source(source)[1]
    alias_map = alias or {}
    grid = g.device.compute_with_storage_grid_size()
    gx = min(work, grid.x)
    gy = min((work+gx-1)//gx, grid.y)
    split = (getattr(g,'qb_tree',None) and name=='v41_index_top' and cfg_map.get('RAPIDTT_TREE_ROOT')
             and cfg_map.get('RAPIDTT_TREE_KEYS'))
    y = 8 if split else 0
    if split and (gy!=1 or work!=g.batch):
        raise ValueError('expected a single final key root per row')
    beside = bool(cells)
    if beside:
        cells = cells[:work]
        cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(*c), tt.CoreCoord(*c)) for c in cells])
    else:
        cells = [(i%gx, y+i//gx) for i in range(gx*gy)]
        cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, y), tt.CoreCoord(gx-1, y+gy-1))])
    data, math = tt.RuntimeArgs(), tt.RuntimeArgs()
    workers = len(cells)
    from .l1_gammas import Gamma
    params = [t.code if isinstance(t,Gamma) else t.buffer_address() for t in tensors] + list(args)
    if any(isinstance(t,Gamma) for t in tensors):
        if name not in ('v41_hyper_streams','v41_attention_inputs','v41_compressor'):
            raise ValueError('no L1 gamma reader')
        cfg_map['HOT_GAMMA'] = 1
        tensors = [g.weights['gammas.bank'] if isinstance(t,Gamma) else t for t in tensors]
    accessor = tt.TensorAccessorArgs(_backing(tensors[0]))
    io_defs, io_kwargs = [], {}
    if (getattr(g, 'chunk_paged', False) and gx == 11 and y == 0 and
            name in ('v41_chunk_records_expand', 'v41_index_score', 'v41_chunk_index_score', 'v41_chunk_index_best', 'v41_chunk_index_top', 'v41_index_top', 'v41_index_blocks',
                     'v41_attention_inputs', 'v41_compressor', 'v41_index_keys', 'v41_index_query')):
        # Send one pointer table per RISC instead of up to 110 copies per launch.
        io_defs, io_kwargs = _panel_args(accessor, workers, work, params)
    for i, (cx, cy) in enumerate(cells):
        if not io_kwargs:
            data[cx][cy] = [i, workers, work] + params
        math[cx][cy] = [(work+workers-1-i)//workers]

    defs = [(key, str(value)) for key, value in cfg_map.items()]

    def kernel(suffix, cfg, rt, static, side=0):
        path, rev = _source(name+suffix)
        extra, kwargs = (io_defs, io_kwargs) if suffix == '_io' else ([], {})
        return tt.KernelDescriptor(kernel_source=path, core_ranges=cores,
            compile_time_args=static, runtime_args=rt, config=cfg,
            compiler_include_paths=[str(KERNELS)],
            defines=[('GRAPH_REV', rev), ('GRAPH_SIDE', str(side)), *defs, *extra], **kwargs)

    access = accessor.get_compile_time_args()
    fidelity = tt.MathFidelity.HiFi2 if cfg_map.get('RAPIDTT_BFP_PHASE') == 2 else tt.MathFidelity.HiFi4
    cfg = tt.ComputeConfigDescriptor(math_fidelity=fidelity,
                                     fp32_dest_acc_en=True, math_approx_mode=False)
    if unpack:
        mode = tt.UnpackToDestMode
        cfg.unpack_to_dest_mode = [mode.UnpackToDestFp32 if i in unpack else mode.Default for i in range(64)]
    kernels = [kernel('_io', tt.ReaderConfigDescriptor(), data, access),
               kernel('_io', tt.WriterConfigDescriptor(), data, access, 1),
               kernel('_compute', cfg, math, [])]
    cbs = [tt.CBDescriptor(size*n, cores,
           [tt.CBFormatDescriptor(i, dtype, size)] +
           ([tt.CBFormatDescriptor(alias_map[i], dtype, size)] if i in alias_map else []))
           for i, (dtype, size, n) in buffers.items()]
    desc = tt.ProgramDescriptor(kernels=kernels, cbs=cbs)
    if split:
        from .l1_slab import combine
        combine(g,g.qb_tree,(list(tensors),desc))
        del g.qb_tree
    elif beside:
        return list(tensors),desc
    else:
        g.append(tt.generic_op,list(tensors),desc)


def _index(g, spec, x, qr, latent, selected, scan=None):
    from .index_blocks import candidates
    from .compressor import key, query
    from .index_score import score
    from .index_top import top512
    from .row_products import linear as project

    base = f'blk.{g.layer}.indexer.'
    look = MODEL.layers[spec.layer].mixer.lookup
    if latent is not None:
        # Only the refresh of the tiles reads these FP32 keys, so a short ring has them.
        keys = g.cache(f'attn.keys.{spec.source}', spec.key_rows, spec.key_words)
        projected = g.temp('attn.key', g.batch, look.dim)
        g.linear(latent, base+'attn_k.weight', projected)
        key(g, projected, keys, spec.key_config)
    projected = g.temp('attn.query', g.batch, look.heads*look.dim)
    rotated = g.temp('dsa.rotated', g.batch*look.heads, look.dim)
    weights = g.temp('attn.weights', g.batch, look.heads)
    # Only these query temporaries can be left undefined before the first
    # ranking; the K append above is unconditional.
    def gates():
        project(g, x, base+'proj.weight', weights, index_start=look.ranked_from)
    finish, g.tp_index_finish = getattr(g, 'tp_index_finish', None), None
    if finish:                                  # the other cards compute most of the queries (index_quarters.query_start)
        finish(projected, gates)
    else:
        project(g, qr, base+'attn_q_b.weight', projected, index_start=look.ranked_from)
        gates()
    query(g, projected, rotated, spec.config, index_start=look.ranked_from)

    tiles = g.cache(f'attn.tiles.{spec.source}', *spec.tiles_shape)
    if latent is not None:
        from .index_keys import append
        append(g, keys, tiles, spec.key_config)
    if g.index_scan == 'short':
        # L20 nominates no sparse blocks below 16K. Its rerankers read
        # that same packed chronological plane, including the live tail.
        scores = g.temp('tp.2048', g.batch, 2048)
        score(g, rotated, weights, tiles, scores, spec.config, 'short')
        top512(g, scores, selected, spec.config, 'short')
    elif look.candidates:
        # L20 scores the full prefix. Each later decoder lookup has a new Q,
        # but only the blocks nominated by the same physical query row at L20.
        blocks = g.locals['attn.blocks']
        scores = g.temp('attn.subscores', g.batch*(look.candidates.records//2048), 2048)
        # A replay owns one L20 block list for all four later queries.
        # First reranker constructs compact BFP8 planes just once.
        if 'tp.rerank' not in g.locals:
            packed = g.temp('tp.rerank', g.batch*2048, 272)
            tensors = [g.ctrl, tiles, blocks, packed]
            paged = 'RAPIDTT_PAGED_KV' in spec.config
            if paged:
                tensors.append(page_table(g))
            g.op('v41_index_blocks_keys', tensors, work=g.batch*512,
                 scratch=6656 if paged else 5504, dual=True, defines=spec.config)
        score(g, rotated, weights, g.locals['tp.rerank'], scores, spec.config, 'subset', blocks=blocks)
        top512(g, scores, selected, spec.config, 'subset', remap=blocks)
    elif scan is not None:
        from .index_quarters import full
        full(scan,spec,tiles)
    else:
        # A buffer for each length of prefix: the only host ranks both.
        scores = g.temp('attn.scores.paired' if spec.paired else 'attn.scores', g.batch*(spec.capacity//2048), 2048)
        score(g, rotated, weights, tiles, scores, spec.config, 'full')
        top512(g, scores, selected, spec.config, 'full')
        if spec.layer in MODEL.nominators:
            g.locals['attn.blocks'] = candidates(g, scores, spec.config)


def _prefix(g, spec, x, qr, activation, scan=None):
    """Owner only: publish carries, compressed records, keys and ordered IDs."""
    from .compressor import compress
    from .compressor_inputs import linear, linear2
    if spec.source is None:
        spec.check_pages(g.pages, g.locals)
        return [], False
    base = f'blk.{g.layer}.attn_'
    values = g.cache(f'attn.global.{spec.source}', plane_rows(spec.capacity), spec.value_words)
    if 'RAPIDTT_PAGED_KV' in spec.config:
        page_table(g)
    selected = g.temp('attn.selected', g.batch, MODEL.index.keep)
    latent = None
    if g.layer == spec.source and spec.paired:
        # AT006: one joined stream computes value and gate on
        # parallel stripe halves into a [value; gate] buffer.
        joined = g.temp('attn.rawgate', g.batch*2, MODEL.attention.kv_dim)
        linear2(g, activation, base+'compressor_kv.weight', base+'compressor_gate.weight', joined)
        latent = compress(g, joined, values, spec.config)
    elif g.layer == spec.source:
        raw = g.temp('attn.latent', g.batch, MODEL.attention.kv_dim)
        linear(g, activation, base+'compressor_kv.weight', raw)
        latent = compress(g, raw, values, spec.config)
    if spec.lookup:
        _index(g, spec, x, qr, latent, selected, scan)
    spec.check_pages(g.pages, g.locals)
    # AT002: a non-lookup layer reuses its selector leader's selection and
    # gathered global panels, but only if that leader ran earlier in this
    # same graph build (standalone member layers gather in full).
    reuse = not spec.lookup and spec.selector in g._dsa_leaders
    if spec.lookup:
        g._dsa_leaders.add(spec.selector)
    return [values, selected], reuse
