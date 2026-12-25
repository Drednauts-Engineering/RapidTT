"""Exact long-context top-512. Reduce scores first, then stable ID priorities.

Both data movers have work in the first and the third phase, and the cutoff of the second one goes out while these run. So
CB 8 and 9 have room for 32 entries: NCRISC never waits to push one, with up to 16 leaves.
"""
from ..spec import LAYOUT, MODEL
from ..spec.kernels import choose
from .graph import _source
from .index import program
from .kv_plan import LONG_CONTEXT


_GROUP = 64  # One SFPU strip of four 16-word rows.
_TOP = MODEL.index.keep
_SUBSET = MODEL.candidates.records  # Keys of the nominated blocks.


def top512(g, scores, selected, config, mode, *, remap=None):
    """Subset IDs are compact until index_blocks.remap. Full IDs are absolute."""
    prefix = int(config['RAPIDTT_ATTN_PREFIX'])
    blocks = LONG_CONTEXT//MODEL.candidates.block
    layouts = {'full': (0, prefix), 'subset': (1, _SUBSET), 'blocks': (2, blocks)}
    if 'RAPIDTT_QUARTER' in config:
        layouts = {'full': (0, prefix//LAYOUT.shards)}
    elif mode == 'short':
        layouts = {'short': (0, 2048)}
    elif mode == 'merge':
        layouts = {'merge': (4, LAYOUT.shards*_TOP)}
    kind, width = layouts.get(mode, (-1, 0))
    if (int(config['RAPIDTT_ATTN_CONTEXT']) != LONG_CONTEXT or not width or
            prefix not in (LONG_CONTEXT, LONG_CONTEXT//2) or
            (mode not in ('full', 'merge', 'short') and prefix != LONG_CONTEXT) or
            width % 2048 or tuple(scores.shape) != (g.batch * (width//2048), 2048) or
            tuple(selected.shape) != (g.batch, _TOP)):
        raise ValueError('invalid long DSA selector geometry')

    u32 = g.tt.uint32
    # v41_index_top_compute includes the short selector's SFPU helpers.
    shared_rev = _source('v41_index_select_compute')[1]
    grid = g.device.compute_with_storage_grid_size()
    kernel = choose('index.top', mode=mode, rows=g.batch, pages=width//2048, beside=bool(getattr(g, 'qb_tree', None)))
    if kernel == 'fused':
        # Single-launch fused L1-tree + Zero-Sort Pass 1. Eliminates up to 10
        # intermediate program launches, 5 no-op screening passes when n <= 32768,
        # DRAM round-trips of maxima/planes/cutoffs, and all Pass-1 SFPU sorts.
        from .attention_heads import signals
        from .chunk_views import View
        buffers = {0: (u32, 4096, 4), 8: (u32, 64, 4), 9: (u32, 64, 4),
                   10: (u32, 64, 2), 16: (u32, 4096, 2),
                   20: (u32, 32768, 1), 21: (u32, 49152, 1)}
        defines = {**config, 'RAPIDTT_TREE_SELECT_REV': shared_rev,
                   'RAPIDTT_TREE_FUSED': 1, 'RAPIDTT_TREE_GX': grid.x,
                   'RAPIDTT_TREE_LEAF': 1, 'RAPIDTT_TREE_ROOT': 1,
                   'RAPIDTT_TREE_KEYS': 0, 'RAPIDTT_TREE_GROUP': _GROUP,
                   'RAPIDTT_TREE_SUMMARY': 0, 'RAPIDTT_TREE_MAP': 0,
                   'RAPIDTT_TREE_RETIRED': 0}
        if mode == 'blocks':
            defines['RAPIDTT_TREE_BLOCKS'] = 1
        pages = width//2048
        for first, rows in ((0, g.batch),) if g.batch <= 6 else ((0, 4), (4, g.batch-4)):
            # The scores of the later rows begin in the first bank again. Controls and results count from the first row of all.
            some = View(scores, rows*pages, 2048, u32, 8192, first*pages*8192) if first else scores
            program(g, 'v41_index_top', [g.ctrl, some, selected, signals(g)], work=rows*16,
                    buffers=buffers, config=defines, args=(g.slots, pages, first), unpack=(0,))
        return
    if kernel == 'short':
        # Single-launch cooperative L1 tournament + direct CB 20 SFPU-bitmask Zero-Sort Pass 1.
        # The mailbox of the prefill carries its signals; v41_index_top_io leaves every byte of it at 0.
        from .chunk_matrix import mailbox
        num_leaves = width // 2048
        work = g.batch * num_leaves
        gx = min(work, grid.x)
        gy = min((work + gx - 1) // gx, grid.y)
        workers = gx * gy
        max_leaves = (work + workers - 1) // workers
        max_owned = (g.batch + workers - 1) // workers
        p1_stride = 2112  # 528 u32s (64B-aligned) per leaf slot
        # CB 20: raw leaves (8192*max_leaves) + cutoffs (64*max_leaves) + batched ctrl_nc (64*max_leaves) + ctrl_own (64*max_owned)
        cb20_bytes = max_leaves * 8192 + max_leaves * 64 + max_leaves * 64 + max_owned * 64
        # CB 21: owner sorted tiles + owner P1 packets + 2x send buffers + sel + cutoff_out
        cb21_bytes = (max_owned * num_leaves * (2048 + p1_stride) +
                      2 * p1_stride + max_owned * 2048 + max_owned * 64)
        buffers = {
            0: (u32, 4096, 1),   # 4 KB format anchor for compute_kernel_hw_startup(0, 16) / copy_init(0)
            8: (u32, 64, 32),    # depth 32 >= 2*max_leaves -> non-blocking NCRISC->BRISC pushes
            9: (u32, 64, 32),    # depth 32 >= 2*max_leaves -> non-blocking NCRISC->TRISC pushes
            16: (u32, 4096, 4),  # depth-4 pipelined output tiles
            20: (u32, cb20_bytes, 1),
            21: (u32, cb21_bytes, 1),
        }
        defines = {
            **config,
            'RAPIDTT_TREE_SELECT_REV': shared_rev,
            'RAPIDTT_TREE_SHORT_L1': 1,
            'RAPIDTT_TREE_GX': gx,
            'RAPIDTT_TREE_LEAVES': num_leaves,
            'RAPIDTT_TREE_MAX_LEAVES': max_leaves,
            'RAPIDTT_TREE_MAX_OWNED': max_owned,
            'RAPIDTT_TREE_LEAF': 1,
            'RAPIDTT_TREE_ROOT': 0,
            'RAPIDTT_TREE_KEYS': 0,
            'RAPIDTT_TREE_GROUP': _GROUP,
            'RAPIDTT_TREE_SUMMARY': 0,
            'RAPIDTT_TREE_MAP': 0,
            'RAPIDTT_TREE_RETIRED': 0,
        }
        if mode == 'subset':
            defines['RAPIDTT_TREE_SUBSET'] = 1
        # The subset bridge selects mode 1 statically. Short trees with
        # more than one panel disable the row-31 gate using mode 4.
        program(g, 'v41_index_top', [g.ctrl, scores, selected, mailbox(g)], work=work,
                buffers=buffers, config=defines,
                args=(0 if g.batch == 32 else 4, g.slots, g.batch), unpack=(0,))
        if remap is not None:
            from . import index_blocks
            index_blocks.remap(g, selected, remap, config)
        return

    # The largest remaining sort is the 128K block plane, not the 1M prefix.
    pages = blocks//2048
    planes = (g.temp('dsa.tree.even', g.batch*pages, _TOP),
              g.temp('dsa.tree.odd', g.batch*(pages//4), _TOP))
    cutoff = g.temp('dsa.tree.cutoff', g.batch, 64)

    def level(src, dst, layout, nodes, span, children, *, keys=False, summary=False, groups=None):
        leaf, root = children == 0, nodes == 1
        tensors = [g.ctrl, src, dst]
        if keys and leaf:
            tensors.append(cutoff)
        meta_bytes = 64
        mapped = groups is not None and (leaf or (root and keys))
        if mapped:
            tensors.append(groups)
            meta_bytes += (2048//_GROUP if leaf else _TOP)*4
        lookup = remap is not None and root and keys
        if lookup:
            if mapped or mode not in ('subset', 'merge') or tuple(remap.shape) != (g.batch, 2048):
                raise ValueError('invalid stable index mapping')
            tensors.append(remap)
            meta_bytes += 8192
        tiles = 3 if keys and leaf else 2
        buffers = {0: (u32, 4096, 2*tiles), 8: (u32, meta_bytes, 2),
                   9: (u32, 64, 2), 16: (u32, 4096, 2)}
        defines = {**config, 'RAPIDTT_TREE_SELECT_REV': shared_rev,
                   'RAPIDTT_TREE_LEAF': int(leaf), 'RAPIDTT_TREE_ROOT': int(root),
                   'RAPIDTT_TREE_KEYS': int(keys), 'RAPIDTT_TREE_GROUP': _GROUP,
                   'RAPIDTT_TREE_SUMMARY': int(summary), 'RAPIDTT_TREE_MAP': int(mapped),
                   'RAPIDTT_TREE_RETIRED': int(leaf and keys and mode == 'blocks')}
        if lookup:
            defines['RAPIDTT_TREE_JOIN'] = 1 if mode == 'merge' else MODEL.candidates.block
        program(g, 'v41_index_top', tensors, work=g.batch*nodes, buffers=buffers,
                config=defines, args=(g.slots, layout, nodes, span, children), unpack=(0,))

    def reduce(source, result, layout, count, groups=None):
        for keys, output in enumerate((cutoff, result)):
            src, span, children, plane = source, 2048, 0, 0
            nodes = count//span
            while True:
                dst = output if nodes == 1 else planes[plane]
                level(src, dst, layout, nodes, span, children, keys=keys, groups=groups)
                if nodes == 1:
                    break
                src, plane, span = dst, 1-plane, span*4
                children, nodes = nodes, (nodes+3)//4

    if mode == 'full':
        maxima = g.temp('dsa.tree.maxima', g.batch*(LONG_CONTEXT//_GROUP//2048), 2048)
        groups = g.temp('dsa.tree.groups', g.batch, _TOP)
        level(scores, maxima, 3, width//2048, 2048, 0, summary=True)
        reduce(maxima, groups, 3, width//_GROUP)
        reduce(scores, selected, kind, _GROUP*_TOP, groups)
    else:
        reduce(scores, selected, kind, width)
