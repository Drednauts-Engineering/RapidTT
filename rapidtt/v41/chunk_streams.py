"""What each card does with its own rows around the experts, 512 at a time.

before the experts  v41_chunk_attention_add             the attention result into H (ResidualCollapse), the experts' input normalized
after them          v41_chunk_expert_add (ROWS_FFN)    the expert sums of all cards in slot order into H, in place; the next attention input
                                        normalized, in FP32 and BF16
both                v41_chunk_gates            the mixing weights of the next collapse: projection, fold and Sinkhorn in one program

The arithmetic is the SFPU and matmul sequence of chunk_hyper_streams, hyper_gates and chunk_hyper_gates; only data movement and program boundaries
differ. chunk_router packs the experts' BF16 input from x.
"""
from . import parallel, fpu_products
from .chunk_router import rows_program

ROWS = 512          # of a card per program
SPLITS = 40

# Every core reads from the DRAM bank that is near to it, and gets work by its speed: the numbers behind it are measured.
# The endpoints of the banks on NoC 0:
#   West (x=0): b0=(0,11) b1=(0,2) b2=(0,9) b3=(0,5)
#   East (x=9): b4=(9,11) b5=(9,3) b6=(9,8) b7=(9,6)
# Cores for each bank:
#   v41_chunk_attention_add: b0:14, b1:12, b2:17, b3:13 (West=56) | b4:14, b5:13, b6:14, b7:13 (East=54)
_ATTENTION_SUM_BANKS = (
    3, 3, 1, 1, 1, 1, 5, 5, 5, 5, 5,
    3, 3, 3, 3, 3, 5, 5, 5, 7, 7, 7,
    3, 3, 3, 2, 3, 7, 7, 7, 7, 7, 7,
    3, 3, 3, 2, 2, 7, 7, 7, 7, 7, 6,
    2, 2, 2, 2, 2, 6, 6, 6, 6, 6, 6,
    2, 2, 2, 2, 2, 6, 6, 6, 6, 6, 6,
    2, 2, 2, 2, 0, 0, 6, 4, 4, 4, 4,
    0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4,
    0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4,
    1, 1, 1, 1, 1, 1, 1, 5, 5, 5, 5,
)
_ATTENTION_SUM_WEIGHTS = (
    211, 205, 225, 225, 228, 230, 199, 213, 194, 226, 243,
    222, 190, 188, 192, 222, 254, 192, 195, 164, 174, 184,
    168, 132, 132, 144, 171, 204, 164, 176, 182, 182, 193,
    249, 239, 239, 174, 179, 241, 221, 226, 210, 242, 209,
    154, 150, 149, 150, 155, 205, 174, 166, 162, 214, 196,
    162, 143, 132, 134, 147, 195, 157, 165, 176, 208, 196,
    161, 157, 155, 163, 131, 132, 194, 166, 193, 161, 188,
    224, 206, 204, 205, 206, 209, 201, 206, 202, 164, 212,
    191, 174, 185, 218, 188, 189, 190, 198, 201, 168, 172,
    213, 211, 209, 209, 209, 212, 214, 203, 207, 211, 244,
)

# The same for v41_chunk_expert_add, which only reads by NoC 0 and only writes by NoC 1.
#   v41_chunk_expert_add: b0:10, b1:11, b2:14, b3:20 (West=55) | b4:10, b5:11, b6:13, b7:21 (East=55)
_EXPERT_SUM_BANKS = (
    3, 1, 1, 1, 1, 1, 7, 5, 5, 5, 7,
    3, 3, 3, 3, 3, 3, 5, 5, 7, 7, 7,
    3, 3, 3, 3, 3, 3, 7, 7, 7, 7, 7,
    3, 3, 3, 3, 3, 3, 7, 7, 7, 7, 7,
    3, 2, 2, 2, 2, 7, 7, 7, 6, 7, 7,
    2, 2, 2, 2, 2, 7, 6, 6, 6, 6, 6,
    2, 2, 2, 2, 2, 6, 6, 6, 6, 6, 6,
    0, 0, 0, 0, 0, 0, 6, 4, 4, 4, 4,
    1, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4,
    1, 1, 1, 1, 1, 5, 5, 5, 5, 5, 5,
)
_EXPERT_SUM_WEIGHTS = (
    300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300,
    200, 200, 200, 200, 200, 100, 100, 100, 100, 200, 200,
    200, 300, 300, 300, 300, 300, 200, 200, 200, 200, 300,
    500, 500, 500, 500, 500, 500, 400, 400, 400, 400, 400,
    300, 300, 200, 200, 200, 300, 300, 300, 300, 400, 400,
    400, 400, 400, 400, 400, 500, 300, 300, 400, 400, 400,
    700, 700, 700, 700, 700, 800, 600, 600, 600, 600, 700,
    600, 600, 500, 500, 500, 500, 400, 500, 500, 500, 600,
    800, 800, 800, 800, 800, 800, 700, 700, 700, 700, 700,
    800, 900, 800, 800, 800, 800, 900, 900, 900, 900, 900,
)


def _weighted_partition(total, weights):
    """Exact min-max greedy integer partition minimizing max_i (count_i / weight_i)."""
    n = len(weights)
    counts = [0] * n
    for _ in range(total):
        k = min(range(n), key=lambda i: ((counts[i] + 1) / weights[i], counts[i], i))
        counts[k] += 1
    starts = []
    acc = 0
    for c in counts:
        starts.append(acc)
        acc += c
    assert acc == total
    return starts, counts


def _bank2d_partition(rows, of_experts):
    """Zero-wrap +y 2D DRAM bank-local partition calibrated from silicon per-core profiles."""
    per_bank = rows // 8
    bank_map = _EXPERT_SUM_BANKS if of_experts else _ATTENTION_SUM_BANKS
    weights = _EXPERT_SUM_WEIGHTS if of_experts else _ATTENTION_SUM_WEIGHTS
    starts = [0] * 110
    counts = [0] * 110
    banks = list(bank_map)
    seen_cores = 0
    for b_id in range(8):
        cs = [cid for cid in range(110) if bank_map[cid] == b_id]
        seen_cores += len(cs)
        ws = [weights[cid] for cid in cs]
        st, cn = _weighted_partition(per_bank, ws)
        for core_id, s, c in zip(cs, st, cn):
            starts[core_id] = s
            counts[core_id] = c
    assert seen_cores == 110 and sum(counts) == rows
    return starts, counts, banks


def hc_weights(g, name):
    key = ('vec_mfpu', name)
    if key not in g.weights:
        g.weights[key] = g.const(fpu_products._pages(g.dev.weight(name)))
    return g.weights[key]


def _rows(g, t, row0, gamma, *, hmid=None, ep=None):
    """512 rows from row0, with the norm weights gamma. hmid: where H goes before the experts. ep: dict(y, reply), the sums
    of the experts and of the shared expert, after them."""
    from .chunk_matrix import mailbox
    tt = g.tt
    fp, bf, u = tt.float32, tt.bfloat16, tt.uint32
    m = t.h.shape[0]
    if row0 % 32 or row0 + ROWS > m or tuple(t.sumsq.shape) != (m, 64) or (ep is None) == (hmid is None):
        raise ValueError('invalid NEP row-program geometry')
    cfg = {'ROWS_FFN': 1} if ep else {}
    if ep and t.act.buffer_page_size() == 2048:
        cfg['ROWS_ACT_PAGED'] = 1
    last = [t.h]*3+[ep['y'], ep['reply']] if ep else [t.h]*5       # H stands in for what a program does not use
    tensors = [t.h, t.y, t.gates_in, t.x, t.act, t.sumsq, t.h if ep else hmid, gamma, parallel._slab(g), *last, mailbox(g)]
    starts, counts, banks = _bank2d_partition(ROWS, of_experts=bool(ep))
    # Circular buffers (v41_chunk_attention_add: 643 KiB, v41_chunk_expert_add: 774 KiB, of 1,007 KiB):
    #   cb0 (cb_in): 64 or 32, cb1 (cb_sums): 4, cb2 (cb_row): 40 (two rows),
    #   cb3 (cb_stage): 1, cb5 (cb_gamma): 20 KB mcast, cb6 (cb_x_in): 16, cb7 (cb_gamma_t): 8,
    #   cb17 (cb_bf): 32 (full row), cb18 (cb_x): 16 (full row), cb19 (cb_act): 16 (full row).
    rows_program(g, 'v41_chunk_expert_add' if ep else 'v41_chunk_attention_add', tensors,
                data=[(s, c, b) for s, c, b in zip(starts, counts, banks)],
                math=[(c,) for c in counts],
                args=(row0, ROWS, 0), config=cfg, unpack=(0, 1, 2, 6, 7, 21),
                buffers={0: (fp, 4096, 64 if ep else 32), 1: (fp, 4096, 4), 2: (fp, 4096, 40),
                         3: (u, 4096, 1), 5: (u, 20480, 1),
                         6: (fp, 4096, 16), 7: (fp, 4096, 8),
                         16: (fp, 4096, 32 if ep else 8), 17: (bf, 2048, 32),
                         18: (fp, 4096, 16), 19: (bf, 2048, 16),
                         20: (fp, 4096, 2), 21: (fp, 4096, 1)})


def _hc(g, t, row0, prefix_hc):
    """Matmul -> in-L1 cb16 -> barrier + multicast -> L1 fold + Sinkhorn, in one program."""
    from .chunk_matrix import mailbox
    tt = g.tt
    fp, bf, u = tt.float32, tt.bfloat16, tt.uint32
    if tuple(t.partials.shape) != (ROWS // 32 * SPLITS, 1024):
        raise ValueError('partials must hold one 512-row superpanel')
    slab = parallel._slab(g)
    w = hc_weights(g, prefix_hc + 'fn.weight')
    panels = ROWS // 32
    # Cores beside each other in a row share a part of the inputs, so one multicast brings them the weights:
    #   s=0..29:  3 cores/split at (3*(s//10) + 0..2, s%10) -> 1 hw mcast (num_dests=2), j1=(6,5,5)
    #   s=30..39: 2 cores/split at (9..10, s-30)            -> 1-hop unicast, j1=(6,6)
    #   The 40 cores that take a tile of others are among those with 5: so 90 cores have 6 tiles and 20 have 5.
    data_mm = [None] * 110
    math_mm = [None] * 110
    j5_cids = []
    for s in range(30):
        row = s % 10
        bx = (s // 10) * 3
        for grp in range(3):
            cid = row * 11 + bx + grp
            j1 = len(range(grp, 16, 3))
            data_mm[cid] = (s, grp, 3, j1, 0, 0, 0)
            math_mm[cid] = (j1, 0)
            if j1 == 5:
                j5_cids.append(cid)
    donors = []
    for s in range(30, SPLITS):
        row = s - 30
        for grp in range(2):
            cid = row * 11 + 9 + grp
            data_mm[cid] = (s, grp, 2, 6, 0, 0, 0)
            math_mm[cid] = (6, 0)
            donors.append((s, grp + 12))
            donors.append((s, grp + 14))
    assert len(j5_cids) == 60 and len(donors) == 40
    for cid, (s2, p2) in zip(j5_cids[20:], donors):
        s1, p1f, p1s, j1, _, _, _ = data_mm[cid]
        data_mm[cid] = (s1, p1f, p1s, j1, s2, p2, 1)
        math_mm[cid] = (j1, 1)
    if sum(a + b for a, b in math_mm) != panels * SPLITS:
        raise AssertionError('HC split assignment does not cover every panel')

    # Build exact (panel, split) -> (owner_core, cb16_slot) map directly from Phase-1 schedule:
    # TRISC packs even primary panels (k=0,2,4 -> slot 0..cnt_e-1), odd primary panels
    # (k=1,3,5 -> slot cnt_e..j1-1), then donor panel (if j2 -> slot j1).
    owner_map = {}
    for cid, (s1, p1_first, p1_step, j1, s2, p2, j2) in enumerate(data_mm):
        if j1 > 6 or j1 + j2 > 8:
            raise AssertionError(f'HC core {cid} exceeds cb16 capacity: j1={j1}, j2={j2}')
        cnt_e = (j1 + 1) >> 1
        for k in range(j1):
            p = p1_first + k * p1_step
            slot = (k >> 1) if (k & 1) == 0 else (cnt_e + (k >> 1))
            if (p, s1) in owner_map:
                raise AssertionError(f'duplicate HC owner for panel={p}, split={s1}')
            owner_map[(p, s1)] = (cid, slot)
        if j2:
            if (p2, s2) in owner_map:
                raise AssertionError(f'duplicate HC donor owner for panel={p2}, split={s2}')
            owner_map[(p2, s2)] = (cid, j1)
    if len(owner_map) != panels * SPLITS:
        raise AssertionError('HC owner_map incomplete')

    # Build split-level W multicast roots (40 roots read 0.96 MB vs 3.60 MB across 150 DRAM reads!)
    primary_by_s = [[] for _ in range(SPLITS)]
    donor_by_s = [[] for _ in range(SPLITS)]
    for cid, (s1, p1_first, p1_step, j1, s2, p2, j2) in enumerate(data_mm):
        if j1:
            primary_by_s[s1].append(cid)
        if j2:
            donor_by_s[s2].append(cid)
    w_npeers = [0] * 110
    w_peers = [[0] * 5 for _ in range(110)]
    for s in range(SPLITS):
        cands = sorted(primary_by_s[s])
        if not cands:
            raise AssertionError(f'no primary W root for split {s}')
        xs = [c % 11 for c in cands]
        lo_x, hi_x = min(xs), max(xs)
        # Match NoC direction: x < 6 uses NoC1 (hi->lo, root=hi_x); x >= 6 uses NoC0 (lo->hi, root=lo_x).
        root = max(cands) if lo_x < 6 else min(cands)
        assert all((c // 11) == (root // 11) and ((c % 11) < 6) == (lo_x < 6) for c in cands)
        peers = [c for c in cands if c != root]
        w_npeers[root] = (lo_x << 16) | (hi_x << 8) | len(peers)
        for idx, pc in enumerate(peers):
            w_peers[root][idx] = pc

    # Phase 2: 16-row-face balanced assignment (max 6 rows vs 8 rows, ZERO face crossings!).
    # There are 32 faces: 18 faces x 3c x (6,5,5)r = 54c (288r) + 14 faces x 4c x (4,4,4,4)r = 56c (224r).
    # Assign 6-row & 5-row cores to fastest Phase-1 cores (5+0 first, then 6+0); all 40 donor cores get 4r!
    r_start = [0] * 110
    r_cnt = [0] * 110
    six_r, five_r, four_r = [], [], []
    for f_idx in range(32):
        base = f_idx * 16
        if f_idx < 18:
            six_r.append((base, 6))
            five_r.append((base + 6, 5))
            five_r.append((base + 11, 5))
        else:
            for off in (0, 4, 8, 12):
                four_r.append((base + off, 4))
    assert len(six_r) == 18 and len(five_r) == 36 and len(four_r) == 56
    # Fastest Phase-1 first: (j2, j1, cid) ascending -> 5+0 (22c), 6+0 (48c), 5+1 (38c), 6+1 (2c).
    fast_order = sorted(range(110), key=lambda c: (data_mm[c][3] + data_mm[c][6], data_mm[c][6], c))
    tasks = six_r + five_r + four_r
    assert len(tasks) == 110
    for cid, (rs, rc) in zip(fast_order, tasks):
        r_start[cid] = rs
        r_cnt[cid] = rc

    data_fused = []
    math_fused = []
    for cid in range(110):
        rs, rc = r_start[cid], r_cnt[cid]
        p = rs // 32
        assert rc and (rs + rc - 1) // 32 == p and ((rs % 32) // 16) == (((rs + rc - 1) % 32) // 16)
        packed = []
        for k in range(0, SPLITS, 2):
            c0, sl0 = owner_map[(p, k)]
            c1, sl1 = owner_map[(p, k + 1)]
            packed.append((((c1 << 4) | sl1) << 16) | ((c0 << 4) | sl0))
        data_fused.append((*data_mm[cid], rs, rc, *packed, w_npeers[cid], *w_peers[cid]))
        math_fused.append((*math_mm[cid], rc))

    rows_program(g, 'v41_chunk_gates',
                [w, t.sumsq, slab, g.input(prefix_hc + 'scale.weight'),
                 g.input(prefix_hc + 'base.weight'), t.gates_out, mailbox(g)],
                data=data_fused, math=math_fused,
                args=(row0, ROWS),
                buffers={0: (bf, 2048, 32), 1: (bf, 2048, 16), 3: (bf, 2048, 96),
                         4: (bf, 2048, 32), 5: (bf, 2048, 16),
                         8: (fp, 4096, 5), 9: (fp, 4096, 5), 10: (fp, 4096, 4), 11: (u, 4096, 1),
                         16: (fp, 4096, 8), 18: (fp, 4096, 2), 19: (fp, 4096, 6)},
                unpack=(8, 9, 10))


def postattn(g, t, row0, prefix, hmid):
    """t: NS(h, y, gates_in=attn gates, x, act, sumsq, gates_out=FFN gates, partials)."""
    _rows(g, t, row0, g.input(prefix + 'ffn_norm.weight'), hmid=hmid)
    _hc(g, t, row0, prefix + 'hc_ffn_')


def postffn(g, t, ep, row0, prefix_next):
    """t: NS(h=H_mid in / H_out in place, y, gates_in=FFN gates, x=x_attn out,
    act=BF16 attention input, sumsq, gates_out=next attn gates, partials)."""
    _rows(g, t, row0, g.input(prefix_next + 'attn_norm.weight'), ep=ep)
    _hc(g, t, row0, prefix_next + 'hc_attn_')
