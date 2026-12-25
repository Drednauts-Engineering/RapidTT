"""Native Q_a and KV RMSNorm, query RoPE, and inverse RoPE on tiled PV."""
from .index import program
from .l1_gammas import gamma


def _rotate(g, aux, src, dst, config, *, inverse, args=()):
    tt = g.tt
    buffers = {0: (tt.float32, 4096, 2),
               16: (tt.bfloat16, 2048, 2) if inverse else (tt.float32, 4096, 2)}
    if inverse:
        buffers[8] = (tt.uint32, 64, 2)
    heads = 32 if 'DRAFT_CARD' in config else 16 if 'RAPIDTT_TP' in config else 64
    program(g, 'v41_rope', [aux, src, dst], work=g.batch*heads, buffers=buffers,
            config={**config, 'RAPIDTT_DSA_INVERSE': int(inverse)},
            args=[g.slots, *args] if inverse else (), unpack=(0,))


def prepare(g, merged, q, qr, window, config, *, kv_norm=None, fan=None, offset=0, seed=False, cells=None, tells=()):
    """Append one KV page per row. fan: also write them and the phases of the queries into a packet, `offset` pages behind its
    start. seed: merged has only the KV projection (DSpark). cells: the cores for it, one for each of its two tasks of a row. Then this gives what append() takes, for the
    launch that sends the packet, and tells is Direct.maker() of each way on which it leaves."""
    tt = g.tt
    prefix = f'blk.{g.layer}.attn_'
    if seed:
        config = {**config, 'RAPIDTT_DSA_SEED': 1}
    # Each Q_a task shares its interleaved phase and inverse RMS across the
    # heads. Only lookup layers also need Q_a with its learned gamma applied.
    coeffs = g.temp('dsa.q_coeffs', g.batch, 128)
    tensors = [g.ctrl, merged, gamma(g, kv_norm or prefix+'kv_a_norm.weight'), window, coeffs]
    lookup = int(qr is not None)
    if lookup:
        tensors.extend([gamma(g, prefix+'q_a_norm.weight'), qr])
    if fan is not None:
        config = {**config, 'RAPIDTT_TP': '1'}
        tensors.append(fan)
    # Dual-NoC: alias CB0->CB1 so NCRISC (NoC0) and BRISC (NoC1) split DRAM/L1
    # reads 50/50 with zero cross-RISC CB8 metadata hop.
    if cells:                                       # the word that every core adds one to when its records are in the packet, and on which cores that send
        (at, *_), cores = tells[0], [xy for _, *xy in tells]
        config = {**config, 'RAPIDTT_DSA_TELLS': sum(map(len, cores))//2}
    op = program(g, 'v41_attention_inputs', tensors, work=g.batch*(1 if seed else 2),
                 buffers={0: (tt.float32, 4096, 2+lookup), 8: (tt.uint32, 64, 1),
                          9: (tt.uint32, 64, 1), 16: (tt.float32, 4096, 1+lookup)},
                 config={**config, 'RAPIDTT_DSA_QR': lookup, 'RAPIDTT_DUAL_NOC': 1},
                 args=[g.slots, offset, *([at, *(v for xy in cores for v in xy)] if cells else ())] if fan is not None else [g.slots],
                 unpack=(0,), alias={0: 1}, cells=cells)
    if cells:
        return op
    if q is not None:
        _rotate(g, coeffs, merged, q, config, inverse=False)
    return coeffs


def prepare_batch(g, merged, qr, window, config, *, fan, panel_pages):
    """The same for the 16 panels of a block in one launch on all 110 cores, for as many packets.

    Core (0,0) reads the norms of the keys and values (and of the queries) once and multicasts them into CB 10, by the
    mailbox of chunk_matrix. A row's keys, values and queries are one read of 7 KiB. qr: also the queries of a lookup.
    """
    from . import chunk_matrix
    tt = g.tt
    rows = g.batch
    prefix = f'blk.{g.layer}.attn_'
    coeffs = g.temp('dsa.q_coeffs', rows, 128)
    tensors = [g.ctrl, merged, gamma(g, prefix+'kv_a_norm.weight'), window, coeffs]
    lookup = int(qr is not None)
    if lookup:
        tensors.extend([gamma(g, prefix+'q_a_norm.weight'), qr])
    tensors.extend([fan, chunk_matrix.mailbox(g)])
    out_tiles = 3 if lookup else 1
    buffers = {
        0: (tt.float32, 4096, 4),              # double-buffered 2-tile [phase|q_x|kv_x]
        8: (tt.uint32, 64, 4),                 # double/quad-buffered ctrl (pos, slot)
        10: (tt.float32, 4096, 1 + 2*lookup),  # core-resident multicast kvnorm (+ qnorm)
        16: (tt.float32, 4096, 2 * out_tiles), # double-buffered output tiles
    }
    program(g, 'v41_attention_inputs', tensors, work=rows, buffers=buffers,
            config={**config, 'RAPIDTT_TP': '1', 'RAPIDTT_DSA_QR': lookup,
                    'RAPIDTT_PREP_BATCH': 1, 'RAPIDTT_PREP_SKIP_LOCAL': 1},
            args=[g.slots, 0, panel_pages], unpack=(0, 10))
    return coeffs


def output(g, pv, out, config, part=()):
    """Gather one head from 16 face-ordered tiles, inverse-rotate, and pack BF16. part: its number, on a card with several."""
    _rotate(g, g.ctrl, pv, out, config, inverse=True, args=part)
