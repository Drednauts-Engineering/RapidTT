"""The projections of the compressor: BF16 rows in, FP32 rows out, on the native BF16 stream."""
import numpy as np

from ..spec import MODEL
from .weight_stream import LINEAR, activation_tiles, descriptor, pack, table, tile_m


HIDDEN, KV = MODEL.hidden, MODEL.attention.kv_dim


def _rows(g, tensor, width, dtype):
    if not 1 <= g.batch <= 32 or tuple(tensor.shape) != (g.batch, width) or tensor.dtype != dtype:
        raise ValueError(f'invalid DSA edge: expected {(g.batch, width)} {dtype}')


def _pages(dev, name, spec):
    if hasattr(dev.store, 'read'):
        raw = dev.store.read(name, transient=True)
        if spec.kind == 30:
            return pack(spec, raw)
        matrix = np.frombuffer(raw, np.float32).reshape(spec.shape)
    else:
        matrix = dev.weight(name)
        if matrix.shape != spec.shape:
            raise ValueError(f'invalid DSA weight shape: {name}')
    # GGML F32 lacks the to_float hook used by pack. At full height the
    # activation packer emits exactly one BF16 stream stripe, minus padding.
    n, k = spec.shape
    pages = np.zeros((n//32, k//256 | 1, 4096), np.uint32)
    for i, stripe in enumerate(pages):
        stripe[:k//256] = activation_tiles(matrix[i*32:i*32+32], 1, k, 32).reshape(-1, 4096)
    return pages.reshape(-1, 4096)


def _pointer(g, name, spec):
    # Jobs carry only addresses. Storage.fixed retains these tensors across
    # batch changes, separate from any global BFP copy or exact FP32 panels.
    key = ('dsa_linear', name)
    if key not in g.weights:
        g.weights[key] = g.const(_pages(g.dev, name, spec))
    return g.weights[key].buffer_address()


def _spec(g, name):
    """The stored matrix of a compressor projection of this layer."""
    spec = g.dev.store.tensors.get(name)
    if (spec is None or spec.kind not in (0, 30) or spec.shape != (KV, HIDDEN) or
            name not in [f'blk.{g.layer}.attn_compressor_{part}.weight' for part in ('kv', 'gate')]):
        raise ValueError(f'invalid DSA projection: {name}')
    return spec


def _stream(g, activation, pointers, n, dst, **options):
    # The Stream reader stages both contiguous rows and faces in L1: at most
    # eight rows of K=5120 per job, 421 KiB of circular buffers.
    m = min(tile_m(g.batch), 8)
    jobs = []
    for start in range(0, g.batch, m):
        rows = range(start, min(start+m, g.batch))
        jobs.append((pointers, rows, (0,)*len(rows)))
    meta = g.const(table(jobs, g.batch)[0])
    beside = getattr(g, 'qb_compress', None)            # parallel._qkv: Q_b on the other part of the grid
    desc = descriptor(g.tt, g.device, (n, HIDDEN, 1, LINEAR), activation, dst, meta, len(jobs), dst, m, bits=16,
                      compressor=True, co_compress=beside is not None, tiles_l1=g.last_a, **options)
    g.last_a = 0
    if beside:
        from .l1_slab import combine
        combine(g,beside,([activation,meta,dst],desc))
        del g.qb_compress
    else:
        g.append(g.tt.generic_op, [activation,meta,dst], desc)


def linear(g, activation, name, dst):
    """The compressor's value projection [B,5120] -> [B,512] of QKV's packed BF16 rows."""
    spec = _spec(g, name)
    _rows(g, activation, HIDDEN, g.tt.bfloat16)
    _rows(g, dst, KV, g.tt.uint32)
    _stream(g, activation, (_pointer(g, name, spec), 0, 0), KV, dst)


def linear2(g, activation, name_a, name_b, dst):
    """Two 512-wide projections of one [B,5120] input in a single stream.

    Stripes 0..15 read name_a's pages into dst rows 0..B-1 and stripes
    16..31 read name_b's pages into dst rows B..2B-1, on parallel cores.
    Per-output K accumulation order is the stream kernel's, unchanged.
    """
    pointers = [_pointer(g, name, _spec(g, name)) for name in (name_a, name_b)]
    _rows(g, activation, HIDDEN, g.tt.bfloat16)
    if name_a == name_b or tuple(dst.shape) != (2*g.batch, KV) or dst.dtype != g.tt.uint32:
        raise ValueError('invalid joined compressor edge')
    _stream(g, activation, (*pointers, 0), 2*KV, dst, linear2=True, gate_rows=g.batch)
