"""FP32 row products of a graph, with the shapes checked."""
from ..spec import MODEL
from .sfpu_products import vector


def linear(g, src, weight_name, dst, *, index_start=None):
    """Multiply [B,K] by [M,K] rows, zero-padding each result to 16 words."""
    spec = g.dev.store.tensors[weight_name]
    if spec.kind not in (0, 30) or len(spec.shape) != 2:
        raise ValueError(f'expected a GGUF F32 or BF16 matrix: {weight_name}')
    rows, cols = spec.shape
    padded = (rows+15)//16*16
    a, index = MODEL.attention, MODEL.index
    dense = rows in (MODEL.hc.gates, MODEL.moe.experts, a.kv_dim) and cols in (MODEL.hidden, MODEL.streams_dim)
    learned = (rows, cols) in ((index.dim, a.kv_dim), (index.heads*index.dim, a.q_rank), (index.heads, MODEL.hidden))
    if (not (dense or learned) or not 1 <= g.batch <= 32 or
            tuple(src.shape) != (g.batch, cols) or tuple(dst.shape) != (g.batch, padded)):
        raise ValueError(f'invalid graph projection: {weight_name} {spec.shape}')

    vector(g, src, weight_name, dst, rows, cols, index_start=index_start)
