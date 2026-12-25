"""The gates of the hyper-connections for the four residual streams, in FP32."""
from ..spec import MODEL
from ..spec.kernels import choose

_BURST = 5  # H tiles per read barrier, up to eight rows


def mixes(g, h, prefix, gates):
    """Replace the 24 projected logits in place with [pre, post, comb, 8 zeros]."""
    from .index import program
    from .fpu_products import project, sliced

    if (not 1 <= g.batch <= 32 or tuple(h.shape) != (g.batch, MODEL.streams_dim) or
            tuple(gates.shape) != (g.batch, 32)):
        raise ValueError('invalid HC state or gate rows')
    scale = g.input(prefix+'scale.weight')
    base = g.input(prefix+'base.weight')
    if tuple(scale.shape) != (1, 16) or tuple(base.shape) != (1, 32):
        raise ValueError('invalid padded HC scale or base')

    matrix = prefix+'fn.weight', gates, MODEL.hc.gates, MODEL.streams_dim
    if choose('gates', rows=g.batch) == 'tail':
        return project(g, h, *matrix, tail=(scale, base))
    sliced(g, h, *matrix)
    # Each row keeps its logits and running sum in DST while streaming H.
    tt = g.tt
    buffers, config, unpack = {0: (tt.float32, 4096, 4), 16: (tt.float32, 4096, 1)}, None, (0,)
    if g.batch <= 8:
        # H through its own ring: one read barrier per burst, not per tile.
        buffers = {0: (tt.float32, 4096, 2), 1: (tt.float32, 4096, 2*_BURST), 16: (tt.float32, 4096, 1)}
        config, unpack = {'RAPIDTT_HC_BURST': _BURST}, (0, 1)
    program(g, 'v41_hyper_gates', [h, scale, base, gates], work=g.batch, buffers=buffers, config=config, unpack=unpack)
