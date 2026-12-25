"""The streams of 256 rows folded and normalized (hyper_streams.Collapse), half of the sums per worker through the L1 slab.
A whole-program barrier protects that handoff of 16 strips."""
from . import parallel
from ..spec import MODEL
from .index import program


def collapse(a, scale):
    """a: NS(g, h, gates, x, activation). x and activation get the rows as FP32 and as BF16."""
    g = a.g
    f, b = g.tt.float32, g.batch
    if b != 256:
        raise ValueError('collapse takes 256 rows')
    slab = parallel._slab(g)
    cfg = {'RAPIDTT_STATE_MODE': 'Collapse', 'RAPIDTT_STATE_BANDS': MODEL.streams_dim//256, 'RAPIDTT_STATE_NORM_BANDS': 16}
    fp = (f, 4096, 4)
    program(g, 'v41_chunk_collapse', [a.h, a.gates, slab], work=b*16, config={**cfg, 'RAPIDTT_STATE_WIDE': 1}, unpack=(0,),
            buffers={0: fp, 16: fp})
    program(g, 'v41_chunk_collapse', [a.x, g.input(scale), slab, a.activation], work=b*16,
            config={**cfg, 'RAPIDTT_STATE_MODE': 'Normalize', 'RAPIDTT_STATE_ACTIVATION': 1}, unpack=(0,),
            buffers={0: fp, 16: (f, 4096, 2), 17: (g.tt.bfloat16, 2048, 2)})
