"""The vocabulary, and what the card says about a step: the greedy IDs, or whether all rows are finite."""
from ..spec import MODEL
from .index import program

VOCAB = MODEL.vocab


def _reduce(g, x, *, check):
    width, parts = (MODEL.streams_dim, 32) if check else (VOCAB, 128)
    u32 = g.tt.uint32
    if (not 1 <= g.batch <= 32 or tuple(x.shape) != (g.batch, width) or
            x.dtype not in (g.tt.float32, u32)):
        raise ValueError('invalid graph sampling input')

    # Each pair fits one even/odd column: full score bits and original ID.
    # A single contiguous read supplies every candidate for a row's merge.
    peaks = g.temp('status.peaks' if check else 'sample.peaks', g.batch, 2*parts)
    result = g.empty(g.batch, 16) if check else g.empty(1, g.batch)
    for merge, src, dst in ((0, x, peaks), (1, peaks, result)):
        config = {'SAMPLE_WIDTH': width, 'SAMPLE_PARTS': parts,
                  'SAMPLE_CHECK': int(check), 'SAMPLE_MERGE': merge}
        buffers = {0: (u32, 4096, 2), 16: (u32, 4096, 2)}
        if not merge and not check:
            buffers[9] = (u32, 64, 2)
        program(g, 'v41_greedy', [src, dst], work=g.batch if merge else g.batch*parts,
                buffers=buffers, config=config, unpack=(0,))
    return result


def select(g, logits):
    """Return [1, batch] uint32 first maxima, or UINT32_MAX for nonfinite rows."""
    return _reduce(g, logits, check=False)


def status(g, h):
    """Return [batch, 16] zero words with UINT32_MAX in word 0 of bad rows."""
    return _reduce(g, h, check=True)
