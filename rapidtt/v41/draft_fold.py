"""Sums and conversions of whole rows of the draft model, on the SFPU."""
from ..spec import MODEL
from .index import program

_TOP = MODEL.draft.layers[0].ffn.top_k


def fold(g, mode, tensors):
    """Embed: [token, table, h, gates]. The rows of a block from the two staged embeddings, in all residual streams.
    Mean: [h, mean]. The mean of the streams, in BF16.
    Experts: [rowmap, routed, common, y, remote]. The routed experts of a row and the shared one, in this order. The rows
    that the leaf computed are in remote, in 2 KiB pages."""
    tt = g.tt
    cols = {'Embed': 1024, 'Mean': 128, 'Experts': 128}[mode]
    bf16, fp32 = (tt.bfloat16, 2048, 2), (tt.float32, 4096, 2)
    config = {'DRAFT_FOLD': mode, 'DRAFT_COLS': cols, 'DRAFT_VOCAB': MODEL.vocab}
    if mode == 'Embed':
        config['DRAFT_STAGED'] = 1
    elif mode == 'Experts':
        config['DRAFT_SPLIT'] = _TOP*g.batch
    program(g, 'v41_draft_fold', tensors, work=g.batch*MODEL.hidden//cols, config=config,
            buffers={0: bf16 if mode == 'Embed' else fp32, 16: bf16 if mode == 'Mean' else fp32},
            unpack=() if mode == 'Embed' else (0,))
