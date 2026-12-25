"""The router: which six experts a row takes, and with which weights. One core has all 384 of them for a row."""
from ..spec import MODEL


def select(g, logits, bias, dst, *, draft=False):
    """Append stable target top-six or DSpark top-three to a [B,32] packet."""
    from .index import program

    experts = (MODEL.draft.layers[0].ffn if draft else MODEL.moe).experts
    if (not 1 <= g.batch <= 32 or tuple(logits.shape) != (g.batch, experts) or
            tuple(bias.shape) != (1, experts) or tuple(dst.shape) != (g.batch, 32)):
        raise ValueError('invalid graph router selection shape')
    # Raw words preserve signed zeros, nonfinites and every rank bit through
    # unpack, TopK-XL and the mixed integer/FP32 output packet.
    tile = (g.tt.uint32, 4096, 1)
    program(g, 'v41_expert_router', [logits, bias, dst], work=g.batch,
            buffers={0: tile, 16: tile}, unpack=(0,),
            config={'RAPIDTT_ROUTE_DRAFT': 1} if draft else None)


def route(g, x, dst, kernel):
    """[B,5120] to [B,32]: IDs, coefficient bits, status, zeros. The kernel is the choice for 'router': its sends, if it
    has any, are in g.vector_wire."""
    from .fpu_products import project, sliced
    if (not 1 <= g.batch <= 32 or tuple(x.shape) != (g.batch, MODEL.hidden) or
            tuple(dst.shape) != (g.batch, 32)):
        raise ValueError('invalid graph router shape')
    prefix = f'blk.{g.layer}.'
    bias = g.input(prefix+'exp_probs_b.bias')
    if tuple(bias.shape) != (1, MODEL.moe.experts):
        raise ValueError('invalid graph router bias')
    name = prefix+'ffn_gate_inp.weight'
    if kernel != 'slices':
        return project(g, x, name, dst, MODEL.moe.experts, MODEL.hidden, tail=(bias,))
    logits = g.temp('route.logits', g.batch, MODEL.moe.experts)
    sliced(g, x, name, logits, MODEL.moe.experts, MODEL.hidden)
    select(g, logits, bias, dst)
