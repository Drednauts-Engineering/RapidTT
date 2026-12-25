"""The routed experts of the draft model, on the cards of its rank.

A card's bank holds the experts that this card computes; the others carry REMOTE in their format word. The hub routes the
rows and sends the routes and the BF16 activation to the leaf. Both cards run v41_draft_expert_jobs on the same routes, so every
(expert, row) slot has the same number on both, and a card emits jobs for its own experts only. The leaf returns its FP32
slot rows, and the fold on the hub reads them by slot: the same four terms in the same order as on one card. If the rank has
one card, it computes all experts, and none is REMOTE.
"""
from ..spec import LAYOUT, LEAF, MODEL
from .weight_stream import WORDS

EXPERTS, TOP = MODEL.draft.layers[0].ffn.experts, MODEL.draft.layers[0].ffn.top_k
# Of each layer. More of them leave the hub more room for experts of the target (draft_graph.reservation).
LEAF_EXPERTS = 56 if LAYOUT.cards > 1 else 0
BANK = 4                # words of an expert: the addresses of Gate, Up and Down, and their formats
REMOTE = 1 << 16        # format word of an expert that the other card computes


def owned(card, leaf=LEAF_EXPERTS):
    """The experts of a layer that a card pins and computes. The leaf's are spread evenly over the IDs."""
    if not 0 <= leaf < EXPERTS:
        raise ValueError(f'the leaf computes 0..{EXPERTS-1} experts of the draft, not {leaf}')
    return [e for e in range(EXPERTS) if ((e+1)*leaf//EXPERTS != e*leaf//EXPERTS) == (card == LEAF)]


def jobs(g, routes, bank, activation, mid, routed, jobs, rowmap, core=(0, 0)):
    """The program that turns the routes of the rows into this card's jobs, on one core. For Graph.append or draft_fused.ride."""
    from .graph import KERNELS, _backing, _source
    tt, rows = g.tt, g.batch
    slots = rows*TOP
    if tuple(bank.shape) != (1, BANK*EXPERTS):
        raise ValueError('invalid bank of the draft experts')
    scratch = 64+4*(BANK*EXPERTS + rows*(32+16) + slots*WORDS)
    tensors = [routes, bank, activation, mid, routed, jobs, rowmap]
    x, y = core
    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(x, y), tt.CoreCoord(x, y))])
    rt = tt.RuntimeArgs()
    rt[x][y] = [0, 1, 1] + [t.buffer_address() for t in tensors]
    path, rev = _source('v41_draft_expert_jobs')
    kernel = tt.KernelDescriptor(
        kernel_source=path, core_ranges=cores,
        compile_time_args=tt.TensorAccessorArgs(_backing(routes)).get_compile_time_args(),
        runtime_args=rt, config=tt.ReaderConfigDescriptor(), compiler_include_paths=[str(KERNELS)],
        # Slots of the other card map to `slots + slot`: its rows in the fold.
        defines=[('GRAPH_REV', rev), ('DRAFT_ROWS', str(rows)), ('DRAFT_BANK', str(BANK)), ('DRAFT_SPLIT', str(slots)),
                 ('DRAFT_EP', '1'), ('GRAPH_SIDE', '0')])
    cb = tt.CBDescriptor((scratch+63)//64*64, cores, [tt.CBFormatDescriptor(0, tt.uint32, 64)])
    return tt.generic_op, tensors, tt.ProgramDescriptor(kernels=[kernel], cbs=[cb])
