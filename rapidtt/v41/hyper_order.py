"""The gates of the hyper-connections, joined before each in-place update of the residual streams."""
from . import parallel
from ..spec import HUB, LAYOUT, LEAF, MODEL
from .hyper_gates import mixes


def _start(group, prefix):
    own = parallel.cards(group)
    g, owner = own[HUB], LAYOUT.layer_rank(group.g.layer)
    if any((c.card, c.rank, c.layer, c.batch) != (i, owner, g.layer, g.batch) for i, c in enumerate(own)):
        raise ValueError('HC requires the layer owner and its local peer')
    if group.hc_on_owner:
        if tuple(group.h.shape) != (g.batch, MODEL.streams_dim) or group.h.buffer_page_size() != MODEL.streams_dim*4:
            raise ValueError('invalid local edge')
        # H stays live and unchanged until join. Defer the write to gates:
        # collapse must still consume the preceding branch's pre-gates.
        group.pending_hc = prefix
        return
    # Both branches use these same group-local buffers. The attention join
    # precedes the in-place H update, hence also the FFN snapshot.
    p = own[LEAF]
    h = p.temp('hc.state', g.batch, MODEL.streams_dim)
    group.edges.between(g, p, group.h, h, 'hc.state')
    mixes(p, h, prefix, p.temp('hc.gates', g.batch, 32))


def launch(group, prefix):
    """Use H after Engram, leaving the old gates for attention collapse."""
    _start(group, prefix+'hc_attn_')


def join(group):
    """Replace the old gates only after the owner's independent work."""
    g, p = group.g, group.peer
    if group.hc_on_owner:
        if tuple(group.gates.shape) != (g.batch, 32) or group.gates.buffer_page_size() != 128:
            raise ValueError('invalid local gate return')
        mixes(g, group.h, group.pending_hc, group.gates)
        del group.pending_hc
        return
    group.edges.between(p, g, p.temp('hc.gates', p.batch, 32), group.gates, 'hc.gates')


def begin_ffn(group, prefix):
    """Mark H' after the shared input send; local HC waits until after routing."""
    _start(group, prefix+'hc_ffn_')


def end_ffn(group):
    """Join on the owner before the EP reply on the same ordered queues."""
    join(group)
