"""What the host does between the front of a layer and its tail: it queues the experts of the rows (chunk_experts.py), and later asks what they did."""
import time
import numpy as np
from .chunk_layer_four import LAST, N, admission
from ..spec import LEAF


_PRE = {}


def _passes(a):
    """The queues of an admission, and those of the second pass where the first one has left something."""
    return [*a.ep, *(q for q, left in zip(a.second, a.left) if left)]


def prefetch(p):
    """Behind the tail of a layer: ask for the header of every schedule and the sticky fault word. In command-queue order they are those of
    this layer, even though the next one reuses the buffers. counts() takes them instead of blocking reads. Returns an event for each card: the
    layer is over there."""
    from . import chunk_experts
    from .chunk_experts import _host
    # Not after chunk_experts.quarters(), which has looked already.
    a, said = p.ep_cmd.get(chunk_experts.KEY) if p.short or p.layer in chunk_experts._chunk else None, []
    for q in _passes(a) if a else ():
        tt = q.tt; hosts = []
        for key in ('jobs.work', 'jobs.fault'):
            t = q.locals[key]; h = _host(tt, tuple(t.shape))
            tt.copy_device_to_host_tensor(t, h[0], blocking=False)
            hosts.append(h[0])
        said.append((q, hosts))
    over = [q.tt.record_event(q.device) for q in p.chunk.base]
    for q, hosts in said: _PRE[id(q.locals['jobs.work'])] = hosts, over[q.card]
    return over


def forget():
    """A chunk is over, perhaps between two layers: nobody asks for the words of its last one any more."""
    _PRE.clear()


def _words(q):
    pre = _PRE.pop(id(q.locals['jobs.work']), None)
    if pre is None:
        return q.locals['jobs.work'].cpu().to_numpy(), q.locals['jobs.fault'].cpu().to_numpy()
    (work, fault), event = pre
    q.tt.event_synchronize(event)
    return (np.array(work.to_numpy(), dtype=np.uint32, copy=True), np.array(fault.to_numpy(), dtype=np.uint32, copy=True))


def counts(a):
    """What the experts of an admission did on each card, if nothing went wrong."""
    def said(q):
        sched, fault = _words(q)
        panels, pairs, ti, jobs, cold, fills, bad, sig = map(int, sched[0, 248:])
        if bad or sig != 0x55344550 or fault.any():
            raise RuntimeError(('capacity / DMA failure', q.rank, q.card, q.batch, panels, pairs, bad))
        return dict(pairs=pairs, jobs=jobs, cold=cold, panels=panels)
    out = []
    for i, q in enumerate(a.ep):
        first = said(q)
        if a.left[i]:
            second = said(a.second[i])
            if second['pairs'] != a.left[i]:
                raise RuntimeError(('the second pass', q.rank, q.card, second, a.left[i]))
            first = {k: n+second[k] for k, n in first.items()}
        out.append(first)
    if out[LEAF]['cold']: raise RuntimeError('cold expert DMA on c1')
    return out


def admit(e, p, words, prime=False):
    """Queue the experts of a layer. Returns (a function that waits for their end and says what the cards did, the time when the host knew that
    they are the right ones). words, prime: see chunk_experts.admit.

    The rows of a short chunk always have room. So the host does not wait for the schedule: a layer of 8 ms has no time for that."""
    if p.experts:
        return p.experts.admit(e)[1:]
    if p.short:
        from .chunk_experts import KEY
        a = admission(p, *KEY)
        for part in a.commands.parts: part.submit()
        done = lambda: ([[0, N]], counts(a)), time.perf_counter_ns()
    else:
        from .chunk_experts import admit as whole
        done = whole(e, p, words, prime)
    if p.layer == LAST-1 and p.chunk.lots and p.chunk.lots.then:
        p.chunk.lots.then.first.submit()        # the homes are free for the first layer of the next chunk
    return done
