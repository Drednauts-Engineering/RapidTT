"""Both hosts finish a stage of the chunked prefill, or neither goes on. A single one asks nobody."""
from collections import deque
from contextlib import contextmanager
from types import SimpleNamespace as NS

import numpy as np

from ..spec import HUB, LAYOUT
from .step_commands import Commands
from .weight_stream import host_u32


def status(link,stage,ok):
    """Over the stream between the hosts. Only while the plans are made: it goes through the machine that has started the hosts, which takes 1 ms and
    sometimes seconds."""
    if LAYOUT.ranks==1:return
    link.dest.write(bytes((stage,int(ok))));link.dest.flush()
    if ok:
        said=b''
        while len(said)<2:                      # the stream may give fewer at a time
            more=link.source.read(2-len(said))
            if not more:raise EOFError('PF4 endpoint peer terminated')
            said+=more
        if said!=bytes((stage,1)):raise RuntimeError('PF4 stage disagreement')


def total(link,n):
    """The sum of a number of all ranks, over the same stream: for a host that has to know it while its cards still have work (chunk_experts_few.py)."""
    if LAYOUT.ranks==1:return n
    link.dest.write(n.to_bytes(4,'little'));link.dest.flush()
    data=link.source.read(4)
    if len(data)!=4:raise EOFError('PF4 endpoint peer terminated')
    return n+int.from_bytes(data,'little')


@contextmanager
def agree(link,n):
    ok=False
    try:
        yield
        ok=True
    finally:status(link,n,ok)


class Words:
    """What the hosts tell each other while they read a prompt: through their first cards, which swap a page behind all that they have been sent
    before. So it does not matter what the machine between the hosts does meanwhile (docs/fabric.md).

    Nobody waits for what the other one says before a layer. It counts for both LAG layers later. By then it is there, because a host that queues
    the end of a layer has waited for its beginning (chunk_experts.admit, chunk_run.apply)."""
    LAG=1 if LAYOUT.ranks>1 else 0
    PAGE=512                                    # words, the least that a link takes (v41_chunk_exchange.cpp). The first ones count: SAID

    def __init__(self):
        self.said,self.number,self.swap=deque(),0,None

    def make(self,e):
        """The program of this rank's card. The links of the prefill have to be open."""
        from .graph import Graph
        from .chunk_edges import Edges
        q=self.q=Graph(e.storage,HUB,32,[])
        self.mine,self.other=q.empty(1,self.PAGE),q.empty(1,self.PAGE)
        Edges(e).duplex(q,self.mine,self.other)
        self.swap=Commands([q],q.order)

    def open(self,e):
        """On both ranks."""
        if LAYOUT.ranks==1:return
        from .chunk_exchange import overdue
        self.make(e)
        with agree(e.link,52):
            self.swap.submit();self.q.tt.synchronize_device(self.q.device)      # TT-NN compiles it
            overdue([self.q])
        self.swap.capture()

    def _send(self,stage,facts,n=0,ok=True):
        self.number+=1
        w=NS(stage=stage,facts=facts,n=n,ok=ok,number=self.number)
        if LAYOUT.ranks>1:
            tt=self.q.tt;page=np.zeros((1,self.PAGE),np.uint32)
            page[0,:5]=self.number,stage,ok,facts,n
            w.page,w.back=host_u32(tt,page),host_u32(tt,np.zeros_like(page))
            tt.copy_host_to_device_tensor(w.page,self.mine)
            self.swap.submit()
            tt.copy_device_to_host_tensor(self.other,w.back,blocking=False)
            w.there=tt.record_event(self.q.device)
        self.said.append(w)

    def _hear(self):
        """(facts of one of the hosts, sum of their numbers) of the oldest word that nobody has heard yet."""
        w=self.said.popleft()
        if LAYOUT.ranks==1:return w.facts,w.n
        self.q.tt.event_synchronize(w.there)
        number,stage,ok,facts,n=map(int,w.back.to_numpy()[0,:5])
        if (number,stage)!=(w.number,w.stage):raise RuntimeError(f'word {w.number} of stage {w.stage}: the other host is at word {number} of stage {stage}')
        if w.ok and not ok:raise RuntimeError(f'the other host has failed at stage {stage}')
        return w.facts|facts,w.n+n

    def say(self,stage,facts):
        """Before a layer. Returns the facts of LAG layers ago. None: nothing was said then, or it is settled."""
        self._send(stage,facts)
        return self._hear()[0] if len(self.said)>self.LAG else None

    def settle(self):
        """What has been said so far counts no more."""
        while self.said:self._hear()

    def both(self,stage,facts=0,n=0,ok=True):
        """Now: (the facts of both hosts together, the sum of their numbers). It waits until the first cards have done all that they were sent."""
        self.settle()
        self._send(stage,facts,n,ok)
        return self._hear()

    @contextmanager
    def agree(self,stage):
        ok=False
        try:
            yield
            ok=True
        finally:self.both(stage,ok=ok)

    def close(self):
        if self.swap:self.swap.close()
        self.said.clear()
        self.swap=self.mine=self.other=self.q=None


def drain(p):
    for q in p.commands.queues:q.tt.synchronize_device(q.device)
