"""Views of the DRAM planes that a chunk reuses, and the scratch allocator of its attention blocks."""
from types import MethodType
from . import graph
from .panel import Panel as Base
from .chunk_fences import Fenced
from ..spec import MODEL


class Panel(Base):
    def __init__(self,t,i,n):
        super().__init__(t,i,n)
        self.backing=graph._backing(t)
        self.start=t.buffer_address()+self.first//8*self.buffer_page_size()

    def buffer_address(self):return self.start


class View(Base):
    """Interleaved eight-bank scratch. Logical addresses are per bank."""
    def __init__(self,t,rows,width,dtype,pitch,offset):
        if (offset%512 or pitch%64 or offset+((rows+7)//8)*8*pitch>t.buffer_page_size()*t.shape[0]):
            raise ValueError('bad bank span')
        self.backing,self.shape,self.dtype=graph._backing(t),(rows,width),dtype
        self.addr=t.buffer_address()+offset//8
        self.pitch=pitch

    def buffer_address(self):return self.addr
    def buffer_page_size(self):return self.pitch
    def cpu(self):raise ValueError('no host mapping of scratch')


def check_programs(order):
    # A construction error is recoverable here (before staging agreement).
    # Once a sender has started, even error cleanup can block on the socket.
    for n,(q,i) in enumerate(order):
        op,io,desc=q.ops[i]
        if op is q.tt.generic_op and len(io)<2:
            raise ValueError(f'generic_op needs input and output: r{q.rank}c{q.card} op {n} {desc.kernels[0].kernel_source}')


class Device(Fenced):
    def TensorAccessorArgs(self,t):return self.tt.TensorAccessorArgs(graph._backing(t))


class Scratch:
    """The full EP Y, middle and rotate planes are *dead* until AP ends.

    Bind transient *buffer* calls only; persistent pages, weights, constants,
    control uploads, outputs and socket configuration are never suballocated.
    Each AP subphase ends with a program boundary on its owning queue.

    passes: over the rows, each with results of its own in Y (chunk_experts_few.py).
    """
    def __init__(self,q,passes=1):
        b=q.batch
        from .chunk_expert_products import caps
        cap,terms=caps(b)
        self.buffers=[q.temp('scratch.y',passes*terms,MODEL.hidden),
                      q.temp('scratch.mid',cap*MODEL.moe.inner//32,512),
                      q.buffer('scratch.rotated',b,MODEL.hidden,q.tt.bfloat16) if q.card else q.temp('scratch.packet',b*MODEL.hidden//1024,512)]
        # Hub rotation is used only by pack.GU. No later reader: Down.RX01
        # may reuse that space in its entirety (no DM access into X in Down).
        if not q.card:q.locals['scratch.rotated']=View(self.buffers[2],b,MODEL.hidden,q.tt.bfloat16,2*MODEL.hidden,0)
        self.peak=0;self.rewind()

    def rewind(self):self.used=[0]*len(self.buffers)

    def bind(self,q):
        native=q.buffer
        def alloc(c,key,rows,width,dtype,pool=None):
            if pool is not None and pool is not c.panel_shared:
                return native(key,rows,width,dtype,pool)
            if pool is None:pool=c.locals
            if key not in pool:
                pitch=width*(2 if dtype==c.tt.bfloat16 else 4)
                size=((rows+7)//8)*8*pitch
                for i in sorted(range(len(self.buffers)),key=lambda j:self.buffers[j].shape[0]*self.buffers[j].buffer_page_size()-self.used[j]):
                    buf=self.buffers[i]
                    if self.used[i]+size<=buf.shape[0]*buf.buffer_page_size():
                        pool[key]=View(buf,rows,width,dtype,pitch,self.used[i])
                        self.used[i]+=size
                        self.peak=max(self.peak,sum(self.used))
                        break
                else:raise MemoryError((c.card,key,size,self.used))
            a=pool[key]
            if a.dtype!=dtype or a.shape!=(rows,width):raise ValueError('bad phase reuse')
            return a
        q.buffer=MethodType(alloc,q)
