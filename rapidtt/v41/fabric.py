"""The link between the ranks, over the cards of both, or of the only rank. It also tells TT-Metal which cards there are.

Each rank opens its cards as a mesh of its own. Only initialization and session input use SSH."""
import ctypes
import os
from pathlib import Path

import numpy as np

from ..link import Alone, Link, HEADER, IDS, HELLO, COVERAGE
from ..spec import HUB, LAYOUT, MODEL
from .weight_stream import awaited, host_u32

PAGE = 4096
MAX_PAGES = 128
ROW = 2*MODEL.hidden         # FP16
STAGES = 8
ZERO = memoryview(bytes(MAX_PAGES*PAGE))
ROW_BYTES = {IDS: 4, COVERAGE: MODEL.moe.experts//8}
CONFIG = Path(__file__).resolve().parents[2]/'config'


def frame_bytes(kind, count):
    """Both ranks know the size of a frame before it crosses, and so the number of pages to receive."""
    if not 1 <= count <= 0xffffffff or kind != HELLO and kind not in ROW_BYTES:
        raise ValueError('invalid fabric kind or batch')
    size = 32 if kind == HELLO else ROW_BYTES[kind]*count
    if size > 0xffffffff:
        raise ValueError('invalid fabric length')
    return size


def chunks(kind, count):
    pages = (HEADER.size+frame_bytes(kind, count)+PAGE-1)//PAGE
    while pages > MAX_PAGES:
        yield MAX_PAGES
        pages -= MAX_PAGES
    yield pages


def environment(graph, mesh=0):
    """What TT-Metal reads when it is loaded. graph: the description of the cards, None for a single one."""
    os.environ.update(TT_METAL_INSPECTOR='0', TT_METAL_INSPECTOR_RPC='0')
    if graph:
        os.environ.update(TT_MESH_ID=str(mesh), TT_MESH_HOST_RANK='0', TT_MESH_GRAPH_DESC_PATH=str(graph))


class Stage:
    """One host DMA source, writable only after a blocking read or CQ drain."""
    def __init__(self, tt, pages):
        self.pages = pages
        self.host = np.zeros((pages,PAGE//4),np.uint32)
        self.tensor = host_u32(tt,self.host)
        # Some bindings copy host_tensor_from_bytes. Reuse the tensor only
        # if its writable storage is visible; otherwise wrap after packing.
        storage = self.host
        if self.tensor is not self.host:
            view = self.tensor.to_numpy() if hasattr(self.tensor,'to_numpy') else None
            if (view is not None and view.flags.writeable and view.flags.c_contiguous
                    and view.dtype == np.uint32 and view.nbytes == self.host.nbytes
                    and np.shares_memory(view,self.tensor.to_numpy())):
                storage = view
            else:
                self.tensor = None
        self.data = memoryview(storage).cast('B')
        self.used = 0


class Fabric(Link):
    words = (MAX_PAGES*PAGE - HEADER.size)//4           # there is a buffer and a recording for every other size, too
    held = None

    def __init__(self, rank, source, dest):
        super().__init__(rank, source, dest, reduce=True, half=True)
        self.staging = []
        self.free = []
        self.device = None                      # until connect()
        self.sockets, self.buffers, self.traces = [], {}, {}
        self.pages = self.transfers = self.replays = 0

    def initialize(self):
        environment(CONFIG/('p150-pair.textproto' if LAYOUT.cards > 1 else 'p150-pair-1x1.textproto'), self.rank)
        self.unbuffered()                       # TT-Metal reads its control messages from the same stream
        plugin = CONFIG.parent/'lib/librapidfabric.so'
        self.context = ctypes.CDLL(str(plugin),mode=ctypes.RTLD_GLOBAL)
        if self.context.rapid_pair_context(self.rank, self.source.fileno(), self.dest.fileno()):
            raise RuntimeError('TT-Metal pair initialization failed')
        import ttnn as tt
        self.tt = tt
        if int(tt.distributed_context_get_rank()) != self.rank:
            raise RuntimeError('unexpected TT-Metal rank')
        tt.distributed_context_barrier()
        tt.set_fabric_config(tt.FabricConfig.FABRIC_2D)

    def connect(self, device):
        tt = self.tt
        self.device = device.cards[HUB]
        for sender in range(2):
            pos = tt.MeshCoreCoord(tt.MeshCoordinate(0,0), tt.CoreCoord(sender,0))
            cfg = tt.SocketConfig([tt.SocketConnection(pos,pos)],tt.SocketMemoryConfig(tt.BufferType.L1,4*PAGE),
                                  sender_rank=sender, receiver_rank=1-sender)
            self.sockets.append(tt.MeshSocket(self.device,cfg))

    def buffer(self, sender, pages):
        key = sender,pages
        if key not in self.buffers:
            self.buffers[key] = self.tt.empty([pages,PAGE//4],dtype=self.tt.uint32,
                                              layout=self.tt.ROW_MAJOR_LAYOUT,device=self.device)
        return self.buffers[key]

    def transfer(self, sender, pages, buf):
        tt, dev = self.tt, self.device
        key = sender,pages
        self.pages += pages
        self.transfers += 1
        if key in self.traces:
            tt.execute_trace(dev,self.traces[key],blocking=False)
            self.replays += 1
        else:
            op = tt.experimental.send_async if sender == self.rank else tt.experimental.recv_async
            op(buf,self.sockets[sender])
            tid = tt.begin_trace_capture(dev)
            op(buf,self.sockets[sender])
            tt.end_trace_capture(dev,tid)
            self.traces[key] = tid

    def drained(self):
        self.free.extend(stage for stage, _ in self.staging)
        self.staging.clear()

    def stage(self, pages):
        if len(self.staging) == STAGES:
            self.tt.synchronize_device(self.device)
            self.drained()
        for i, slot in enumerate(self.free):
            if slot.pages == pages:
                return self.free.pop(i)
        if len(self.free)+len(self.staging) == STAGES:
            self.free.pop(0)
        return Stage(self.tt,pages)

    def hold(self, *message):
        """send() these arguments, but behind what the caller launches first: with release(), or before the next message in either direction."""
        self.release()
        self.held = self.step, message

    def release(self):
        if self.held:
            (step, message), self.held = self.held, None
            now, self.step = self.step, step
            try:
                self.send(*message)
            finally:
                self.step = now

    def send(self, kind, layer, count, *buffers):
        self.release()
        parts = [memoryview(b).cast('B') for b in buffers]
        length = sum(map(len,parts))
        if length != frame_bytes(kind,count):
            raise ValueError('invalid fixed fabric length')
        part = memoryview(HEADER.pack(b'RTE1',kind,layer,self.step,count,length))
        parts = iter(parts)
        for pages in chunks(kind,count):
            slot = self.stage(pages)
            dst = slot.data
            pos = 0
            while part is not None and pos < len(dst):
                n = min(len(part),len(dst)-pos)
                dst[pos:pos+n] = part[:n]
                pos += n
                part = part[n:] if n < len(part) else next(parts,None)
            if pos < slot.used:
                dst[pos:slot.used] = ZERO[:slot.used-pos]
            slot.used = pos
            tensor = slot.tensor if slot.tensor is not None else host_u32(self.tt,slot.host)
            buf = self.buffer(self.rank,pages)
            self.staging.append((slot,tensor))
            # Upload and send share one ordered CQ, including repeated full chunks.
            self.tt.copy_host_to_device_tensor(tensor,buf)
            self.transfer(self.rank,pages,buf)
        self.sent += HEADER.size+length

    def post_chunk(self, pages):
        buf = self.buffer(1-self.rank,pages)
        self.transfer(1-self.rank,pages,buf)
        return buf

    def recv(self, kind, layer, count, size):
        if size != frame_bytes(kind,count):
            raise ValueError('invalid fabric receive bounds')
        self.release()
        data = None
        offset = 0
        for pages in chunks(kind,count):
            part = memoryview(awaited(self.tt,self.device,self.post_chunk(pages)).to_numpy().ravel()).cast('B')
            self.drained()
            if len(part) != pages*PAGE:
                raise ValueError('invalid fabric read size')
            if data is None:
                # Drain the agreed page count even on a bad header. Never
                # allocate more than the locally expected payload size.
                header = HEADER.unpack_from(part)
                length = HEADER.size+min(size,header[-1])
                if length <= len(part):
                    data = part[:length]
                    offset = length
                else:
                    data = memoryview(np.empty(length,np.uint8))
            if offset < len(data):
                n = min(len(part),len(data)-offset)
                data[offset:offset+n] = part[:n]
                offset += n
        if header != (b'RTE1',kind,layer,self.step,count,size) or offset != HEADER.size+size:
            raise ValueError(f'bad fabric frame {header} expected {kind,layer,self.step,count,size}')
        self.received += len(data)
        return data[HEADER.size:]

    def stats(self):
        return dict(transfers=self.transfers, recorded=len(self.traces), replays=self.replays,
                    logical_bytes=self.sent+self.received, page_bytes=self.pages*PAGE)

    def close(self,success):
        if success:
            self.release()
            self.tt.synchronize_device(self.device)
            self.tt.distributed_context_barrier()
        for tid in self.traces.values():
            self.tt.release_trace(self.device,tid)
        self.traces.clear()
        self.buffers.clear()
        self.sockets.clear()
        self.free.clear()
        if success:
            self.staging.clear()
        self.device = None


class OneHost(Alone):
    """The only rank, with the cards of this host."""
    def initialize(self):
        environment(CONFIG/'mesh/1x2.textproto' if LAYOUT.cards > 1 else None)
        import ttnn as tt
        self.tt = tt
        tt.init_distributed_context()           # of one process: its barriers return at once
        if LAYOUT.cards > 1:
            tt.set_fabric_config(tt.FabricConfig.FABRIC_2D)

    def connect(self, device):
        self.device = device.cards[HUB]

    def drained(self):
        """Nothing is on its way."""

    def stats(self):
        return {}

    def close(self, success):
        if success:
            self.tt.synchronize_device(self.device)
        self.device = None
