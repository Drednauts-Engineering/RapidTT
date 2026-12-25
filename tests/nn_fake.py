"""nn/cards.py without cards: NumPy arrays, operations on them, and recordings of these. For the tests of nn/engine.py.

Every rank computes all cards of the mesh, and read() gives it those of its host, as on real cards. Two ranks in two threads can have
Wires between them: then a gather over the hosts brings what the cards of the other rank really have. When a recording ends, the
memory of everything that it made is overwritten: what a program leaves for the next one has to be allocated before."""
from itertools import count
import queue
from types import SimpleNamespace as NS
from weakref import WeakValueDictionary

import numpy as np

from rapidtt.nn.cards import NUMBERS, Cards
from rapidtt.nn.mail import Usual

TYPES = dict(float32='<f4', bfloat16='<f4', uint32='<u4', int32='<i4', uint16='<u2', uint64='<u8')
BANKS, SPACE = 8, 1 << 20           # of GDDR, and the bytes of a bank that every tensor gets for itself
PLACES, FREE = WeakValueDictionary(), count(1)


class Tensor:
    def __init__(self, parts, dtype):
        self.parts, self.dtype, self.place = parts, dtype, None         # one array for every card of the mesh

    shape = property(lambda self: self.parts[0].shape)
    spec = property(lambda self: self)
    layout = None

    def deallocate(self, force):
        self.parts = None

    def memory_config(self):
        """As rows.line() lays it on 110 cores."""
        tiles = -(-self.shape[-1]//32)
        each = -(-tiles//110)
        return NS(shard_spec=NS(shape=(self.shape[-2], 32*each), grid=NS(num_cores=lambda: -(-tiles//each))))

    # ---- as an interleaved buffer in GDDR: a page is a row
    def buffer_aligned_page_size(self):
        return self.shape[-1]*self.parts[0].itemsize

    def buffer_num_pages(self):
        return self.parts[0].size//self.shape[-1]

    def buffer_address(self):
        if self.place is None:
            self.place = next(i for i in FREE if i % 4096 not in PLACES) % 4096
            PLACES[self.place] = self
        return self.place*SPACE

    def bytes_at(self, card, bank, offset, size):
        """What stands there in a bank, in pieces that can be written."""
        raw, page = self.parts[card].reshape(-1).view('u1'), self.buffer_aligned_page_size()
        while size:
            n = min(size, page-offset % page)
            at = (offset//page*BANKS+bank)*page+offset % page
            assert at+n <= len(raw), 'behind the end of the buffer'
            yield raw[at:at+n]
            offset, size = offset+n, size-n


def told(x, heat, each, cores, cap=None, reach=7, most=13):
    """What the kernels of nn/draw.py say about a row of the logits of a card: uint32 [cores, 16]."""
    out, wide = np.zeros((cores, 16), '<u4'), 32*each
    out[:, 0], out[:-(-len(x)//wide), 2:3].view('<f4')[:] = 0x7f800000, x.max()
    if not heat:                                                # nobody draws from it
        return out
    z = cap[1]*np.tanh(cap[0]*x.astype(float)) if cap else x.astype(float)
    d = np.full(wide*cores, -np.inf)
    d[:len(x)] = (z-z.max())*heat
    out[:, 1] = np.exp(d).reshape(cores, wide).sum(1).astype('<f4').view('<u4')
    likely = np.flatnonzero(d >= -reach)
    for core in np.unique(likely//wide):
        mine = likely[likely//wide == core]
        bits = (x.max()-x[mine]).astype('<f4').view('<u4')+0x8000 >> 16
        order = np.argsort(bits, kind='stable')
        mine, bits = mine[order], bits[order]
        out[core, 0] = (bits[most] if len(mine) > most else 0x7f80) << 16 | min(len(mine), most)
        out[core, 3:3+len(mine)] = (mine[:most].astype('<u4') % wide << 16 | bits[:most])
    return out


def tell(form, first, cap, y, table, rest, out, number):
    """The program: `out` gets what is told, and `rest` the tiles of the line."""
    rows, each, cores, words = (form['NN_'+k] for k in ('ROWS', 'EACH', 'PARTS', 'WORDS'))
    y = y.reshape(rows, -1)[:, :32*words]
    here = min(words, form['NN_VOCABULARY']-int(number.ravel()[0])*words)*32        # words of this card
    heats = table.reshape(-1, table.shape[-1])[0, first:first+form['NN_MOST']].view('<f4')
    for r in range(rows):
        out.reshape(rows, cores, 16)[r] = told(y[r, :here], heats[r] if r < len(heats) else 0, each, cores, cap)
    tiles = np.zeros((rows, 32*each*cores), '<f4')
    tiles[:, :y.shape[1]] = y
    half = min(rows, 16)
    rest.reshape(-1).view('<f4')[:] = tiles.reshape(rows//half, half, -1, 2, 16).transpose(2, 0, 3, 1, 4).ravel()


class Wires:
    """Between the cards of two ranks. Both have to come with the same operation: real cards would wait for each other forever."""
    def __init__(self, patience=20):
        self.patience, self.sent = patience, (queue.Queue(), queue.Queue())

    def swap(self, rank, parts):
        self.sent[rank].put([p.copy() for p in parts])
        try:
            other = self.sent[1-rank].get(timeout=self.patience)
        except queue.Empty:
            raise TimeoutError('the mesh hangs') from None
        if [p.shape for p in other] != [p.shape for p in parts]:
            raise TimeoutError('the mesh hangs: the ranks run different programs')
        return other


class Fake(Cards):
    free = 1 << 40                  # bytes of GDDR of a card

    def __init__(self, hosts=1, per_host=1, rank=0, wires=None):
        self.hosts, self.per_host, self.rank, self.n, self.wires = hosts, per_host, rank, hosts*per_host, wires
        self.first, self.mesh, self.tt = rank*per_host, NS(dram_grid_size=lambda: NS(x=BANKS, y=1)), TT(self)
        self.grid, self.shape = NS(x=11, y=10), (hosts, per_host)
        self.numbers, self.mail = Tensor([np.full(1, i, '<u4') for i in range(self.n)], 'uint32'), Usual(self)
        NUMBERS.update({t: t for t in ('float32', 'uint32', 'int32', 'uint16')})

    def programs(self):
        return 0

    def gauges(self):
        return []
    number = property(lambda self: self.numbers)

    def put(self, a, format, split=None, layout=None, memory=None):
        a = np.asarray(a).astype(TYPES[format])
        parts = [a]*self.n if split is None else np.array_split(a, self.n, split)
        return Tensor([p.copy() for p in parts], format)

    def publish(self, page, table):
        self.tt.write(lambda page, table: np.copyto(table, page.reshape(1, -1)), page, table)

    def gather(self, x, dim):
        return self.tt.op(lambda parts: [np.concatenate(parts, dim)]*self.n, x.dtype, x, together=True)

    def read_all(self, tensors, same=0):
        return [[p.copy() for p in x.parts[self.first:][:1 if i < same else self.per_host]] for i, x in enumerate(tensors)]


class TT:
    """The operations of TT-NN that the engine calls, and op() for those of a Net of the tests."""
    ROW_MAJOR_LAYOUT, TILE_LAYOUT = 'rows', 'tiles'

    def __init__(self, cards):
        self.cards, self.traces, self.tape, self.made = cards, {}, None, []
        for t in TYPES:
            setattr(self, t, t)

    def op(self, f, dtype, *tensors, together=False):
        """f gives the array of a card from those of the tensors there. together: those of all cards, from lists of them."""
        def run():
            if together:
                return f(*(t.parts for t in tensors))
            return [f(*(t.parts[i] for t in tensors)) for i in range(self.cards.n)]
        x = Tensor([np.array(p) for p in run()], dtype)
        self.made.append(x)

        def again():
            for p, new in zip(x.parts, run()):
                p[...] = new
        if self.tape is not None:
            self.tape.append(again)
        return x

    def write(self, f, *tensors):
        """An operation that changes some of its tensors. A recording does not run it, so f must not depend on that."""
        def run():
            for i in range(self.cards.n):
                f(*(t.parts[i] for t in tensors))
        if self.tape is None:
            run()
        else:
            self.tape.append(run)

    # ---- recordings
    def is_trace_capture_active(self, mesh):
        return self.tape is not None

    def begin_trace_capture(self, mesh, cq_id):
        self.tape = []
        self.spoil()
        return len(self.traces)

    def end_trace_capture(self, mesh, trace, cq_id):
        self.traces[trace], self.tape = (self.tape, self.made), None
        self.made = []

    def execute_trace(self, mesh, trace, cq_id, blocking):
        tape, made = self.traces[trace]
        for run in tape:
            run()
        self.spoil(made)

    def release_trace(self, mesh, trace):
        del self.traces[trace]

    def spoil(self, made=None):
        for x in self.made if made is None else made:
            for p in x.parts:
                p[...] = 0x5bad
        if made is None:
            self.made = []

    # ---- programs of kernels, as launch.py puts them together. Two of them run here: nn_moves.cpp and those of nn/draw.py
    DataMovementProcessor, NOC = NS(RISCV_0=0, RISCV_1=1), NS(NOC_0=0, NOC_1=1)
    KernelDescriptor = ProgramDescriptor = staticmethod(lambda **parts: NS(**parts))
    TileDescriptor = DataMovementConfigDescriptor = RuntimeArgs = staticmethod(lambda *_, **__: None)
    ComputeConfigDescriptor = staticmethod(lambda **parts: NS(**parts))
    UnpackToDestMode, MathFidelity, BufferType = NS(UnpackToDestFp32=1, Default=0), NS(HiFi4=4), NS(DRAM=None, L1='L1')
    # The cores of a program, which Launch.gather() reads and rewrites (test_nn_launch.py has what it makes of them)
    CoreCoord = staticmethod(lambda x, y: NS(x=x, y=y))
    CoreRange = staticmethod(lambda start, end: NS(start=start, end=end))
    CoreRangeSet = staticmethod(lambda ranges: NS(ranges=lambda: ranges))
    CBFormatDescriptor = staticmethod(lambda index, format, page, tile: NS(buffer_index=index))
    CBDescriptor = staticmethod(lambda size, cores, formats: NS(total_size=size, core_ranges=cores, format_descriptors=formats, has_buffer=lambda: False))
    SemaphoreDescriptor = staticmethod(lambda id, core_ranges, initial_value: NS(id=id, core_ranges=core_ranges))

    def cb_descriptor_from_sharded_tensor(self, index, tensor, core_ranges=None):
        whole = self.CoreRangeSet([self.CoreRange(self.CoreCoord(0, 0), self.CoreCoord(10, 9))])        # without them: those of the tensor
        return NS(total_size=0, core_ranges=core_ranges or whole, format_descriptors=[NS(buffer_index=index)], has_buffer=lambda: True)

    def generic_op(self, tensors, program):
        kernel = program.kernels[0]
        if kernel.kernel_source.endswith('nn_draw_io.cpp'):
            y, table, rest, told = tensors
            form = {k: int(v, 0) for k, v in kernel.defines}
            first = (kernel.common_runtime_args[1]-table.buffer_address())//4       # word of the heats
            limits = next(k for k in program.kernels if 'compute' in k.kernel_source).common_runtime_args[1:]
            cap = [float(np.uint32(w).view(np.float32)) for w in limits]
            return self.write(lambda *parts: tell(form, first, cap, *parts), y, table, rest, told, self.cards.numbers)
        assert self.tape is None and kernel.kernel_source.endswith('nn_moves.cpp')
        address, moves = kernel.common_runtime_args
        for card in range(self.cards.n):
            for move in PLACES[address//SPACE].parts[card][:moves].astype(int):
                source, target, size, there, here, pages, wide, broad = move[:8]
                for p in range(pages):
                    a, b = ([*PLACES[at//SPACE].bytes_at(card, i % BANKS, at % SPACE+i//BANKS*page, size)] for at, i, page in
                            ((source, there+p, wide), (target, here+p, broad)))
                    data = np.concatenate(a)
                    for part in b:
                        part[:], data = data[:len(part)], data[len(part):]

    # ---- between the host and the cards
    MeshShape = staticmethod(lambda *_: None)
    Shape, TensorSpec = tuple, staticmethod(lambda shape, dtype, *_, **__: NS(shape=shape, dtype=dtype))
    host_tensor_from_bytes = staticmethod(lambda data, spec: data)
    from_host_shards = staticmethod(lambda parts, shape: parts)

    def copy_host_to_device_tensor(self, parts, x):
        for p, data in zip(x.parts, parts, strict=True):
            if x.dtype == 'bfloat16':       # here its values are FP32, and they come as bits
                data = (data.view('<u2').astype('<u4') << 16).view('u1')
            p.reshape(-1).view('u1')[:] = data

    def copy_device_to_host_tensor(self, x, parts, blocking):
        c = self.cards
        assert blocking, 'the cards of another host cannot be asked whether they are done'
        for i in range(c.first, c.first+c.per_host):
            parts[i][:] = x.parts[i].reshape(-1).view('u1')

    # ---- operations
    def create_sharded_memory_config(self, *_, **__):
        return None

    def CoreGrid(self, y, x):
        return None
    ShardStrategy = ShardOrientation = NS(HEIGHT=None, ROW_MAJOR=None)

    DRAM_MEMORY_CONFIG = None

    def slice(self, x, first, last, memory_config):
        return self.op(lambda a: a[tuple(map(slice, first, last))], x.dtype, x)

    def get_memory_view(self, mesh, kind):
        if kind == self.BufferType.L1:
            return NS(largest_contiguous_bytes_free_per_bank=0)        # nobody has L1 to spare: buffers go no higher than before
        return NS(num_banks=BANKS, block_table=[dict(size=str(self.cards.free//BANKS), allocated='no')])

    def allocate_tensor_on_device(self, spec, mesh):
        return Tensor([np.zeros(spec.shape, TYPES[spec.dtype]) for _ in range(self.cards.n)], spec.dtype)

    def copy(self, x, y):
        self.write(lambda a, b: np.copyto(b, a), x, y)

    def synchronize_device(self, mesh):
        """On two hosts TT-Metal ends it with a barrier. Who comes alone waits for ever."""
        if self.cards.wires:
            self.cards.wires.swap(self.cards.rank, [np.zeros((0, 7))])

    def to_layout(self, x, layout):
        return x

    def bitcast(self, x, dtype):
        return self.op(lambda a: (a.view('<u4') >> 16).astype('<u2'), dtype, x)

    def all_gather(self, x, dim, cluster_axis):
        """Between the hosts: card i of each gets the parts of the cards i."""
        c = self.cards
        assert cluster_axis == 0

        def run(parts):
            if c.wires:
                other = c.wires.swap(c.rank, parts)
                parts = [(parts if i//c.per_host == c.rank else other)[i] for i in range(c.n)]
            return [np.concatenate(parts[i % c.per_host::c.per_host], dim) for i in range(c.n)]
        return self.op(run, x.dtype, x, together=True)

    def argmax(self, x, dim, keepdim):
        return self.op(lambda a: a.argmax(dim, keepdims=keepdim).astype('<u4'), 'uint32', x)

    def max(self, x, dim, keepdim):
        return self.op(lambda a: a.max(dim, keepdims=keepdim), x.dtype, x)

    def gather(self, x, dim, index):
        return self.op(lambda a, i: np.take_along_axis(a, i, dim), x.dtype, x, index)

    def multiply(self, x, y):
        return self.op(lambda a: a*a.dtype.type(y), x.dtype, x)

    def add(self, x, y):
        return self.op(np.add, x.dtype, x, y)
