"""The cards that compute a model together: one, the two or four of a host, or the four of two hosts, as one mesh of TT-NN.

A tensor is on all of them, the whole of it or a part on each: split=d means that dimension d is divided, and card i has the
i-th part. Every process (rank) has the cards of its host and makes the same calls in the same order, for an operation is
one program on all cards. So nothing here asks how many hosts there are, except to open the cards and to read from them.
"""
import ctypes
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np

from .. import pace, ports
from .weights import TILE_BYTES

ROOT = Path(__file__).resolve().parents[2]
# (hosts, cards of a host): the shape of the mesh, and its description for TT-Metal. The cards are counted row by row.
MESHES = {(1, 1): ((1, 1), None), (1, 2): ((1, 2), '1x2'), (2, 1): ((2, 1), '2x1'), (2, 2): ((2, 2), '2x2'), (1, 4): ((2, 2), '2x2-one-host')}
BANKS = 8                           # of the memory of a card
# Bytes of L1 for tensors and buffers, and what the kernels of programs get of them, beside the 69 KB that TT-Metal has for these. The next program
# is sent while one runs, if there is room for the kernels of both. Otherwise the cores wait 2 to 3 us for it.
L1, KERNELS = 1536*1024-41888-70688, 20 << 10
# At the end of the L1. Some compute kernels take a whole tile of 2 KB where they need the first part of it, and must not read beyond the end.
# With several cards TT-NN has the semaphores of its operations between them there: some of 16 bytes for every such program
SPARE = 2048


def lane(vc=2):
    """The cores in the memory push weights (ahead.py) in a virtual channel of the NoC that is their own. In the one that all other writes have, 1, they wait for
    these, and these for them: then a step of Qwen4 takes up to 7 % longer on four cards. TT-NN has no option for it. But it looks for its kernels in
    TT_METAL_KERNEL_PATH first, so its own one stands there with this number in it. If another version of TT-NN has other lines, it stays as it is."""
    root, name = Path(os.environ.get('TT_METAL_RUNTIME_ROOT') or os.environ.get('TT_METAL_HOME', '/')), 'tt_metal/impl/buffers/kernels/tensor_prefetcher.cpp'
    if 'TT_METAL_KERNEL_PATH' in os.environ or not (root/name).exists():
        return
    # All in one channel: the weights, in both layouts of a matrix, and what counts them, which would overtake them in another one. The functions that this
    # kernel calls have got the number before it begins, those of a pipe get it from it.
    text, first = (root/name).read_text(), '#include "api/dataflow/dataflow_api.h"\n'
    for line in (first, '(set_state_dest, coalesced_page_size, noc);', 'src_addr, set_state_dest, coalesced_page_size, noc);',
                 'set_state_dest, t_coal_page_size, noc_index);', 'get_noc_addr_helper(remote_noc_xy, remote_sent), credit_units, noc);'):
        if text.count(line) != 1:
            return
        text = text.replace(line, f'{line}#undef NOC_UNICAST_WRITE_VC\n#define NOC_UNICAST_WRITE_VC {vc}\n' if line == first else f'{line[:-2]}, NOC_UNICAST_WRITE_VC);')
    there = Path(os.environ.get('TT_METAL_CACHE_DIR') or tempfile.gettempdir())/f'rapidtt-{hashlib.sha256(text.encode()).hexdigest()[:16]}'
    if not (there/name).exists():
        (there/name).parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile('w', dir=there, delete=False) as f:            # another process may do the same now
            f.write(text)
        os.replace(f.name, there/name)
    os.environ['TT_METAL_KERNEL_PATH'] = str(there)


def places():
    """In a trace TT-Metal puts the kernels of the programs where native/places.cpp says, if that is better by its model. For this the library has to be there before anything of TT-Metal is, and for
    all to see: then TT-Metal finds the functions of that file by the names of its own. With RAPIDTT_KERNEL_PLACES=0 it does all by itself. Gives how many traces have had such places so far."""
    if os.environ.get('RAPIDTT_KERNEL_PLACES') == '0' or not os.environ.get('RAPIDTT_LIB'):
        return 0
    return ctypes.CDLL(os.environ['RAPIDTT_LIB'], mode=ctypes.RTLD_GLOBAL).rapid_kernel_places(1)


class Recording:
    """What f() does on the cards. run() does it again, with what its inputs hold then."""
    def __init__(self, cards, f):
        self.cards, tt, ahead = cards, cards.tt, cards.ahead
        cards.settle()
        begun, self.trace = ahead.begun if ahead else 0, tt.begin_trace_capture(cards.mesh, cq_id=0)
        try:
            f()
            cards.settle()
        except BaseException:
            if ahead:
                ahead.forget()
            raise
        finally:
            tt.end_trace_capture(cards.mesh, self.trace, cq_id=0)
        self.steps = ahead.begun-begun if ahead else 0  # those whose weights the memory brings

    def run(self, blocking=False, first=None):
        """first: what the host does as soon as the cards have begun. They can wait for that, but not for the weights that the memory is asked for here: these
        are for the next step, and for two rings it takes 600 us to ask."""
        self.cards.tt.execute_trace(self.cards.mesh, self.trace, cq_id=0, blocking=False)
        if first:
            first()
        for _ in range(self.steps):
            self.cards.ahead.ask()
        if blocking:
            self.cards.tt.synchronize_device(self.cards.mesh)

    def close(self):
        self.cards.tt.release_trace(self.cards.mesh, self.trace)


class Cards:
    ahead = None                                        # an Ahead (ahead.py), if the memory brings some weights
    expected = ()                                       # each Matrix that has asked it for some, for its next step
    wired = False                                       # whether wire.py brings the rows of a chunk from card to card, and not TT-NN: when each model
                                                        # has checked its chunks with it, this goes

    def __init__(self, hosts=1, per_host=1, rank=0, channel=None, trace_bytes=0, ring=KERNELS):
        """channel: (source, dest), binary files to the other rank. TT-Metal says over them what it needs to open the mesh. ring: another value of
        KERNELS."""
        self.hosts, self.per_host, self.rank, self.n = hosts, per_host, rank, hosts*per_host
        self.first = rank*per_host                      # the number of this rank's first card
        self.shape, graph = MESHES[hosts, per_host]
        os.environ.setdefault('TT_METAL_OPERATION_TIMEOUT_SECONDS', '30')
        os.environ.update(TT_METAL_INSPECTOR='0', TT_METAL_INSPECTOR_RPC='0')
        places()                                        # before the library for two hosts, which brings TT-Metal along
        if graph:
            os.environ.update(TT_MESH_ID='0', TT_MESH_HOST_RANK=str(rank), TT_MESH_GRAPH_DESC_PATH=str(ROOT/f'config/mesh/{graph}.textproto'))
        if hosts > 1:
            source, dest = channel
            self.plugin = ctypes.CDLL(str(ROOT/'lib/librapidfabric.so'),
                                      mode=ctypes.RTLD_GLOBAL)
            if self.plugin.rapid_pair_context(rank, source.fileno(), dest.fileno()):
                raise RuntimeError('the two hosts cannot open their cards together')
            self.plugin.rapid_prefetch_here(rank, per_host)     # for ahead.py
        from .push import install
        self.push = install(lane)
        import ttnn as tt
        self.tt = tt
        NUMBERS.update({tt.float32: 'float32', tt.uint32: 'uint32', tt.int32: 'int32', tt.uint16: 'uint16', tt.uint8: 'uint8'})
        self.meet()
        if self.n > 1:
            tt.set_fabric_config(tt.FabricConfig.FABRIC_2D)
        self.mesh = tt.open_mesh_device(mesh_shape=tt.MeshShape(*self.shape), trace_region_size=trace_bytes, l1_small_size=SPARE if self.n == 1 else 8*SPARE,
                                        worker_l1_size=L1-ring)
        ports.alike(tt, self.mesh.get_device_ids())     # those of this host
        self.grid = self.mesh.compute_with_storage_grid_size()
        from .exchange import Exchange                  # they need this module
        from .mail import Mail, Usual
        from .wire import Wire
        self.mail = (Usual if 'RAPIDTT_SIMULATED' in os.environ else Mail)(self)
        self.exchange, self.wire = Exchange(self), Wire(self)

    def settle(self):
        """Wait until the cards have done all that was there to do, and tell the memory of all the room in the ring of ahead.py that nobody has told it of.
        Programs follow each other in any order, so each begins and ends like that: when it is recorded, and before that when it is compiled, for it has to
        be made of the same operations then."""
        self.idle()
        if self.ahead:
            self.ahead.answer()

    def idle(self):
        """Behind operations of TT-NN, before the first program of our own. The kernels that get the weights in its products end before the NoC has answered
        to all of their atomics. If another program comes at once, its kernel takes such an answer for one to itself and waits for the last one for ever.
        The way to the host and back is longer than any answer takes."""
        if not self.tt.is_trace_capture_active(self.mesh):
            self.tt.synchronize_device(self.mesh)

    def gauges(self):
        return pace.cards(self.tt, self.mesh.get_device_ids())

    def meet(self):
        """Wait for the other host."""
        if self.hosts > 1:
            self.tt.distributed_context_barrier()

    def close(self, together=True):
        """together: wait for the other host first. After a failure it may be gone. No core may read or write the memory of the host any more when that goes."""
        from ..aside import close_all                   # it needs this module
        closed = False
        try:
            self.mail.release()
            if together:
                self.meet()
            if self.ahead:
                self.ahead.close()
        finally:
            try:
                close_all()
            finally:
                try:
                    self.tt.close_mesh_device(self.mesh)
                    closed = True
                finally:
                    if not closed:
                        self.mail.halt()
                    self.mail.close()

    # ---- to the cards ------------------------------------------------------------------------------------------------
    def put(self, a, format, split=None, layout=None, memory=None):
        """A NumPy array. The card rounds it to the format. layout: tiles, if it is not given."""
        tt = self.tt
        spread = tt.replicate_tensor_to_mesh_mapper(self.mesh) if split is None else tt.shard_tensor_to_mesh_mapper(self.mesh, split)
        return tt.Tensor(np.ascontiguousarray(a), format, self.mesh, layout or tt.TILE_LAYOUT, memory or tt.DRAM_MEMORY_CONFIG,
                         mesh_mapper=spread)

    def _on_host(self, x, arrays):
        """These arrays as a tensor of TT-NN in the memory of the host, with the shape and the type of x: one for each card of this host,
        or the same for all."""
        tt, spec = self.tt, self.tt.TensorSpec(x.shape, x.dtype, self.tt.ROW_MAJOR_LAYOUT)
        mine = [tt.host_tensor_from_bytes(a.reshape(-1).view(np.uint8), spec) for a in arrays]
        # In the places of the other host's cards any tensor of this shape will do.
        return tt.from_host_shards([mine[(i-self.first) % len(mine)] for i in range(self.n)], tt.MeshShape(*self.shape))

    def fill(self, tensor, *arrays, given=False):
        """Give a tensor that put() has made in rows other numbers: the same on all cards, or an array for each card of this host.
        They have its data type, and can be changed at once. given: nobody will change them any more, so they need not be copied."""
        self.tt.copy_host_to_device_tensor(self._on_host(tensor, arrays if given else [np.array(a, order='C') for a in arrays]), tensor)

    def publish(self, page, table):
        """An operation: `page`, uint32 in rows, one page in GDDR, goes to the L1 of every core, where `table` is (rows.everywhere). To send it to each of
        them takes the host 45 us longer."""
        from .launch import Launch                      # it needs this module
        p, bytes = Launch(self), 4*page.shape[-1]
        p.buffer(0, [0], 'uint32', 1, page=bytes)
        p.move('nn_page_all', [0], common=[page.buffer_address(), table.buffer_address()], bytes=bytes, last=len(p.all)-1, letter=0)
        p.run(page, table)

    def load(self, weights, name, split=None, parts=0):
        """A matrix of a set of weights as [1, 1, inputs, outputs]. split: None, 'inputs' or 'outputs', a part for every card. parts: only
        so many, and cards beside each other have the same one."""
        n = parts or self.n
        mine = [weights.part(name, split, i*n//self.n, n) for i in range(self.first, self.first+self.per_host)]
        return self.tiles([p.tiles for p in mine], mine[0].shape, weights.format(name))

    def tiles(self, mine, shape, format, piece=None):
        """A matrix [1, 1, *shape] from its tiles, row by row, as the card has them: bytes for every card of this host. TT-NN takes no such bytes
        for BFP, so they go as pages of words, and the card puts them in place. piece: rows and columns of tiles that stand behind each
        other in the memory, one piece in each bank in turn. None: single tiles."""
        tt, page = self.tt, TILE_BYTES[format]
        if format == 'bfp2':                            # pages of words that stand where the pieces of a matrix would
            from .launch import Stored
            across, (high, wide) = shape[1]//32, piece or (1, 1)
            mine = [np.ascontiguousarray(t).reshape(-1, across//wide, wide*page) for t in mine]
            mine = [np.pad(t, ((0, -len(t) % high), (0, 0), (0, 0))).reshape(-1, high, *t.shape[1:]).swapaxes(1, 2).reshape(-1, high*wide*page) for t in mine]
            spec = tt.TensorSpec(tt.Shape((len(mine[0]), high*wide*page//4)), tt.uint32, tt.ROW_MAJOR_LAYOUT)
            mine = [tt.host_tensor_from_bytes(np.ascontiguousarray(t).reshape(-1), spec) for t in mine]
            return Stored(tt.from_host_shards([mine[(i-self.first) % self.per_host] for i in range(self.n)], tt.MeshShape(*self.shape)).to(self.mesh, tt.DRAM_MEMORY_CONFIG), (1, 1, *shape))
        spec = tt.TensorSpec(tt.Shape((mine[0].size//page, page//4)), tt.uint32, tt.ROW_MAJOR_LAYOUT)
        mine = [tt.host_tensor_from_bytes(np.ascontiguousarray(t).reshape(-1), spec) for t in mine]
        # Each rank sends the parts of its own cards. In the places of the others any tensor of this shape will do.
        words = tt.from_host_shards([mine[(i-self.first) % self.per_host] for i in range(self.n)],
                                    tt.MeshShape(*self.shape)).to(self.mesh, tt.DRAM_MEMORY_CONFIG)
        memory = tt.DRAM_MEMORY_CONFIG
        if piece:
            banks = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(BANKS-1, 0))])
            memory = tt.MemoryConfig(tt.BufferType.DRAM, tt.NdShardSpec(tt.Shape((32*piece[0], 32*piece[1])), banks))
        spec = tt.TensorSpec(tt.Shape((1, 1, *shape)), getattr(tt, FORMATS[format]), tt.TILE_LAYOUT, memory)
        matrix = tt.allocate_tensor_on_device(spec, self.mesh)
        self._pages(words, matrix, page)
        return matrix

    def _pages(self, source, target, page, together=16):
        """Copy every page to the same place of the other tensor, whatever the two say that it means."""
        tt, (x, y) = self.tt, (self.grid.x, self.grid.y)
        pages, cores = source.buffer_num_pages(), x*y
        args = tt.RuntimeArgs()
        for i in range(cores):
            args[i % x][i//x] = [i*pages//cores, (i+1)*pages//cores]
        everywhere = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(x-1, y-1))])
        access = [a for t in (source, target) for a in tt.TensorAccessorArgs(t).get_compile_time_args()]
        kernel = tt.KernelDescriptor(kernel_source=str(ROOT/'rapidtt/kernels/nn_pages.cpp'), core_ranges=everywhere,
                                     compile_time_args=[page, together, *access], runtime_args=args,
                                     common_runtime_args=[source.buffer_address(), target.buffer_address()],
                                     config=tt.ReaderConfigDescriptor())
        room = tt.CBDescriptor(page*together, everywhere, [tt.CBFormatDescriptor(0, tt.uint32, page)])
        tt.generic_op([source, target], tt.ProgramDescriptor(kernels=[kernel], cbs=[room]))

    def holes(self):
        """The pieces of GDDR that are free on every card, in bytes."""
        view = self.tt.get_memory_view(self.mesh, self.tt.BufferType.DRAM)
        return [int(b['size'])*view.num_banks for b in view.block_table if b['allocated'] == 'no']

    def room(self):
        """Bytes of GDDR that are free on every card."""
        return sum(self.holes())

    def programs(self):
        """How many TT-NN has made so far. It keeps them all."""
        return self.mesh.num_program_cache_entries()

    @property
    def number(self):
        """For the kernels: its first word, at one address of all cores, says which card this is. A program is the same on all cards."""
        return self.exchange.area

    # ---- between them ------------------------------------------------------------------------------------------------
    def _settle(self):
        """Before an operation of TT-NN between the cards. Its first run makes semaphores in L1. On cards TT-NN sets them to 0 behind the
        programs that are under way, but in the simulator at once, and one of those programs may still write to the same place."""
        if 'RAPIDTT_SIMULATED' in os.environ and not self.tt.is_trace_capture_active(self.mesh):
            self.tt.synchronize_device(self.mesh)

    def sum(self, x, rows=None):
        """Every card has a part of a sum: now all have the sum. A line in L1 (rows.py) becomes the sum in place, or if it has FP32 another one in BF16.
        With `rows` (rows.Rows) only the rows of its table are added up, and those behind them are 0."""
        if self.n == 1:
            return x
        if self.exchange.fits(x):
            return self.exchange.sum(x, rows)
        if self.wired and self._is_chunk(x) and x.shape[2] % (32*self.n) == 0:
            return self.wire.gather(self.wire.share(x))
        self._settle()
        return self.tt.all_reduce(x)

    def _is_chunk(self, x):
        """[1, 1, rows, columns] in tiles in GDDR."""
        return x.layout == self.tt.TILE_LAYOUT and tuple(x.shape)[:2] == (1, 1) and x.memory_config() == self.tt.DRAM_MEMORY_CONFIG

    def gather(self, x, dim):
        """Dimension dim is divided over the cards: now all have the whole."""
        if self.n == 1:
            return x
        if self.wired and dim == 2 and self._is_chunk(x):
            return self.wire.gather(x)
        for axis in (1, 0):                             # first within a row of the mesh, then the rows
            if self.shape[axis] > 1:
                self._settle()
                x = self.tt.all_gather(x, dim=dim, cluster_axis=axis)
        return x

    def part(self, x, dim):
        """Of a tensor that is the same on all cards each gets its part, one n-th of dimension dim."""
        tt = self.tt
        if self.n == 1:
            return x
        # If its label does not say that it is the same, TT-NN complains, though it does the right thing.
        x.update_tensor_topology(tt.TensorTopology(self.mesh.shape, [tt.PlacementReplicate()]*2, x.tensor_topology().mesh_coords()))
        return tt.mesh_partition(x, dim, cluster_axis=None)

    def share(self, x):
        """Every card has a part of a sum, [1, 1, rows, columns] in tiles in GDDR. Now each has the sum of its rows, one n-th of them."""
        if self.wired or self.n == 1:
            return x if self.n == 1 else self.wire.share(x)
        for axis in (0, 1):                             # first between the rows of the mesh: each has a half then, and its cards share that
            if self.shape[axis] > 1:
                self._settle()
                x = self.tt.reduce_scatter(x, dim=2, cluster_axis=axis)
        return x

    def columns(self, x, ranges, width):
        """Every card has its rows of a chunk: now each has all rows of its columns. ranges and width: nn/wire.py."""
        return x if self.n == 1 else self.wire.columns(x, ranges, width)

    def rows(self, x):
        """Every card has its columns of a chunk: now each has all columns of its rows."""
        return x if self.n == 1 else self.wire.rows(x)

    # ---- from them ---------------------------------------------------------------------------------------------------
    def read(self, x):
        """What the cards of this host have, one NumPy array for each: FP32 for all formats of real numbers. TT-NN's own way
        (get_device_tensors, composers) would fetch the parts of the other host too, over the network: 34 ms."""
        return self.read_all([x])[0]

    def read_all(self, tensors, same=0):
        """read() of each. The host waits only once. same: so many of them, the first ones, are the same on all cards: they come from
        the first card alone."""
        tt, begun = self.tt, []
        for i, x in enumerate(tensors):
            if x.dtype not in NUMBERS:
                x = tt.typecast(x, tt.float32)
            if x.layout != tt.ROW_MAJOR_LAYOUT:
                x = tt.to_layout(x, tt.ROW_MAJOR_LAYOUT)
            at = [tt.MeshCoordinate(*divmod(c, self.shape[1])) for c in range(self.first, self.first+(1 if i < same else self.per_host))]
            begun.append((x.cpu_shards(at, blocking=i+1 == len(tensors)), getattr(np, NUMBERS[x.dtype]), tuple(x.shape)))
        return [[np.asarray(x.to_numpy()).view(number).reshape(shape) for x in parts] for parts, number, shape in begun]

    def landing(self, x, arrays=None):
        """Memory of this host where a tensor in rows comes down with fetch(): (an array for each card of this host, the same for TT-NN)."""
        if arrays is None:
            arrays = [np.empty(tuple(x.shape), NUMBERS[x.dtype]) for _ in range(self.per_host)]
        return arrays, self._on_host(x, arrays)

    def fetch(self, tensors, landings):
        """What the cards of this host have now, in the arrays of these landings. Unlike read_all() without another copy: for much data that is
        ten times as fast, 15 GB/s."""
        for x, (_, host) in zip(tensors, landings, strict=True):
            # TT-NN pins memory that is used again. If nobody waited, it would ask all cards of the mesh whether they are done, and fail
            # at those of the other host (PinnedMemoryImpl::add_barrier_event).
            self.tt.copy_device_to_host_tensor(x, host, blocking=True)


NUMBERS = {}                        # data type of TT-NN -> of NumPy, for those that NumPy has too: filled with the first Cards
# The operations of TT-NN have no BFP2: only kernels of our own read it, as those of DeepSeek do.
FORMATS = dict(bfp2='bfloat4_b', bfp4='bfloat4_b', bfp8='bfloat8_b', bf16='bfloat16', fp32='float32')      # bfp2: TT-NN has no such thing, see kernels/nn_fpu.hpp
