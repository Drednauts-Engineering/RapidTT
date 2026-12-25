"""Programs of our own kernels: which cores of a card run what, for tt.generic_op.

The cores have numbers, i = grid.x*y + x. A Launch takes the buffers, the semaphores and the kernels of one program, and run() sends it.
TT-NN keeps the program, and a trace repeats it with the same arguments. So whatever changes from step to step stands in tables that the
kernels read (rows.py). kernels/nn_io.hpp has what the kernels share.

    p = Launch(cards)
    p.shard(0, x)                                               # circular buffer 0 is the part of x on every core that has one
    p.buffer(1, range(110), 'bfp4', pages=16)
    p.move('nn_dense_read', range(110), args=lambda i: [i], common=[weights.buffer_address()], size=8)       # NN_SIZE is 8
    p.compute('nn_dense_compute', range(110), size=8)
    p.run(x, weights, y)                                        # what is written comes last
"""
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..kernel_files import KERNELS, version
from .cards import FORMATS
from .weights import TILE_BYTES


def words(values):
    """Arguments for a kernel: integers, and the bits of floating point numbers in FP32."""
    return [int(np.float32(v).view(np.uint32)) if isinstance(v, (float, np.floating)) else int(v) & 0xffffffff for v in values]


@lru_cache(maxsize=1024)
def cores(tt, wide, numbers):
    """Launch.cores(), once for the same numbers: half of what the host does for a program was this."""
    blocks = []
    for i in numbers:
        if blocks and i == blocks[-1][1]+1 and i % wide:
            blocks[-1][1] = i
        else:
            blocks.append([i, i])
    whole = []                                              # equal pieces of rows below each other are one rectangle
    for a, b in blocks:
        if whole and whole[-1][1]+wide == b and whole[-1][0] % wide == a % wide:
            whole[-1][1] = b
        else:
            whole.append([a, b])
    return tt.CoreRangeSet([tt.CoreRange(*(tt.CoreCoord(i % wide, i//wide) for i in ends)) for ends in whole])


@lru_cache(maxsize=4096)
def numbers(ranges):
    """The cores of ((left, top, right, bottom), ...) as pairs (x, y)."""
    return frozenset((x, y) for left, top, right, bottom in ranges for x in range(left, right+1) for y in range(top, bottom+1))


def corners(ranges):
    """A CoreRangeSet as numbers() takes it."""
    return tuple((r.start.x, r.start.y, r.end.x, r.end.y) for r in ranges.ranges())


@lru_cache(maxsize=4096)
def rectangles(some):
    """Cores (x, y) in the rectangles that TT-Metal makes of them: the same piece of rows below each other is one."""
    found, open_ = [], {}
    for y in sorted({y for _, y in some}):
        xs = sorted(x for x, row in some if row == y)
        first = [x for x in xs if x-1 not in xs]
        now = {}
        for left, right in zip(first, [x for x in xs if x+1 not in xs]):
            top, before = open_.get((left, right), (y, y-1))
            now[left, right] = (top if before == y-1 else y), y
        found += [(left, top, right, last) for (left, right), (top, last) in open_.items() if now.get((left, right), (y, y))[0] != top]
        open_ = now
    return tuple(sorted(found+[(left, top, right, last) for (left, right), (top, last) in open_.items()]))


class Marks:
    """While it is open, the kernels of all programs note when they get where (kernels/nn_mark.hpp).

        with Marks(cards) as marks:
            net.step(x)
            print(marks.table({(0, 1): 'first weights'}))"""
    address = None

    def __init__(self, cards):
        from .rows import everywhere
        self.cards, self.words = cards, everywhere(cards, 80)

    def __enter__(self):
        Marks.address = self.words.buffer_address()
        return self

    def __exit__(self, *_):
        Marks.address = None

    def table(self, names):
        """names: {(processor, number of the mark): what it says}. us from the first mark of a core on: of the first core that comes there,
        in the middle, and of the last one."""
        clocks = self.cards.read(self.words)[0].reshape(-1, 5, 16)
        start = np.where(clocks, clocks, 1 << 32).min((1, 2))
        lines = []
        for at, name in names.items():
            there = clocks[:, at[0], at[1]]
            us = np.sort((there[there > 0]-start[there > 0]).astype(float))/1350
            lines.append(f'{name:32s} {us[0]:7.2f} {np.median(us):7.2f} {us[-1]:7.2f}   {len(us)} cores' if len(us) else f'{name}: nowhere')
        return '\n'.join(lines)


class Held:
    """A tensor for the programs of later. Another one can take its place as long as no program knows its address."""
    def __init__(self, tensor):
        self.tensor = tensor

    def __getattr__(self, name):
        return getattr(self.tensor, name)


class Stored(Held):
    """A matrix of tiles in a format that TT-NN does not have, in pages of words. shape: that of the matrix"""
    def __init__(self, tensor, shape):
        super().__init__(tensor)
        self.shape = shape


@dataclass(frozen=True)
class Apart:
    """Cores of which a few are beside each other: a row of the grid gets less from GDDR than its cores can take. Of every `period` cores from `first` on
    `share` are taken. The i-th of them is cores[i], and kernels/nn_column.hpp counts them the same way.

    The cards send the kernels of a program to a rectangle of cores at once, but to single cores one after the other. Those of a linear attention are 55 KB: to
    16 single cores that takes longer than the attention itself, and all cores wait for it if the programs before were short."""
    period: int
    share: int
    all: int                        # cores of the grid
    first: int = 0

    @classmethod
    def of(cls, count, all):
        """So many cores, as far apart as it goes."""
        ways = [cls(period, share, all) for period in range(1, all//count+12) for share in range(1, period+1)]
        return min((w for w in ways if len(w.cores) >= count), key=lambda w: (w.share/w.period, w.period))

    @classmethod
    def block(cls, count, all, wide):
        """So many in one or two rectangles, at the left of a grid that is so wide: as narrow as it goes, but three or four beside each other. In two columns
        16 cores take a us longer to read what they need."""
        return cls(wide, max(-(-count//(all//wide)), 4 if count % 4 == 0 else 3), all)

    @classmethod
    def beside(cls, count, others, all, wide):
        """So many in whole columns at the right, with a block() of so many others at the left. None if there are too few. Without others they have a column more:
        then they are .3 to .6 us faster, and with others .4 to 1.3 slower."""
        share = min(-(-count//(all//wide))+(not others), wide)
        return cls(wide, share, all, wide-share) if not others or cls.block(others, all, wide).share+share <= wide else None

    @property
    def cores(self):
        return [i for i in range(self.first, self.all) if (i-self.first) % self.period < self.share]

    def filled(self, count):
        """So many that `count` of them are one rectangle: those behind them have the kernels, too, and nothing to do. For the cards send all that a program needs to one rectangle
        after the other (Launch.gather)."""
        return -(-count//self.share)*self.share

    def constants(self):
        return dict(first=self.first, period=self.period, share=self.share)


class Launch:
    waiting = None                  # the programs so far that become one: together()

    def __init__(self, cards):
        self.cards, self.tt, self.wide, self.all = cards, cards.tt, cards.grid.x, range(cards.grid.x*cards.grid.y)
        self.kernels, self.buffers, self.semaphores, self.common = [], [], [], []       # common: the arguments for all cores, as each kernel got them

    def cores(self, numbers):
        """Numbers of cores in the form of TT-NN."""
        return cores(self.tt, self.wide, numbers if isinstance(numbers, range) else tuple(sorted(set(numbers))))

    # ---- memory --------------------------------------------------------------------------------------------------------
    def buffer(self, index, cores, format, pages, page=0, tile=(32, 32)):
        """A circular buffer. index: several are the same memory, for one thing after the other. format: of nn/weights.py, or a name of TT-NN. page:
        bytes, if it is not a tile."""
        tt = self.tt
        page = page or TILE_BYTES[format]*tile[0]*tile[1]//1024
        self.buffers.append(tt.CBDescriptor(page*pages, self.cores(cores), [
            tt.CBFormatDescriptor(i, getattr(tt, FORMATS.get(format, format)), page, tt.TileDescriptor(*tile))
            for i in (index if isinstance(index, tuple) else (index,))]))

    def shard(self, index, tensor, cores=None):
        """A circular buffer that is the part of a sharded tensor on each of its cores, or of these."""
        self.buffers.append(self.tt.cb_descriptor_from_sharded_tensor(index, tensor, **({} if cores is None else dict(core_ranges=self.cores(cores)))))

    def semaphore(self, value=0, cores=None):
        """A word at one address of all cores, or of these, which has this value when the program starts. Gives its number."""
        self.semaphores.append(self.tt.SemaphoreDescriptor(len(self.semaphores), core_ranges=self.cores(cores or self.all), initial_value=value))
        return len(self.semaphores)-1

    # ---- kernels -------------------------------------------------------------------------------------------------------
    def kernel(self, config, name, cores, args, common, constants, tensors=()):
        """args(i): the arguments of core i. common: those that all cores get. A constant x of 5 is NN_X in the kernel. tensors: those for which it has
        a TensorAccessor, wherever they are."""
        tt, table, cores, source, most = self.tt, self.tt.RuntimeArgs(), list(cores), f'{name}.cpp', 0
        for i in cores if args else ():
            table[i % self.wide][i//self.wide] = mine = words(args(i))
            most = max(most, len(mine))
        # TT-NN takes two programs that differ only in the number of their arguments for the same one. So the kernel is told the numbers.
        constants = dict(constants, args=most, commons=len(common), **({} if Marks.address is None else dict(marks=Marks.address)))
        self.common.append(common)
        self.kernels.append(tt.KernelDescriptor(
            kernel_source=str(KERNELS/source), core_ranges=self.cores(cores), runtime_args=table, common_runtime_args=words(common), config=config,
            compile_time_args=[a for t in tensors for a in tt.TensorAccessorArgs(t).get_compile_time_args()],
            compiler_include_paths=[str(KERNELS)],
            defines=[('NN_VERSION', version(source)), ('NN_WIDE', str(self.wide)), *(('NN_'+k.upper(), str(int(v))) for k, v in constants.items())]))

    def move(self, name, cores, noc=0, args=None, common=(), tensors=(), **constants):
        """A kernel for the processor that moves data on this NoC: reads and writes of L1 and GDDR."""
        tt = self.tt
        self.kernel(tt.DataMovementConfigDescriptor(getattr(tt.DataMovementProcessor, f'RISCV_{noc}'), getattr(tt.NOC, f'NOC_{noc}')),
                    name, cores, args, common, constants, tensors)

    def compute(self, name, cores, args=None, common=(), fidelity='HiFi4', fp32=True, full=False, exact=(), precise=False, **constants):
        """fp32: DST has 32 bits, and room for 4 tiles, or 8 if the math waits for the packer (full). exact: the buffers that go to DST as
        they are, past the 16 bits of the FPU. precise: what is packed in BFP8 is rounded once. Otherwise the packer cuts off all behind 8 bits
        first, and the error is 1.14 times as large."""
        tt = self.tt
        config = tt.ComputeConfigDescriptor(math_fidelity=getattr(tt.MathFidelity, fidelity), fp32_dest_acc_en=fp32, dst_full_sync_en=full,
                                            bfp8_pack_precise=precise)
        if exact:
            config.unpack_to_dest_mode = [tt.UnpackToDestMode.UnpackToDestFp32 if i in exact else tt.UnpackToDestMode.Default for i in range(64)]
        self.kernel(config, name, cores, args, common, constants)

    # ---- the program ---------------------------------------------------------------------------------------------------
    def descriptor(self):
        self.gather()
        return self.tt.ProgramDescriptor(kernels=self.kernels, semaphores=self.semaphores, cbs=self.buffers)

    def gather(self):
        """Before each program the dispatcher of a card sends the arguments, the buffers and the semaphores, to one rectangle of cores after the other, and waits every time until all of these
        have answered: .9 us. That is more than some programs take, and then all cores wait for the next one. What goes to the very same rectangle goes at once. So whoever has a buffer
        or a semaphore on some of the cores with the same kernels has it on their whole rectangle."""
        alike = {}                                      # core -> the numbers of its kernels
        for i, kernel in enumerate(self.kernels):
            for core in numbers(corners(kernel.core_ranges)):
                alike.setdefault(core, []).append(i)
        groups = {}
        for core, kernels in alike.items():
            groups.setdefault(tuple(kernels), set()).add(core)
        pieces = [(r, numbers((r,))) for some in groups.values() for r in rectangles(frozenset(some))]
        old = [corners(b.core_ranges) for b in self.buffers]
        new = [tuple(sorted(r for r, cores in pieces if not cores.isdisjoint(numbers(ranges)))) or ranges for ranges in old]
        # A number can stand for one buffer here and for another one there. And what no longer stands side by side needs more of the L1
        named = [{f.buffer_index for f in b.format_descriptors} for b in self.buffers]
        if (any(named[i] & named[j] and not numbers(new[i]).isdisjoint(numbers(new[j])) for i in range(len(new)) for j in range(i))
                or self.height(new) > max(self.height(old), self.tt.get_memory_view(self.cards.mesh, self.tt.BufferType.L1).largest_contiguous_bytes_free_per_bank)):
            new = old
        for b, before, now in zip(self.buffers, old, new):
            if now != before:
                b.core_ranges = self.ranges(now)
        for s in self.semaphores:
            before = corners(s.core_ranges)
            now = tuple(sorted(r for r, cores in pieces if not cores.isdisjoint(numbers(before)))) or before
            if now != before:
                s.core_ranges = self.ranges(now)

    def ranges(self, rectangles):
        tt = self.tt
        return tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(left, top), tt.CoreCoord(right, bottom)) for left, top, right, bottom in rectangles])

    def height(self, ranges):
        """Bytes of L1 up to which the buffers go if they are on these cores: each stands above all that any of its cores has already."""
        top = {}
        for b, mine in zip(self.buffers, ranges):
            if b.has_buffer():                          # it stands in a tensor
                continue
            cores = numbers(mine)
            end = max((top.get(c, 0) for c in cores), default=0)+b.total_size
            top.update(dict.fromkeys(cores, end))
        return max(top.values(), default=0)

    def run(self, *tensors):
        """tensors: all that it reads and writes. The last one is written."""
        if Launch.waiting is not None:
            Launch.waiting.append((self, tensors))
        else:
            self.tt.generic_op([t.tensor if isinstance(t, Held) else t for t in tensors], self.descriptor())


@contextmanager
def together(cards):
    """What is launched meanwhile becomes one program, so it runs at the same time. No two of them may have a core in common, neither for kernels
    nor for buffers or semaphores, and none may need what another one makes."""
    if Launch.waiting is not None:                      # part of a larger one
        yield
        return
    Launch.waiting = parts = []
    try:
        yield
    finally:
        Launch.waiting = None
    if parts:
        whole = Launch(cards)
        for part, _ in parts:
            whole.kernels += part.kernels
            whole.buffers += part.buffers
            whole.semaphores += part.semaphores
        whole.run(*(t for _, tensors in parts for t in tensors[:-1]), *(tensors[-1] for _, tensors in parts))


class Kept:
    """Programs that no trace repeats, and that differ in little but the arguments which all cores get: those of the layers of an encoder. The host
    needs 0.15 ms to build one, and a card is done with some of them as soon. So each is built once, and gets other arguments."""
    def __init__(self):
        self.made = {}

    def run(self, key, common, build, *tensors):
        """common: lists of these arguments. Each kernel has one of them, or none. key: what else the program depends on. build(*common) gives its
        Launch. tensors: as for Launch.run()."""
        key = key, *map(len, common), Marks.address
        if key not in self.made:
            launch = build(*common)
            of = [[i for i, mine in enumerate(launch.common) if mine is all] for all in common]         # the kernels that have each list
            self.made[key] = launch.tt, launch.descriptor(), [list(all) for all in common], of
        tt, descriptor, last, of = self.made[key]
        for old, new, kernels in zip(last, common, of):
            for i, value in enumerate(new):
                if value != old[i]:
                    old[i] = value
                    for k in kernels:
                        descriptor.kernels[k].common_runtime_args[i] = words([value])[0]
        tt.generic_op(list(tensors), descriptor)
