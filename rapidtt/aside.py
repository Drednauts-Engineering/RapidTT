"""Kernels that run beside all programs, on cores that nobody uses.

TT-Metal keeps the last column of a card, ten cores, to send the programs to the others. It needs three of them. The other seven can be borrowed
("service cores" in TT-Metal): a program for them goes past the queue of the programs, starts at once, and runs until its kernels return. The
programs go on beside it, the recorded ones too.

    with Aside(tt, card, 3) as aside:                           # cores 0, 1 and 2 of it. Or aside.close() in the end, whatever happens before
        ring = aside.room(4096)                                 # the same address in the L1 of all of them
        aside.start([aside.kernel('expert_fetch', 0, args=lambda i: [i], common=[aside.stop, ring])])
        ...

How they end. `stop` is the address of a few words that are 0 when the kernels start. close() sets the first one to 1. Every kernel looks at it again
and again. When it is not 0 any more, the kernel lets everything arrive that it has on its way in the NoC, reads, writes and atomics, and then, as
the last thing that it does, writes 1 to word 1+N behind `stop`, where N is the number of its NoC:

    nn::words(stop)[1+noc_index] = 1;

A core has two processors that move data, one for each NoC, and can run one kernel or two. close() waits until each kernel that was started has
written its word, then for the firmware, which says when all processors of a core are back, and gives the cores back. If a kernel does not end in
PATIENCE seconds that is an error, and the card must be reset: whatever is still on its way when the card is closed can leave the NoC stuck,
for the next process that opens it, too. So close() comes before the card is closed, and before the memory goes that the kernels read or write. Whoever closes a card
calls close_all() first.

Only unicasts: a multicast from here could meet those of the program that runs, and they could block each other for good
(tests/test_multicast.py: test_beside_the_programs).

TT-NN has no Python for these cores, but libtt_metal.so exports the functions. They are C++: an exception in one of them would end the process
with the card open. So everything that they refuse is checked here before.
"""
import ctypes as c
from pathlib import Path
import time

import numpy as np

from .nn.launch import KERNELS, version, words

NAMES = dict(                       # what is called, as the linker knows it
    manager='_ZN2tt8tt_metal8internal20service_core_managerERNS0_11distributed10MeshDeviceE',
    manager0='_ZN2tt8tt_metal8internal20service_core_managerEv',   # newer tt-metal: a no-arg singleton
    rules='_ZN2tt8tt_metal8internal18ServiceCoreManager4implEv',
    borrowed='_ZNK2tt8tt_metal8internal22ServiceCoreManagerImpl15is_service_coreEiNS_7xy_pairE',
    context='_ZN2tt8tt_metal12MetalContext8instanceEN4ttsl10StrongTypeIiNS0_12ContextIdTagEEE',
    cluster='_ZNK2tt8tt_metal12MetalContext11get_clusterEv',
    dispatcher='_ZN2tt8tt_metal12MetalContext25get_dispatch_core_managerEv',
    unused='_ZN2tt8tt_metal21dispatch_core_manager28get_available_dispatch_coresEi',
    card='_ZNK2tt8tt_metal11distributed10MeshDevice10get_deviceEmm',
    claim='_ZN2tt8tt_metal8internal18ServiceCoreManager5claimEPNS0_7IDeviceERKSt6vectorINS_7xy_pairESaIS6_EE',
    release='_ZN2tt8tt_metal8internal18ServiceCoreManager7releaseEPNS0_7IDeviceERKSt6vectorINS_7xy_pairESaIS6_EE',
    allocate='_ZN2tt8tt_metal8internal18ServiceCoreManager11allocate_l1EPNS0_7IDeviceENS_7xy_pairEm',
    free='_ZNK2tt8tt_metal8internal18ServiceCoreManager15bytes_availableEPNS0_7IDeviceENS_7xy_pairE',
    wait='_ZNK2tt8tt_metal8internal18ServiceCoreManager9wait_doneEPNS0_7IDeviceENS_7xy_pairE',
    write='_ZN2tt8tt_metal6detail15WriteToDeviceL1EPNS0_7IDeviceERKNS_7xy_pairEjSt4spanIKhLm18446744073709551615EENS_8CoreTypeE',
    read='_ZNK2tt7Cluster9read_coreEPvjNS_8cxy_pairEm')
TENSIX = 5                          # tt::CoreType
PATIENCE = 5                        # seconds for the kernels to see `stop` and to end
OPEN = []                           # those that nobody has closed yet


def close_all():
    """Whoever closes a card calls this before, for the case that something went wrong and nobody has ended the kernels beside the programs."""
    wrong = []
    while OPEN:
        try:
            OPEN[-1].close()
        except RuntimeError as e:           # the others can end nevertheless
            wrong.append(e)
    if wrong:
        raise wrong[0]


class Core(c.Structure):            # tt::xy_pair
    _fields_ = [('x', c.c_size_t), ('y', c.c_size_t)]


class Place(c.Structure):           # tt::cxy_pair
    _fields_ = [('x', c.c_size_t), ('y', c.c_size_t), ('chip', c.c_size_t)]


class Bytes(c.Structure):           # std::span<uint8_t>
    _fields_ = [('at', c.c_void_p), ('size', c.c_size_t)]


class Vector(c.Structure):          # std::vector<tt::xy_pair>
    _fields_ = [('begin', c.c_void_p), ('end', c.c_void_p), ('room', c.c_void_p)]


def pointer(mesh):
    """The C++ object of a mesh. An object of nanobind has behind its head the distance to a pointer to it (nb_inst)."""
    head = object.__basicsize__
    offset, flags = c.c_int32.from_address(id(mesh)+head).value, c.c_uint32.from_address(id(mesh)+head+4).value
    if flags & 7 != 2:              # ready, and not inside of the Python object
        raise RuntimeError('this is not a mesh that TT-NN has opened')
    return c.c_void_p.from_address(id(mesh)+offset).value


class Metal:
    """The functions of libtt_metal.so for one card."""
    def __init__(self, tt, mesh, at):
        self.lib = c.CDLL(str(Path(tt.__file__).resolve().parent/'build/lib/libtt_metal.so'))
        self.mesh, self.chip = c.c_void_p(pointer(mesh)), mesh.get_device_id(tt.MeshCoordinate(*at))
        if hasattr(self.lib, NAMES['manager']):
            self.manager = c.c_void_p(self('manager', c.c_void_p, self.mesh))
        else:                       # newer tt-metal takes no mesh
            self.manager = c.c_void_p(self('manager0', c.c_void_p))
        self.card = c.c_void_p(self('card', c.c_void_p, self.mesh, *map(c.c_size_t, at)))
        self.context = c.c_void_p(self('context', c.c_void_p, 0))
        self.cluster = c.c_void_p(self('cluster', c.c_void_p, self.context))

    def __call__(self, name, result, *args):
        function = getattr(self.lib, NAMES[name])
        function.restype = result
        return function(*args)

    def unused(self):
        """The cores that nobody has, as TT-Metal counts them: (11, y) in a grid of 11 x 10 for the programs."""
        rules = c.c_void_p(self('rules', c.c_void_p, self.manager))
        dispatcher = c.c_void_p(self('dispatcher', c.c_void_p, self.context))
        # std::vector by value: on aarch64 the hidden return slot goes in x8, which ctypes/libffi
        # sets only when restype is the structure itself, not when it is None with a byref first arg
        found = self('unused', Vector, dispatcher, self.chip)
        count = ((found.end or 0)-(found.begin or 0))//c.sizeof(Core)
        cores = [Core.from_address(found.begin+i*c.sizeof(Core)) for i in range(count)]
        return [(k.x, k.y) for k in cores if not self('borrowed', c.c_bool, rules, self.chip, k)]

    def several(self, name, cores):
        """claim or release."""
        array = (Core*len(cores))(*(Core(*k) for k in cores))
        start = c.addressof(array)
        self(name, None, self.manager, self.card, c.byref(Vector(start, start+c.sizeof(array), start+c.sizeof(array))))

    def of(self, name, result, core, *more):
        """allocate, free or wait."""
        return self(name, result, self.manager, self.card, Core(*core), *more)

    def write(self, core, address, array):
        """Into the L1 of a core, past all queues."""
        self('write', c.c_bool, self.card, c.byref(Core(*core)), c.c_uint32(address), Bytes(array.ctypes.data, array.nbytes), TENSIX)

    def read(self, place, address, array):
        """From the L1 of a core, past all queues. place: (x, y) as a kernel sees it. All that the host has written to the card before is there then:
        PCIe lets no read overtake a write, and the card says that it has a write when all bytes are in L1. (ReadFromDeviceL1 of TT-Metal asks all
        cores of the card for this first, which takes 0.5 ms.)"""
        self('read', None, self.cluster, c.c_void_p(array.ctypes.data), c.c_uint32(array.nbytes), Place(*place, self.chip), c.c_uint64(address))


class Aside:
    def __init__(self, tt, device, count, at=(0, 0)):
        """count: of cores. device: a mesh of TT-NN, at: the card of this host in it."""
        self.tt, self.device, self.at, self.metal, self.kernels, self.cores = tt, device, at, Metal(tt, device, at), None, []
        there = self.metal.unused()
        if len(there) < count:
            raise RuntimeError(f'{count} cores are wanted beside the programs, but the dispatcher of card {self.metal.chip} leaves only {len(there)}')
        self.metal.several('claim', there[:count])
        self.cores = there[:count]
        OPEN.append(self)
        try:
            # As a kernel sees them: (x, y) for get_noc_addr().
            self.places = [(p.x, p.y) for p in (device.worker_core_from_logical_core(tt.CoreCoord(*k)) for k in self.cores)]
            self.stop = self.room(64)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def left(self):
        """Bytes of L1 that every borrowed core still has."""
        return min(self.metal.of('free', c.c_size_t, k) for k in self.cores)

    def room(self, size):
        """The address of so many bytes, all 0, in the L1 of every borrowed core: a multiple of 64."""
        if self.kernels is not None:
            raise RuntimeError('the kernels run already')
        if size > (left := self.left()):
            raise MemoryError(f'{size} bytes of L1 are wanted on the borrowed cores of card {self.metal.chip}, which have {left} left')
        address, *others = [self.metal.of('allocate', c.c_uint64, k, c.c_size_t(size)) for k in self.cores]
        if any(a != address for a in others):
            raise RuntimeError(f'the borrowed cores of card {self.metal.chip} have room at different addresses')
        for i in range(len(self.cores)):
            self.write(i, address, np.zeros(-(-size//4), '<u4'))
        return address

    def write(self, i, address, values):
        """Words into the L1 of borrowed core i, at once."""
        self.metal.write(self.cores[i], address, np.ascontiguousarray(values, '<u4'))

    def read(self, i, address, count=1):
        """Words from there. What has been written before is there by then, on all of them."""
        values = np.empty(count, '<u4')
        self.metal.read(self.places[i], address, values)
        return values

    def kernel(self, name, noc, args=None, common=(), **constants):
        """A kernel for the processor that moves data on this NoC, on all borrowed cores. args(i): the arguments of number i. common: those that all
        of them get. A constant x of 5 is NN_X in the kernel, as in nn/launch.py. NN_USED: so many cores are borrowed."""
        tt, table, most, source = self.tt, self.tt.RuntimeArgs(), 0, f'{name}.cpp'
        for i, (x, y) in enumerate(self.cores) if args else ():
            table[x][y] = mine = words(args(i))
            most = max(most, len(mine))
        constants = dict(constants, args=most, commons=len(common), used=len(self.cores))
        return tt.KernelDescriptor(
            kernel_source=str(KERNELS/source), runtime_args=table, common_runtime_args=words(common), compiler_include_paths=[str(KERNELS)],
            core_ranges=tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(*k), tt.CoreCoord(*k)) for k in self.cores]),
            config=tt.DataMovementConfigDescriptor(getattr(tt.DataMovementProcessor, f'RISCV_{noc}'), getattr(tt.NOC, f'NOC_{noc}')),
            defines=[('NN_VERSION', version(source)), ('NN_WIDE', str(self.device.compute_with_storage_grid_size().x)),
                     *(('NN_'+k.upper(), str(int(v))) for k, v in constants.items())])

    def start(self, kernels):
        """Once. The kernels run when this returns. If it fails none does: TT-Metal compiles them and lays them out before it starts the first one."""
        tt, card = self.tt, self.tt.MeshCoordinate(*self.at)
        if self.kernels is not None:
            raise RuntimeError('the kernels run already')
        program = tt.MeshProgramDescriptor({tt.MeshCoordinateRange(card, card): tt.ProgramDescriptor(kernels=list(kernels))})
        nothing = tt.allocate_tensor_on_device(tt.TensorSpec(tt.Shape((1, 16)), tt.uint32, tt.ROW_MAJOR_LAYOUT), self.device)
        tt.generic_op([nothing, nothing], program)
        self.kernels = len(kernels)

    def close(self):
        """End the kernels, wait until they have, and give the cores back. A second time it does nothing."""
        cores, self.cores = self.cores, []
        if not cores:
            return
        OPEN.remove(self)
        try:
            if self.kernels:
                self._end(cores)
        finally:
            self.metal.several('release', cores)

    def _end(self, cores):
        for k in cores:
            self.metal.write(k, self.stop, np.ones(1, '<u4'))
        late, end = range(len(cores)), time.monotonic()+PATIENCE
        while late:
            late = [i for i in late if (self.read(i, self.stop, 3)[1:] == 1).sum() < self.kernels]
            if late and time.monotonic() > end:
                raise RuntimeError(f'the kernels on the borrowed cores {[cores[i] for i in late]} of card {self.metal.chip} have not ended in '
                                   f'{PATIENCE} s. The card must be reset')
        for k in cores:             # only the firmware is left to say it. Before that this would be a C++ exception after a while
            self.metal.of('wait', None, k)
