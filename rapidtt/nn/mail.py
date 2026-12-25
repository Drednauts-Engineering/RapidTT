"""What the host has for a program that was recorded, and what it wants to know of it: a letter, and the answer.

    letter = cards.mail.letter(words)               # letter.table: so many words in the L1 of every core
    letter.land()                                   # first in the program: they are what the host has written last
    parcel = cards.mail.parcel(pages, size)         # what does not fit there
    parcel.land(letter, tensor)                     # in the program, before it needs this tensor
    answer = cards.mail.answer(tensors)             # for tensors like these
    answer.tell(tensors, letter)                    # last in the program
    letter.write(words)                             # on the host, before every run
    parcel.write(letter, array)                     # behind that, or, if mail.late, while the program runs
    arrays = answer.wait(letter.number)             # and in the end: of every tensor an array for each card of this host

To write a tensor or to read one takes TT-NN some 10 to 100 us, a third to a fifth of that if nobody has waited for the cards before. (It sleeps while it
waits. Perhaps the core is slow when it has just been woken up.) The cards had nothing to do for 0.4 to 0.5 ms in every round of Muse Glimmer 1.5, of 6 to
14 ms.
Here the cards read and write the memory of the host by themselves: a program fetches its letter there, and in the end it leaves the answer, and behind
that the number of the letter. For this number the host waits without sleep, on one core.
"""
import ctypes
import mmap
import time

import numpy as np

from ..ops import backend
from ..weight_dma import HUGE, _check, _driver, device_file, whole
from .launch import Launch
from .rows import everywhere

SIZE = 4*HUGE                       # bytes for every card
LINE = 64                           # bytes: everything begins at a multiple of it
ROOM = 64 << 10                     # bytes in the L1 of the core that writes an answer
PATIENCE = 30.                      # s, as for the programs of TT-NN: a card that has said nothing by then hangs
RESET, ALL = 0xffb121b0, 0x47800    # the register of a core that holds its processors, and the bits of all five
FAR = 1 << 30                       # behind every number of a letter


class Mail:
    late = True                     # a program that has begun can still wait for a parcel

    def __init__(self, cards):
        """Before the Exchange of these cards: it tells the cores the addresses."""
        self.cards, self.lib, self.used, self.open = cards, _driver(cards.tt), 0, []        # open: of every card of this host the device, and what is pinned
        self.landed = []                            # the letters and parcels that a program takes, for engine.Program
        self.parcels, self.copies = [], None
        try:
            for chip in cards.mesh.get_device_ids():
                path, device = device_file(cards.tt, chip), ctypes.c_void_p()
                _check(self.lib.tt_device_open(path.encode(), ctypes.byref(device), 0), f'open {path}')
                self.open.append((device, []))
            self.rooms, self.addresses = self.pin(SIZE)
            if any(at >> 32 != at+SIZE-1 >> 32 for at in self.addresses):
                raise RuntimeError(f'the kernels cannot count in memory at {self.addresses}')
        except BaseException:
            self.close()
            raise

    def pin(self, bytes):
        """So many bytes, in pages of 2 MB, for each card of this host, which it can read and write: [the memory], [where the card finds it]."""
        rooms, addresses = [], []
        for device, pins in self.open:
            pages, address = mmap.mmap(-1, bytes+HUGE, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS), ctypes.c_uint64()
            room = np.frombuffer(pages, np.uint8)
            room = room[-room.ctypes.data % HUGE:][:bytes]
            pages.madvise(mmap.MADV_HUGEPAGE)
            at = room.ctypes.data
            whole(range(at, at+bytes, HUGE), 1)
            _check(self.lib.tt_pin_pages(device, at, bytes, 0, ctypes.byref(address), None), 'pin memory for a card')
            pins.append((at, room))
            if address.value % LINE:
                raise RuntimeError(f'the card finds this memory at {address.value:#x}')
            rooms.append(room)
            addresses.append(address.value)
        return rooms, addresses

    def vault(self):
        """For copies.py"""
        from .vault import Vault                        # it needs this module
        self.copies = self.copies or Vault(self)
        return self.copies

    def room(self, bytes):
        """So many bytes that belong to nobody else: how far from the beginning, the same on all cards, and those of each card of this host."""
        at, self.used = self.used, self.used-(-bytes//LINE)*LINE
        if self.used > SIZE:
            raise MemoryError(f'the mail of a card needs more than {SIZE} bytes')
        return at, [room[at:self.used] for room in self.rooms]

    def letter(self, words):
        return Letter(self, words)

    def parcel(self, pages, size):
        return Parcel(self, pages, size)

    def answer(self, tensors):
        return Answer(self, tensors)

    def release(self):
        """If the host has failed before it has written a parcel, a core looks for its number in the memory of the host again and again, and nothing else ends
        that. So all of them get one. What stands there then is worth nothing, and nobody reads the answer."""
        far = FAR+max((p.number for p in self.parcels), default=0)
        for parcel in self.parcels:
            for _, line in parcel.places:
                line[-1] = far

    def halt(self):
        """The cards could not be closed: whatever their cores do, they must not go on with it when the memory goes that they read and write, for it gets
        another owner. What they have on its way arrives. Whoever opens the cards next begins with the same."""
        tt, mesh, grid = self.cards.tt, self.cards.mesh, self.cards.grid
        cores = [mesh.worker_core_from_logical_core(tt.CoreCoord(x, y)) for y in range(grid.y) for x in range(grid.x+1)]        # and the column of the dispatcher
        for device, _ in self.open:
            for core in cores:
                self.lib.tt_noc_write32(device, core.x, core.y, RESET, ALL)        # a card that does not answer any more reads nothing either
        time.sleep(.01)

    def close(self):
        """When the cards are closed, or behind halt(): until then a program may still write there."""
        if self.copies:
            self.copies.close()
        while self.open:
            device, pins = self.open.pop()
            try:
                while pins:
                    at, room = pins.pop()
                    _check(self.lib.tt_unpin_pages(device, at, room.nbytes), 'unpin the memory of a card')
            finally:
                _check(self.lib.tt_device_close(device), 'close a card')


class Flags:
    """The last word of some lines, one in the memory of each card. A card writes a number there."""
    def __init__(self, lines):
        self.words = [line[-4:].view('<u4') for line in lines]
        self.at, self.count = (ctypes.c_void_p*len(lines))(*(w.ctypes.data for w in self.words)), len(lines)
        self.look = backend().rapid_await
        self.look.argtypes = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_double

    def wait(self, number):
        if self.look(self.at, self.count, number, PATIENCE):
            raise TimeoutError(f'the cards have said {[int(w[0]) for w in self.words]} in {PATIENCE:.0f} s, not {number}')


class Post:
    """So many bytes from the host for a program, and behind them a line whose last word is their number. A second line says that the cards have
    taken those with this number. Then the host can write others."""
    def __init__(self, mail, bytes):
        self.mail, self.cards, self.number, self.due, self.bytes = mail, mail.cards, 0, 0, bytes       # due: the number of the last ones that a program takes
        self.at, rooms = mail.room(bytes+2*LINE)
        self.places = [(r[:bytes], r[bytes:][:LINE].view('<u4')) for r in rooms]
        self.taken = Flags([r[bytes+LINE:] for r in rooms])
        self.clocks = [r[bytes+LINE:][:4].view('<u4') for r in rooms]      # for parcels: before their number, the wait of each card

    def put(self, arrays, number):
        self.taken.wait(self.due)
        self.number = number
        for i, (place, line) in enumerate(self.places):
            a = arrays[i % len(arrays)]
            place[:a.nbytes] = a.reshape(-1).view(np.uint8)
            line[-1] = number                           # behind the bytes: a card that sees it finds them

    def landed(self):
        """A program takes what was written last."""
        self.due = self.number
        self.mail.landed.append(self)


class Letter(Post):
    """The words of a table in the L1 of all cores, and the line with their number."""
    def __init__(self, mail, words):
        super().__init__(mail, -(-4*words//LINE)*LINE)
        self.table = everywhere(self.cards, (self.bytes+LINE)//4)

    @property
    def stamp(self):
        """Where its number is in the L1 of every core."""
        return self.table.buffer_address()+self.bytes+LINE-4

    def write(self, *words):
        """uint32, the same for all cards, or an array for each card of this host."""
        self.put(words, self.number+1)

    def land(self):
        self.landed()
        p, bytes = Launch(self.cards), self.bytes+LINE
        p.buffer(0, [0], 'uint32', 1, page=bytes)
        p.move('nn_page_all', [0], common=[self.at, self.table.buffer_address(), self.cards.number.buffer_address()], bytes=bytes, last=len(p.all)-1,
               letter=1)
        p.run(self.cards.number, self.table)


class Parcel(Post):
    """All pages of a tensor in GDDR or L1. It has the number of a letter, and may come later than that: the program waits for it."""
    def __init__(self, mail, pages, size):
        super().__init__(mail, pages*size)
        self.pages, self.size = pages, size
        mail.parcels.append(self)

    def write(self, letter, *arrays):
        """The pages one behind the other, the same for all cards, or an array for each card of this host."""
        self.put(arrays, letter.number)

    def land(self, letter, tensor):
        self.landed()
        p, number, together = Launch(self.cards), self.cards.number, min(self.pages, ROOM//self.size)
        p.buffer(0, [0], 'uint32', 1, page=self.size*together+LINE)
        p.move('nn_parcel', [0], common=[number.buffer_address(), self.at, letter.stamp, tensor.buffer_address(), self.pages], tensors=[tensor],
               size=self.size, together=together)
        p.run(number, letter.table, tensor)


class Answer:
    """What some tensors in GDDR hold when a program ends, uint32, FP32 or uint16 in rows."""
    def __init__(self, mail, tensors):
        from .cards import NUMBERS                      # it needs this module
        self.cards, sizes = mail.cards, [x.buffer_num_pages()*x.buffer_aligned_page_size() for x in tensors]
        if max(x.buffer_aligned_page_size() for x in tensors) > ROOM:
            raise ValueError(f'an answer in pages of more than {ROOM} bytes')
        self.at, rooms = mail.room(sum(sizes)+LINE)
        self.told = Flags([r[-LINE:] for r in rooms])
        self.arrays = []                                # until the program runs again
        for x, at in zip(tensors, np.cumsum([0, *sizes]).tolist()):
            shape, kind = tuple(x.shape), np.dtype(NUMBERS[x.dtype])
            steps = [x.buffer_aligned_page_size()*int(np.prod(shape[i+1:-1])) for i in range(len(shape)-1)]
            self.arrays.append([np.ndarray(shape, kind, r, at, (*steps, kind.itemsize)) for r in rooms])

    def tell(self, tensors, letter):
        p, number = Launch(self.cards), self.cards.number
        p.buffer(0, [0], 'uint32', 1, page=ROOM)
        p.move('nn_mail_out', [0], common=[number.buffer_address(), self.at, letter.stamp, *(v for x in tensors for v in (
            x.buffer_address(), x.buffer_aligned_page_size(), x.buffer_num_pages()))], count=len(tensors), room=ROOM)
        p.run(number, letter.table, *tensors)

    def wait(self, number):
        try:
            self.told.wait(number)
        except TimeoutError:
            from . import push
            if self.cards.ahead and hasattr(ring := self.cards.ahead.requests[0][0], 'stamp'):
                push.check(self.cards, ring)
            raise
        return self.arrays


class Usual:
    """The same in the ways of TT-NN: for simulated cards, which cannot reach the memory of a host, and for programs without a letter."""
    addresses, late = [0]*4, False

    def __init__(self, cards):
        self.cards, self.landed = cards, []

    def letter(self, words):
        return Page(self.cards, words)

    def parcel(self, pages, size):
        return Pages(self.cards, pages, size)

    def answer(self, tensors):
        return Copy(self.cards, tensors)

    def vault(self):
        """There is none: copies.py has another way."""

    def release(self):
        """No core reads the memory of the host"""

    halt = close = release


class Page:
    number = 0

    def __init__(self, cards, words):
        self.cards, self.table = cards, everywhere(cards, words)
        self.page = cards.put(np.zeros((1, 1, 1, words), '<u4'), cards.tt.uint32, layout=cards.tt.ROW_MAJOR_LAYOUT)

    def write(self, *words):
        self.cards.fill(self.page, *words)

    def land(self):
        self.cards.publish(self.page, self.table)


class Pages:
    def __init__(self, cards, pages, size):
        self.cards, self.size = cards, size
        self.pages = cards.put(np.zeros((pages, size//4), '<u4'), cards.tt.uint32, layout=cards.tt.ROW_MAJOR_LAYOUT)

    def write(self, letter, *arrays):
        self.cards.fill(self.pages, *arrays)

    def land(self, letter, tensor):
        self.cards._pages(self.pages, tensor, self.size)


class Copy:
    def __init__(self, cards, tensors):
        """Before anything is recorded, so that no program uses this memory for something else."""
        self.cards = cards
        self.out = [cards.tt.allocate_tensor_on_device(x.spec, cards.mesh) for x in tensors]
        self.landings = [cards.landing(x) for x in self.out]
        self.arrays = [arrays for arrays, _ in self.landings]

    def tell(self, tensors, letter):
        for x, out in zip(tensors, self.out):
            self.cards.tt.copy(x, out)

    def wait(self, number):
        self.cards.fetch(self.out, self.landings)
        return self.arrays
