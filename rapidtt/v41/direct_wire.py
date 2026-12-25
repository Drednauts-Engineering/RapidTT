"""Transfers that write straight into the memory of another card: kernels/v41_direct_wire.hpp has the way of the bytes, kernels/v41_direct_board.hpp what they
keep in L1, and this module the programs.

A sender does not ask whether the place is free. The order of the programs has to see to it: the last one that reads a transfer has ended before the
next one of its kind is sent. tests/test_v41_direct_order.py proves it for every step.
"""
from dataclasses import dataclass
import os
from typing import NamedTuple
from zlib import crc32

import numpy as np

from ..kernel_files import KERNELS
from ..spec import HUB, LAYOUT, LEAF
from .graph import _source
from .weight_stream import host_u32, place

PIECE, TOGETHER, SEATS = 2048, 2, 6         # bytes of a piece, or less; pieces of a packet; packets that a sender holds
ROW_SEATS = 14                              # those of a sender beside a program that reads the GDDR as fast as it can: one for each transaction ID
KINDS = 64                                  # of transfers that can come to a card from its own host, and as many from the other one: of one step
DEFINES = {'RAPIDTT_WIRE_KINDS': str(KINDS)}        # of every kernel that includes v41_direct_board.hpp
# 2^20 clocks that a card waits for a transfer: two thirds of the time after which the host gives up, at 1,350 MHz. So the cards still say what has not come.
LIMIT = int(2/3*float(os.environ.get('TT_METAL_OPERATION_TIMEOUT_SECONDS', 30))*1350e6) >> 20
WAITER = 0, 0                               # the core that waits
BESIDE, ACROSS = 'beside', 'across'         # the links to the other card of the host, and to the card with the same number on the other host
# The cores that send, one for each link: from the cards of rank 0 and of rank 1 to the other host, from the hub and from the leaf to the other card.
LANES = {(ACROSS, 0): ((3, 0), (2, 1)), (ACROSS, 1): ((5, 0), (3, 1)), (BESIDE, HUB): ((7, 0), (4, 1)), (BESIDE, LEAF): ((0, 1), (5, 1))}
WHAT = {1: 'did not come in time', 2: 'came again before anyone had used it', 3: 'came from a card that has a fault itself',
        4: 'could not be sent: the other host has not begun this step', 5: 'could not be sent: the other host has a step with other transfers'}
THERE, READY = 32, 21                       # words of the board: ahead of the counts, and the one of the pieces that a program makes. v41_direct_board.hpp
LISTED = 1+KINDS+2+15 & -16                 # words of a list: the sum of what comes, a place for every kind, the sums of what goes to the other cards


class Board(NamedTuple):
    """What a card keeps from one program to the next: kernels/v41_direct_board.hpp."""
    words: object           # in L1
    records: object         # of its faults, in the GDDR: 16 words of each core that can have one

    @classmethod
    def make(cls, tt, card):
        """While nothing is in L1 that not all cards have: the words need the same address everywhere."""
        grid = card.compute_with_storage_grid_size()
        data = np.zeros((grid.x*grid.y, THERE+2*2*KINDS*2), np.uint32)
        cfg = tt.create_sharded_memory_config(data.shape, tt.CoreGrid(y=grid.y, x=grid.x), tt.ShardStrategy.HEIGHT,
                                              orientation=tt.ShardOrientation.ROW_MAJOR)
        return cls(host_u32(tt, data).to(card, cfg), place(tt, card, np.zeros((1, 3*16), np.uint32)))


@dataclass(frozen=True)
class Place:
    """`size` bytes of every page of a buffer, from byte `first` of page `row` on. tensor: None on the other host."""
    tensor: object
    pages: int
    page: int
    first: int
    size: int
    row: int

    @classmethod
    def of(cls, tensor, first=0, size=None, row=0, rows=None):
        """A part of a buffer, or all of it. rows: so many pages of it, not all behind the first one."""
        if isinstance(tensor, cls):
            return tensor
        return cls.there(tensor.shape[0] if rows is None else row+rows, tensor.buffer_page_size(), first, size, row, tensor)

    @classmethod
    def there(cls, pages, page, first=0, size=None, row=0, tensor=None):
        """The same in a buffer on the other host, of so many pages of `page` bytes."""
        size = page if size is None else size
        if size % 64 or first % 64 or page % 64 or not 0 < size <= page-first or not 0 <= row < pages:
            raise ValueError(f'{size} bytes at {first} of pages of {page}')
        return cls(tensor, pages, page, first, size, row)

    @property
    def shape(self):
        return self.pages, self.page, self.first, self.size, self.row

    @property
    def bytes(self):
        return (self.pages-self.row)*self.size

    @property
    def address(self):
        return self.tensor.buffer_address()

    def pieces(self, piece):
        """Where the pieces lie: the bytes of a page, how many of them are in each, from which byte of which page on."""
        return self.page, self.size//piece, self.first, self.row


class Way(NamedTuple):
    """From one card to another one: (rank, card) each."""
    sender: tuple
    receiver: tuple

    @property
    def side(self):
        """The links on which it leaves. To the card in the other corner it goes on from the one across, which has nothing to do with it."""
        return BESIDE if self.sender[0] == self.receiver[0] else ACROSS

    @property
    def lanes(self):
        return LANES[self.side, self.sender[self.side == BESIDE]]


@dataclass(frozen=True)
class Transfer:
    way: Way
    kind: int               # its number on the card that gets it, for each side
    source: Place           # None there
    target: Place
    after: int = 0          # so many cores of the program in the launch of which it is sent make its pieces: Direct.maker()

    @property
    def piece(self):
        """The bytes that go to one address: as many as fit into the pages on both sides."""
        return min(PIECE, *(p.size & -p.size for p in (self.source, self.target)))


class Plan:
    """The kinds of transfer of one step: their numbers, the same on both hosts, and their places."""
    def __init__(self):
        self.names = {}                 # (card that gets them, side) -> {(group of buffers, sender, key, shape of the place): (number, address)}
        self.groups = {}
        self.lists = {}                 # for each card of this host: the page with the places for what comes from the other one,
        self.words = None               # and what finish() has written there

    def group(self, card, side, buffers):
        """A number for the buffers of a graph. Those between the hosts count for themselves: the two hosts have the same ones."""
        known = self.groups.setdefault((card, side), [])
        for i, other in enumerate(known):
            if other is buffers:
                return i
        known.append(buffers)
        return len(known)-1

    def number(self, way, g, key, place):
        """The number of a kind. A kind has one place. g: the graph of the card that gets it, or of the one with its number on this host."""
        kinds = self.names.setdefault((way.receiver, way.side), {})
        address = place.address if place.tensor is not None else None
        name = self.group(way.receiver[1], way.side, g.locals), way.sender[1], key, place.shape
        n, old = kinds.setdefault(name, (len(kinds), address))
        if old != address:
            raise ValueError(f'two places for the transfer {key!r}')
        if n >= KINDS:
            raise ValueError(f'more than {KINDS} kinds of transfer in a step')
        return n

    def sum(self, receiver):
        """Both hosts have to agree on this before one writes into the memory of this card of the other."""
        return crc32(repr(list(self.names.get((receiver, ACROSS), ()))).encode())

    def name(self, receiver, side, n):
        return next((key for (*_, key, _), (k, _) in self.names.get((receiver, side), {}).items() if k == n), f'number {n}')


class Direct:
    """The transfers of an engine. node: gives the fabric node of a (rank, card)."""
    def __init__(self, dev, rank, node):
        self.tt, self.rank, self.node = dev.tt, rank, node
        self.address, self.records = dev.boards[HUB].words.buffer_address(), [b.records for b in dev.boards]
        if self.address % 64 or any(b.words.buffer_address() != self.address for b in dev.boards):
            raise ValueError('the boards of the cards have to be at the same address')
        self.plan = Plan()

    # ---- a step
    def begin(self, *graphs):
        """A new step. graphs: one of each card, if the hosts have transfers with each other. Their next programs tell the cards of the other host where the
        pieces belong."""
        self.plan, tt, rank = Plan(), self.tt, self.rank
        for g in graphs if LAYOUT.ranks > 1 else ():
            table = self.plan.lists[g.card] = g.empty(1, LISTED)
            sem, rt = tt.ProgramDescriptor(), tt.RuntimeArgs()
            here, there = (rank, g.card), [(1-rank, card) for card in range(LAYOUT.cards)]
            way = Way(here, there[g.card])
            for lane, (x, y) in enumerate(way.lanes):
                # Whatever comes from the other host leaves the lanes across of one of its cards.
                peer = g.device.worker_core_from_logical_core(tt.CoreCoord(*LANES[ACROSS, 1-rank][lane]))
                rt[x][y] = [table.buffer_address(), LISTED*4, self.address, g.card, peer.x, peer.y, *self._connect(g, way, lane, sem, x, y),
                            len(there), *(v for r in there for v in self._route(r))]
            g.append(tt.generic_op, [table, self.records[g.card]], tt.ProgramDescriptor(
                kernels=[self._kernel(g, 'v41_direct_table', self._cores(way.lanes), rt)], semaphores=sem.semaphores,
                cbs=[self._buffer(0, LISTED*4, 1, self._cores(way.lanes)), self._buffer(1, 128, 1, self._cores(way.lanes))]))
        return self.plan

    def finish(self):
        """All transfers of the step are known now."""
        plan, words = self.plan, []
        for card, table in plan.lists.items():
            data = np.zeros((1, LISTED), np.uint32)
            data[0, 0] = plan.sum((self.rank, card))
            for n, address in plan.names.get(((self.rank, card), ACROSS), {}).values():
                data[0, 1+n] = address
            data[0, 1+KINDS:][:LAYOUT.cards] = [plan.sum((1-self.rank, other)) for other in range(LAYOUT.cards)]
            words.append((data, host_u32(self.tt, data)))
            self.tt.copy_host_to_device_tensor(words[-1][1], table)
        plan.words = words

    # ---- transfers
    def across(self, g, sender, data, key, into=None):
        """A transfer between the hubs of the two hosts, which both of them name in the same order. data: what this one sends, or where it wants it.
        into: on the sender, the place on the other host (Place.there), if that is not a buffer like the one here."""
        way = Way((sender, HUB), (1-sender, HUB))
        place = Place.of(data)
        return self._transfer(way, g, key, *(place, into or Place(None, *place.shape)) if sender == self.rank else (None, place))

    def beside(self, a, b, x, y, key, after=0):
        """A transfer from graph a to graph b, on the other card of this host. x and y: buffers, or places in them. after: see Transfer."""
        if a.card == b.card:
            raise ValueError('invalid local edge')
        return self._transfer(Way((self.rank, a.card), (self.rank, b.card)), b, key, Place.of(x), Place.of(y), after)

    def one(self, graphs, sender, receiver, data, place, key, after=0):
        """From one card, (rank, card), to another one: the transfer, or None if this host has nothing to do with it. Both hosts name it in the same order.
        data: what the sender sends, on its host. place: where the receiver wants it, or a buffer like it. after: see Transfer."""
        if self.rank not in (sender[0], receiver[0]):
            return None
        place = Place.of(place)
        return self._transfer(Way(sender, receiver), graphs[receiver[1]], key, Place.of(data) if sender[0] == self.rank else None,
                              place if receiver[0] == self.rank else Place(None, *place.shape), after)

    def fan(self, graphs, sender, data, places, key, after=0):
        """From one card, (rank, card), to all others: the transfers that this host has to do with. Both hosts name them in the same order. graphs: of the
        cards of this host. data: what the sender sends, if it is one of them. places: where each of them wants it, and so does the one with its number on
        the other host. after: see Transfer. The first one that leaves by a link waits for the makers, and so do those behind it."""
        found, sides = [], set()
        for to in ((rank, card) for card in range(LAYOUT.cards) for rank in range(LAYOUT.ranks)):
            if to != sender and (t := self.one(graphs, sender, to, data, places[to[1]], key, 0 if Way(sender, to).side in sides else after)):
                sides.add(t.way.side)
                found.append(t)
        return found

    def _transfer(self, way, g, key, source, target, after=0):
        if source and source.bytes != target.bytes:
            raise ValueError(f'{source.bytes} bytes for a place of {target.bytes}')
        return Transfer(way, self.plan.number(way, g, key, target), source, target, after)

    def send(self, g, *transfers, op=None, coming=(), tells=False):
        """A program that sends. The transfers of a link go one behind the other. op: (tensors, descriptor) of one that leaves the cores of LANES free, for
        the same launch. coming: transfers for which this launch waits as well, as wait() does."""
        tt, here = self.tt, (self.rank, g.card)
        self._sender(g, transfers)
        waiting, flags = self._waiting(g, coming, tells) if coming else ([], [])
        rt, sem, cores = tt.RuntimeArgs(), tt.ProgramDescriptor(semaphores=flags), []           # the links take other semaphores than those that are there
        waiter = g.device.worker_core_from_logical_core(tt.CoreCoord(*WAITER))
        for side in dict.fromkeys(t.way.side for t in transfers):
            some = [t for t in transfers if t.way.side == side]
            way = Way(here, (self.rank, 1-g.card) if side == BESIDE else (1-self.rank, g.card))         # the card at the end of the links
            cores += way.lanes
            each = [[t.piece, t.source.bytes//t.piece, t.source.address, *t.source.pieces(t.piece), t.target.address if side == BESIDE else 0,
                     *t.target.pieces(t.piece), self.flag(t), t.way.receiver[1], *self._route(t.way.receiver), t.after] for t in some]
            for lane, (x, y) in enumerate(way.lanes):
                rt[x][y] = [lane, waiter.x, waiter.y, self.address, self.records[g.card].buffer_address(), LIMIT, side == ACROSS,
                            *self._connect(g, way, lane, sem, x, y), *(v for args in each for v in args)]
        cores, many = self._cores(cores), [str(sum(t.way.side == side for t in transfers)) for side in (BESIDE, ACROSS)]
        # Separate the reads of X from the router's weights. A launch with a draft tap also sends other data.
        request = getattr(g, 'micro_request', None)
        apart = op is not None and request is not None and all(t.source.tensor is request for t in transfers)
        kernels = [self._kernel(g, 'v41_direct_send', cores, rt, reader, SEND_BESIDE=many[0], SEND_AWAY=many[1],
                                **({'SEND_REQUEST': '1'} if reader and apart else {})) for reader in (True, False)]
        cbs = [self._buffer(0, PIECE, TOGETHER*SEATS, cores), self._buffer(1, 128, 1, cores)]
        self._append(g, op, [*(t.source.tensor for t in transfers), *(t.target.tensor for t in coming)], kernels+waiting, cbs, sem.semaphores)

    def rows(self, g, transfer, owner, maps, shared=None, counts=0, op=None):
        """A program that sends the packet of a leaf's experts (expert_fold.prepare_return) to the hub, but for the rows that are not there: v41_expert_reply_wire.cpp. owner: does the packet have
        a place for the shared expert? maps, shared: the buffers with its first page and with these rows. counts: words in L1 to which Down adds, in the same launch (op). None: it
        has ended before."""
        self._sender(g, [transfer])
        tt, way = self.tt, transfer.way
        rt, sem, cores = tt.RuntimeArgs(), tt.ProgramDescriptor(), self._cores(way.lanes)
        waiter = g.device.worker_core_from_logical_core(tt.CoreCoord(*WAITER))
        for lane, (x, y) in enumerate(way.lanes):
            rt[x][y] = [lane, waiter.x, waiter.y, self.address, *self._connect(g, way, lane, sem, x, y), transfer.source.address, maps.buffer_address(),
                        shared.buffer_address() if owner else 0, g.batch, counts, transfer.target.address, self.flag(transfer), *self._route(way.receiver)]
        more = dict(MIRROR_SEATS=str(ROW_SEATS), RAPIDTT_COMBINE_OWNER=str(int(owner)), **({} if counts else dict(RAPIDTT_WIRE_DRAINED='1')))
        kernels = [self._kernel(g, 'v41_expert_reply_wire', cores, rt, reader, **more) for reader in (True, False)]
        cbs = [self._buffer(0, PIECE, TOGETHER*ROW_SEATS, cores), self._buffer(1, 128, 1, cores), self._buffer(2, PIECE, 1, cores)]
        self._append(g, op, [transfer.source.tensor, maps, *([shared] if owner else [])], kernels, cbs, sem.semaphores)

    def wait(self, g, *transfers, op=None, tells=False):
        """A program that ends when they are here. op: of one that leaves core WAITER free, for the same launch. tells: it goes on until then, and semaphore 0 of all
        cores says so."""
        kernels, flags = self._waiting(g, transfers, tells)
        self._append(g, op, [t.target.tensor for t in transfers], kernels, [], flags)

    def _waiting(self, g, transfers, tells):
        """The kernel that waits for them, and the semaphores that it needs."""
        tt, (x, y), flags, more = self.tt, WAITER, [], {}
        rt = tt.RuntimeArgs()
        rt[x][y] = self.waits(g, transfers)
        if tells:
            grid = g.device.compute_with_storage_grid_size()
            every = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(grid.x-1, grid.y-1))])
            flags, more = [tt.SemaphoreDescriptor(0, core_ranges=every, initial_value=0)], dict(WAIT_TELLS=str(grid.x | grid.y << 8))
        return [self._kernel(g, 'v41_direct_wait', self._cores([WAITER]), rt, True, WAIT_MANY=str(len(transfers)), **more)], flags

    def waits(self, g, transfers):
        """The arguments of a program on core WAITER that waits for them: the board, the records and the limit of board::arrived(), and the kinds. Its
        defines have to say how many: TT-NN takes programs that differ in their arguments alone for the same, and then they need as many of these."""
        if any(t.target.tensor is None or t.way.receiver != (self.rank, g.card) for t in transfers):
            raise ValueError('another card waits for this')
        return [self.address, self.records[g.card].buffer_address(), LIMIT, *map(self.flag, transfers)]

    def maker(self, g, way):
        """The arguments of a program that makes what a transfer in its own launch sends: the word that each of its cores adds one to on each core that sends, and
        where these are."""
        cores = (g.device.worker_core_from_logical_core(self.tt.CoreCoord(x, y)) for x, y in way.lanes)
        return [self.address+4*READY, *(v for c in cores for v in (c.x, c.y))]

    @staticmethod
    def flag(t):
        """The number of a kind among all that can come to its card."""
        return t.kind + KINDS*(t.way.side == BESIDE)

    # ---- faults
    def faults(self, plan):
        """What the cards of this host have written down, in words."""
        out = []
        for card, tensor in enumerate(self.records):
            for what, kind, lane, there, used, waited, other, *_ in tensor.cpu().to_numpy().reshape(3, 16).tolist():
                if what:
                    # A record of a sender is about what goes to a card of the other host, one of the waiting core about what comes.
                    receiver = (1-self.rank, other) if what > 3 else (self.rank, card)
                    out.append(f'rank {self.rank}, card {card}: {plan.name(receiver, (ACROSS, BESIDE)[kind//KINDS], kind % KINDS)!r} over link {lane} '
                               f'{WHAT.get(what, what)} ({there:,} there, {used:,} used, after {waited*2**20/1350e6:.1f} s)')
        return out

    # ---- parts of programs
    def _sender(self, g, transfers):
        """Can this card send them?"""
        tt = self.tt
        if tt.get_fabric_config(g.device) != tt.FabricConfig.FABRIC_2D or tt.get_tt_fabric_max_payload_size_bytes() < TOGETHER*PIECE:
            raise ValueError('the fabric has other packets than the kernels')
        if any(t.source is None or t.way.sender != (self.rank, g.card) for t in transfers):
            raise ValueError('another card sends this')

    def _route(self, receiver):
        node = self.node(receiver)
        return node.chip_id, int(node.mesh_id)

    def _connect(self, g, way, lane, sem, x, y):
        """Arguments of a core that sends over one of the links to the card beside or across."""
        args = list(self.tt.setup_fabric_connection(g.device, self.node(way.sender), self.node(way.receiver), lane, sem, self.tt.CoreCoord(x, y)))
        if len(args) != 3:
            raise ValueError('expected a worker with a channel of its own')
        return args

    def _cores(self, coords):
        tt = self.tt
        return tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(*xy), tt.CoreCoord(*xy)) for xy in coords])

    def _buffer(self, index, size, n, cores):
        tt = self.tt
        return tt.CBDescriptor(n*size, cores, [tt.CBFormatDescriptor(index, tt.uint32, size)])

    def _kernel(self, g, name, cores, rt, reader=False, **more):
        """reader: on the processor and the NoC that read. The other ones go to the router."""
        tt = self.tt
        cfg = (tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_1, tt.NOC.NOC_1) if reader else
               tt.DataMovementConfigDescriptor(tt.DataMovementProcessor.RISCV_0, tt.NOC.NOC_0))
        path, rev = _source(name)
        defines = [('GRAPH_REV', rev), ('RAPIDTT_WIRE_READER', str(int(reader))), *DEFINES.items(), ('RAPIDTT_WIRE_SEATS', str(SEATS)),
                   *more.items()]
        if name != 'v41_direct_wait':
            defines += tt.get_fabric_kernel_defines(g.device, 'Mesh')
        return tt.KernelDescriptor(kernel_source=path, core_ranges=cores, config=cfg, runtime_args=rt, compiler_include_paths=[str(KERNELS)],
                                   defines=defines)

    def _append(self, g, op, own, kernels, cbs, semaphores):
        tensors, desc = op or ([], None)
        tensors = tensors or [self.records[g.card]]                 # TT-NN wants two tensors
        tensors = [*tensors, *(t for i, t in enumerate(own) if all(t is not other for other in (*tensors, *own[:i])))]
        if desc is not None:
            kernels, cbs = [*desc.kernels, *kernels], [*desc.cbs, *cbs]
        g.append(self.tt.generic_op, tensors, self.tt.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=semaphores))
