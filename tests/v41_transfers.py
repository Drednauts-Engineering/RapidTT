"""What the programs of a plan send and wait for, read from their descriptors, and whether all cards get through with it.

A direct transfer (rapidtt/v41/direct_wire.py) needs three things that no program checks: that every wait has its send, that no card waits for something
which another one sends only later, and that the place of a transfer is free when it comes. check() proves them for the programs of all cards.
"""
from collections import defaultdict
from itertools import count
from pathlib import Path
from typing import NamedTuple

from rapidtt.spec import HUB, LAYOUT, LEAF
from rapidtt.v41 import draft_wire
from rapidtt.v41.direct_wire import ACROSS, BESIDE, KINDS, LANES

FIRST = 10                                                      # argument of v41_direct_send.cpp: from there on a transfer has
PIECE, PIECES, SOURCE, TARGET, KIND, CARD, WORDS = 0, 1, 2, 7, 12, 13, 17
PACKET, MAPS, SHARED, ROWS, COUNTS, THERE, ROW_KIND = 7, 8, 9, 10, 11, 12, 13       # arguments of v41_expert_reply_wire.cpp
SIDE = {xy: side for (side, _), cores in LANES.items() for xy in cores}


class Area(NamedTuple):
    """A stretch of some pages of a buffer."""
    row: int
    end: int                    # the page behind the last one
    first: int                  # bytes of every page
    last: int

    def meets(self, other):
        return self.row < other.end and other.row < self.end and self.first < other.last and other.first < self.last


class Program(NamedTuple):
    what: str
    touches: frozenset          # the addresses of buffers of the plan that it reads or writes
    adds: object = None         # one of them: a product writes its own columns there and nothing else
    puts: tuple = ()            # direct transfers: (card that gets it, number of the kind there, bytes)
    takes: tuple = ()           # those that it waits for: (card, number, address of the buffer, the Area that they fill, whether that is all of it)
    reads: tuple = ()           # what it sends: (address of the buffer, Area)
    meets: tuple = ()           # transfers through sockets: (sender, receiver, page, bytes). Both programs run at the same time
    lists: tuple = ()           # 'send': the places for the other host, 'need': those that it has sent


def kernels(desc):
    """(name, defines, arguments of a core by core) of every kernel."""
    for k in desc.kernels:
        yield Path(k.kernel_source).stem, dict(k.defines), {(x, y): args for x, column in (k.runtime_args or {}).items() for y, args in column.items()}


def sends(desc):
    """(side, arguments) of every direct transfer that a program sends. Both lanes have the same, but for their number."""
    for name, defines, args in kernels(desc):
        if name == 'v41_direct_send' and defines['RAPIDTT_WIRE_READER'] == '0':
            lanes = {(SIDE[xy], a[0]): a for xy, a in args.items()}
            assert len(lanes) == len(args)
            for (side, lane), a in lanes.items():
                if not lane:
                    many = int(defines['SEND_AWAY' if side == ACROSS else 'SEND_BESIDE'])
                    assert a[FIRST:] == lanes[side, 1][FIRST:] and len(a) == FIRST+WORDS*many and a[FIRST-4] == (side == ACROSS)
                    for i in range(FIRST, len(a), WORDS):
                        yield side, a[i:i+WORDS]


def rows(desc):
    """(defines, arguments of the first lane) of the program that sends the rows of a leaf's experts to the hub."""
    for name, defines, args in kernels(desc):
        if name == 'v41_expert_reply_wire' and defines['RAPIDTT_WIRE_READER'] == '0':
            lanes = {a[0]: a for a in args.values()}
            assert [SIDE[xy] for xy in args] == [BESIDE]*2 and lanes[0][7:] == lanes[1][7:]
            yield defines, lanes[0]


def waits(desc):
    """The kinds of transfer that a program waits for."""
    for name, defines, args in kernels(desc):
        first = {'v41_direct_wait': 0, 'v41_expert_jobs': 3+int(defines.get('DISPATCH_WAITS', 0))}.get(name)       # 3: v41_graph.hpp
        if first or name == 'v41_direct_wait':
            (a,) = args.values()
            if first == 0 or 'DISPATCH_WAITS' in defines:
                assert int(defines['WAIT_MANY']) == len(a[first+3:])
                yield from a[first+3:]


def direct(q, tensors, desc, plan):
    """The puts, takes and reads of a program."""
    shard, puts, takes, reads = LAYOUT.shard(q.rank, q.card), [], [], []
    for side, a in sends(desc):
        assert side == ACROSS or a[CARD] == 1-q.card
        puts.append((LAYOUT.shard(1-q.rank if side == ACROSS else q.rank, a[CARD]), a[KIND], a[PIECE]*a[PIECES]))
        address, _, each, first, row = a[SOURCE:SOURCE+5]
        assert a[PIECES] % each == 0
        reads.append((address, Area(row, row+a[PIECES]//each, first, first+each*a[PIECE])))
    for defines, a in rows(desc):                                   # not all of its pages go, but any of them can
        assert q.card == LEAF
        (pages,) = {t.shape[0] for t in tensors if t.buffer_address() == a[PACKET]}
        assert pages == 1+a[ROWS]*(6+int(defines['RAPIDTT_COMBINE_OWNER']))*10
        puts.append((LAYOUT.shard(q.rank, HUB), a[ROW_KIND], pages*2048))
        reads.append((a[PACKET], Area(0, pages, 0, 2048)))
    for kind in waits(desc):
        names = plan.names[(q.rank, q.card), BESIDE if kind >= KINDS else ACROSS]
        (address, (end, page, first, size, row)), = [(at, name[-1]) for name, (n, at) in names.items() if n == kind % KINDS]
        (pages,) = {t.shape[0] for t in tensors if t.buffer_address() == address}
        takes.append((shard, kind, address, Area(row, end, first, first+size), (end-row, size) == (pages, page)))
    return tuple(puts), tuple(takes), tuple(reads)


def socket_ends(e):
    """id of a socket -> (sender, receiver, page) with the cards numbered over all ranks."""
    rank, base = e.storage.rank, LAYOUT.shard(e.storage.rank, HUB)
    ends = {id(s): (LAYOUT.shard(k, HUB), LAYOUT.shard(1-k, HUB), pitch) for (k, pitch), s in e.edges.host.items()}
    ends.update({id(s): (base+k, base+1-k, pitch) for (k, pitch), pair in e.edges.local.items() for s in pair})
    return ends


def draft_meets(q, name, defines, args, base):
    """The transfers of the draft model for one sequence (draft_wire.py, draft_head.py), which drive the links between the cards themselves."""
    if name == 'v41_draft_wire' and defines['RAPIDTT_WIRE_READER'] == '0':
        role, tx, first = int(defines['DRAFT_ROLE']), int(defines['RAPIDTT_WIRE_TX']), next(iter(args.values()))
        sender = draft_wire.SENDERS[role]
        assert tx == (sender == q.card)
        parts = [first[1]]
        if 'DRAFT_SHARED_REPLY' in defines:           # two launches on the leaf, one that receives both on the hub
            parts = [draft_wire.COMMON_PAGES, draft_wire.PAGES[draft_wire.REPLY]]
            assert first[1] == sum(parts)
        for n in parts:
            yield base+sender, base+1-sender, 2048, n*2048
    elif name == 'v41_draft_markov_choose' and defines['MARKOV_SYNC_TX'] == '1':
        for _ in range(int(defines['MARKOV_SYNC_STEPS'])):              # the other core receives at the same time
            yield base+HUB, base+LEAF, 128, 128
            yield base+LEAF, base+HUB, 128, 128


def programs(e, order, plan):
    """The programs of this rank's cards: shard -> [Program]. e: an engine or a draft model. plan: the transfers that Edges.begin() returned."""
    ends, base, tt = socket_ends(e), LAYOUT.shard(e.storage.rank, HUB), e.storage.dev.tt
    queues = {base+c: [] for c in range(LAYOUT.cards)}
    for q, i in order:
        fn, tensors, desc = q.ops[i]
        shard = base+q.card
        if fn is not tt.generic_op:
            tx, rx, pitch = ends[id(desc)]
            assert fn is (tt.experimental.send_async if shard == tx else tt.experimental.recv_async)
            assert pitch == tensors.buffer_page_size()
            queues[shard].append(Program('send_async' if shard == tx else 'recv_async', frozenset([tensors.buffer_address()]),
                                         meets=((tx, rx, pitch, tensors.shape[0]*pitch),)))
            continue
        tensors = [t for t in tensors if hasattr(t, 'buffer_address')]
        puts, takes, reads = direct(q, tensors, desc, plan)
        touches, names, meets = set(), [], []
        for name, defines, args in kernels(desc):
            names.append(name)
            for a in args.values() if name not in ('v41_direct_send', 'v41_direct_wait', 'v41_expert_reply_wire') else ():
                touches.update(v for v in a if isinstance(v, int) and v >= 1 << 28)
            touches.update(v for v in getattr(desc.kernels[len(names)-1], 'common_runtime_args', None) or () if isinstance(v, int) and v >= 1 << 28)
            meets += draft_meets(q, name, defines, args, base)
        # Besides, all buffers of its launch, but for those that only the transfers need.
        touches.update({t.buffer_address() for t in tensors}-{at for at, _ in reads}-{at for _, _, at, *_ in takes})
        lists = ('send',) if 'v41_direct_table' in names else ('need',) if any(to//LAYOUT.cards != e.storage.rank for to, *_ in puts) else ()
        # a product writes to its second argument: it may share the launch with another program
        adds = next(iter(next(kernels(desc))[2].values()))[1] if names[0] == 'v41_weight_stream_io' else None
        if names[0] == 'v41_sfpu_rows_io':
            _, defines, _ = next(kernels(desc))
            pitch, first, size = int(defines['VECTOR_PITCH']), int(defines['VECTOR_FIRST']), 16*desc.kernels[0].common_runtime_args[0]
            if size < pitch:                                    # the hub's part of the queries of the index, among those of the other cards
                adds = tensors[-1].buffer_address()
                reads += (adds, Area(0, tensors[-1].shape[0], first, first+size)),
        queues[shard].append(Program('+'.join(dict.fromkeys(names)), frozenset(touches), adds, puts, takes, reads, tuple(meets), lists))
    return queues


def check(steps, names=str):
    """steps: one after the other, shard -> [Program] of all ranks. Raises AssertionError. Returns the number of times that a place was used again."""
    queues, step_of = defaultdict(list), defaultdict(list)
    for n, step in enumerate(steps):
        for shard, programs in step.items():
            queues[shard] += programs
            step_of[shard] += [n]*len(programs)
    cards = sorted(queues)
    # who has to have begun before a program can end
    sends, gets, meets, tables = defaultdict(list), defaultdict(list), defaultdict(list), {}
    away = lambda a, b: a//LAYOUT.cards != b//LAYOUT.cards               # noqa: E731    on different hosts
    for c in cards:
        for i, p in enumerate(queues[c]):
            for to, kind, _ in p.puts:
                sends[to, kind].append((c, i))
            for to, kind, *place in p.takes:
                gets[to, kind].append((c, i, *place))
            for tx, rx, *what in p.meets:
                meets[tx, rx, *what, c == tx].append((c, i))
            if 'send' in p.lists:
                tables[c, step_of[c][i]] = i
    needs = defaultdict(list)
    for flag in {*sends, *gets}:
        sends[flag].sort(key=lambda at: (step_of[at[0]][at[1]], at[1]))             # a kind of a step has one sender
        assert len(sends[flag]) == len(gets[flag]), f'{names(flag)}: {len(sends[flag])} sends, {len(gets[flag])} waits'
        for at, (c, i, *_) in zip(sends[flag], gets[flag]):
            needs[c, i].append(at)
    for key in list(meets):
        one, other = meets[key], meets[(*key[:-1], not key[-1])]
        assert len(one) == len(other), f'a socket with {len(one)} and {len(other)} programs: {key}'
        for a, b in zip(one, other):
            needs[a].append(b)
    for c in cards:
        for i, p in enumerate(queues[c]):
            if 'need' in p.lists:
                needs[c, i] += [(to, tables[to, step_of[c][i]]) for to in {to for to, *_ in p.puts if away(c, to)}]
    # what is known to have ended when a program begins: on every card, the last one
    known = {c: dict.fromkeys(cards, -1) for c in cards}
    start = {c: [] for c in cards}
    at = dict.fromkeys(cards, 0)
    while any(at[c] < len(queues[c]) for c in cards):
        moved = False
        for c in cards:
            while at[c] < len(queues[c]):
                i = at[c]
                if len(start[c]) == i:
                    start[c].append(dict(known[c]))
                    moved = True
                if any(len(start[a]) <= k for a, k in needs[c, i]):
                    break
                for a, k in needs[c, i]:
                    for o in cards:
                        known[c][o] = max(known[c][o], start[a][k][o])
                known[c][c] = i
                at[c] += 1
                moved = True
        assert moved, 'all cards wait: ' + '; '.join(f'{c}: {queues[c][at[c]].what}' for c in cards if at[c] < len(queues[c]))
    # nobody may still use a place, or have the last flag of its kind before it, when the next transfer is sent
    again = 0
    places = defaultdict(list)
    for (to, kind), puts in sends.items():
        for (c, i), (_, j, address, *place) in zip(puts, gets[to, kind]):
            places[to, address, *place].append((j, c, i, kind))
            places[to, 'flag', kind, True].append((j, c, i, kind))
    for (to, where, area, whole), messages in places.items():
        messages.sort()
        users = [n for n, p in enumerate(queues[to]) if where in p.touches and (whole or p.adds != where) or any(at == where and part.meets(area) for at, part in p.reads)]
        for m, (j, c, i, kind) in enumerate(messages):
            before = [x for x, *_ in messages[:m]] if where == 'flag' else [n for n in users if n < j]
            if before:
                again += 1
                last = max(before)
                assert start[c][i][to] >= last, (f'{names((to, kind))} can come to card {to} while it still runs program {last}, {queues[to][last].what}, '
                                                 f'which uses its place: sent by program {i} of card {c}, {queues[c][i].what}, for program {j}')
    # A list is not sent before the last one has been used: a sender looks its place up ahead of the pieces, and they have been waited for.
    for (to, kind), puts in sends.items():
        for (c, i), (_, j, *_) in zip(puts, gets[to, kind]):
            if away(c, to):
                assert j < tables.get((to, step_of[c][i]+1), len(queues[to])), f'card {to} sends the next list before it has waited for {names((to, kind))}'
    return again


class Addresses:
    """Buffers with addresses of their own, for programs() to know them by."""
    def __init__(self):
        self.next = count(1 << 28, 64)

    def of(self, graph):
        """A class of graphs whose alloc() makes such buffers."""
        addresses = self.next

        class Placed(graph):
            def alloc(self, *args):
                t = super().alloc(*args)
                a = next(addresses)
                t.buffer_address = lambda: a
                return t
        return Placed
