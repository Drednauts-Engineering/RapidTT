"""Weights that the memory brings to the cores of a product by itself, while the cards compute something else.

    self.out = Matrix(cards, weights, ..., deep=True)
    self.ahead = Ahead(cards, [(m, 13) for layer in self.layers for m in (layer.out, layer.down)])
    self.ahead.begin()                  # in every step, before its first product
    y = layer.out.step(x)               # as ever, in the order of the list

The cores in the GDDR (DRISCs, with a program of TT-NN: the tensor prefetcher) push the matrices of the list, block after block, into a ring in
the L1 of each core of the product. So the memory goes on while the cores compute attention, sums or norms, for which it has nothing to do. The
other products read their weights as before (nn/dense.py), and so do the cores of a matrix from where its format changes on. Cards that cannot do
that, and the simulator, read all of them so.

The memory pushes as soon as it knows of room in the ring, with all it has. A product that reads its weights at that time takes twice as long. So a
product that has emptied the ring tells the memory only of as much room as it can fill until then. The rest is told when the next product has read its
weights, if what comes behind that leaves the memory alone. Or else the next experts tell it, as soon as each core has its own weights (nn/moe.py):
that is a long time before they are done.

The matrices can be on two numbers of cores, with a ring for each (rings=2). The memory pushes one matrix after the other, and the next one waits until its
ring has room, also if there was some for another one: queue() says in which order. Then what the memory has pushed when somebody begins to read depends on
all programs before that: timeline() goes through a step with the us that they take.

The memory is always asked for one step more than the cards have begun. So the first weights of a step come while the host prepares it. The host
asks (cards.Recording.run): on two hosts TT-NN cannot do that from a recording.
"""
from collections import Counter, namedtuple
from itertools import groupby
from math import inf, prod

import numpy as np

from . import push
from .cards import BANKS
from .launch import Launch
from .rows import everywhere
from .weights import TILE_BYTES

PUSHED = 435e3                      # bytes in a us that the cores in the memory push to all cores of a product together
SLOWLY = 450e3                      # and those of two rings while the cards compute. They push 500 (push.py), but who reads there himself must not wait for them
# The memory serves its ports in turn, by weights that stay in the card. TT-NN gives other ones to the ports of the cores in it, also while these
# only wait. Then every product that reads its weights itself takes 10 % longer, and if the process dies, those of whoever has the card next.
ALIKE = dict(free_sender_mpfe_weight=0, noc1_sender_mpfe_weight=0, ordinary_mpfe_weight=0)         # as behind a reset
UNIT = 16                           # bytes in which both sides count what is in the ring
# In the list of a step: a program that reads weights itself. The memory stands still for the us until each core has its own ones, and the program takes `rest`
# us more. tells: it says then that the memory can go on (Ahead.give). Otherwise the next one of these does. lead: for so many us the program reads less than
# the memory has, and the memory goes on.
Own = namedtuple('Own', 'reads rest tells lead', defaults=(True, 0.))


class Busy(float):
    """In the list of a step: from now on the memory has other weights to bring for so many us, which somebody has asked for (push.ask), while the programs go on."""




class Turn(namedtuple('Turn', 'size config start before first owed hold more')):
    """For a product: bytes of the ring, the addresses of the page that both sides keep about it, of the ring, of where the last product has ended and
    of the first block of this one. Units of room that nobody has told the memory yet, before it and behind it. And blocks of zeros behind its own."""
    @property
    def args(self):
        """What a kernel needs that takes the blocks: Blocks in nn_ring.hpp"""
        return [self.config, self.before, self.first, self.owed, self.hold]


def with_experts(events, router, experts, us):
    """The programs of a step, if the memory brings the first weights of the experts as soon as the router has chosen (push.py). router, experts: which of the events
    they are. us: what it takes for a unit for every core. They come while the programs between these two run, as far as there is time."""
    all_, before = events[experts], sum(e.reads+e.rest if isinstance(e, Own) else e[1] if isinstance(e, tuple) else e for e in events[router+1:experts])
    us = min(us, all_.reads)
    return [*events[:router+1], Busy(us), *events[router+1:experts], all_._replace(reads=max(all_.reads-min(us, before), 1.)), *events[experts+1:]]


def places(blocks, ring):
    """Where the blocks of a step stand in a ring of so many bytes. blocks: (bytes, number) for each matrix. The rule is that of TT-NN: a block
    stands at a multiple of its size, and none across the end. What is left out counts as if it was there. Returns for each matrix where the one
    before it has ended, where it begins, and what both sides count for it. None if the step does not end where it began, at the start of the
    ring: its products are recorded with these places."""
    at, found = 0, []
    for size, number in blocks:
        whole, first = ring//size*size, -(-at//size)*size
        first, skipped = (0, ring-at) if first >= whole else (first, first-at)
        laps, end = divmod(first+number*size, whole)
        found.append((at, first, skipped+number*size+laps*(ring-whole)))
        at = end
    return found if at == 0 else None


def fitting(blocks, room):
    """A ring of nearly `room` bytes: its size, places(), and how many blocks of zeros come behind the last matrix, so that the step ends where it
    began. They take the memory a few us. A small ring would be full before the memory has used all the time that it has."""
    last, number = blocks[-1]
    least, enough = max(size for size, _ in blocks), 7*room//8
    for more in range(room//last):
        step = last if more else 64
        for size in range(room//step*step, max(least, enough)-1, -step):
            if found := places([*blocks[:-1], (last, number+more)], size):
                return size, found, more
    raise ValueError(f'no ring of up to {room} bytes ends a step where it began')


def largest(matrices):
    """The number of cores that have the most bytes of these matrices."""
    every = [m.runs[0].cores for m in matrices]
    return max(every, key=lambda n: sum(prod(m.runs[0].matrices[0].shape) for m, of in zip(matrices, every) if of == n))


def whole(matrices):
    """{cores: bytes of L1 on each of them that hold all of the largest matrix for so many}: with such rings nobody waits in the middle of a matrix."""
    most = Counter()
    for m in matrices:
        run = m.runs[0]
        most[run.cores] = max(most[run.cores], prod(run.matrices[0].shape)//1024*TILE_BYTES[run.formats[0]]//run.cores)
    return dict(most)


class Ring:
    """The L1 that the memory fills for the matrices on so many cores."""
    def __init__(self, matrices, room):
        self.matrices, self.owed, self.next = matrices, 0, 0       # owed: units of room that nobody has told
        if not matrices:
            # Just the experts. The first block fills the ring; the sender looks for letters while the second waits until close().
            self.cores, self.size, self.more = 2*BANKS, 8*TILE_BYTES['bfp8'], 0
            self.blocks, self.places = [(self.size, 2)], [(0, 0, 2*self.size)]
            return
        self.cores = matrices[0].runs[0].cores
        kinds = {(m, *m.runs[0].piece, m.runs[0].formats, m.runs[0].matrices[0].shape[-2]) for m in matrices}
        for m, high, columns, formats, inputs in kinds:
            if not m.deep or self.cores % BANKS or columns > 8 or len(m.runs[0].matrices) > 1:
                raise ValueError(f'the memory cannot push {inputs} rows in {formats} for {self.cores} cores in blocks of {high} x {columns} tiles')
        size = {m: high*columns*TILE_BYTES[formats[0]] for m, high, columns, formats, _ in kinds}
        self.blocks = [(size[m], m.runs[0].matrices[0].shape[-2]//(32*m.runs[0].piece[0])) for m in matrices]
        self.size, self.places, self.more = fitting(self.blocks, room)

    def counts(self):
        """For each block of a step, those of zeros, too: what both sides have counted behind it since the step began, in bytes."""
        found, before = [], 0
        for k, ((size, number), (_, first, taken)) in enumerate(zip(self.blocks, self.places)):
            number += self.more*(k+1 == len(self.places))
            whole = self.size//size*size
            behind = [(b+1)*size+(first+(b+1)*size)//whole*(self.size-whole) for b in range(number)]
            found.append([before+taken-behind[-1]+n for n in behind])
            before += taken
        return found

    def open(self, cards):
        tt, p = cards.tt, Launch(cards)
        self.space = tt.experimental.create_prefetcher_pipe_space(
            cards.mesh, sender_cores=tt.CoreRangeSet(set()), receiver_domain=p.cores(range(self.cores)), ring_size=self.size,
            max_receivers_per_pipe=self.cores//BANKS, num_dram_senders=2*BANKS)
        self.pipes = tt.experimental.create_prefetcher_pipes_for_tensor_prefetcher(self.space, [(b, p.cores(range(b, self.cores, BANKS))) for b in range(BANKS)])
        self.pushed = [(m.runs[0].matrices[0], n) for m, (_, n) in zip(self.matrices, self.blocks)]
        if not self.matrices:
            zeros = np.zeros((16, self.cores, TILE_BYTES['bfp8']), np.uint8)
            self.pushed.append((cards.tiles([zeros]*cards.per_host, (16*32, 32*self.cores), 'bfp8', (16, 1)), 2))
        if self.more:
            last = self.matrices[-1].runs[0]
            high, columns = last.piece[0]*self.more, last.piece[1]
            zeros = np.zeros((high, self.cores*columns, TILE_BYTES[last.formats[0]]), np.uint8)
            self.pushed.append((cards.tiles([zeros]*cards.per_host, (32*high, 32*self.cores*columns), last.formats[0], (high, columns)), self.more))

    def turn(self, hold):
        """For the product of its next matrix, behind which so many units are not told, if there are so many."""
        (before, first, taken), start = self.places[self.next], self.space.buffer_address()
        self.next += 1
        owed, self.owed = self.owed, min(hold, self.owed+taken//UNIT)
        return Turn(self.size, self.space.config_address(), start, start+before, start+first, owed, self.owed, 0 if self.next < len(self.places) else self.more)

    def tell(self, rest=0):
        """For a program that tells the memory of all room but so many units: three arguments of nn::ring::resume()"""
        told, self.owed = self.owed-rest, rest
        return [self.cores, self.space.config_address(), told]


def queue(rings, turns, late=0):
    """[(ring, the how many-th matrix there)] in the order in which the memory pushes those of a step. turns: the ring of each, in the order of their
    products. A matrix comes when the one before it in its ring has been used, also before others that are used first, but only if there is room for all of
    it: otherwise the memory stays at it until its product, and that waits for the others. late: those on the most cores let so many others go before them, if
    these are used first."""
    last, seen, found = dict.fromkeys(rings, -1), Counter(), []
    for i, ring in enumerate(turns):
        k = seen[ring]
        found.append((last[ring] if ring.places[k][2] <= ring.size else i-1, i, ring, k))
        last[ring] = i
        seen[ring] += 1
    order = [f[1:] for f in sorted(found, key=lambda f: f[:2])]
    wide = max(rings, key=lambda r: r.cores) if late else None
    for f in [f for f in order if f[1] is wide]:
        if behind := [g for g in order[order.index(f)+1:] if g[1] is not wide and g[0] < f[0]][:late]:
            at = order.index(behind[-1])
            order.remove(f)
            order.insert(at, f)
    return [(ring, k) for _, ring, k in order]


def pieces(blocks):
    """[(ring, how many of its blocks)] for the ring of each block, one after the other"""
    return [(ring, sum(1 for _ in some)) for ring, some in groupby(blocks)]


def timeline(rings, order, events, rate=SLOWLY):
    """What the memory is told in a step, so that it stands still whenever a program reads its weights itself, and has pushed all that it could before.
    order: in which it pushes, pieces(). None: always the block that is needed first, of the rings that have room by then. With the order that comes of that a step goes on whatever the us are
    in truth: what a block has waited for was used by products that need nothing behind it.
    events: the programs of the step in their order: (ring, us) for the product of the next matrix from there, the us of others, and Own.
    Returns the us of the step, for every product the units of room that are not told by its end, for every Own that tells the products before it, and for
    each ring the units that are not told when it has its weights, and the order. If the us are wrong, somebody waits longer, but never forever: whatever a product needs, the
    memory has been told of by then."""
    counts, quiet = {r: r.counts() for r in rings}, False       # quiet: the memory stands still until somebody says so
    users = {r: [i for i, e in enumerate(events) if isinstance(e, tuple) and e[0] is r] for r in rings}
    # Of each ring the blocks of a step: what both sides have counted behind it, the us that it takes, and who needs it
    blocks = {r: [(n, size*r.cores/rate, user) for (size, _), some, user in zip(r.blocks, counts[r], users[r]) for n in some] for r in rings}
    line, pushed = order and [r for r, n in order for _ in range(n)], []            # the ring of each block so far, in two steps
    # Of each ring the bytes that the memory can have pushed, when the cards have used what they have, and since when. At first the rings are full.
    room, there = {r: [(r.size, -inf)] for r in rings}, {r: [(0, -inf)] for r in rings}
    clock, seen, count = -inf, Counter(), Counter()         # when the memory is ready for its next block, and how many it has pushed

    def ready(ring):
        """For its next block: since when there is room, who needs it, and the ring"""
        lap, i = divmod(count[ring], len(blocks[ring]))
        behind = lap*counts[ring][-1][-1]+blocks[ring][i][0]
        while seen[ring] < len(room[ring]) and room[ring][seen[ring]][0] < behind:
            seen[ring] += 1
        return max(clock, room[ring][seen[ring]][1]) if seen[ring] < len(room[ring]) else inf, blocks[ring][i][2], ring

    def push(until=inf):
        nonlocal clock
        lap = min(count[r]//len(blocks[r]) for r in rings)
        if lap == 2 or quiet:
            return False
        begin, _, ring = ready(line[len(pushed) % len(line)]) if line else min((ready(r) for r in rings if count[r]//len(blocks[r]) == lap), key=lambda w: w[:2])
        if begin >= until:
            return False
        n, us, _ = blocks[ring][count[ring] % len(blocks[ring])]
        clock = begin+us
        count[ring] += 1
        pushed.append(ring)
        there[ring].append((lap*counts[ring][-1][-1]+n, clock))
        return True
    now, turn, products, stops, known = 0., Counter(), [], [], []
    for e in events:
        if isinstance(e, Own):
            if not quiet:
                while push(now+e.lead):
                    pass
                known.append({r: there[r][-1][0] for r in rings})
            if e.tells:
                stops.append((len(products), {r: room[r][-1][0] for r in rings}))
                clock = max(clock, now+e.reads)
            quiet, now = not e.tells, now+e.reads+e.rest
        elif isinstance(e, tuple):
            ring, us = e
            mine = counts[ring][turn[ring]]
            for n in mine:
                while there[ring][-1][0] < n:
                    if not push():
                        raise ValueError(f'product {len(products)} waits for the memory, and that for a product or a program behind it')
                now = max(now, next(t for m, t in reversed(there[ring]) if m <= n))+us/len(mine)
                room[ring].append((ring.size+n, now))
            turn[ring] += 1
            products.append((ring, ring.size+mine[-1], len(known)))
        elif isinstance(e, Busy):
            clock = max(clock, now)+e
        else:
            now += e
    known.append(dict.fromkeys(rings, inf))
    return (now, [(n-min(n, known[i][ring]))//UNIT for ring, n, i in products],
            [(before, {r: (n-min(n, known[i+1][r]))//UNIT for r, n in now.items()}) for i, (before, now) in enumerate(stops)],
            pieces(pushed[:sum(map(len, blocks.values()))]))


def best(rings, turns, steps, whole=False):
    """The order in which the memory pushes, for steps of all kinds the same: that with the shortest first one of them (timeline). steps: lists of events. whole: it can
    only go to another ring behind a matrix. Returns pieces()."""
    ways = [pieces(r for r, k in queue(rings, turns, late) for _ in r.counts()[k]) for late in range(4 if len(rings) > 1 else 1)]

    def took(order):
        try:
            return timeline(rings, order, steps[0])[0]
        except ValueError:                                  # in this order somebody would wait forever
            return inf
    if len(rings) > 1 and not whole and len(order := timeline(rings, None, steps[0])[3]) <= push.PIECES:
        ways.append(order)
    us, i = min((took(order), i) for i, order in enumerate(ways))
    if us == inf:
        raise ValueError('in no order the memory comes through a step')
    return ways[i]


def matrices_of(order):
    """[(ring, the how many-th matrix there)] in the order of pieces() that end behind matrices"""
    found, at, left = [], Counter(), Counter()
    for ring, n in order:
        left[ring] += n
        while at[ring] < len(ring.blocks) and left[ring] >= (some := ring.blocks[at[ring]][1]+ring.more*(at[ring]+1 == len(ring.blocks))):
            found.append((ring, at[ring]))
            left[ring] -= some
            at[ring] += 1
    return found


class Ahead:
    mail = None                                             # a push.Mail, if the memory brings experts, too

    def __init__(self, cards, matrices, room=512 << 10, prompt=True, rings=1, experts=None):
        """matrices: those of a step in its order, each with the us from its product to the next one that reads its weights itself: inf, if the memory
        is to push on without a pause. Or, for more than one ring, all programs of the step in their order: (matrix, us of its product), the us of others, and
        Own for those that read weights themselves (or a list without a pause). Or {rows: such a list}, if these are not the same for steps of all kinds.
        A ring is for those on the same number of cores, a multiple of the banks. rings: for so many of these numbers, those with the most bytes, and the
        others are read as before. room: bytes of L1 for all rings, on every core: as much as the memory can bring during the longest pause of a step
        (tests/test_nn_speed.py: test_ring), or {cores: the bytes for that ring}. prompt: the next product behind one of these tells the memory of the rest of
        the room, not the next experts. experts: an Experts (moe.py). The memory brings what a router chooses of all that are like it. With no matrices it brings just these."""
        if not matrices and experts:
            ring = Ring([], 0)
            self.cards, self.prompt, self.size = cards, False, ring.size
            self.matrices, self.rings, self.order = (), [ring], [(ring, 2)]
            self.next, self.begun, self.stood, self.stops = 0, 0, 0, None
            return self._open(experts, False)
        steps = matrices if isinstance(matrices, dict) else {None: matrices}
        matrices = [e[0] for e in next(iter(steps.values())) if isinstance(e, tuple) and not isinstance(e, Own)]
        every, bytes = [m.runs[0].cores for m in matrices], Counter()
        for m, cores in zip(matrices, every):
            if cores % BANKS == 0:
                bytes[cores] += prod(m.runs[0].matrices[0].shape)
        if not bytes:
            raise ValueError(f'the memory cannot push for {sorted(set(every))} cores')
        numbers = [cores for cores, _ in bytes.most_common(rings)]
        most = [max(prod(m.runs[0].matrices[0].shape)//cores for m, of in zip(matrices, every) if of == cores) for cores in numbers]     # of a core
        self.rings = [Ring([m for m, of in zip(matrices, every) if of == cores], room[cores] if isinstance(room, dict) else room*mine//sum(most))
                      for cores, mine in zip(numbers, most)]
        self.cards, self.prompt, self.size = cards, prompt, sum(r.size for r in self.rings)
        self.matrices, self.turns = zip(*((m, self.rings[numbers.index(of)]) for m, of in zip(matrices, every) if of in numbers))
        mine = {m: r for m, r in zip(self.matrices, self.turns)}
        # Our own sender can go to the other ring in the middle of a matrix (push.py)
        split = cards.push and len(self.rings) == 2 and len(self.matrices)+2 <= push.MOST
        if any(isinstance(e, Own) for events in steps.values() for e in events):
            steps = {rows: [(mine[e[0]], e[1]) if isinstance(e, tuple) and not isinstance(e, Own) and e[0] in mine else
                            e[1] if isinstance(e, tuple) and not isinstance(e, Own) else e for e in events] for rows, events in steps.items()}
            self.order = best(self.rings, self.turns, [*steps.values()], whole=not split)
            self.plans = {rows: timeline(self.rings, self.order, events)[1:3] for rows, events in steps.items()}
        else:                                               # every program that asks tells of all room
            self.order = pieces(r for r, k in queue(self.rings, self.turns) for _ in r.counts()[k])
            self.plans = {rows: ([(r.size-int(min(us*PUSHED/r.cores, r.size)))//UNIT for m, us in events for r in [mine.get(m)] if r], None)
                          for rows, events in steps.items()}
            if len(self.rings) > 1 and any(any(holds) for holds, _ in self.plans.values()):
                raise ValueError('for two rings a pause takes the us of all programs')
        self.holds, self.stops = next(iter(self.plans.values()))        # of the step that has begun
        self.next, self.begun, self.stood = len(self.matrices), 0, 0    # the product whose turn it is, steps, and the pauses of this one so far
        self._open(experts, split)

    def _open(self, experts, split):
        cards, tt = self.cards, self.cards.tt
        if not tt.experimental.is_tensor_prefetcher_supported(cards.mesh) or not (self.matrices or cards.push):
            return
        for ring in self.rings:
            ring.open(cards)
        wide = max(self.rings, key=lambda r: r.cores)
        # The senders look for letters while they wait for room for the next step. If all of it fits, they are done with it too early, and nobody would read the last ones
        facts = experts.facts() if experts and cards.push and wide.counts()[-1][-1] > wide.size else ()
        flag = everywhere(cards, 16) if facts else None
        if split:                                           # the matrices of each ring, and the order for itself
            self.requests = [(ring, ring.pushed) for ring in self.rings]
            again = push.signal(cards, self.rings, self.requests, [(self.rings.index(ring), n) for ring, n in self.order], facts)
        else:
            found = {ring: iter(ring.pushed) for ring in self.rings}
            order = [(ring, x) for ring, k in matrices_of(self.order) for x in (next(found[ring]), *(found[ring] if k+1 == len(ring.places) else ()))]
            self.requests = [(ring, [x for _, x in some]) for ring, some in groupby(order, lambda x: x[0])]
            again = push.signal(cards, self.rings, self.requests, facts=facts)
        if cards.push and not again:
            raise ValueError(f'our sender has no room for the list of these {len(self.matrices)} matrices on {len(self.rings)} rings')
        tt.experimental.start_tensor_prefetcher(cards.mesh, **ALIKE)
        cards.ahead = self
        for m in self.matrices:
            m.ring = self
        tt.synchronize_device(cards.mesh)                   # the weights are there
        if again:
            self.requests.insert(0, again)
            self.ask()                                     # each sender keeps the order and places on its own card
            self.requests = [again]
        self.ask()
        if again:
            at, senders = push.check(cards, again[0])
            if facts and len(senders[0]) == 2*BANKS and all(sorted(mine) == sorted(senders[0]) for mine in senders):
                self.mail = push.Mail(at+12, senders[0], flag, experts.kind)        # behind what check() reads: nn_push.hpp

    def needed(self, matrix):
        """So many matrices of a step have to come up to this one: what a letter to the senders may not overtake (nn_push.hpp: Letter). 0 if the memory does not bring it"""
        return self.matrices.index(matrix)+1 if matrix in self.matrices else 0

    @property
    def waits(self):
        """Whether a program that reads its weights itself has to tell the memory then to go on."""
        return self.stood < len(self.stops) and self.stops[self.stood][0] == self.next if self.stops is not None else any(r.owed for r in self.rings)

    def ask(self):
        """For all weights of one step. Each host asks for those of its own cards: they are all that TT-Metal knows (native/fabric.cpp). If a new
        version of it knew others, the first request, and not the last one, would fail."""
        for ring, pushed in self.requests:
            self.cards.tt.experimental.queue_tensor_prefetcher_request(self.cards.mesh, pushed, prefetcher_pipes=ring.pipes)

    def begin(self, rows=None):
        """A step begins, or its recording. rows: which of the lists is for it."""
        if self.cards.ahead is not self or not self.matrices:
            return
        if self.next < len(self.matrices):
            raise RuntimeError(f'a step has ended after {self.next} of {len(self.matrices)} products whose weights the memory brings: the rest of '
                               'them is still in the ring. The cards must be opened again')
        self.next, self.stood, self.begun = 0, 0, self.begun+1
        self.holds, self.stops = self.plans.get(rows, (self.holds, self.stops))
        for ring in self.rings:
            ring.next = 0
        if not self.cards.tt.is_trace_capture_active(self.cards.mesh):
            self.ask()

    def forget(self):
        """The recording of a step has failed, and nothing of it has run."""
        self.next, self.stood = len(self.matrices), len(self.stops or ())
        for ring in self.rings:
            ring.owed = 0

    def turn(self, matrix):
        """For the product of this matrix, which must be the next one of the list."""
        i = self.next
        if i == len(self.matrices) or self.matrices[i] is not matrix:
            raise RuntimeError(f'product {i} of the {len(self.matrices)} whose weights the memory brings is another one, or begin() was not called')
        self.next = i+1
        return self.turns[i].turn(self.holds[i])

    def answer(self):
        """Now the memory has time for the next weights: a program begins or ends."""
        if self.next == len(self.matrices):
            self.stood = len(self.stops or ())
        if any(r.owed for r in self.rings):
            self._empty([0]*len(self.rings))

    def give(self):
        """The same for a program that tells the memory itself, on every core that has a ring: three common arguments for each of them (nn::ring::resume)."""
        if self.stops is None:
            return [a for r in self.rings if r.owed for a in r.tell()]
        if self.next == len(self.matrices) and self.stood == len(self.stops):       # no part of a step
            return []
        if not self.waits:
            raise RuntimeError(f'a program that reads its weights itself is not in the list, behind {self.next} products and {self.stood} others like it')
        self.stood += 1
        return [a for r, rest in self.stops[self.stood-1][1].items() if r.owed > rest for a in r.tell(rest)]

    def wake(self, p, rows, busy, reading, once=0):
        """What give() has for the program p, if the plan of the step says that it reads from the memory itself and tells it then to go on. Otherwise
        nothing. busy: the cores with its kernels, which tell when they have all. The others that have a ring wait `once` clocks, and so many for each run
        of `rows`."""
        told = self.give() if self.stops is not None and self.waits else []
        if idle := sorted({*range(max(told[::3], default=0))}-{*busy}):
            p.move('nn_ring_wait', idle, common=[rows.table.buffer_address(), *told], told=len(told)//3, reading=reading, once=once)
        return told

    def _empty(self, rest):
        """Tell the memory of all the room there is, and throw away so many bytes of each ring: of all at once, because it pushes for them in turn."""
        p, area, first = Launch(self.cards), self.cards.exchange.area, 0
        rings = sorted(zip(self.rings, rest), key=lambda r: -r[0].cores)
        for n in range(len(rings), 0, -1):                  # so many rings have these cores
            p.move('nn_ahead', range(first, rings[n-1][0].cores), common=[v for r, bytes in rings[:n] for v in (r.space.config_address(), r.owed, bytes//UNIT)],
                   rings=n)
            first = rings[n-1][0].cores
        p.run(area, area)
        for ring in self.rings:
            ring.owed = 0

    def close(self):
        """The cores in the memory do not stop before they have pushed all that was asked for: the next step, and the rest of one that broke off."""
        broken = self.next < len(self.matrices)
        self._empty([sum(n for _, _, n in r.places)+(sum(n for _, _, n in r.places[r.next:]) if broken else 0) for r in self.rings])
        self.cards.tt.experimental.stop_tensor_prefetcher(self.cards.mesh)
        self.cards.ahead = None
        for m in self.matrices:                             # now the cores read them
            m.ring = None
