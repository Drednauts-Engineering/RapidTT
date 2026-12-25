"""Which recorded steps to keep while several requests run.

A server needs some twenty shapes of a step: the rows of one to eight people, drafted or not, near the beginning of their texts or
beyond, where the index is another one. To record a shape takes 0.3 to 1.4 s, in which everybody waits. So ``BatchPlanCache`` records
the usual ones at the start (``warm_buckets()``), the others when they are needed, and drops one only if there is no room for the next:

* What a shape takes is measured when it is recorded: the buffers on each card that were not there before (``settle()``). It is
  known from then on, also after the plan is dropped. Before, the plan of the most similar shape stands for it.
* There is room if these buffers fit into the holes, one by one as TT-Metal puts them there (room.py), and behind them KEEP, for what
  comes and goes. The largest hole alone is no measure. Once some plans were dropped it no longer grew, although 400 MB had become
  free. So every new shape cost all other plans, and a load of 8 people recorded the same shapes up to 12 times: 34 s of 145.
* The plan that nobody has used for the longest time goes first, one at a time, until there is room.
* The planes that the engine keeps whatever plan goes (KV pages, fixed weights) belong to no plan, though a build can make them.

Both ranks drop the same plans: each says whether it has room, and one without is enough.

One request at a time, in the decode CLI and in the server, keeps ``PlanCache``.
"""
import struct
import sys
import time

from . import room
from ..spec import LAYOUT, MODEL
from .card_weights import WORKSPACE
from .plan_cache import PlanCache

BLOCK = MODEL.draft.block if MODEL.draft else 0     # proposals of a drafted block
DRAFTED = 1+BLOCK                   # its rows: the last token and the proposals
CAPACITY = 24                       # plans, for the descriptors on the host
BANKS = 8
MIB = (1 << 20)//BANKS              # sizes are those in one bank, see room.py
# Buffers for which there is always room, per card for the traces and the DRAM. The encoder of images works on the last card. It was
# tried with the workspace in one piece (tests/test_vision.py). On the other one nobody takes more than 8 MiB at a time.
KEEP = [sizes for card in range(LAYOUT.cards) for sizes in ([8*MIB], [WORKSPACE//BANKS] if card == LAYOUT.cards-1 else
                                                            [16*MIB]*(WORKSPACE//BANKS//(16*MIB)))]
GUESS = [16*MIB], [8*MIB]*12        # a shape before any has been measured: its trace, its other buffers
RECORDINGS = [16*MIB], [36*MIB], [16*MIB], [16*MIB]     # of the draft, or to move accepted rows: at most, on both cards
# Canonical plan buckets for zero mid-run captures (ordered highest priority first).
DECODE_BUCKETS = tuple((b, True) for b in (5, 6, 7, 8, 4, 2)) + ((8, False),)
# Eight rows come first: of eight people, or of fewer with drafts. Save the last short capture for narrow prefill.
DECODE_BUCKETS_MULTI = ((8, True), (7, True), (6, True), (5, True), (8, False))
# With the index of long texts: the end of a prompt behind the chunks, one person, several.
LONG_MULTI = ((1, True, 0, False), (DRAFTED, True, 0, False), (8, True, 4, False), *((b, True, 0, True) for b in (8, 7, 6, 5)))
CANONICAL_BUCKETS = ((1, True), *DECODE_BUCKETS)
EXTENDED_BUCKETS = ((12, True), (16, True))


class BatchPlanCache(PlanCache):
    def __init__(self, storage):
        super().__init__(storage)
        # Retained plans use the dual-pool lifetime. A full Python collection
        # at each request retirement stalls all other live sequences.
        self.dual = True
        self.storage = storage
        self.costs = {}            # key: the sizes of its buffers, per card for the traces and the DRAM
        self.places = {}           # key of a plan: {address: size} of the same
        self.before = None         # (key, buffers, planes) before the build that is not settled yet
        self._warming = False

    def _rooms(self):
        """[({address: size} of the buffers, holes)] of the traces and of the DRAM of every card."""
        tt = self.device.tt
        return [room.read(tt.get_memory_view(card, kind)) for card in self.device.cards
                for kind in (tt.BufferType.TRACE, tt.BufferType.DRAM)]

    def _planes(self):
        """{name: size} of the planes that stay, per card."""
        kinds = 'pages', 'fixed', 'shared'
        return [{(kind, name): -(-t.shape[0]//BANKS)*(-(-t.buffer_page_size()//64)*64) for kind in kinds
                 for name, t in getattr(self.storage, kind)[card].items() if hasattr(t, 'shape')}
                for card in range(len(self.device.cards))]

    def settle(self):
        """The plan that was built last has run once, so it has all of its buffers. Nothing else has taken room meanwhile."""
        if self.before is None:
            return
        (key, before, planes), self.before = self.before, None
        own = [{at: size for at, size in used.items() if was.get(at) != size}
               for (used, _), was in zip(self._rooms(), before, strict=True)]
        for card, (now, then) in enumerate(zip(self._planes(), planes, strict=True)):
            for name in now.keys()-then.keys():
                own[2*card+1].pop(next((at for at, size in own[2*card+1].items() if size == now[name]), None), None)
        self.places[key] = own
        self.costs[key] = [list(buffers.values()) for buffers in own]

    def _cost(self, key):
        """The sizes of the buffers of a shape, or of the one like it: with the same index, and with as many rows or the next more."""
        if key in self.costs or not self.costs:
            return self.costs.get(key) or [sizes for _ in self.device.cards for sizes in GUESS]
        index = lambda k: [x for x in k[2:] if str(x).startswith('tp4.')]
        like = [k for k in self.costs if index(k) == index(key)] or list(self.costs)
        return self.costs[min(like, key=lambda k: (k[0] < key[0], abs(k[0]-key[0])))]

    def _fits(self, rooms, key):
        return all(room.fits(holes, [*sizes, *keep]) for (_, holes), sizes, keep in zip(rooms, self._cost(key), KEEP))

    @staticmethod
    def _sync_flag(link, flag):
        """Whether it is set on one of the ranks."""
        return any(any(said) for said in link.both(58, 1, struct.pack('<i', int(flag))))

    def _drop(self, key, rooms):
        """Evict a plan. The rooms without it."""
        self._evict(key)
        own = self.places.pop(key, None)
        if own is None:             # the first one of all, with which the engine took buffers of its own
            after = self._rooms()
            self.costs[key] = [[size for at, size in was.items() if at not in used] for (was, _), (used, _) in zip(rooms, after)]
            return after
        return [({at: size for at, size in used.items() if at not in gone}, room.without(holes, gone))
                for (used, holes), gone in zip(rooms, own, strict=True)]

    def get(self, engine, key, build):
        self._uses[key] += 1
        if key in self.plans:
            self.plans.move_to_end(key)
            return self.current
        self.before = None
        if self.plans:
            self._sync()
            rooms = self._rooms()
            # Startup has already admitted the capture on BOTH ranks. Never run
            # the request-time replacement policy against the short-index plans.
            while (not self._warming and self.plans and
                   self._sync_flag(engine.link, len(self.plans) >= CAPACITY or not self._fits(rooms, key))):
                rooms = self._drop(next(iter(self.plans)), rooms)
            self.before = key, [used for used, _ in rooms], self._planes()
        plan = build(engine, key[0], engine.micro, key[1])
        self.builds[key] += 1
        self.plans[key] = plan
        return plan

    def warm_buckets(self, engine, *, buckets=None, max_batch=None, shorts=None, link=None, multi_dspark=True):
        """Warm valid causal inputs. An explicit list warms only the requested target plans."""
        from .kv_plan import multi
        explicit = buckets is not None
        if buckets is None and shorts is None and multi_dspark and multi() and engine.draft_block:
            return self.warm_multi_dspark(engine, max_batch=max_batch, link=link)
        if buckets is None:
            cap = min(int(max_batch or engine.micro), 2 * engine.micro)
            buckets = CANONICAL_BUCKETS + tuple(b for b in EXTENDED_BUCKETS if b[0] <= cap)
            if multi() and engine.draft_block:
                specs = [(1, True, 0, False), (DRAFTED, True, 0, False)]
                specs.extend((b, predict, 0, predict) for b, predict in buckets[1:])
                return self._warm(engine, specs, shorts, link, long_pass=shorts is None)
        specs = [(b, predict, 0, False) for b, predict in buckets]
        return self._warm(engine, specs, shorts, link, targets_only=explicit)

    def warm_multi_dspark(self, engine, *, max_batch=None, link=None):
        """Warm solo, then the step of eight rows for two people who have as many each, and the one for more of them with the drafts of so many, then those of fewer rows."""
        from ..batch_sched import EACH, draft_width
        from .kv_plan import multi
        from types import SimpleNamespace
        if not (multi() and engine.draft_block):
            return self.warm_buckets(engine, max_batch=max_batch, link=link, multi_dspark=False)
        cap = min(8, int(max_batch or engine.micro))
        live = SimpleNamespace(done=False, pending=1)
        drafts = [(k, depth) for k in range(2, cap+1) if (depth := draft_width(live, k))]
        specs = [(1, True, 0, False), (DRAFTED, True, 0, False), *([(8, True, EACH, False)] if drafts else [])]       # batch_sched.blocks()
        if cap == 1:
            specs.append((8, True, 0, False))       # nobody else records it here, and who writes a text again takes it (BatchDriver._copied)
        specs.extend((b, predict, 0, predict) for b, predict in DECODE_BUCKETS_MULTI)
        return self._warm(engine, specs, None, link, long_pass=True, multi_dspark=True, drafts=drafts)

    def _warm(self, engine, specs, shorts, link, *, long_pass=False, targets_only=False, multi_dspark=False, drafts=()):
        """Record steps of these shapes, (rows, predict, rows of a group, all of them for different requests), as long as there is
        room. long_pass: then those that predict with the index of long texts, too. drafts: (people, proposals for each), behind the first step of eight rows."""
        from ..engine import Sequence
        link = link if link is not None else engine.link
        pool = engine.paged_kv
        if self._sync_flag(link, bool(engine.slots or engine.input_rows or engine.failed
                                      or (pool is not None and pool.used_count))):
            return []
        if shorts is None:
            shorts = (engine.short_limit < engine.slot_positions,)
        long_pass = long_pass and shorts == (True,)
        start, warmed, full_specs = time.monotonic(), [], []
        warmers = []                    # they keep their slots 0, 1, ... until the end

        def space(key=None, sizes=None):
            """Whether both ranks have room for a plan, or for other buffers (sizes). Without both: whether KEEP is still there."""
            sizes = sizes or (self._cost(key) if key else [()]*(2*len(self.device.cards)))
            enough = all(room.fits(holes, [*own, *keep]) for (_, holes), own, keep in zip(self._rooms(), sizes, KEEP))
            return not self._sync_flag(link, not enough or key is not None and len(self.plans) >= CAPACITY)

        def capture(spec, short, *, full=False):
            width, predict, group, ordinary = spec
            count = width//group if group else (width if ordinary or width > engine.micro else 1)
            available = min(pool.slots, pool.free_count) if pool is not None else engine.slot_count
            if ordinary:
                count = min(count, available)
            if self._sync_flag(link, count > available or (ordinary and count < 2)):
                return True
            # Match the driver's split on executors without single-pass B16.
            step = min(count, engine.max_rows//group) if group else count
            warmers.extend(Sequence() for _ in range(count-len(warmers)))
            seqs = warmers[:count]
            chunks = [[0] * (width//count + int(i < width % count)) for i in range(count)]
            try:
                engine.reserve(seqs)
                if pool is not None:
                    for seq, chunk in zip(seqs, chunks, strict=True):
                        pool.allocate_for_slot(engine.slots[seq], len(chunk))
                    engine.sync_page_table()
                for start in range(0, count, step):
                    rows = chunks[start:start+step]
                    batch = sum(map(len, rows))
                    key = engine.step_key(batch, predict, len(rows), group, bool(short))
                    known = self._sync_flag(link, key in self.plans)
                    if known and full:
                        continue
                    if not known and not space(key):
                        return False
                    engine.run(seqs[start:start+step], rows, predict, group=group, short=short)
                    if not known and not space():
                        # It has taken more than was expected. Both ranks let it go, and know its size from now on.
                        self._sync()
                        self._evict(key)
                        self.places.pop(key, None)
                        return False
                    warmed.append((batch, predict, short))
                    if long_pass and not full and predict:
                        full_specs.append((batch, predict, group, ordinary))
                if not targets_only and not full and engine.draft_block and engine.draft_cold:
                    if not space(sizes=RECORDINGS):
                        return False
                    engine.draft_proposal(width, 0, BLOCK, slot=engine.slots[seqs[0]])
                for k, depth in drafts if ordinary and width == 8 and not full else ():
                    if not space(sizes=RECORDINGS):
                        return False
                    proposals = engine.draft_multi([(engine.slots[seq], 1, 0) for seq in seqs[:k]], depth)
                    if self._sync_flag(link, proposals is None):
                        return False
                return True
            finally:
                for seq in seqs:
                    seq.tokens = []
                    if pool is not None and seq in engine.slots:
                        pool.free_slot(engine.slots[seq])
                engine.sync_page_table()

        self._warming = True
        try:
            for short in shorts:
                for spec in specs:
                    if not capture(spec, short):
                        return warmed
            if not targets_only and engine.tree and space(sizes=RECORDINGS):
                engine.warm_relocation()
            full_specs = list(dict.fromkeys(full_specs))
            if multi_dspark:
                # Only replay shapes actually admitted above. Custom verifier splits come last.
                priority = {spec: i for i, spec in enumerate(LONG_MULTI)}
                full_specs.sort(key=lambda spec: priority.get(spec, len(LONG_MULTI)))
            for spec in full_specs:
                capture(spec, False, full=True)
            return warmed
        finally:
            self._warming = False
            engine.retire(warmers)
            engine.warmed()
            self.builds.clear()
            self.drops.clear()
            mib = {key: [round(sum(sizes)/MIB, 1) for sizes in cost] for key, cost in self.costs.items()}
            print(f'rank={getattr(link, "rank", "?")} batch_warmed={warmed} seconds={time.monotonic()-start:.1f} plans={len(self.plans)} '
                  f'keys={list(self.plans)} MiB of traces and DRAM per card={mib} pools={self._pools()}', file=sys.stderr, flush=True)
