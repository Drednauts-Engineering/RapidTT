"""Executor-local ownership of recorded steps, not of slots or model state.

A plan is kept under the key that Executor.step_key gives its shape: (rows, predict), then the scan mode, if it is not
the ordinary one, and what else sets steps of the same width apart."""
from collections import Counter, OrderedDict

from ..spec import LAYOUT
from .card_weights import WORKSPACE


# Resident reserves a separate 256 MiB trace region per graph card. Do not
# infer trace headroom from the DRAM view (or vice versa).
_TRACE = 256 << 20
_TRACE_SLACK = 32 << 20
_MAX_ROWS = 8
_MAX_PLANS = 8                      # also bounds the descriptors on the host
_DUAL_PLANS = 12                    # two disjoint sets of verifier (1,6,8) and prefill (1,7,8) plans
_SCANS = 'tp4.2048', 'tp4.scan'     # scan modes in a key
_CARDS = set(range(LAYOUT.cards))


class PlanCache:
    def __init__(self, storage):
        self.device = storage.dev
        self.plans = OrderedDict()
        self._charges = {}
        self.dual = False
        self.builds = Counter()
        self.drops = Counter()
        self.low_water = None
        self._uses = Counter()

    def settle(self):
        """The step that was built last has run for the first time: its traces are recorded."""

    @property
    def current(self):
        return next(reversed(self.plans.values()), None)

    def _sync(self):
        for card in self.device.cards:
            self.device.tt.synchronize_device(card)

    def _evict(self, key=None):
        # Both queues have been drained before any trace or tensor is freed.
        if key is None:
            key = next(iter(self.plans))
        self.drops[key] += 1
        self.plans[key].close()
        del self.plans[key]

    def _pools(self):
        """(Allocated bytes, contiguous headroom) per P150A card and pool."""
        tt = self.device.tt
        pools = []
        try:
            trace, dram = tt.BufferType.TRACE, tt.BufferType.DRAM
            if trace == dram:
                return None
            for card in self.device.cards:
                for kind, reserve in ((trace, _TRACE_SLACK), (dram, WORKSPACE)):
                    v = tt.get_memory_view(card, kind)
                    banks = v.num_banks
                    total = banks * v.total_bytes_per_bank
                    used = banks * v.total_bytes_allocated_per_bank
                    free = banks * v.largest_contiguous_bytes_free_per_bank
                    if (banks != 8 or not 0 <= used <= used + free <= total or
                            (total != _TRACE if kind == trace else total <= _TRACE) or
                            (self.plans and not used)):
                        return None
                    pools.append((used, free - reserve))
        except (AttributeError, RuntimeError, TypeError, ValueError, OverflowError):
            return None
        if self.dual:
            rooms = tuple(b for a,b in pools)
            self.low_water = tuple(map(min,self.low_water or rooms,rooms))
        return pools

    def _make_room(self, key):
        # Warm and replay submit identical FIFO orders on each card. Both
        # ranks still exchange the staging signature before either submission;
        # a rank can rebuild while its peer replays, without a cache handshake.
        def recorded(plan):
            def pair(commands):
                segments = commands.segments
                return len(segments)==len(_CARDS) and {q.card for q, tid, call in segments
                                                       if tid is not None and call is None} == _CARDS
            return 1 <= plan.batch <= _MAX_ROWS and pair(plan.commands) and all(pair(p) for p in (getattr(plan,'early',None),getattr(plan,'entry',None)) if p)

        known = 1 <= key[0] <= _MAX_ROWS and all(recorded(plan) for plan in self.plans.values())
        pools = self._pools() if known else None
        # A session can reuse two prefill widths, the seed and verifier
        # widths. Every admission still pays all four pool charges.
        capacity = _DUAL_PLANS if self.dual and known else _MAX_PLANS
        while self.plans:
            # New prediction traces always run alone. TFMT short status
            # tails have the same single jobs and smaller row buffers as
            # B8 status. Reuse only a released B8 status charge; require
            # 32 MiB extra per pool for padding and width-specific commands
            # in addition to the usual workspace and trace reserve.
            need = self._charges.get(key)
            scan = tuple(k for k in key[2:] if k in _SCANS)
            b8 = (8,False)+scan             # what a step of eight rows without a prediction took, in the same scan mode
            if not need and key[0] < 8 and b8 in self._charges:
                if not key[1]:
                    need = tuple(n + _TRACE_SLACK for n in self._charges[b8])
                elif key[0] > 1 and ((1,True)+scan in self.plans or (1,True)+scan in self._charges):
                    # Nobody has measured what this step of two to seven rows takes. That of eight rows without a prediction
                    # and 2*_TRACE_SLACK are enough: so the usual steps, (1, True) and (8, False), need not go for it.
                    need = tuple(n + 2*_TRACE_SLACK for n in self._charges[b8])
            if (pools and len(self.plans) < capacity and need and
                    all(room >= cost for (_, room), cost in zip(pools, need, strict=True))):
                return
            # Keep the hotter graph; OrderedDict breaks ties by recency.
            victim = min(self.plans, key=lambda k: ((k[1] if self.dual else False), self._uses[k]))
            self._evict(victim)
            if not pools:
                continue
            # Price exactly what Step.close released. Storage.fixed/pages
            # (including the 1M KV planes) and the fabric traces stay live.
            # Largest extents alone can undercount fragmented frees. The
            # workspace stays uncommitted, including variable Engram uploads.
            after = self._pools()
            if after:
                cost = tuple(a-b for (a, _), (b, _) in zip(pools, after, strict=True))
                if min(cost) > 0:
                    prior = self._charges.get(victim, cost)
                    self._charges[victim] = tuple(map(max, cost, prior))
                else:
                    after = None
            pools = after
        if not pools:
            self._charges.clear()

    def get(self, engine, key, build):
        """The plan of `key`, built if there is none: build(engine, rows, micro, predict)."""
        self._uses[key] += 1
        if key in self.plans:
            self.plans.move_to_end(key)
            return self.current
        if self.plans:
            self._sync()
            self._make_room(key)
        plan = build(engine, key[0], engine.micro, key[1])
        self.builds[key] += 1
        self.plans[key] = plan
        return plan

    def close(self):
        if self.plans:
            self._sync()
            while self.plans:
                self._evict()
        self._charges.clear()
        self._uses.clear()
