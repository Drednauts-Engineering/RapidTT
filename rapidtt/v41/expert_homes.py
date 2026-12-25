"""Where every expert of a rank lives: on one card, on both, or in host RAM. Decided once, before the preload.

An expert in BFP2 has the same numbers in three forms: native pages on a card (11.1 MB), a compact home on a card (8.3 MB),
from which the card decodes it, and packets in host RAM (7.7 MB). Any other one lives on a card for good. Measured:
a job of a step of six rows takes 22 us from either kind of home and 115 from host RAM. In a chunk of the prefill
an expert takes 9 us more from a compact home than from native pages, and 23 to 190 more from host RAM. So the native pages
of one expert are never worth the home of another, and the room on the cards goes
1. to the experts that cannot be in host RAM, and to native pages on both cards for the busiest ones of all;
2. to replaceable homes on the hub, whose content follows the traffic, if there will be experts in host RAM. They are compact, too: the card
   makes the packets when an expert comes from host RAM;
3. to compact homes, for as many experts as fit;
4. when everyone has a home, to native pages in place of compact homes: for the busiest experts of every layer, down to one
   line for all cards of both ranks (native_top).
What an expert costs is known from the calibration (prior), what fits from the free memory of the cards and of the host, and from what the graph needs
besides (spec/room.py). The placement changes the speed, never a result.
"""
from functools import cache
from heapq import heapify, heappop, heappush
import sys

import numpy as np

from . import kv_plan as kv
from . import expert_packets
from .expert_packets import COMPACT, NATIVE, STEP, WARM_PACKETS, blocks, demand, native_top, places, replaceable
from ..placement import for_experts
from ..spec import HUB, LAYOUT, MACHINE, MODEL, PRECISION, STATE
from ..spec.room import GDDR_GIB, LAYOUTS, extra_slots, more

ROOM = LAYOUTS.get(LAYOUT.name)
IDLE_FROM = 24 << 30        # ROOM.idle_mib is for experts where every card has so much for them at a KV pool of 1M tokens
LAYER_SLOTS = 64            # replaceable homes of one layer, at most: the dispatcher indexes them with seven bits

# How the work of a layer is counted: one job is one expert in one verify step, and one in BFP2 from native pages takes 25 units of time. Measured with two hosts
# of two cards. By the calibration none of these numbers is worth more than 1.5 % of the time of the experts there, with a quarter of the PCIe speed neither
# (computed).
LEAF_SHARE, LEAF_SHIFT = .58, .04       # share of the leaf: less the shift where it also runs the shared expert, plus the shift in the other layers
REUSE_STEPS = 48                        # jobs in so many consecutive steps count once when permanent homes are given
SWAPS = 24                              # exchanges between the cards, at most, to even out one layer
# So much more work than the leaf the hub should have in a layer of its own host, and in the others. With the shared expert the leaf begins 14 us later than the hub that has
# the layer. But a hub that ends before the other cards brings the weights of the next attention into L1 meanwhile (weight_prefetch.py), which saves it up to 26 us. Chosen by a model of the
# steps of one to eight people with measured times, which ends as the cards do: there the hub was the last one in half of the layers, and its leaf in a tenth.
AHEAD = 0, -5
COMPACT_TIME, COMPACT_LOAD = 23, .9     # of a job from a compact home, and the same relative to native pages while homes are given


def ram_time():
    """Of a job of an expert in host RAM. Most find it in a replaceable home on the hub, by the calibration 84 to 90 % on four cards. The others wait for 7.7 MB, which
    takes the hub 80 to 100 us more: 25 units on the average for people who get answers where the hub has PCIe 5.0 x16, and longer in another slot."""
    return round(25+25*16*2**5/8*128/130*1e9/MACHINE.from_ram(HUB))


class Planner:
    def __init__(self, rank, prior, routes, parts, permanent, budgets, ram):
        self.rank, self.budgets = rank, budgets
        self.ram = ram                  # bytes on the host
        self.ids = LAYOUT.experts(rank)
        self.prior, self.routes = prior, routes
        self.hits = uses = demand(prior,routes)
        keys = sorted(parts, key=lambda k:(-int(uses[k]),-int(prior[k]),k))
        self.permanent = permanent
        # These get a home on both cards, if there are two.
        self.twice = {k for k in keys if uses[k] >= ROOM.mirror_jobs[rank]} if ROOM.mirror_jobs else set()
        self.fixed = [k for k in keys if k in permanent or k in self.twice]
        self.flex = [k for k in keys if k not in permanent and k not in self.twice]
        assert len(keys)==MODEL.depth*len(self.ids) and all(sum(parts[k])==NATIVE for k in keys if k not in permanent)
        self.sizes = {k:sum(parts[k]) for k in self.fixed}
        # Time of one job from a native home; a wider format takes longer.
        self.time = {k:25+9*(parts[k][0]>NATIVE//3)+5*(parts[k][2]>NATIVE//3) for k in keys}
        # Count distinct jobs, not tokens.
        self.load = {k:max(1,int(uses[k]))*self.time[k] for k in keys}

    def card(self, layer, cost, row):
        """The card for one more expert of a layer. row is the work that the hub and the leaf already have in it."""
        if len(row) == 1:
            return HUB
        share = LEAF_SHARE + (-LEAF_SHIFT if LAYOUT.layer_rank(layer)==self.rank else LEAF_SHIFT)
        return int(row[1]+cost/2 <= (sum(row)+cost)*share)

    def mandatory(self):
        """Homes with native pages: for the experts that cannot be in host RAM, and two for the busiest ones of all."""
        owners, aliases = {}, {}
        cards = len(self.budgets)
        used = [0]*cards
        loads = [[0]*cards for _ in range(MODEL.depth)]
        for k in self.fixed:
            row, cost = loads[k[0]], self.load[k]
            c = self.card(k[0],cost,row)
            owners[k] = c
            row[c] += cost
            used[c] += self.sizes[k]
            if k in self.twice:
                aliases[k] = 1-c
                used[1-c] += self.sizes[k]
        if any(u > b for u,b in zip(used,self.budgets)):
            # Mirrors are optional, and so are native pages for BFP2. If the bias itself won't fit,
            # solve the two-card split over the few distinct native triple sizes before declaring OOM.
            aliases.clear()
            self.flex = [k for k in self.fixed if k not in self.permanent]+self.flex
            self.fixed = [k for k in self.fixed if k in self.permanent]
            owners = self._fit_fixed()
            used, loads = [0]*cards, [[0]*cards for _ in range(MODEL.depth)]
            for k, c in owners.items():
                used[c] += self.sizes[k]
                loads[k[0]][c] += self.load[k]
        return owners, aliases, used, loads

    def _fit_fixed(self):
        groups = {}
        for k in self.fixed:
            groups.setdefault(self.sizes[k], []).append(k)
        sizes = sorted(groups, reverse=True)
        total = sum(self.sizes[k] for k in self.fixed)

        @cache
        def split(i, need, room):
            if need > room:
                return None
            if need <= 0:
                return ()
            if i == len(sizes):
                return None
            size = sizes[i]
            count = len(groups[size])
            for n in range(min(count, room // size), -1, -1):
                rest = split(i + 1, need - n * size, room - n * size)
                if rest is not None:
                    return (n, *rest)
            return None

        # Put at least total - budget[1] on card 0. Card 1 takes the rest.
        take = split(0, total - sum(self.budgets[1:]), self.budgets[0])
        if take is None:
            raise _budget_error(self.rank, self.budgets, 'mandatory experts do not fit')
        card0 = {k for size, n in zip(sizes, take) for k in groups[size][:n]}
        return {k: int(k not in card0) for k in self.fixed}

    def swaps(self, owners, warm, aliases):
        """Greedily reduce prior-window squared c0-c1 skew using equal-size swaps.
        The Gram matrix counts co-routing. Mirrors are flexible and exempt;
        immutable fixed-only pairs preserve tier, panel state and GDDR charge.
        """
        away = ram_time()
        for l,row in enumerate(blocks(self.routes,STEP)):
            hits = np.zeros((len(row),MODEL.moe.experts),np.float32)
            hits[np.arange(len(row))[:,None],row] = 1
            x = np.ascontiguousarray(hits[:,self.ids])
            g = x.T@x
            z = np.zeros(len(self.ids),np.float32)
            size = np.zeros(len(self.ids),np.int64)
            for j,e in enumerate(self.ids):
                k = l,e
                if k in aliases: continue
                if k not in owners:
                    z[j] = away
                else:
                    size[j] = COMPACT if k in warm else self.sizes[k]
                    unit = COMPACT_TIME if k in warm else self.time[k]
                    z[j] = unit if not owners[k] else -unit
            counts = np.diag(g)
            other = AHEAD[LAYOUT.layer_rank(l) != self.rank]
            for _ in range(SWAPS):
                a, = np.where((size>0)&(z>0))
                b, = np.where(z<0)
                if not len(a) or not len(b):break
                credit = z*(g@z-other*counts-z*counts)
                delta = credit[a,None]+credit[b]-2*(z[a,None]*z[b])*g[np.ix_(a,b)]
                delta[size[a,None]!=size[b]] = -np.inf
                i,j = np.unravel_index(np.argmax(delta),delta.shape)
                if delta[i,j]<=0: break
                for x in (int(a[i]),int(b[j])):
                    owners[l,self.ids[x]] ^= 1
                    z[x] *= -1

    def _lru_dp_slots(self, rows, slots):
        """Exact prior-only Mattson stack-distance 1D knapsack DP for per-layer panel capacity (<=64/layer).
        Returns the number of slots per layer that maximizes prior LRU hits across all layers.
        """
        cum = []
        for l,steps in enumerate(blocks(self.routes,STEP)):
            nr = {e for _,e in rows[l]}
            maxc = min(LAYER_SLOTS, len(nr))
            c = np.zeros(maxc+1, np.int64)
            if maxc > 0:
                stack = []
                h = [0]*maxc
                for blk in steps.tolist():
                    seen = set()
                    for e in blk:
                        if e in seen or e not in nr:
                            continue
                        seen.add(e)
                        try:
                            d = stack.index(e)
                            if d < maxc: h[d] += 1
                            stack.pop(d)
                        except ValueError:
                            pass
                        stack.insert(0, e)
                        if len(stack) > maxc:
                            stack.pop()
                c[1:] = np.cumsum(h)
            cum.append(c)
        target = min(slots, sum(len(c)-1 for c in cum))
        dp = np.full(target+1, -10**15, np.int64)
        dp[0] = 0
        choice = np.zeros((len(cum), target+1), np.int16)
        for l,c in enumerate(cum):
            ndp = np.full(target+1, -10**15, np.int64)
            for k in range(min(len(c), target+1)):
                val = dp[:target+1-k] + c[k]
                better = val > ndp[k:]
                ndp[k:] = np.where(better, val, ndp[k:])
                choice[l, k:] = np.where(better, k, choice[l, k:])
            dp = ndp
        alloc = [0]*len(cum)
        rem = target
        for l in reversed(range(len(cum))):
            k = int(choice[l, rem])
            alloc[l] = k
            rem -= k
        return alloc

    def _fair_slots(self, rows, slots):
        """D'Hondt allocation by the work of the experts without a home, for a calibration without routes."""
        mass = [sum(self.load[k] for k in row) for row in rows]
        alloc = [0]*len(rows)
        heap = [(-v,l) for l,v in enumerate(mass) if v]
        heapify(heap)
        for _ in range(slots):
            _,l = heappop(heap)
            alloc[l] += 1
            if alloc[l] < min(LAYER_SLOTS,len(rows[l])):
                heappush(heap,(-mass[l]/(alloc[l]+1),l))
        return alloc

    def plan(self, agree):
        """Assign compact homes only after the mandatory ones, to the card that's light for
        this layer. Neither placement nor eviction can split a triple. agree: takes the line of
        this rank to that of both.
        """
        owners, aliases, used, loads = self.mandatory()
        routes = len(self.routes) >= STEP
        free = len(self.flex)           # experts that can still get a home
        qty = [(b-u)//COMPACT for b,u in zip(self.budgets,used)]
        everyone = sum(qty) >= free
        slots = 0
        if not everyone:
            hub = self.budgets[HUB]-used[HUB]
            wanted = ROOM.cache_slots[self.rank]+extra_slots(LAYOUT.name, PRECISION.name)
            slots = min(hub//COMPACT, free, replaceable(wanted, len(self.flex), hub+sum(qty[HUB+1:])*COMPACT, self.ram))
            used[HUB] += COMPACT*slots
            free -= slots
            qty[HUB] = (self.budgets[HUB]-used[HUB])//COMPACT
        if sum(qty) > free:
            # Keep the split of the budgets when there are fewer experts than places.
            first_card = free*qty[0]//sum(qty)
            qty = [first_card, free-first_card][:len(qty)]
        used = [u+n*COMPACT for u,n in zip(used,qty)]
        tail, rows = self.flex, STEP*REUSE_STEPS
        if routes and len(self.routes) >= rows:
            # Prefer fixed homes for jobs spread across many prior chunks,
            # leaving burstier jobs eligible for recency.
            spread = demand(self.prior,self.routes,rows)
            tail = sorted(tail,key=lambda k:-spread[k])
        warm = tail[:sum(qty)]
        remaining = list(qty)
        for k in warm:
            row, cost = loads[k[0]], self.load[k]*COMPACT_LOAD
            # Keep the highest-demand jobs balanced while filling each card's exact count.
            c = self.card(k[0],cost,row)
            if not remaining[c]: c = 1-c
            owners[k] = c
            row[c] += cost
            remaining[c] -= 1
        assert not any(remaining)
        # Allocate exact panel slots, filled in highest-demand order per layer.
        rows = [[] for _ in range(MODEL.depth)]
        for k in self.flex:
            if k not in owners:
                rows[k[0]].append(k)
        # The physical queue depth is also a hard limit for tiny host tails.
        available = sum(min(LAYER_SLOTS, len(row)) for row in rows)
        used[HUB] -= max(0, slots-available)*COMPACT
        slots = min(slots, available)
        alloc = (self._lru_dp_slots if routes else self._fair_slots)(rows, slots)
        seeds = {k for row,n in zip(rows,alloc) for k in row[:n]}
        warm = set(warm)
        if routes and len(used) > 1:
            self.swaps(owners,warm,aliases)
        place = places(self.prior, self.routes)
        top = agree(min(native_top([place[k] for k in warm if owners[k]==c], b-u)
                        for c,(b,u) in enumerate(zip(self.budgets,used))) if everyone else 0)
        for k in [k for k in warm if place[k] < top]:
            warm.remove(k)
            used[owners[k]] += NATIVE-COMPACT
        return owners,aliases,warm,seeds,tuple(used),top


def _budget_error(rank, budgets, reason):
    return MemoryError(f'rank {rank}: {reason}, KV pool={kv.KV_POOL_TOKENS} tokens, budgets={budgets}')


def _can_reclaim(rank, free):
    """Whether the measured idle GDDR applies. Decided at a fixed 1M pool."""
    if kv.PAGED_KV:
        # Reconstruct just the prefix-plane difference. Static rings, draft
        # deductions and the shared table don't change as the pool grows.
        diff = kv.TOTAL_PHYS_PAGES * kv.PAGE_TOKENS - kv.LONG_CONTEXT
        rows = {s: diff//MODEL.layers[s].mixer.lookup.ratio for s in MODEL.sources}
        records = sum(rows.values()) * kv.RECORD_BYTES
        tiles = sum(n for s,n in rows.items() if LAYOUT.layer_rank(s) == rank) // 8 * kv.BFP8_TILE
        free = free[0] + records + tiles, *(f + records for f in free[1:])
    return min(free) >= IDLE_FROM


def reclaimed(rank):
    """Idle GDDR per card, less the state of the KV slots after the first that no reserve covers."""
    extra = kv.SLOTS-1
    draft = sum(p.rows*p.words*4 for p in STATE if p.name.startswith('draft.'))

    def uncharged(card):
        rings = sum(min(kv.SLOT_ALLOWANCE, extra*kv._rings(owner, owner == rank and card == HUB))
                    for owner in range(LAYOUT.ranks))
        return rings + extra*draft*((rank, card) == (LAYOUT.draft_rank, HUB))
    return [max(0, (m << 20)-uncharged(c)) for c,m in enumerate(ROOM.idle_mib[rank])]


def expert_budgets(rank, free, prefill=False):
    """Bytes for experts on each card, from what all reserves leave free. prefill: also keep the paged prefill's room."""
    idle = reclaimed(rank) if _can_reclaim(rank, free) else [0]*LAYOUT.cards
    kept = [p + (u if prefill else 0) for p,u in zip(ROOM.plans_mib[rank], ROOM.prefill_mib[rank])]
    return tuple(b - (k << 20) + e for b,k,e in zip(free, kept, idle))


def check_room(reserved, prefill):
    """Whether the experts of this precision fit, by the description of the machine alone: to be asked before a card is taken. reserved: bytes that
    stay free on [rank][card] (run.reserved). Returns the bytes of experts that every host gets into its RAM."""
    if ROOM is None:
        raise ValueError(f'rapidtt/spec/room.py does not say yet what DeepSeek V4.1 takes of the cards on {LAYOUT.name}')
    native, stays = expert_packets.on_a_card(PRECISION)
    ram, in_ram, lacks = for_experts(MACHINE.ram), [], []
    for rank, kept in enumerate(reserved):
        here = list(LAYOUT.experts(rank))
        free = [(m << 20)+more(MACHINE.gddr_gib)-k for m, k in zip(ROOM.left_mib[rank], kept, strict=True)]
        others = int((~stays[:, here]).sum())
        homes, missing = expert_packets.share(int((native*stays)[:, here].sum()), others, sum(expert_budgets(rank, free, prefill)), ram,
                                      ROOM.cache_slots[rank], extra_slots(LAYOUT.name, PRECISION.name))
        in_ram.append((others-homes)*expert_packets.PACKED)
        one = 'process' if MACHINE.processes > 1 else 'host'
        lacks += [f'{size/1e9:.1f} GB {where}'+f' of {one} {rank}'*(LAYOUT.ranks > 1) for size, where in zip(missing, ('on the cards', 'of RAM')) if size]
    if lacks:
        raise ValueError(f'the experts of precision {PRECISION.name} do not fit on {LAYOUT.name} of machine {MACHINE.name}: '
                         f'{", ".join(lacks)} are missing. `bin/rapidtt levels deepseek-v4.1-flash-1214` says what fits')
    return in_ram


def origin(rank, left, host_budget):
    """For the log: which numbers of the placement are computed for this machine, and which are those that a table has for its layout. left: bytes that the
    cards have beside the dense matrices."""
    of = 'measured with such cards' if MACHINE.gddr_gib == GDDR_GIB else f'estimated for {MACHINE.gddr_gib} GiB from cards with {GDDR_GIB}'
    table = ' '.join(f'{name}={getattr(ROOM, name)[rank]}' for name in ('plans_mib', 'prefill_mib', 'idle_mib', 'mirror_jobs') if getattr(ROOM, name))
    table += f' cache_slots={ROOM.cache_slots[rank]+extra_slots(LAYOUT.name, PRECISION.name)}'
    return (f'machine {MACHINE.name} as {LAYOUT.name}. Estimated from its description: ram_time={ram_time()} (host RAM at {MACHINE.from_ram(HUB)/1e9:.1f} GB/s), '
            f'at most {host_budget/(1 << 30):.1f} GiB of experts in RAM (of {MACHINE.ram >> 30}). From rapidtt/spec/room.py, {of}: {table}. '
            f'The cards have {[b >> 20 for b in left]} MiB left, by the same table {[m+(more(MACHINE.gddr_gib) >> 20) for m in ROOM.left_mib[rank]]}')


def kv_expert_summary(rank, budgets, homes, permanent, *, warm=None, top=0):
    """Report per-card MiB and rank-wide unique homes. Supply warm to exclude mutable seeds. top: the line of native_top()."""
    return dict(rank=rank, paged_kv=kv.PAGED_KV, kv_pool_tokens=kv.KV_POOL_TOKENS,
                phys_pages=kv.TOTAL_PHYS_PAGES,
                slots=kv.SLOTS, max_seq_context=kv.MAX_SEQ_CONTEXT,
                kv_gddr_mib=tuple(kv.kv_bytes(rank, c) / (1 << 20) for c in range(LAYOUT.cards)),
                expert_budget_mib=tuple(b / (1 << 20) for b in budgets),
                resident_experts=len(homes), permanent_experts=len(permanent),
                warm_experts=len(warm) if warm is not None else len(homes) - len(permanent), native_top=top)


def place(dev,rank,parts,permanent,agree):
    """Permanent homes {expert: card} of a rank, the experts with which the replaceable homes on the hub start, the bytes of
    both per card, and the line of native_top(). All other experts stay in host RAM, as a copy of the replaceable ones does.
    permanent: the experts that cannot be there. agree(line): the lower one of both ranks."""
    if PRECISION.placement != 'tb_w4':
        raise ValueError(f'unknown placement policy {PRECISION.placement}')
    if dev.expert_set.warm_packet != WARM_PACKETS['tb1920']:
        raise ValueError('the numbers for the placement policy tb_w4 (spec/room.py) were measured with tb1920 homes')
    budgets = expert_budgets(rank, dev.budgets, prefill=dev.chunked)
    if min(budgets) < 0:
        raise _budget_error(rank, budgets, 'negative expert budget')
    planner = Planner(rank,dev.prior,dev.routes,parts,permanent,budgets,dev.host_budget)
    homes,other,warm,seeds,charged,top = planner.plan(agree)
    if (not permanent <= homes.keys() or (warm|seeds)&permanent or
            not warm<=homes.keys() or seeds&homes.keys() or not other.keys()<=homes.keys()-warm):
        raise ValueError('invalid expert partition')
    dev.expert_set.warm = warm
    dev.expert_set.warm_layers = {(homes[k],k[0]) for k in warm} | {(HUB,layer) for layer,_ in seeds}
    dev.mirror_targets = other
    dev.mirror_layers = {l for l,e in other}
    if kv.PAGED_KV and not getattr(dev, '_kv_summary_printed', False):
        dev.kv_expert_summary = kv_expert_summary(rank, budgets, homes.keys() | seeds, permanent, warm=warm, top=top)
        print('kv_expert_summary', dev.kv_expert_summary, file=sys.stderr, flush=True)
        dev._kv_summary_printed = True
    return homes,seeds,list(charged),top
