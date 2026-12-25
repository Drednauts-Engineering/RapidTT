"""A token step on the EP cards: the two of each of two hosts, or fewer (spec/layout.py). Host inputs are supplied before replay.

Card 0 owns the residual streams and selection on each stage. Card 1 has no
host I/O in a step. Independent microbatches can occupy the two attention
stages at once, but their expert traffic always uses the same rank order.

With fewer cards a card has the work of several, one after the other. What these would send each other stays in its buffers:
no program waits for another one of the same card.
"""
from concurrent.futures import wait
import ctypes
from functools import lru_cache, partial
import hashlib
import sys
import threading
from weakref import WeakKeyDictionary

import numpy as np

from .reference_attention import all_phases, turns
from . import kv_plan
from .kv_plan import LONG_CONTEXT, multi, slot_count, slot_positions
from .expert_jobs import dispatch, gaps
from . import (hyper_order, expert_shared, expert_guess, gc_quiet, vocab_head, l1_gammas, expert_fold, hyper_streams, weight_prefetch, expert_products,
               parallel, draft_tree)
from .. import batch_sched, pace
from ..engine import Engine
from .graph import MOST, Graph, Storage
from .edges import Edges
from .engram_gates import engram
from .expert_router import route
from ..images import FIRST
from ..link import HELLO, IDS
from .step_commands import Commands
from .plan_cache import PlanCache
from .greedy import VOCAB, select, status
from ..spec import HUB, LAYOUT, LEAF, MODEL
from ..spec.kernels import choose
from .weight_stream import host_u32
from .expert_loading import counters, coverage
from .expert_store import rotate
from .l1_slab import both

_ORIG_HOST_U32 = host_u32
# Read once: staging, submission and drafting run for every step.
HIDDEN, EXPERTS, TOP_K = MODEL.hidden, MODEL.moe.experts, MODEL.moe.top_k
EXPERT_RANK = np.array([LAYOUT.expert_rank(e) for e in range(EXPERTS)])
EMBED_RANK, HEAD_RANK = LAYOUT.embed_rank, LAYOUT.head_rank
PAIR = LAYOUT.ranks > 1
NGRAM_LAYERS = MODEL.ngram_layers
NGRAM_RANK, ORDER = (LAYOUT.ngram_rank, MODEL.ngram.order) if NGRAM_LAYERS else (None, 1)
DRAFT_RANK, BLOCK = (LAYOUT.draft_rank, MODEL.draft.block) if MODEL.draft else (None, 0)
BROKEN = -1 << 31               # instead of an ID: a transfer between the cards has failed
SHORT = 2048                    # steps below this position rank fewer index keys and have plans of their own
FAR = 65536                     # from here on two people get batch_sched.EACH rows, whatever these are worth: with the keys for every row the index would take longer than fewer rows save
MICRO = 8                       # rows of a microbatch: a tile of the FPU has eight
WIDEST = min(expert_products.MAX_BATCH, parallel.MAX_BATCH)     # rows of a step that runs in one pass: attention and experts take slices


def _warm_embed_mmap(tbl):
    """Background page-cache warm for Rank 0's 1.32 GB mmap embedding table (eliminates cold decode page faults)."""
    try:
        libc = ctypes.CDLL(None)
        libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
        libc.madvise.restype = ctypes.c_int
        # Linux MADV_WILLNEED = 3; advise in 64 MiB chunks then gently touch 1 byte per 4 KiB page.
        raw = tbl.view(np.uint8).ravel()
        n = raw.nbytes
        chunk = 64 << 20
        base = raw.ctypes.data
        for off in range(0, n, chunk):
            sz = min(chunk, n - off)
            libc.madvise(base + off, sz, 3)
        # Fault pages into page tables so decode lookup never pays minor page faults.
        acc = 0
        for off in range(0, n, chunk):
            acc ^= int(raw[off:min(n, off + chunk):4096].sum(dtype=np.uint64))
        _ = acc
    except Exception:
        pass


def _writable_host_pair(tt, shape):
    """2-slot reusable writable host_u32 pair for real ttnn backends, else None."""
    if host_u32 is not _ORIG_HOST_U32 or getattr(tt, '__name__', '') != 'ttnn':
        return None
    pair = []
    for _ in range(2):
        arr = np.zeros(shape, np.uint32)
        tensor = host_u32(tt, arr)
        if tensor is arr:
            return None
        view = tensor.to_numpy() if hasattr(tensor, 'to_numpy') else None
        if (view is None or not view.flags.writeable or not view.flags.c_contiguous
                or view.dtype != np.uint32 or view.shape != arr.shape
                or not np.shares_memory(view, tensor.to_numpy())):
            return None
        pair.append((view, tensor))
    return [pair, 0]


def schedule(batch, micro):
    """Each wave gives the index of the microbatch that each rank runs. A rank is one wave behind the rank before it."""
    if not 1 <= batch <= 32 or not 1 <= micro <= 32:
        raise ValueError('graph needs 1..32 independent sequences and microbatch width 1..32')
    widths = tuple(min(micro,batch-i) for i in range(0,batch,micro))
    return widths, tuple(tuple(i-r if 0 <= i-r < len(widths) else None for r in range(LAYOUT.ranks))
                         for i in range(len(widths)+LAYOUT.ranks-1))


FARTHEST = 6                    # word of a control row: in a step of several sequences the end of the farthest one (kernels/v41_index_gate.hpp)


def controls(positions, slots, context=512):
    """A slot occurs in one contiguous run. Carry links are one-based within a group."""
    if not 1 <= len(positions) <= 32 or len(slots) != len(positions):
        raise ValueError('invalid control geometry')
    data = np.zeros((len(slots),256),np.uint32)
    seen = set()
    for i, (pos, slot, row) in enumerate(zip(positions,slots,data)):
        if slot in seen:
            if slot != slots[i-1] or pos != positions[i-1]+1:
                raise ValueError('noncontiguous causal rows')
            row[2] = i
            data[i-1,3] = i+1
        seen.add(slot)
        # A slot holds SLOT_CONTEXT positions (kv_plan.configure).
        if not 0 <= pos < slot_positions(context) or not 0 <= slot < slot_count(context):
            raise ValueError('invalid graph position or slot')
        row[:2] = pos,slot
        row[16:208] = turns(pos)
    if len(seen) > 1:
        data[:,FARTHEST] = max(positions)+1
    return data


def panel_controls(starts, slot):
    """controls() of the 32 positions from every start on, in one slot: a chunk of the prefill, of which controls() would take
    45 ms."""
    row = np.tile(np.arange(32), len(starts))
    at = np.repeat(np.asarray(starts), 32)+row
    data = np.zeros((len(at),256),np.uint32)
    data[:,0], data[:,1], data[:,2], data[:,3] = at, slot, row, (row+2)*(row < 31)
    data[:,16:208].view('f')[:] = np.concatenate((*all_phases(at,False), *all_phases(at,True),
        *all_phases(np.maximum(at-1,0),True)), 1)
    return data


class _Upload:
    """One of two alternating sets per group. host_u32 borrows the array, whereas to_numpy() can return a copy."""
    ready = None

    def __init__(self, g, embed):
        self.ctrl = np.zeros((g.batch, 256), np.uint32)
        self.args = host_u32(g.tt, self.ctrl)
        if embed:
            data = np.zeros((g.batch, HIDDEN), np.uint32)
            self.embedding = host_u32(g.tt, data)
            # The low half stays zero, including when an image bypasses this buffer.
            self.high = data.view(np.uint16)[:, int(sys.byteorder == 'little')::2]

    def prepare(self, engine, entries, width):
        """No device commands until stage(): even the slots may change before the decision."""
        self.ready = None
        positions = [p+i for _, p, _ in entries for i in range(width)]
        slots = [slot for slot, _, _ in entries for _ in range(width)]
        try:
            self.ctrl[:] = controls(positions, slots, engine.context)
        except ValueError:       # e.g. the last step of a slot
            return
        table, seeds = engine._embed_bf16, {}
        for i, (_, _, token) in enumerate(entries):
            if token is not None and table is not None and 0 <= token < len(table):
                self.high[i*width] = table[token]
                seeds[i*width] = token
        self.ready = (positions, slots, engine.context), table, seeds


class Group:
    """One microbatch of a step on the cards of a rank: its buffers, and its programs in the order of the queues."""
    def __init__(self, engine, batch, order, predict=True, alone=True, first=0):
        # alone: no other microbatch of this step is on its way between the ranks. first: see Step.
        self.edges = engine.edges
        self.scan4 = getattr(engine,'scan4',False)
        self.small_index = getattr(engine,'small_index',False)
        own = [Graph(engine.storage,i,batch,order) for i in range(LAYOUT.cards)]
        self.g, self.peer = g, p = (*own, None)[:2]         # peer: the leaf, if there is one
        for c in own:
            c.slot_group = int(getattr(engine, 'slot_group', 0) or 0)
            # A narrow verifier's last group can contain a single whole slot.
            # Its grp key is distinct from the ordinary mixed batch.
            c.solo_slot = (batch == c.slot_group if c.slot_group >= 2
                           else bool(getattr(engine, 'solo_slot', False)))
            c.shares = alone and batch <= MOST
        self.alone, self.predict = alone, predict
        self.hc_on_owner = p is None or choose('gates.card', rows=batch, alone=alone) == 'hub'       # parallel.py asks too
        self.router = choose('router', rows=batch, alone=alone)
        self.rotated = choose('experts.gate', rows=batch) == 'multicast'
        self.back = choose('experts.return', rows=batch, alone=alone)
        self.ids_first = predict and choose('head', alone=alone) == 'ids'
        g.router_sends = self.router == 'sends'
        self.h, self.gates = g.empty(batch,MODEL.streams_dim), g.empty(batch,32)
        self.x, self.y = g.empty(batch,HIDDEN), g.empty(batch,HIDDEN)
        self.activation = g.bf16(batch,HIDDEN)
        self.peer_x = p and p.bf16(batch,HIDDEN)
        # Native EP shares one request across both links. Each BF16 row
        # occupies five 2 KiB pages. The six-expert sum returns in FP32.
        self.request = g.empty(parallel.wire_pages(batch,2*HIDDEN),512)
        # When both hubs can compute the same expert, the other hub returns its terms, not a sum. The owner folds both shards.
        self.misses = self.reply_map = None
        if batch <= 8 and getattr(g.dev, 'helper', None) is not None:
            self.misses = [g.empty(1,16) for _ in range(2)]
            self.reply_map = g.empty(batch,16)
            self.reply = g.alloc(TOP_K*batch,HIDDEN,g.tt.float32)
        else:
            self.reply = g.empty(parallel.wire_pages(batch,4*HIDDEN),512) if LAYOUT.ranks > 1 else None
        self.common = own[LAYOUT.shared_card].empty(batch,HIDDEN)       # of the shared expert
        self.routes = [g.empty(batch,32) for _ in range(MODEL.depth)]
        self.route_in, self.peer_route = g.empty(batch,32), p and p.empty(batch,32)         # where the routes of a layer come in
        self.maps = [c.empty(batch,16) for c in own]
        self.picks = [c.empty(1,16) for c in own]           # a bit for each expert that both cards of the host have: does the leaf compute it?
        pairs = TOP_K*batch   # (row, expert)
        self.local_y = g.alloc(pairs,HIDDEN,g.tt.float32)
        self.other_y = p and p.alloc(pairs,HIDDEN,g.tt.float32)
        self.mid = [c.bf16(pairs,MODEL.moe.inner) for c in own]
        # Each card's expert input times H32, where no sender rotates it. Rewritten once per layer.
        self.expert_input = [c.bf16(batch,HIDDEN) for c in own]
        self.engram = engine.engram
        self.draft = engine.draft
        self.prepared_attention = first or None
        # One BF16 packet feeds BOTH sockets; write the packed activation
        # while normalizing. Receive the FP32 reply directly at wire pitch.
        g.micro_request = self.request
        self.coverage = None
        if engine.coverage is not None and not first:
            if 'supply.coverage' not in g.weights:
                g.weights['supply.coverage'] = g.const(engine.coverage)
            self.coverage = g.weights['supply.coverage']
        self.features = self.draft.bind(g) if self.draft and not first else None
        self.tap_leaf = self.main_x = None
        if self.features and self.ids_first and LAYOUT.shards == 4 and 5 <= batch <= 8:
            self.tap_leaf = self.draft.bind(p, LEAF)
        self.embedding = None
        if g.rank == EMBED_RANK and not first:
            self.embedding = g.empty(batch,HIDDEN)
            g.op('v41_hyper_begin',[self.embedding,self.h,self.gates],work=batch*80,scratch=256)
        self._uploads = None

    def stage(self, engine, histories, positions, slots, keep):
        """The controls of the rows, and what the tokens are. The n-gram rows come later (Engram.stage)."""
        g = self.g
        rows = ready = None
        if host_u32 is _ORIG_HOST_U32 and getattr(g.tt, '__name__', '') == 'ttnn':
            if self._uploads is None:
                self._uploads = [_Upload(g, self.embedding is not None) for _ in range(2)]
            rows = self._uploads[0]
            self._uploads.reverse()
            ready, rows.ready = rows.ready, None

        def upload(data, tensor):
            host = host_u32(g.tt,data.view(np.uint32))
            keep.extend([data,host])
            g.tt.copy_host_to_device_tensor(host,tensor)

        comb = getattr(engine, 'tree_rows', None)
        if comb is not None:
            data = draft_tree.controls(positions[0], comb, slots[0], engine.context)
        elif ready and ready[0] == (positions, slots, engine.context):
            data = None
        else:
            data = controls(positions, slots, engine.context)
        if rows:
            if data is not None:
                rows.ctrl[:] = data
            g.tt.copy_host_to_device_tensor(rows.args, g.ctrl)
        else:
            upload(data, g.ctrl)
        if self.embedding is not None:
            tokens = [h[-1] for h in histories]
            tbl = getattr(engine, '_embed_bf16', None)
            if rows and tbl is not None and max(tokens) < FIRST:
                seeds = ready[2] if ready and ready[1] is tbl else {}
                for i, token in enumerate(tokens):
                    if seeds.get(i) != token:
                        rows.high[i] = tbl[token]
                g.tt.copy_host_to_device_tensor(rows.embedding, self.embedding)
                return
            embed_rows = getattr(engine, 'embedding_rows', None)
            upload(embed_rows(tokens) if embed_rows is not None else np.stack([engine.embedding(t) for t in tokens]),
                   self.embedding)

    def begin_layer(self, layer):
        """The n-gram entry, attention, and the experts' input on its way to the other cards."""
        g = self.g
        for c in parallel.cards(self):
            c.layer = layer
        self.info = self.routes[layer]
        prefix = f'blk.{layer}.'
        owner = g.rank == LAYOUT.layer_rank(layer)
        first, second = NGRAM_LAYERS
        if layer == first:
            kv = g.temp('engram.kv',g.batch,MODEL.ngram_kv_dim) if owner else None
            rows = self.engram.output(g,layer) if owner else None
            if g.batch <= 8 and LAYOUT.shards > 1:
                parallel.linear_rows(self,prefix+'engram_kv.weight',rows,kv,NGRAM_RANK,lambda c,_: weight_prefetch.beside(c))
            else:
                parallel.linear(self,prefix+'engram_kv.weight',rows,kv,NGRAM_RANK)
            if owner:
                engram(g,self.h,kv)
        elif first < layer <= second:
            kv = parallel.precompute(self,layer)
            if layer == second and owner:
                engram(g,self.h,kv)
        if not owner:
            parallel.qdsao(self, prefix)
            self.edges.move(parallel.cards(self),self._inputs())
            return
        # HC reads H, not the attention result. The old pre-gate stays
        # live until join, whether HC runs here or on the peer.
        hyper_order.launch(self,prefix)
        if self.features and layer in MODEL.draft.taps:
            self.draft.observe(self.features,layer,self.h)
        if self.prepared_attention != layer:
            hyper_streams.collapse(g,self.h,self.gates,prefix+'attn_norm.weight',self.x,activation=self.activation,attention=True)
        self.prepared_attention = None
        if expert_guess.fits(g):
            expert_guess.append(g,self.x,g.temp('foresee.routes',g.batch,32))
        parallel.qdsao(self, prefix)
        if not self.hc_on_owner or hasattr(self,'pending_hc'):
            hyper_order.join(self)
        g.emit_request = True
        hyper_streams.residual_collapse(g,self.h,self.gates,self.y,prefix+'ffn_norm.weight',self.x,self.activation)
        g.emit_request = False
        # Queue the activation first: its sender need not wait for the
        # peer's hyper-connection, even for a batch larger than the FIFO.
        self._start_ffn(prefix)

    def _start_ffn(self,prefix):
        g=self.g
        if self.router == 'sends':
            if not g.next_router:
                raise ValueError('missing L1 router publication')
            inputs = self._inputs()
            if inputs:
                g.vector_wire = lambda op: self.edges.direct.send(g,*inputs,op=op)
            route(g,self.x,self.info,self.router)
            if hasattr(g,'vector_wire'):
                raise ValueError('missing vector producer')
            self.edges.move(parallel.cards(self),inputs,send=False,beside=self._beside_input)
        else:
            self.edges.move(parallel.cards(self),self._inputs(),beside=self._beside_input)
        hyper_order.begin_ffn(self,prefix)
        if self.peer is not None:
            expert_shared.append(self.peer,self.peer_x,self.common)

    def _beside_input(self, c, busy):
        """While the leaf waits for the input of the experts it gets the weights of the shared one."""
        return weight_prefetch.shared(c) if c is self.peer else None

    def distribute(self, owner):
        """The routes to all other cards, and what each card has to compute."""
        g, p = self.g, self.peer
        if g.rank == owner:
            if self.router != 'sends':
                route(g,self.x,self.info,self.router)
        # The launch of a dispatch also sends: on the owner the routes to all other cards, on a hub which of the mirrors the leaf computes.
        own, direct, sends, picks = parallel.cards(self), self.edges.direct, [], None
        if LAYOUT.shards > 1:
            sends = direct.fan(own,(owner,HUB),self.info,(self.route_in,self.peer_route),'routes')
        if g.layer in getattr(g.dev,'mirror_layers',()):
            picks = direct.beside(g,p,*self.picks,'picks',after=1)
            sends.append(picks)
        self.jobs, away = [], g.rank != owner
        # A card without a leaf computes the shared expert itself, and the dispatch is on a core that this leaves free. Meanwhile the first experts come from
        # host RAM (expert_fetch.py).
        shared, beside = p is None and not away, None
        corner = shared and g.batch <= expert_shared.ROWS
        # One row leaves the dispatch and its senders free. In the corner case those cores run the shared expert instead.
        self.rotate_beside = g.batch == 1 and not corner
        if self.misses:
            # Both lists travel with the routes, even an empty one. The shared expert leaves a corner for dispatch, not core (0,0) for waits.
            gaps(g,self.misses[g.rank])
            lists = [direct.across(g,r,line,'misses') for r,line in enumerate(self.misses)]
            going, coming = ([], sends) if away else (sends, [])
            direct.send(g, *going, lists[g.rank], coming=[*coming, lists[1-g.rank]])
            sends = []
        elif corner and sends:
            direct.send(g,*sends)
            sends = []
        for c, info, x, y in zip(own, (self.route_in if away else self.info,self.peer_route), self.sources(), (self.local_y,self.other_y)):
            mine, others = ([t for t in sends if (t.way.receiver if i else t.way.sender) == (c.rank,c.card)] for i in (1,0))
            wire = partial(direct.send,c,*others) if others else None
            if wire and c is g and hasattr(self,'pending_hc') and choose('gates', rows=g.batch) == 'tail':
                wire = partial(self._beside_routes,wire)
            if self.rotate_beside:
                wire = partial(rotate,c,self.activation if c is g else self.peer_x,x,wire)
            jobs = dispatch(c,info,x,self.mid[c.card],y,self.maps[c.card],picks and self.picks[c.card],keep=self.info if away and c is g else None,
                            waits=direct.waits(c,mine) if mine else (),
                            tells=direct.maker(c,picks.way) if picks and c is g else (),
                            wire=wire,corner=corner,misses=self.misses)
            if corner:
                jobs, beside = jobs
            self.jobs.append(jobs)
        if shared:
            expert_shared.append(g,self.activation,self.common,beside=beside)

    def _beside_routes(self, send, op):
        """The gates for the sum of the experts share the launch that hands these out and sends the routes. They look at the streams, and these are ready since the attention."""
        g = self.g
        g.vector_wire = lambda gates: send(op=both(g,op,gates))
        hyper_order.end_ffn(self)
        if hasattr(g,'vector_wire'):
            raise ValueError('missing HC join')

    def sources(self):
        """What Gate reads on each card: the experts' input, or what rotate() makes of it."""
        return (self.activation,self.peer_x) if self.rotated else self.expert_input

    def experts(self):
        g, p, direct = self.g, self.peer, self.edges.direct
        owner = g.rank == LAYOUT.layer_rank(g.layer)
        self.coming, self.peer_y, sends = [], None, None
        if p is not None:
            expert_fold.prepare_return(p, self.maps[LEAF], self.common if owner else None)
            packet = expert_fold.local_return(direct, p, g)
            self.coming, self.peer_y = [packet], packet.target.tensor
            sends = partial(expert_fold.send_return, direct, p, packet, self.back)
        early = self.back == 'early'
        for c,x,source,out,jobs in reversed(list(zip(parallel.cards(self), (self.activation,self.peer_x), self.sources(), (self.local_y,self.other_y), self.jobs))):
            if not self.rotated and not self.rotate_beside:
                rotate(c, x, source)
            expert_products.append(c,source,self.mid[c.card],out,jobs,sends if c is p and early else None)
        if owner and (hasattr(self,'pending_hc') or not self.hc_on_owner):
            hyper_order.end_ffn(self)
        if p is not None:
            if not early:
                sends()
            p.ep_tx = None
        if not owner and not self.misses:
            if self.coming:
                op = self._whole_ahead(g)
                direct.wait(g, *self.coming, op=op, tells=bool(op))
            expert_fold.combine_local(g, self.info, self.maps[HUB], self.local_y, self.peer_y, self.reply)

    def finish_layer(self, owner):
        g, direct = self.g, self.edges.direct
        if self.tap_leaf and g.layer in MODEL.draft.taps:
            # The leaf has sent its experts. While the hub adds them and prepares the next attention it projects this tap.
            self.draft.project(self.tap_leaf, (g.layer,))
        if LAYOUT.ranks > 1:
            if self.misses:
                data = (self.maps[HUB],self.local_y) if owner != g.rank else (self.reply_map,self.reply)
                replies = [direct.across(g,1-owner,t,key) for t,key in zip(data,('reply.map','reply.rows'))]
            else:
                replies = [direct.across(g,1-owner,self.reply,'reply')]
            if owner != g.rank:
                direct.send(g,*replies)
                return
            self.coming.extend(replies)
        shared = self.common if self.peer is None else None         # else it is in the leaf's packet
        on = choose('experts.sum', last=LAYOUT.ends_run(g.layer)) == 'residual'
        if self.coming:         # the rows of the leaf, too: the gates of the hub have been computed meanwhile. In the rest of the time the weights of the next product come
            stays = g.layer+1 < MODEL.depth and LAYOUT.layer_rank(g.layer+1) == g.rank
            op = self._whole_ahead(g) or (weight_prefetch.beside(g,g.layer+1) if stays else None)
            direct.wait(g,*self.coming,op=op,tells=bool(op))
        if on:
            self.prepared_attention = g.layer+1
            hyper_streams.combine_collapse(g,self.h,self.gates,self.info,self.maps[HUB],self.peer_y,self.local_y,
                                      self.reply,f'blk.{g.layer+1}.attn_norm.weight',self.x,self.activation,shared=shared,reply_map=self.reply_map)
            return
        expert_fold.combine_local(g, self.info, self.maps[HUB], self.local_y, self.peer_y, self.y, self.reply, shared=shared,
                                 owner=True,reply_map=self.reply_map)
        # The head's collapse takes the last residual along: see head().
        if not (self.ids_first and g.layer == MODEL.depth-1):
            hyper_streams.residual(g,self.h,self.gates,self.y)

    def _whole_ahead(self, c, told=True):
        """The weights of the next product of a card behind this layer, if it is one that all cores compute (weight_prefetch.whole), else None."""
        following = self.g.layer+1
        name = f'blk.{following}.engram_kv.weight' if following == NGRAM_LAYERS[0] else 'output.weight' if following == MODEL.depth and self.predict else None
        return weight_prefetch.whole(c,name,told) if name else None

    def second_rows(self):
        """Behind the experts of the first n-gram layer: the entry of the second one depends on nothing between. So the leaves project it in parts, beside these layers."""
        parallel.precompute(self,NGRAM_LAYERS[0],self.engram.output(self.g,NGRAM_LAYERS[1]) if self.g.rank == NGRAM_RANK else None)

    def bring_ahead(self):
        """From here on the cards of the host with the n-gram table have nothing to do until it has their rows (Step.early): time for what is still missing of the weights of the projection."""
        for c in parallel.cards(self) if self.g.rank == EMBED_RANK else ():
            if op := self._whole_ahead(c,told=False):
                c.append(c.tt.generic_op,[self.maps[c.card],self.picks[c.card]],op[1])

    def handoff(self):
        """The rank with the first layers sends the residual streams to the rank with the next ones."""
        g, direct = self.g, self.edges.direct
        both = [direct.across(g,EMBED_RANK,t,key) for t,key in ((self.h,'state'),(self.gates,'gates'))]
        if g.rank == EMBED_RANK:
            direct.send(g,*both)
        else:
            op = weight_prefetch.beside(g,LAYOUT.layers(g.rank)[0])
            direct.wait(g,*both,op=op,tells=bool(op))

    def _inputs(self):
        """The transfers of the experts' input, from the owner's hub to all other cards, into the rows that their programs read."""
        if LAYOUT.shards == 1:
            return []
        layer, direct = self.g.layer, self.edges.direct
        packet = direct.fan(parallel.cards(self),(LAYOUT.layer_rank(layer),HUB),self.request,(self.activation,self.peer_x),'request')
        if self.tap_leaf and layer in MODEL.draft.taps:
            packet.append(self.draft.mean_transfer(direct, self.features, self.tap_leaf, layer))
        return packet

    def _project_taps(self):
        """What the draft needs of its tapped layers, on the rank that has them."""
        if self.features is not None and self.tap_leaf is None:
            self.draft.project(self.features)

    def _seed_tail(self):
        """The new rows of the draft's windows."""
        if self.features is not None:
            self.draft.seed_tail(self.features, self.main_x)

    def head(self, predict):
        g = self.g
        owner = g.rank == HEAD_RANK
        if not predict:
            if owner:
                self._project_taps()
                self._seed_tail()
                self.ids = status(g,self.h)
            self._guard(predict)
            return
        x = logits = None
        if owner:
            args = g,self.h,self.gates
            if self.ids_first:
                hyper_streams.residual_head(*args,self.y,'output_norm.weight',self.x,self.activation)
            else:
                hyper_streams.collapse(*args,'output_norm.weight',self.x,head=True,activation=self.activation)
            x, logits = self.activation, g.alloc(g.batch,VOCAB,g.tt.float32)
            self.logits = logits
        if self.ids_first:
            # IDs from the four quarters' window tables. What the draft needs and the logits gather follow the IDs as
            # separate traces (Step.execute).
            self.ids, collect = vocab_head.head(self, x, logits, HEAD_RANK)
            if self.tap_leaf:
                # The leaf's table has left. Join before the cut so the read of the IDs sees any transfer fault.
                self.main_x = self.draft.return_sum(self.edges, self.tap_leaf, self.features)
            self._guard(predict)
            marks = [len(g.order)]
            for part in (self._project_taps, self._seed_tail):
                if owner:
                    part()
                marks.append(len(g.order))
            self.head_marks = marks
            collect()
            return

        def draft_rows():
            # On the owner card between its own head quarter and the collect wait.
            self._project_taps()
            self._seed_tail()
        parallel.linear(self, 'output.weight', x, logits, HEAD_RANK, before_collect=draft_rows if owner else None)
        if owner:
            self.ids = select(g,logits)
        self._guard(predict)

    def _guard(self, predict):
        g = self.g
        if self.coverage is not None:
            g.op('v41_status_gather', [self.coverage, self.ids, *self.routes], [predict, g.batch],
                 work=1, scratch=128+MODEL.depth*(128+64))

    def inspect(self, dev, record):
        used = []
        for layer,buf in enumerate(self.routes):
            rows = buf.cpu().to_numpy()
            ids = rows[:,:TOP_K].astype(np.int64)
            if rows[:,12].any() or (ids >= EXPERTS).any():
                raise FloatingPointError(f'invalid router result at layer {layer}')
            for eid in ids[EXPERT_RANK[ids] == self.g.rank]:
                if (layer,int(eid)) not in dev.on_card and (layer,int(eid)) not in dev.ram:
                    raise FileNotFoundError(f'graph expert not resident: layer={layer} id={eid}')
            used.append(ids)
        if record:
            dev.recorded.append(np.stack(used, axis=1).astype(np.uint16))


def _read_ids(groups, taps):
    """The IDs of every group, or BROKEN for all if this card says that a transfer has failed (direct_wire.py). taps: the products for the draft, if
    they come behind the IDs. The read is queued first, so they run while the host works on the IDs."""
    direct = groups[0].edges.direct
    record = direct and direct.records[HUB].cpu(blocking=False)         # there before the IDs
    tt, device = groups[0].g.tt, groups[0].g.device
    ids = [g.ids.cpu(blocking=False) for g in groups]
    there = tt.record_event(device)
    if taps is not None:
        taps.submit()
    tt.event_synchronize(there)                                         # not asleep: weight_stream.awaited()
    ids = [x.to_numpy().copy() for x in ids]
    if direct and record.to_numpy().any():
        for x in ids:
            x.fill(BROKEN % (1 << 32))
    return ids


class Step:
    """first: the first layer that it computes. Something else has made the streams, the input of its attention and what this attention takes over
    from a layer before it, and has read the row for the draft (chunk_last_row.py)."""
    signature = bytes(32)           # of what this host has staged (Executor.run)
    early = entry = None            # what begins before the rest of a step, if that waits for something
    drafts = drafted = True         # somebody drafts behind this step, and waits for the projections of the taps. drafted: behind every step of this shape

    def __init__(self, engine, batch, micro, predict, first=0):
        sg = int(getattr(engine, 'slot_group', 0) or 0)
        if 8 < batch <= WIDEST and (sg >= 2 or not predict or batch == WIDEST):
            micro = batch
        elif sg >= 2 and batch > micro:
            micro = micro//sg*sg        # The rows of a group depend on each other: they stay in one microbatch.
        widths, waves = schedule(batch, micro)
        alone = len(widths) == 1
        self.predict, self.hold, self.first = predict, [], first
        self.order, self.batch = [],batch
        self.slot_group = sg
        self.drafts = self.drafted = sg >= 2 or bool(getattr(engine, 'solo_slot', False))       # run() changes the first for a step of blocks
        self.groups = [Group(engine,b,self.order,predict,alone,first) for b in widths]
        self.queues = parallel.cards(self.groups[0])
        self.edges = engine.edges
        self.transfers = self.edges.begin(*self.queues)
        self.commands = Commands(self.queues,self.order)
        # One cut behind the first layer on all cards. The n-gram rows are for the second one: the host reads them from the disk while the first runs. The rows for the other n-gram layer
        # may come later, up to a second cut on its cards, behind the experts of the first one.
        # Prompts have theirs read ahead (prefetch), and several microbatches do other layers next to the first.
        split = predict and alone and not first
        for wave in waves:
            live = [(owner,self.groups[i]) for owner,i in enumerate(wave) if i is not None]
            for offset in range(MODEL.depth//LAYOUT.ranks):
                now = [(owner,group) for owner,group in live if LAYOUT.layers(owner)[offset] >= first]
                # In a full wave both hosts do independent attention before
                # posting requests. Match sends in owner order, never a cycle.
                for owner,group in now:
                    group.begin_layer(LAYOUT.layers(owner)[offset])
                for owner,group in now:
                    group.distribute(owner)
                for _,group in now:
                    group.experts()
                for owner,group in now:
                    if LAYOUT.layers(owner)[offset] == NGRAM_LAYERS[0]:
                        if split and group.g.rank == NGRAM_RANK:
                            self.entry = Commands(self.queues,self.order[len(self.early.order):])
                        group.second_rows()
                    group.finish_layer(owner)
                if split and wave[EMBED_RANK] is not None and offset==0:
                    self.groups[wave[EMBED_RANK]].bring_ahead()
                    self.early = Commands(self.queues,self.order.copy())
            if wave[HEAD_RANK] is not None:
                self.groups[wave[HEAD_RANK]].head(predict)
            if LAYOUT.ranks > 1 and wave[EMBED_RANK] is not None and not first:
                self.groups[wave[EMBED_RANK]].handoff()
        self.edges.finish()
        begun = sum(len(part.order) for part in (self.early,self.entry) if part)
        if begun:
            self.commands.order = self.order[begun:]
        marks = self.groups[0].head_marks if alone and self.groups[0].ids_first else None
        self.taps = self.seed = self.gather = self.gather_local = self.gather_send = None
        if marks is not None:
            # The IDs come first: [... IDs] | the draft's taps | the seed of the draft (both on rank 1) | the gather of the logits (whole
            # steps only).
            ids, taps, seed = marks
            if not begun <= ids <= taps <= seed <= len(self.order):
                raise ValueError('invalid head-first cut')
            self.commands.order = self.order[begun:ids]
            self.taps = Commands(self.queues, self.order[ids:taps]) if taps > ids else None
            self.seed = Commands(self.queues, self.order[taps:seed]) if seed > taps else None
            self.gather = Commands(self.queues, self.order[seed:]) if len(self.order) > seed else None
            # The gather of the logits in two parts: what rank 0 collects of its own cards stays at the end of the block, and the transfer
            # from r0c0 to r1c0 runs with the next block, while that is staged.
            if self.gather is not None:
                g0 = self.groups[0].g
                host0 = getattr(self.groups[0].edges, 'host', {}).get((1-HEAD_RANK, 2048))
                if host0 is not None:
                    if g0.rank != HEAD_RANK and len(self.gather.order) >= 2:
                        q, idx = self.gather.order[-1]
                        fn, _, desc = q.ops[idx]
                        if q is g0 and fn is g0.tt.experimental.send_async and desc is host0:
                            self.gather_local = Commands(self.queues, self.gather.order[:-1])
                            self.gather_send = Commands(self.queues, self.gather.order[-1:])
                    elif g0.rank == HEAD_RANK and len(self.gather.order) == 1:
                        q, idx = self.gather.order[0]
                        fn, _, desc = q.ops[idx]
                        if q is g0 and fn is g0.tt.experimental.recv_async and desc is host0:
                            self.gather_local = None
                            self.gather_send = Commands(self.queues, self.gather.order)

    def submit_seed(self, ids):
        """Rank 1, after the IDs left: the DSpark seed tail (r1c0 only, no socket), for valid IDs."""
        if self.seed is not None and np.all(np.asarray(ids) >= 0):
            self.seed.submit()

    def submit_gather(self, first, full, engine=None):
        """The logits gather of a full step (and of the capture run). Rank 0 queues its sends before it waits for the
        IDs; rank 1 queues its receive after sending them, whatever the IDs, so both ends always meet.
        When engine._defer_gather is active on a full replay, rank 0 runs gather_local now and both ranks defer
        gather_send (r0c0->r1c0 pair) until the next run (or request end)."""
        if self.gather is not None and (first or full) and not self.gathered:
            self.gathered = True
            gsend = getattr(self, 'gather_send', None)
            if gsend is None:
                self.gather.submit()
                return
            glocal = getattr(self, 'gather_local', None)
            if glocal is not None:
                glocal.submit()
            if (not first and full and engine is not None
                    and getattr(engine, '_defer_gather', False)):
                engine._pending_gather = gsend
                return
            gsend.submit()

    def stage(self, engine, histories, positions, slots):
        self.hold.clear()
        self.inputs = positions, slots
        off = 0
        for group in self.groups:
            end = off+group.g.batch
            group.stage(engine,histories[off:end],positions[off:end],slots[off:end],self.hold)
            if group.embedding is not None and not self.early:
                engine.engram.stage(group.g,first=off)
            off = end

    def message(self, ids, again=False):
        """What the host with the vocabulary tells the other one behind a step: its IDs, what it has staged, and whether the same step with these IDs comes next for certain."""
        return IDS, 40, self.batch+9, ids.tobytes()+self.signature+int(again).to_bytes(4,'little')

    def followed(self, engine, ids, other):
        """On the host that has the IDs first: whether there is nothing to decide before the next step (BatchDriver._certain). other: this step is no usual one."""
        certain = getattr(engine,'certain',None)
        return bool(certain and (self.early or self.drafts) and not other and np.all(ids >= 0) and certain(ids.tolist()))

    def execute(self, engine, full, begun=False):
        """begun: the cards have the first layer already (Executor._begin_next)."""
        dev,link = engine.device,engine.link
        head = link.rank == HEAD_RANK
        early = self.early
        if early:
            if not begun:
                early.submit()
            if engine.engram is not None:
                engine.engram.stage(self.groups[0].g,NGRAM_LAYERS[:1])
                self.entry.submit()
                engine.engram.stage(self.groups[0].g,NGRAM_LAYERS[1:])
        first = self.commands.submit()
        if engine.prefetch_queue:
            engine.prefetched = dev.workers.submit(engine.engram.prefetch, engine.prefetch_queue)
            engine.prefetch_queue = ()
        logits = None
        verify = getattr(engine,'verify',None) if head else None
        if verify is not None:
            # The previous block's deferred logits check, while this block runs.
            verify.resolve()
        if self.predict and getattr(self,'inputs',None):
            _look_ahead(*self.inputs, BLOCK if self.drafts else 1)
            if early and not head and not self.drafts:
                positions, slots = self.inputs
                if len(set(slots)) == self.batch:
                    _prepare_next(engine, [(s, p+1, None) for p, s in zip(positions, slots)], 1)
        cut = getattr(self, 'gather', None) is not None or getattr(self, 'seed', None) is not None
        self.gathered = False
        if head:
            ids = np.full(self.batch,-1,dtype='<i4')
            sent, taps = False, getattr(self, 'taps', None)
            # The message with the IDs would wait behind the projections for .2 ms, and with it all cards of the other host. Without a draft nobody else waits for these.
            behind = taps if cut and not self.drafts else None
            # With a draft the other host needs them only when its layers are done. So the draft goes ahead of the message, which takes the host 50 us (draft_ahead).
            holds = self.drafts and getattr(engine,'holds_ids',False)
            try:
                result = _read_ids(self.groups, None if behind else taps)
                actual = np.concatenate([r.ravel() if self.predict else r[:,0] for r in result]).astype('<i4')
                if cut:
                    # head-first: the IDs leave first, then the seed tail and the gather's receive (rank 0 queued
                    # its sends before waiting for these IDs). The logits are read or held below, after both.
                    holds = holds and np.all(actual >= 0)
                    if not holds:
                        engine.again = self.followed(engine,actual,first or full)
                        link.send(*self.message(actual,engine.again))
                        sent = True
                    if behind:
                        behind.submit()
                    self.submit_seed(actual)
                    self.submit_gather(first, full, engine)
                if full and np.all(actual >= 0) and verify is not None and not first:
                    # Read and checked later (late_logits.Verify): the next draft is queued first.
                    logits = verify.hold(self.groups,actual)
                elif full and np.all(actual >= 0):
                    # v41_greedy already rejects poison. Audit the gather on capture and by request.
                    rows = [vocab_head.read_logits(g) for g in self.groups]
                    logits = rows[0] if len(rows)==1 else np.concatenate(rows)
                    if (first or getattr(engine, 'verify_logits_check', False)) and (
                            not np.isfinite(logits).all() or not np.array_equal(actual, logits.argmax(axis=-1))):
                        raise FloatingPointError('graph argmax mismatch')
                ids = actual
                if cut and not sent:
                    engine.again = self.followed(engine,actual,first or full)
                    link.hold(*self.message(actual,engine.again))
                    sent = True
            finally:
                draft = getattr(engine, 'draft', None)
                if draft is not None:
                    inputs = getattr(self, 'inputs', None)
                    # A nondeferred tap seeds inline even on a gather-only cut.
                    seeded = (getattr(self, 'first', 0) or (cut and getattr(self, 'seed', None) is not None)
                              or all(getattr(getattr(gr, 'features', None), 'dspark_seeded', False)
                                     for gr in self.groups))
                    if (inputs is not None and len(inputs[1]) and seeded and np.all(ids >= 0)
                            and hasattr(draft, 'mark_ring_dirty')):
                        by_slot = {}
                        for pos, slot in zip(*inputs, strict=True):
                            by_slot.setdefault(int(slot), []).append(int(pos))
                        for slot, positions in by_slot.items():
                            if slot or len(by_slot) > 1:
                                draft.mark_ring_dirty(positions, slot=slot)
                            else:
                                draft.mark_ring_dirty(positions)
                    elif hasattr(draft, 'invalidate_ring'):
                        draft.invalidate_ring()
                if not sent:
                    link.send(*self.message(ids))
                if cut:
                    try:
                        self.submit_gather(first, full, engine)     # drain rank 0's queued sends on every path
                    except BaseException:
                        pass
        else:
            if cut:
                self.submit_gather(first, full, engine)
            ids, theirs, again = np.split(np.frombuffer(link.recv(IDS,40,self.batch+9,4*self.batch+36),'<i4'),[self.batch,self.batch+8])
            if theirs.tobytes() != self.signature:
                raise RuntimeError('peer failed staging or sequence identities differ')
            engine.again = bool(again[0])
        if head and getattr(engine,'launch_next',None) and engine.again:
            engine.failed = False           # all rows of this step are there
            engine.launch_next()
        if head and (ids <= -2).any():
            # Failure cleanup can close the socket before the queued reply completes.
            link.tt.synchronize_device(link.device)
            link.drained()
        if (ids == BROKEN).any():
            raise RuntimeError('a transfer between the cards has failed: ' +
                               ('; '.join(self.edges.direct.faults(self.transfers)) or 'the log of the other host says which one'))
        # A partial-cache run encodes the missing expert on the ordinary
        # result edge. Report it on both ranks, without copying any routes.
        absent = ids[ids <= -2]
        if len(absent):
            layer, eid = divmod(-2-int(absent[0]), EXPERTS)
            raise FileNotFoundError(f'graph expert not resident: layer={layer} id={eid} rank={LAYOUT.expert_rank(eid)}')
        if first:
            for part in (early, self.entry):
                if part:
                    part.capture()
            self.commands.capture()
            gsend = getattr(self, 'gather_send', None)
            gparts = (getattr(self, 'gather_local', None), gsend) if gsend is not None else (getattr(self, 'gather', None),)
            for part in (getattr(self, 'taps', None), getattr(self, 'seed', None), *gparts):
                if part is not None:
                    part.capture()
            engine.plans.settle()
            engine.recorded += 1
            gc_quiet.captured()     # a plan that stays is left out of the automatic collections
            if (self.batch == 6 and self.predict and getattr(engine, 'tree', False)
                    and hasattr(getattr(engine, 'device', None), 'tt')
                    and hasattr(engine.device.tt, 'begin_trace_capture')
                    and hasattr(engine, 'relocator') and not engine.relocator().card_traces):
                # The programs that move an accepted leaf, for even and odd positions on every card, are compiled and recorded with the
                # first step of six rows, so that no later block has to.
                engine.relocator().warm()
                if hasattr(link.tt, 'distributed_context_barrier'):
                    link.tt.distributed_context_barrier()
        else:
            engine.replays += 1
        valid = ((ids >= 0) & (ids < VOCAB)).all()
        if not valid or engine.record_routes:
            for group in self.groups:
                group.inspect(dev,engine.record_routes and valid)
        if not valid:
            raise FloatingPointError('nonfinite graph output, check weight coverage on both ranks')
        self.hold.clear()
        engine.last_ids = ids.tolist() if self.predict else []
        return logits if full else engine.last_ids

    def close(self):
        self.commands.close()
        for part in (getattr(self, 'taps', None), getattr(self, 'seed', None), getattr(self, 'gather', None),
                     getattr(self, 'gather_local', None), getattr(self, 'gather_send', None)):
            if part is not None:
                part.close()
                part.order.clear()
        for part in (self.early, self.entry):
            if part:
                part.close()
                part.order.clear()
                self.commands.order.clear()
        self.order.clear()
        for group in self.groups:
            group._uploads = None
            if hasattr(group, 'attn_panels'):
                group.attn_panels.clear()
            for c in parallel.cards(group):
                c.close()
            if group.features:
                group.features.close()
            if group.tap_leaf:
                group.tap_leaf.close()
        self.groups.clear()
        self.hold.clear()


def _prepare_next(engine, entries, width):
    """If the next step replays the same plan, it can use what the embedding host prepares during this one."""
    step = getattr(engine.plans, 'current', None)
    if isinstance(step, Step) and step.early and step.batch == len(entries)*width:
        group, = step.groups
        if group.embedding is not None and group._uploads:
            group._uploads[0].prepare(engine, entries, width)


def _look_ahead(positions, slots, most):
    """While the cards compute a step: what the controls of the next ones need. A sequence goes on behind any of its rows, with as many of them again, or with a draft: at most so many. If it is
    the only one, its block has a draft of its own length."""
    rows = {}
    for pos, slot in zip(positions, slots, strict=True):
        rows.setdefault(slot, []).append(pos)
    for at in rows.values():
        for pos in range(at[0]+1, at[-1]+1+(MICRO if len(rows) == 1 else max(most, len(at)))):
            turns(pos)


class Executor(Engine):
    """Own a bounded set of sequence slots; positions are per-sequence, not per-batch."""
    context, micro, max_rows, short_limit = LONG_CONTEXT, MICRO, WIDEST, SHORT
    dspark = False
    engram = None
    warm_counts = None
    # Rank 1's deferred verify-logits (late_logits.Verify), see defer_logits.
    verify = None
    # The transfer of the logits between the hosts (Step.gather_send), put off until the next step.
    _defer_gather = False
    _pending_gather = None
    _embed_bf16 = None
    images = None                   # ImageRows, if the cards also run the chunked prefill
    last_row = None                 # chunk_last_row.LastRow, if a chunk leaves what it takes
    # What Step and Group read while a plan is built. run() sets them for each step.
    scan4 = small_index = solo_slot = False
    slot_group = 0

    def __init__(self, store, link, device, *, draft=False, ids_only=True, plans=None, images=True):
        """draft: propose tokens with the draft model of the release. ids_only: no step will ask for logits.
        plans: the class that keeps the recorded steps, if it is not PlanCache. images: take them, if the cards also run the chunked prefill."""
        from . import chunk_matrix
        from .engram import Engram
        self.store, self.link, self.device = store, link, device
        self.record_routes = device.record_routes and link.rank == HEAD_RANK
        self.storage = Storage(device, link.rank, slot_count(LONG_CONTEXT))
        for card in range(LAYOUT.cards):
            # Decode shares the L1 mailbox of the prefill. It is there before the first step, so that a step gets the same
            # kernels and addresses whether the prefill came first or not.
            chunk_matrix.mailbox(Graph(self.storage, card, 1, []))
        self.slot_count, self.slot_positions = self.storage.slots, slot_positions(LONG_CONTEXT)
        if kv_plan.PAGED_KV:
            self._init_paged_kv()
        self.failed = False
        self.engram = Engram(self.storage) if link.rank == NGRAM_RANK else None
        self.embedding = lru_cache(16384)(lambda token: device.weight('token_embd.weight',token))
        self._embed_bf16 = None
        if link.rank == EMBED_RANK:
            self._embed_bf16 = np.frombuffer(store.read('token_embd.weight'), '<u2').reshape(VOCAB, HIDDEN)
            threading.Thread(target=_warm_embed_mmap, args=(self._embed_bf16,), daemon=True, name='embed-warm').start()
        self.slots = WeakKeyDictionary()
        self.dspark, self.draft = draft, None
        trees = self.dspark and draft_tree.settings().enabled
        # Both ranks decide alone, from the same history, how many rows a drafted block has and whether it is a tree. So
        # they need the same settings, the same KV layout, and the same idea of what a step reads back. And each of them writes into the L1 of the
        # other one's hub.
        policy = (draft_tree.settings().sha256, draft_tree.TOP3) if trees else None
        settings = repr((self.dspark, policy, ids_only, device.record_routes,
                         self.slot_count, self.slot_positions, self.paged_kv is not None, [b.words.buffer_address() for b in device.boards]))
        mine = hashlib.sha256(settings.encode()).digest()
        link.agree(41, mine, f'the ranks have different settings, here {settings}')
        self.coverage = coverage(link, device)
        self.draft_block = BLOCK if self.dspark else 0
        self.plans = (plans or PlanCache)(self.storage)
        self.prefetch_queue = ()
        self.prefetched = None
        self.edges = Edges(device, link.rank)
        l1_gammas.install(self.storage)
        self.recorded = self.replays = self.input_rows = 0
        gc_quiet.install()
        if device.chunked and MODEL.vision and images:
            # Behind everything that stays in L1, and before the first step: its programs must fit beside the former, and its
            # weights must not lie between the buffers of steps that come and go.
            from ..image_rows import ImageRows
            from ..vision import on_leaf
            self.images, self.image_tokens = ImageRows(on_leaf(store, device)), MODEL.vision.tokens
            link.tt.distributed_context_barrier()       # no card waits for the other host while that still compiles
        if self.dspark:
            self.draft_cold = True
            try:
                # Complete the preload on the owner before the peer can enter
                # an input receive. Only rank 1 has the draft model.
                ready = bytearray(32)
                drafts = link.rank == DRAFT_RANK
                try:
                    if drafts:
                        from .draft import Draft
                        self.draft = Draft(device, self.edges, shared=LAYOUT.ranks > 1)
                        ready[0] = 1
                finally:
                    # A long host-side weight conversion must not leave the
                    # other card spinning in a blocking device kernel.
                    link.tt.distributed_context_barrier()
                    if drafts:
                        link.send(HELLO,43,1,ready)
                        if not ready[0]:
                            link.tt.synchronize_device(link.device)
                            link.drained()
                    else:
                        ready = link.recv(HELLO,43,1,32)
                        if not ready[0]:
                            raise RuntimeError(f'draft model preload failed on rank {DRAFT_RANK}')
                    self.tree = trees
                if LAYOUT.ranks > 1:
                    self._init_draft_words(device, link)
            except BaseException:
                if self.draft:
                    self.draft.close()
                if self.images:
                    self.images.close()
                self.edges.close()
                raise

    def _init_paged_kv(self):
        from ..paged_kv import PagedKVAllocator
        self.paged_kv = PagedKVAllocator(kv_plan.TOTAL_PHYS_PAGES, self.storage.slots)
        self.storage.paged_kv = self.paged_kv
        for card in range(LAYOUT.cards):
            g = Graph(self.storage, card, 1, [])
            try:
                kv_plan.page_table(g)
            finally:
                g.close()
        self._pt_pool = _writable_host_pair(self.device.tt, self.paged_kv.page_table_host.shape)
        self._pt_hold = [None, None]
        self._pt_idx = 0

    def sync_page_table(self):
        # Queue one immutable snapshot on both ordered queues before any consuming trace.
        if self.paged_kv is None or not self.paged_kv.dirty:
            return
        tt = self.device.tt
        data = self.paged_kv.page_table_host
        if self._pt_pool:
            pair, idx = self._pt_pool
            view, host = pair[idx]
            view[:] = data
            self._pt_pool[1] = 1 - idx
        else:
            snapshot = data.copy()
            host = host_u32(tt, snapshot)
            self._pt_hold[self._pt_idx] = snapshot, host
            self._pt_idx ^= 1
        for pages in self.storage.pages:
            tt.copy_host_to_device_tensor(host, pages['attn.page_table'])
        self.paged_kv.dirty = False

    def warm_verifier(self):
        """TP4 only. Use independent valid short causal requests; never fake a KV prefix.

        The medium DSA graph accepts short prefixes too. Force its selection
        *only* for these startup calls, not during a user request. Always
        stage, submit and capture with both real ranks and both queues.
        """
        from ..engine import Sequence
        from time import monotonic
        import sys
        if self.slots or self.input_rows or self.failed:
            raise ValueError('prewarm requires a fresh executor')
        start = monotonic()
        self.plans.dual = True
        for short in (True,False,True,False):
            for width, predict in ((8,False),(7,False),(1,False),(1,True),(6,True),(8,True)):
                seq = Sequence()
                self.reserve([seq])
                try:
                    if self.paged_kv is not None:
                        self.paged_kv.allocate_for_slot(self.slots[seq], width)
                    self.run([seq],[[0]*width],predict,short=short)
                    if self.draft_cold:
                        self.draft_proposal(width,0,5)
                finally:
                    slot = self.slots.pop(seq)
                    if self.paged_kv is not None:
                        self.paged_kv.free_slot(slot)
                pools = self.plans._pools()
                print(f'rank={self.link.rank} warm small={short} B={width} predict={predict} '
                      f'plans={len(self.plans.plans)} pools={pools}',file=sys.stderr,flush=True)
        self.discard_drafts()
        if self.tree:
            # Trees: compile the programs that move a leaf before any request (rows onto themselves).
            self.relocator().warm()
        self.warm_counts = self.input_rows,self.recorded,self.draft.calls if self.draft else 0
        self.warmed()
        self.plans.builds.clear()
        self.plans.drops.clear()
        gc_quiet.retired()
        print(f'rank={self.link.rank} warm_counts={self.warm_counts} warm_seconds={monotonic()-start:.4f}',
              file=sys.stderr, flush=True)

    def warmed(self):
        super().warmed()
        self.replays = 0
        if self.draft:
            self.draft.calls = 0

    draft_words = None

    def _init_draft_words(self, device, link):
        from .draft_head import Words
        if link.rank == DRAFT_RANK:
            self.draft.words.send(link)
        else:
            self.draft_words = Words.receive(device, self.edges, link)

    def discard_drafts(self):
        if self.draft is not None:
            self.draft.discard()

    def drafting_ahead(self):
        draft = self.draft
        return draft is not None and (draft.pending is not None or draft.pending_multi is not None)

    def kv_changed(self):
        if self.draft is not None:
            self.draft.invalidate_ring()

    def _draft_page(self, pos, token, slot):
        """Read the local hub on each host. The Markov chain already agreed on the best three of every step."""
        self._release()
        try:
            if self.draft_words:
                return self.draft_words.read()[0]
            return self.draft.propose(pos, token, slot=slot) if slot else self.draft.propose(pos, token)
        finally:
            if self.draft_cold:
                # Only the owner captures the three draft layers. Wait for its first JIT before starting the verifier.
                self.link.tt.distributed_context_barrier()
                self.draft_cold = False

    def draft_proposal(self, pos, token, limit, slot=0):
        if not self.dspark or not 0 <= limit <= BLOCK:
            raise ValueError('invalid draft mode or width')
        if not pos or not limit:
            return []
        ids = np.asarray(self._draft_page(pos, token, slot)[:limit], dtype='<i4')
        if np.any((ids < 0) | (ids >= VOCAB)):
            raise FloatingPointError('invalid draft predictions')
        return ids.tolist()

    tree_rows = None
    _relocator = None

    def _release(self):
        """The other host waits for that message. So it has to go before anything here waits for the other host."""
        if self.holds_ids:
            self.link.release()

    def draft_multi_ahead(self, entries, draft_d):
        # Only the draft layers can run ahead. The vocabulary waits for confirmation on both hosts.
        launched = False
        if self.link.rank == DRAFT_RANK and self.draft is not None:
            try:
                launched = self.draft.propose_multi_ahead(entries, draft_d, begin=self.holds_ids)
            finally:
                self._release()
            if self.again:
                self.draft.confirm()
        if self.engram is not None and not self.failed:
            texts = {slot: s.tokens for s, slot in self.slots.items()}
            self._rows_ahead([[*texts[slot][max(0,pos+1-ORDER):pos], token] for slot, pos, token in entries])
        return launched

    def _rows_ahead(self, histories):
        """While the draft is computed, the host with the n-gram table reads the rows of the tokens with which the next step begins."""
        if self.prefetched is not None:
            # Never share the host LRU with a running prompt prefetch. Its
            # failure is reported by the next staging exchange.
            try:
                self.prefetched.result()
            except BaseException:
                return
        self.engram.warm(histories)

    def draft_multi(self, entries, draft_d):
        """What the next step verifies behind these tokens: of up to draft_d proposals for each, eight in all, those that are worth one of its rows (draft_tree.likely).
        entries = [(slot, pos, token), ...] in the same order on both hosts."""
        k, draft_d = len(entries), int(draft_d)
        if not getattr(self, 'dspark', False) or not (2 <= k < self.micro and 1 <= draft_d <= BLOCK and k*draft_d <= 8):
            return None
        self._release()
        try:
            pages = self.draft_words.read(k, draft_d) if self.draft_words else self.draft.propose_multi(entries, draft_d)
        finally:
            if self.draft_cold:
                self.link.tt.distributed_context_barrier()
                self.draft_cold = False
        if np.any((pages[:, :draft_d] < 0) | (pages[:, :draft_d] >= VOCAB)):
            raise FloatingPointError('invalid multi-slot draft predictions')
        if k == 2 and max(pos for _, pos, _ in entries) >= FAR:
            each = min(draft_d, batch_sched.EACH-1)
            out = draft_tree.likely(pages, each, 2*each, 2*each)
        else:
            out = draft_tree.likely(pages, draft_d, self.micro-k, batch_sched.LEAST-k)
        if self.again:
            at = {slot: s for s, slot in self.slots.items()}
            self._begin_next([at[slot] for slot, _, _ in entries], *batch_sched.blocks([token for _, _, token in entries], out, draft_d))
        return out

    def draft_tree(self, pos, token, limit, slot=0):
        """Build the same tree on both hosts from the local page and the policy checked at startup."""
        if not self.tree or limit != draft_tree.STEPS:
            return (self.draft_proposal(pos, token, limit, slot=slot) if slot
                    else self.draft_proposal(pos, token, limit)), None
        out = np.asarray(self._draft_page(pos, token, slot)).view('<u4')
        if draft_tree.TOP3:
            proposals, runners, margins, thirds, margins2 = draft_tree.parse_pairs_top3(out)
        else:
            proposals, runners, margins = draft_tree.parse_pairs(out)
            thirds = margins2 = None
        if any(not 0 <= t < VOCAB for t in proposals):
            raise FloatingPointError('invalid draft predictions')
        comb = draft_tree.build(draft_tree.settings().model, pos, proposals, runners, margins,
                               thirds=thirds, margins2=margins2, allow_eos=True)
        if comb.k < draft_tree.STEPS and tuple(comb.chain) != tuple(proposals[:comb.k]):
            raise ValueError('tree layout disagrees with the proposals')
        if self.again and batch_sched.EOS not in proposals:
            tree = comb if comb.is_tree or comb.k < draft_tree.STEPS else None                   # as BatchDriver._solo_block() verifies them
            s, = (s for s, at in self.slots.items() if at == slot)
            self._begin_next([s], [[token, *(tree.tokens if tree else proposals)]], tree=tree)
        return list(proposals), comb

    def relocator(self):
        if self._relocator is None:
            from .draft_tree_commit import Relocator
            self._relocator = Relocator(self.storage, getattr(self.draft, 'storage', None))   # no Executor reference
        return self._relocator

    def warm_relocation(self):
        self.relocator().warm()
        if hasattr(self.link.tt, 'distributed_context_barrier'):
            self.link.tt.distributed_context_barrier()

    def relocate(self, s, l, slot=0):
        """Commit an accepted leaf (draft_tree_commit.Relocator) on this rank's cards, before the next draft launch."""
        if slot:
            self.relocator()(s, l, slot=slot)
        else:
            self.relocator()(s, l)
        if self.draft is not None:
            if slot:
                self.draft.mark_ring_dirty((l,), slot=slot)
            else:
                self.draft.mark_ring_dirty((l,))

    def draft_ahead(self, pos, history, slot=None):
        """Before the next DSpark proposal: the draft's rank queues it, the one with the n-gram table reads row 0.

        Only work fixed by committed tokens: the seed and the first verifier
        row. Proposals, Engram slots and staged bytes are unchanged.
        """
        if not self.dspark or self.failed or self.draft_cold or not history:
            return
        s0 = next(iter(self.slots.values()), 0) if slot is None else int(slot)
        if self.link.rank == DRAFT_RANK:
            if self.draft is not None:
                self.draft.launch(pos, history[-1], slot=s0, begin=self.holds_ids)
            self._release()
            if self.draft is not None and self.again:
                self.draft.confirm()
        if self.engram is None:
            return
        try:
            tbl = self._embed_bf16
            if tbl is not None:
                int(tbl[history[-1], 0])
            else:
                self.embedding(history[-1])
        except Exception:
            pass
        self._rows_ahead([history])
        if self._embed_bf16 is not None:
            _prepare_next(self, [(s0, pos, history[-1])], 1+BLOCK)

    def prefetch(self, prompts, start, stop):
        if not self.engram or start >= stop:
            return
        # No predictions: only the next known, bounded segment of the prompt.
        width, back = max(32, self.ngram_ahead), ORDER-1
        queue = [p[max(0,i-back):i+1] for p in prompts for i in range(start, min(start+width,stop))]
        self.prefetch_queue = queue[:width]

    def reserve(self, sequences, *, preferred=None):
        if not 1 <= len(sequences) <= 32 or len(set(sequences)) != len(sequences):
            raise ValueError('expected 1..32 distinct sequences')
        if self.dspark and not multi() and (len(sequences)!=1 or set(self.slots)-set(sequences)):
            raise ValueError('neural drafting supports one live sequence')
        fresh = [seq for seq in sequences if seq not in self.slots]
        free = sorted(set(range(self.slot_count))-set(self.slots.values()))
        if any(s.failed for s in sequences) or any(s.tokens for s in fresh) or self.failed:
            raise ValueError('invalid graph sequence or missing device KV')
        if len(free) < len(fresh):
            raise ValueError('all device KV slots in use')
        if preferred:
            free_set = set(free)
            assigned = {}
            for seq in fresh:
                want = preferred.get(seq)
                if want is not None and want in free_set:
                    assigned[seq] = want
                    free_set.remove(want)
            rem = iter(sorted(free_set))
            for seq in fresh:
                self.slots[seq] = assigned[seq] if seq in assigned else next(rem)
        else:
            self.slots.update(zip(fresh,free))

    def retire(self, sequences):
        self.discard_drafts()
        for seq in sequences:
            self.slots.pop(seq,None)
        if sequences and not getattr(getattr(self,'plans',None),'dual',False):
            gc_quiet.retired()      # plans of the kind that stays remain frozen

    def embedding_rows(self, tokens):
        """Row-major (len(tokens), 5120) FP32-bit uint32 embeddings; vectorized BF16 widen on official mmap."""
        if self.images is not None and max(tokens) >= FIRST:
            return self.images.embed(tokens, self.embedding_rows)
        tbl = self._embed_bf16
        if tbl is not None:
            return tbl[tokens].astype(np.uint32) << 16
        return np.stack([self.embedding(t) for t in tokens])

    def add_image(self, base, grid, pixels):
        self.images.add(base, grid, pixels)

    def drop_image(self, base):
        self.images.drop(base)

    def encode_image(self, ids):
        return self.images.encode(ids)

    def defer_logits(self):
        self._defer_gather = True
        if self.link.rank != HEAD_RANK:
            return None
        from .late_logits import Verify
        self.verify = Verify()
        return self.verify

    def flush_logits(self):
        # The pair transfer to the head's rank runs before the next block's staging, or at the end of a request.
        pending = self._pending_gather
        if pending is not None:
            self._pending_gather = None
            pending.submit()

    def undefer_logits(self):
        self._defer_gather = False
        if self.verify is not None:
            self.verify.drop()
            self.verify = None

    def step_key(self, rows, predict, sequences=1, group=0, short=False):
        key = (rows, predict, 'tp4.2048') if short else (rows, predict, 'tp4.scan') if self.scan4 else (rows, predict)
        if not multi():
            return key
        if group:
            # The last split on a narrow verifier can be exactly one slot. Its
            # broadcast plan is not the one of a mixed run of this width.
            return (*key, 'grp', group)
        return (*key, 'solo') if sequences == 1 and predict and self.dspark and 2 <= rows <= 1+BLOCK else key

    def is_recorded(self, rows, group, short=False):
        return self.step_key(rows, True, rows//group if group else 1, group, short) in self.plans.plans

    begun = None                        # (plan, inputs) of a step whose first layer the cards have already

    def _key(self, positions, sequences, predict=True, group=0, short=None):
        """Of the plan for these rows."""
        # Use proposed positions, since rejections can cross a scan
        # boundary in either direction.
        last = max(positions)
        self.scan4 = last >= LONG_CONTEXT//4 and LAYOUT.shards == 4 and not multi()
        self.small_index = last < SHORT if short is None else short
        return self.step_key(len(positions), predict, sequences, group if group > 1 else 0, self.small_index)

    @staticmethod
    def _signature(predict, full, histories, positions, slots, layout=b''):
        data = np.asarray([positions,slots,[h[-1] for h in histories]],'<u4')
        return hashlib.sha256(bytes([predict,full])+data.tobytes()+layout).digest()

    def _begin_next(self, seq, chunks, group=0, tree=None):
        """Both hosts, as soon as they have the tokens of a step that comes for certain: its first layer needs only these. The cards compute it while the hosts write down the tokens before, and
        run() goes on behind it. If something else comes nevertheless, nobody reads what this layer has left: rows at the end of the sequences, as those of a refused draft."""
        histories, positions, slots = [], [], []
        for s, chunk in zip(seq,chunks,strict=True):
            at = len(s.tokens)
            text = [*s.tokens[max(0,at+1-ORDER):],*chunk]
            histories += [text[max(0,end-ORDER):end] for end in range(len(text)-len(chunk)+1,len(text)+1)]
            positions += range(at,at+len(chunk))
            slots += [self.slots[s]]*len(chunk)
        if tree is not None:
            s, = seq
            histories = tree.histories(s.tokens[-ORDER:], chunks[0][0])
        plan = self.plans.plans.get(self._key(positions,len(seq),group=group))
        if plan is None or not plan.early:
            return
        if self.paged_kv is not None and self.paged_kv.dirty:
            self.sync_page_table()
        self.failed = True
        try:
            if self.engram is not None:
                self.engram.begin_step(histories)
            self.tree_rows = tree
            try:
                plan.stage(self,histories,positions,slots)
            finally:
                self.tree_rows = None
            plan.early.submit()
        except BaseException:
            if self.link.rank == HEAD_RANK:
                self.link.send(IDS,40,plan.batch+9,np.full(plan.batch,-1,'<i4').tobytes()+bytes(36))
            raise
        form = tree.words().tobytes() if tree is not None else b''
        plan.signature = self._signature(True,False,histories,positions,slots,form)
        self.begun, self.failed = (plan,(histories,positions,slots,form)), False

    def run(self, seq, chunks, predict, full=False, *, group=0, tree=None, short=None):
        # A sequence cannot straddle two waves: the second would need KV
        # from a first wave which has not yet completed its decode stage.
        # group: 0 no blocks of drafts, 1 blocks of any lengths, or how long all are, which has a recorded step of its own.
        n, blocks, group = sum(map(len,chunks)), group == 1, group if group > 1 else 0
        if group and any(len(c) != group for c in chunks):
            raise ValueError('a group is the same number of rows of every sequence')
        if n > self.micro:
            tail = not predict and n <= WIDEST
            if n > 32 or not (tail or (predict and (n == len(seq) or 2 <= group <= 1+BLOCK))):
                raise ValueError('oversized causal group')
        if self.failed:
            raise RuntimeError('cannot reuse a failed executor')
        self._release()
        if self.paged_kv is not None and self.paged_kv.dirty:
            self.sync_page_table()
        self.failed = True
        plan, signature = None, bytes(32)
        try:
            histories, positions, slots = [],[],[]
            for s,chunk in zip(seq,chunks,strict=True):
                s.failed = True
                for token in chunk:
                    positions.append(len(s.tokens))
                    slots.append(self.slots[s])
                    s.tokens.append(token)
                    histories.append(s.tokens[-ORDER:])
            if tree is not None:
                # A drafted tree of six rows: the n-grams and the embedding of every row follow its path.
                if len(seq) != 1 or len(chunks[0]) != 1+BLOCK or not predict or tuple(chunks[0][1:]) != tuple(tree.tokens):
                    raise ValueError('a tree is one drafted B6 block of the 1M graph')
                at = positions[0]
                histories = tree.histories(seq[0].tokens[max(0,at-ORDER):at], chunks[0][0])         # never all of a long text: that took .24 ms for 128,000 tokens
            if self.prefetched is not None:
                self.prefetched.result()
                self.prefetched = None
            (ready, inputs), self.begun = self.begun or (None,None), None
            if not predict or full or inputs != (histories,positions,slots,tree.words().tobytes() if tree is not None else b''):
                ready = None
            # What a chunk has left out of the only row, if it is that one (chunk_last_row.py).
            rest = self.last_row if self.last_row and self.last_row.takes(seq, positions, histories, predict) else None
            if self.engram is not None and not rest and not ready:
                self.engram.begin_step(histories)       # first of all: to read them takes 0.5 ms, as long as the first layer
            if self._pending_gather is not None:
                self.flush_logits()
            key = self._key(positions,len(seq),predict,group,short)
            self.slot_group, self.solo_slot = group, key[-1] == 'solo'
            try:
                plan = rest or self.plans.get(self, key, Step)
            finally:
                self.slot_group, self.solo_slot = 0, False
            plan.drafts = plan.drafted or blocks
            if tree is not None and not all(getattr(c, 'tp_l1', 0) for grp in plan.groups for c in parallel.cards(grp)):
                raise ValueError('tree rows need the TP4 L1-head readers on every card')
            if ready is not plan:
                ready, self.tree_rows = None, tree
                try:
                    plan.stage(self,histories,positions,slots)
                finally:
                    self.tree_rows = None
                plan.signature = self._signature(predict,full,histories,positions,slots,tree.words().tobytes() if tree is not None else b'last row' if rest else b'')
            signature = plan.signature
        finally:
            # A step in two parts begins at once, for its cards wait for those of the other host themselves, and not for ever (kernels/v41_direct_board.hpp). So the hosts compare what they
            # have staged only when the IDs come. All others compare it before their cards wait for anything.
            at_once = bool(getattr(plan,'early',None))
            if not at_once:
                self.link.send(HELLO,42,n,signature)
            elif signature == bytes(32) and self.link.rank == HEAD_RANK:
                self.link.send(IDS,40,n+9,np.full(n,-1,'<i4').tobytes()+bytes(36))
            if self.verify is not None:
                # The previous block's logits read joins r1c0's queue after this rank's
                # HELLO (fabric messages share that queue; rank 0 must not wait for it) and before this step's
                # receive and traces (nothing may overwrite those logits first).
                self.verify.enqueue()
            peer = self.link.recv(HELLO,42,n,len(signature)) if PAIR and not at_once else signature
        if signature != peer:
            raise RuntimeError('peer failed staging or sequence identities differ')
        self.again = False
        result = plan.execute(self,full,begun=True) if ready else plan.execute(self,full)
        self.failed, self.certain, self.launch_next = False, None, None
        self.input_rows += n
        self.link.step += 1
        for s in seq:
            s.failed = False
        if self.again and n == len(seq):        # behind a drafted block comes the next draft, and with that the next step begins
            self._begin_next(seq,[[t] for t in self.last_ids])
        return result

    def prefill(self, sequences, chunks):
        if (len(sequences) != len(chunks) or
                any(not chunk or len(s.tokens)+len(chunk)>self.slot_positions or
                    any(not 0<=t<VOCAB for t in chunk) for s,chunk in zip(sequences,chunks))):
            raise ValueError('invalid graph prefill')
        self.reserve(sequences)
        if self.ngram_ahead and len(sequences)==1:
            chunk=chunks[0]
            # Direct callers have no BatchDriver to reserve the write horizon.
            if self.paged_kv is not None:
                seq = sequences[0]
                self.paged_kv.allocate_for_slot(self.slots[seq], len(seq.tokens) + len(chunk))
            # Use only the plans that stay; a step of two to six rows
            # would evict hot plans on both sides of the handoff.
            while chunk:
                deficit=-len(chunk)%8
                if deficit and 7*deficit<=len(chunk):
                    take=7
                else:
                    take=8 if len(chunk)>=8 else 1
                self.run(sequences,[chunk[:take]],False)
                chunk=chunk[take:]
            return
        # Pack adjacent positions as independent rows of the same projection.
        # The attention kernels consume only each row's own visible prefix.
        owners, rows, space = [],[],self.micro
        for seq,chunk in zip(sequences,chunks,strict=True):
            offset = 0
            while offset < len(chunk):
                take = min(space,len(chunk)-offset)
                owners.append(seq)
                rows.append(chunk[offset:offset+take])
                offset += take
                space -= take
                if not space:
                    self.run(owners,rows,False)
                    owners, rows, space = [],[],self.micro
        if rows:
            self.run(owners,rows,False)

    def stats(self):
        current = self.plans.current
        return dict(recorded=self.recorded, replays=self.replays, input_rows=self.input_rows, kv_slots=self.slot_count,
                    draft_calls=self.draft.calls if self.draft else 0,
                    draft_weight_bytes=self.draft.dev.bytes if self.draft else None,
                    context=self.context, microbatch=self.micro,
                    segments=len(current.commands.segments) if current else 0,
                    retained_plans=len(self.plans.plans),
                    warm_counts=self.warm_counts,
                    plan_builds=dict(self.plans.builds),plan_evictions=dict(self.plans.drops),
                    pool_min_free=self.plans.low_water, pool_last=self.plans._pools() if self.plans.dual else None,
                    direct_panels=counters(self.storage),
                    engram=self.engram.stats() if self.engram else None, gc=gc_quiet.stats())

    def drain(self):
        cards = self.device.cards
        for card in cards:
            self.device.tt.synchronize_device(card)
        self.link.drained()
        return len(cards)

    def gauges(self):
        return pace.cards(self.device.tt, [chip for card in self.device.cards for chip in card.get_device_ids()])

    def last_step(self):
        return next(reversed(self.plans.plans), None)

    def pools(self):
        return self.plans._pools()

    def draft_times(self):
        times = getattr(self.draft, 'latency', None)
        return times[-1] if times else None

    def close(self):
        try:
            self._pending_gather = None
            self.plans.close()
        finally:
            self._embed_bf16 = None
            if self.engram is not None:
                if self.prefetched is not None:
                    wait([self.prefetched])
                self.engram.close()
            if self.draft_words:
                self.draft_words.close()
                self.draft_words = None
            if self.draft:
                self.draft.close()
                self.draft = None
            if self.images:
                self.images.close()
                self.images = None
            if self._relocator is not None:
                # The programs that move a leaf go before the storage and the device.
                self._relocator.close()
                self._relocator = None
            self.edges.close()
            self.embedding.cache_clear()
            self.engram = None
            try:
                self.storage.close()
            finally:
                # Take back gc_quiet's gc.freeze(): frozen objects are never collected, and a cycle would keep the TT-NN objects of this
                # engine past run.engine() to the end of the interpreter.
                gc_quiet.close()
