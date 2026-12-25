"""The draft model (DSpark): proposes the next five tokens of a sequence.

The three layers run on the rank with the output head, the vocabulary on all cards, in the queues of the target and with
buffers of their own. draft_graph.py has the graphs. Its windows hold features of rows that the target has verified, never of its own tokens, and the target
checks every proposal.
"""
import sys
import time

import numpy as np

from . import bfp, draft_attention, draft_features, draft_experts, draft_head, draft_converted, draft_graph
from ..spec import HUB, LAYOUT, LEAF, MODEL, STATE
from .draft_formats import FORMATS
from .draft_weights import DraftWeights
from .graph import Graph, Storage
from .greedy import VOCAB
from .kv_plan import LONG_CONTEXT, slot_count, slot_positions
from .release_weights import Tensor
from .weight_stream import HostPair, awaited, pack

WIDTH, LAYERS, TAPS, HIDDEN = MODEL.draft.block, len(MODEL.draft.layers), MODEL.draft.taps, MODEL.hidden
# Of the target's embedding, the card has two rows: the last token's, and this one's for the tokens that are not known yet.
NOISE = MODEL.draft.noise_token
RING = STATE['draft.kv.0'].rows     # of a slot's window
MANY = 12                           # changed rows of a window that the controls can name. Of more, all are copied.
TILE = 8                            # rows of the largest graph for several sequences
TOKEN, COPY = draft_graph.TOKEN_AT//4, draft_graph.COPY_AT//4


def _bf16(values):
    raw = values.view('I')
    return ((raw + 0x7fff + ((raw >> 16) & 1)) >> 16).astype('H')


def _embedding(store):
    """The target's table in BF16, two columns to a word. Only the index of a proposed token crosses PCIe after preload."""
    return np.frombuffer(store.read('token_embd.weight'), '<u2').reshape(VOCAB, HIDDEN).copy().view('I')


class _Device:
    """The weights of the draft model on its cards, by their names in the release."""
    def __init__(self, owner):
        self.owner = owner
        self.cards, self.tt, self.expert_mailboxes = owner.cards, owner.tt, owner.expert_mailboxes
        self.weights, self.store = DraftWeights(owner.store), draft_converted.Store()
        self.addresses, self.shared = {}, {}        # of matrices on the hub or copied to the leaf; what all shapes use
        self.bytes = [0]*LAYOUT.cards

    def weight(self, name):
        return self.weights.tensor(name.removesuffix('.weight') if '.hc_' in name else name)

    def pin(self, card, words):
        self.bytes[card] += words.nbytes
        return self.owner.pin(card, words)

    def stored(self, name):
        """The converted pages of a matrix of attention, of the shared expert or of a head."""
        part = 'attention' if '.attn.' in name else 'shared' if '.shared_experts.' in name else 'head'
        return self.store.dense_pages(name, FORMATS[part])

    def ptr(self, name):
        if name not in self.addresses:
            self.addresses[name] = self.pin(HUB, self.stored(name))
        return self.addresses[name]

    def pack(self, name, matrix, part, *, copy=False):
        """Pin a matrix from the official weights. The prefill still needs the original on the hub."""
        words = pack(Tensor(name, matrix.shape, 30), _bf16(np.ascontiguousarray(matrix, np.float32)))
        pages = bfp.compress(words, FORMATS[part])
        self.addresses[name] = self.pin(HUB, pages)
        if copy:
            self.addresses[LEAF, name] = self.pin(LEAF, pages)

    def bank(self, layer, card):
        """[experts, words] of draft_experts.BANK: where the experts of a card are. Those of the other card are REMOTE."""
        want = FORMATS['experts']
        if set(self.store.formats(layer).values()) != {(want, want)}:
            raise ValueError(f'the experts of draft layer {layer} are not stored in {want} bits')
        bank = np.zeros((draft_experts.EXPERTS, draft_experts.BANK), np.uint32)
        bank[:, 3] = draft_experts.REMOTE
        for eid in draft_experts.owned(card):
            bank[eid] = *(self.pin(card, m) for m in self.store.pages(layer, eid)), want | want << 8
            if eid % 8 == 7:
                self.tt.synchronize_device(self.cards[card])
        return bank


class Draft:
    """For one sequence, launch() and propose(). For several, propose_multi_ahead() and propose_multi()."""
    # What was launched and not read yet: (slot, position, token), or the exception that launch() met. For several
    # sequences: ((seeds, depth), graphs).
    pending = pending_multi = words = None
    spoken = False                  # the vocabulary goes behind the last launch already: confirm()

    def __init__(self, owner, edges, *, shared=False):
        self.dev = dev = _Device(owner)
        self.storage = Storage(dev, LAYOUT.draft_rank, slot_count(LONG_CONTEXT))
        self.order, self.edges = [], edges
        self.graphs = [Graph(self.storage, card, WIDTH, self.order) for card in range(LAYOUT.cards)]
        self.multi = {}                 # (sequences, proposals) -> graphs, see draft_graph.build_multi
        self.changed = {}               # slot -> rows of its windows that are newer on the hub than on the leaf, if there is one
        self.positions = slot_positions(LONG_CONTEXT)
        self.calls, self.latency = 0, []
        g = self.graphs[HUB]
        free = _free(g)
        try:
            self.token = g.empty(1, 16)
            self.embedding = _embedding(owner.store)
            self.table = g.empty(2, HIDDEN//2)
            self.split = draft_head.Split(dev, LAYOUT.draft_rank if shared else None)
            self.words = draft_head.Words(self.storage, edges, self.split) if shared else None
            self.output = draft_graph.build(self, self.table)
            self.host_rows, self.host_ctrl = HostPair(g.tt, self.table.shape), HostPair(g.tt, g.ctrl.shape)
            for words in self.host_rows.words:
                words[1] = self.embedding[NOISE]
            # What the target's graphs multiply its features with (draft_features.py, draft_attention.seed).
            main = dev.weight('mtp.0.main_proj.weight')
            copy = shared and LAYOUT.cards > 1
            for tap, part in zip(TAPS, np.split(main, len(TAPS), axis=1), strict=True):
                dev.pack(f'main.{tap}', part, 'main', copy=copy)
            g.input('mtp.0.main_norm.weight')
            if copy:
                self.graphs[LEAF].input('mtp.0.main_norm.weight')
            dev.pack('seed', np.concatenate([dev.weight(f'mtp.{i}.attn.wkv.weight') for i in range(LAYERS)]), 'seed')
            dev.weights.close()
            dev.bytes[HUB] += self.table.shape[0]*self.table.buffer_page_size()
            for q in self.graphs:
                dev.bytes[q.card] += sum(t.shape[0]*t.buffer_page_size() for t in q.weights.values())
            room = draft_graph.reservation(self.split.rank)
            if any(n > most for n, most in zip(dev.bytes, room, strict=True)):
                raise MemoryError(f'the draft model needs {dev.bytes} bytes, {room} are reserved')
            for q in self.graphs:
                g.tt.synchronize_device(q.device)
            print(f'rank={g.rank} draft formats={FORMATS} bytes={dev.bytes} reserved={room} used={free-_free(g)} free={_free(g)}',
                  file=sys.stderr, flush=True)
        except BaseException:
            self.close()
            raise

    # ---- the draft's part of the target's steps

    def bind(self, target, card=HUB):
        """A graph in the target's command order and with its controls, but with the draft's weights and windows."""
        g = Graph(self.storage, card, target.batch, target.order)
        g.ctrl = target.ctrl
        return g

    @staticmethod
    def observe(g, layer, h):
        """Take the mean of the residual streams before a tapped layer updates them. project() needs it."""
        draft_features.capture(g, layer, h)

    @staticmethod
    def mean_transfer(direct, g, leaf, layer):
        """The mean in the packet of the layer's expert inputs, for the projection on the leaf."""
        key = draft_features.mean_key(layer)
        dest = leaf.buffer(key, g.batch, HIDDEN, g.tt.bfloat16)
        return direct.beside(g, leaf, g.locals[key], dest, key)

    @staticmethod
    def project(g, layers=TAPS):
        """Each projection after that layer's experts on the leaf, or all together behind the IDs on the hub."""
        for layer in layers:
            draft_features.project(g, layer)

    @staticmethod
    def return_sum(edges, leaf, g):
        """Normalize on the leaf so only one BF16 vector per row comes back to the hub."""
        main_x = g.bf16(g.batch, HIDDEN)
        edges.between(leaf, g, draft_features.finish(leaf), main_x, 'draft.main')
        return main_x

    @staticmethod
    def seed_tail(g, main_x=None):
        """After project(): the new rows of all windows, once per step."""
        if getattr(g, 'dspark_seeded', False):
            raise RuntimeError('DSpark seed appended twice')
        draft_attention.seed(g, draft_features.finish(g) if main_x is None else main_x)
        g.dspark_seeded = True

    # ---- the leaf's copy of the windows. Without a leaf, new rows only end a launch that has read the old ones.

    def mark_ring_dirty(self, positions=None, slot=0):
        """The windows of a slot have new rows at these positions. None: they may have changed anywhere."""
        if self.pending_multi is not None and any(s == slot for s, _, _ in self.pending_multi[0][0]):
            self._drain()
        if positions is None:
            self.changed.pop(slot, None)
        elif slot in self.changed:
            self.changed[slot].update(p % RING for p in positions)
        if isinstance(self.pending, tuple) and self.pending[0] == slot:
            self.pending = None

    def invalidate_ring(self):
        """All windows may have changed, or a launch did not finish."""
        self._drain()
        self._forget()

    def _forget(self):
        self.changed.clear()
        if not isinstance(self.pending, BaseException):
            self.pending = None

    def _copy(self, slot):
        """What the leaf copies before it reads the windows of a slot (v41_draft_wire.cpp): the number of rows, 0 for all of them
        and 0xffffffff for none; then these rows; and last the slot's first row in a window."""
        words, rows = np.zeros(16, np.uint32), self.changed.get(slot)
        words[15] = slot*RING
        if rows is not None and len(rows) <= MANY:
            words[0] = len(rows) or 0xffffffff
            words[1:1+len(rows)] = sorted(rows)
        return words

    # ---- one sequence

    def _fits(self, slot, pos, token):
        return 0 <= slot < self.storage.slots and 1 <= pos < self.positions and 0 <= token < VOCAB

    def _run(self, graphs, order, send, *slots):
        """send: writes what a card needs of the launch. All cards wait for the hub, which has something to do at once, and its leaf waits for that. So the hub gets everything first."""
        recorded = graphs[HUB].trace is not None
        for q in graphs:
            send(q)
            if recorded:
                q.tt.execute_trace(q.device, q.trace, blocking=False)
        if not recorded:
            # The order of both cards' programs, since each waits for the other.
            for q, i in order:
                fn, data, program = q.ops[i]
                fn(data, program)
        self.behind = graphs, slots

    def _go_on(self):
        """The rest of the last launch, if it has not gone yet: the layers behind the first one (draft_graph.cut). With it the leaf has all rows that have changed."""
        (graphs, slots), self.behind = self.behind, ((), ())
        for q in reversed(graphs):
            if q.later is not None:
                q.tt.execute_trace(q.device, q.later, blocking=False)
        if LAYOUT.cards > 1:
            self.changed.update((slot, set()) for slot in slots)

    def _capture(self, graphs):
        """Record the traces, after the programs have run once and their result was read."""
        g, *leaf = graphs
        for p in leaf:
            g.tt.synchronize_device(p.device)
        for q in reversed(graphs):
            q.capture()
        print(f'rank={g.rank} draft_capture rows={g.batch} free={_free(g, sync=False)}', file=sys.stderr, flush=True)

    def _start(self, slot, pos, token):
        from .executor import controls
        if not self._fits(slot, pos, token):
            raise ValueError(f'no draft after token {token} at position {pos} of slot {slot}')
        rows = controls(range(pos, pos+WIDTH), [slot]*WIDTH, LONG_CONTEXT+WIDTH)
        try:
            self.host_rows.next()[0] = self.embedding[token]
            words = self.host_ctrl.next()
            words[:] = rows
            words[0, TOKEN] = token
            if LAYOUT.cards > 1:
                words[0, COPY:COPY+16] = self._copy(slot)

            def send(q):
                if q.card == HUB:
                    self.host_rows.send(self.table)
                self.host_ctrl.send(q.ctrl)
            self.started = time.monotonic_ns()
            self._run(self.graphs, self.order, send, slot)
        except BaseException:
            self.invalidate_ring()
            raise

    def launch(self, pos, token, slot=0, begin=False):
        """Run the graph for a token that is already certain. propose() reads the result. begin: only the first layer now, for messages to the other host follow. The others then wait for
        propose(), so it has to come within 400 us."""
        self._drain()
        self.pending = None
        if self.graphs[HUB].trace is None or not self._fits(slot, pos, token):
            return
        try:
            self._start(slot, pos, token)
            if not begin:
                self._go_on()
            self.pending = slot, pos, token
        except BaseException as exc:
            # Raised by propose().
            self.pending = exc

    def confirm(self):
        """Both hosts will ask for what was launched last, whatever else comes. So the other layers go now, and the vocabulary, for whose rows the cards of the other host wait then."""
        if self.pending_multi is not None:
            (seeds, depth), _ = self.pending_multi
            shape = len(seeds), depth
        elif isinstance(self.pending, tuple):
            shape = 1, draft_head.STEPS
        else:
            return
        self._go_on()
        if self.words and self.words.recorded(*shape):
            self.words.submit(*shape)
            self.spoken = True

    def _unsure(self):
        if self.spoken:             # better than cards that wait for those of the other host
            raise RuntimeError('nobody asks for a draft of which both hosts were certain')

    def _speak(self, *shape):
        """The vocabulary for a proposal, if confirm() has not asked for it."""
        if self.words and not self.spoken:
            self.words.submit(*shape)
        self.spoken = False

    def discard(self):
        self.pending = None
        self.invalidate_ring()

    def propose(self, pos, token, slot=0):
        """The page of proposals after a token (draft_head.chain): five IDs, then the best three of every step."""
        self._drain()
        entered = time.monotonic_ns()
        pending, self.pending = self.pending, None
        if isinstance(pending, BaseException):
            raise pending
        if pending != (slot, pos, token):
            self._unsure()
            # Another launch, if there is one, precedes these copies in the queue.
            self._start(slot, pos, token)
        self._go_on()
        self._speak()
        page = awaited(self.graphs[HUB].tt, self.graphs[HUB].device, self.output).to_numpy().reshape(-1).view('<i4')
        done = time.monotonic_ns()
        if np.any((page[:WIDTH] < 0) | (page[:WIDTH] >= VOCAB)):
            raise FloatingPointError('invalid draft predictions')
        if self.graphs[HUB].trace is None:
            self._capture(self.graphs)
        else:
            self.latency.append((max(0, entered-self.started), done-self.started))
            if len(self.latency) % 100 == 0:
                self.report()
        self.calls += 1
        return page

    def report(self):
        """How long the host was busy after a launch before it asked, and when it had the IDs, in us."""
        if self.latency:
            gap, total = np.asarray(self.latency, np.float64).T/1000
            waited = total[gap < total*.8]
            print(f'rank={self.storage.rank} draft_latency n={len(total)} gap_p50={np.median(gap):.1f} total_p50={np.median(total):.1f} '
                  f'total_mean={total.mean():.1f} waited_p50={np.median(waited) if len(waited) else 0:.1f}',
                  file=sys.stderr, flush=True)

    # ---- several sequences

    def _graphs(self, k, depth):
        if (k, depth) not in self.multi:
            st = self.multi[k, depth] = draft_graph.build_multi(self, k, depth)
            g = st.graphs[HUB]
            st.host_embed, st.host_ctrl, st.host_tokens = (HostPair(g.tt, t.shape) for t in (st.embed, g.ctrl, st.tokens[HUB]))
            for words in st.host_embed.words:
                words.view(np.uint16)[:, 1::2] = self.embedding[NOISE].view(np.uint16)
        return self.multi[k, depth]

    def _seeds(self, entries, depth):
        seeds = tuple((int(slot), int(pos), int(token)) for slot, pos, token in entries)
        if (len(seeds) < 2 or not 1 <= depth <= WIDTH or len(seeds)*depth > TILE or len({slot for slot, _, _ in seeds}) != len(seeds)
                or not all(self._fits(*seed) for seed in seeds)):
            raise ValueError(f'no draft of {depth} tokens after {entries}')
        return seeds

    def _drain(self):
        """Wait for a launch for several sequences that nobody will read: it reads host memory that the next one writes."""
        pending, self.pending_multi = self.pending_multi, None
        if pending is not None:
            self._unsure()
            try:
                pending[1].output.cpu().to_numpy()
            except BaseException:
                self._forget()
                raise

    def propose_multi_ahead(self, entries, depth, begin=False):
        """Launch a recorded graph for tokens that are already certain. Says whether it did. begin: see launch()."""
        self._drain()
        if self.pending is not None:
            return False
        try:
            seeds = self._seeds(entries, depth)
        except (ValueError, TypeError, OverflowError):
            return False
        st = self.multi.get((len(seeds), depth))
        if st is None or st.graphs[HUB].trace is None:
            return False
        try:
            self._start_multi(seeds, depth, st)
            if not begin:
                self._go_on()
        except Exception as exc:
            # Raised by the next proposal.
            self.pending = exc
            return False
        self.pending_multi = (seeds, depth), st
        return True

    def propose_multi(self, entries, depth):
        """The proposals after each (slot, position, token), all slots different: [entries, 16], see draft_head.chains(). At most eight in all."""
        try:
            seeds = self._seeds(entries, depth)
        except BaseException:
            self._drain()
            raise
        k = len(seeds)
        if self.pending_multi is not None:
            key, st = self.pending_multi
            if key == (seeds, depth):
                self.pending_multi = None
                return self._finish_multi(seeds, depth, st)
            self._drain()
        pending, self.pending = self.pending, None
        if isinstance(pending, BaseException):
            raise pending
        st = self._graphs(k, depth)
        self._start_multi(seeds, depth, st)
        return self._finish_multi(seeds, depth, st)

    def _start_multi(self, seeds, depth, st):
        from .executor import controls
        ctrl = np.concatenate([controls(range(pos, pos+depth), [slot]*depth, LONG_CONTEXT+depth) for slot, pos, _ in seeds])
        try:
            embed, tokens = st.host_embed.next().view(np.uint16), st.host_tokens.next()
            for i, (slot, _, token) in enumerate(seeds):
                embed[i*depth, 1::2] = self.embedding[token].view(np.uint16)
                tokens[i, 0] = token
                if LAYOUT.cards > 1:
                    ctrl[i*depth, COPY:COPY+16] = self._copy(slot)
            st.host_ctrl.next()[:] = ctrl

            def send(q):
                if q.card == HUB:
                    st.host_embed.send(st.embed)
                st.host_ctrl.send(q.ctrl)
                st.host_tokens.send(st.tokens[q.card])
            self._run(st.graphs, st.order, send, *(slot for slot, _, _ in seeds))
        except BaseException:
            self.invalidate_ring()
            raise

    def _finish_multi(self, seeds, depth, st):
        try:
            self._go_on()
            self._speak(len(seeds), depth)
            pages = awaited(st.graphs[HUB].tt, st.graphs[HUB].device, st.output).to_numpy().reshape(len(seeds), 16).view('<i4')
            if np.any((pages[:, :depth] < 0) | (pages[:, :depth] >= VOCAB)):
                raise FloatingPointError('invalid multi-slot draft predictions')
            if st.graphs[HUB].trace is None:
                self._capture(st.graphs)
        except BaseException:
            self.invalidate_ring()
            raise
        self.calls += 1
        return pages

    def close(self):
        self.spoken = False
        try:
            self._drain()
        finally:
            self.report()
            if self.words:
                self.words.close()
            for st in self.multi.values():
                for q in st.graphs:
                    q.close()
                st.order.clear()
            self.multi.clear()
            for q in self.graphs:
                q.close()
            self.order.clear()
            self.storage.close()
            self.dev.weights.close()
            self._forget()


def _free(g, sync=True):
    """Bytes that a card can still give to one buffer that is spread over its DRAM banks."""
    if sync:
        g.tt.synchronize_device(g.device)
    view = g.tt.get_memory_view(g.device, g.tt.BufferType.DRAM)
    return view.num_banks*view.largest_contiguous_bytes_free_per_bank
