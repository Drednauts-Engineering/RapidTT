"""An Executor without cards, for tests of two ranks: its state has the same rings as on the cards.

It subclasses the real ``execution.Executor`` and replaces only ``run`` (the device step), so the real
``reserve`` / ``retire`` / ``prefill`` / ``draft_proposal`` / ``draft_ahead`` and
``lookup.graph_greedy`` run unmodified over a real ``Link`` between two ranks.

The toy model keeps exactly the device's position-indexed state, with the same indexing as
``kv_plan.DSAPlan.rows`` and ``draft_attention``:

* rank 0: layer 0 (window only) and layer 1 (ratio-2 compressor source with a 17-row pair-carry ring);
* rank 1: layer 2 (ratio-1 source) and layer 3 (consumer of layer 2), the vocabulary head and DSpark's ring;
* every layer: a 160-row window ring, the query reads its last 128 rows;
* every source: append-only global values and 32-key index tiles rebuilt from a 256-key ring; a query reads
  all visible keys up to TOPK, otherwise the top-TOPK by a score over the tiles.

Values are 64-bit hashes of everything a row reads, so ANY stale or misplaced ring read changes every later
output. Each row's result depends only on its own reads (chunk-invariant), which makes "prefix-cached turn"
versus "fresh full prefill" a bit-exact comparison of the state management.
"""
from __future__ import annotations

import hashlib
import time
from weakref import WeakKeyDictionary

import numpy as np

from .executor import BLOCK, Executor
from ..spec import MODEL
from ..link import HELLO, IDS
from .toy_hash import easy_next, fold, mix, u

VOCAB = 129280
EOS = 1
WINDOW_RING, WINDOW, PAIR_RING, KEY_RING, PANEL, TOPK = 160, 128, 17, 256, 32, 8
CAPACITY = 1 << 15


class Source:
    def __init__(self, ratio):
        self.ratio = ratio
        self.values = np.zeros(CAPACITY, np.uint64)
        self.ring = np.zeros(KEY_RING, np.uint64)
        self.tiles = np.zeros(CAPACITY, np.uint64)
        self.carry = np.zeros(PAIR_RING, np.uint64)

    def at(self, records):
        """Where records are in values and tiles. An index, an array of them or a slice."""
        return records

    def append(self, k, value):
        self.values[self.at(k)] = value
        self.ring[k % KEY_RING] = int(mix(np.uint64(value) ^ np.uint64(0x55)))
        p0 = k // PANEL * PANEL
        # The device rebuilds the whole 32-key panel a step touches from the FP32 key ring.
        self.tiles[self.at(slice(p0, p0 + PANEL))] = self.ring[np.arange(p0, p0 + PANEL) % KEY_RING]

    def read(self, pos, q):
        visible = (pos + 1) // self.ratio
        if not visible:
            return 0
        if visible <= TOPK:
            return fold(self.values[self.at(slice(0, visible))], 3)
        scores = mix(self.tiles[self.at(slice(0, visible))] ^ np.uint64(q))
        order = np.lexsort((np.arange(visible), -scores.astype(np.float64)))[:TOPK]
        return fold(self.values[self.at(np.sort(order))], 5)


class ToyState:
    def __init__(self, rank, *, eos=True):
        self.rank = rank
        self.eos = eos
        self.layers = (0, 1) if rank == 0 else (2, 3)
        self.window = {l: np.zeros(WINDOW_RING, np.uint64) for l in self.layers}
        self.sources = {1: Source(2)} if rank == 0 else {2: Source(1)}
        self.draft = np.zeros(WINDOW_RING, np.uint64)
        rng = np.random.default_rng(1214)
        self.base = (rng.standard_normal(VOCAB).astype(np.float32) * np.float32(0.5))

    def row(self, pos, token, history, h):
        if self.rank == 0:
            h = fold([token, *history, 7], 1)
        for layer in self.layers:
            win = self.window[layer]
            win[pos % WINDOW_RING] = int(mix(np.uint64(h) ^ u(layer * 1000003 + pos)))
            lo = max(0, pos - WINDOW + 1)
            local = fold(win[np.arange(lo, pos + 1) % WINDOW_RING], layer)
            sel = 0
            if layer == 1:
                src = self.sources[1]
                latent = int(mix(np.uint64(h) ^ np.uint64(0xABC)))
                j = (pos // 2) % PAIR_RING
                if pos % 2 == 0:
                    src.carry[j] = latent
                else:
                    src.append(pos // 2, fold([src.carry[j], latent], 9))
                sel = src.read(pos, int(mix(np.uint64(h) ^ np.uint64(layer))))
            elif layer == 2:
                src = self.sources[2]
                src.append(pos, int(mix(np.uint64(h) ^ np.uint64(0xDEF))))
                sel = src.read(pos, int(mix(np.uint64(h) ^ np.uint64(layer))))
            elif layer == 3:
                sel = self.sources[2].read(pos, int(mix(np.uint64(h) ^ np.uint64(layer))))
            h = fold([h, local, sel, pos], 11 + layer)
        if self.rank == 1:
            self.draft[pos % WINDOW_RING] = int(mix(np.uint64(h) ^ np.uint64(0x77)))
        return h

    def logits(self, h, token):
        z = self.base.copy()
        r = int(mix(np.uint64(h)))
        first = easy_next(token) if r % 4 else 100 + r % 120000
        if self.eos and r % 61 == 0:
            first = EOS
        z[first] += 12.0
        for i, boost in enumerate((9.0, 8.0, 7.0)):
            z[100 + int(mix(u(r + i))) % 120000] += boost
        return z


class ToyDraft:
    """DSpark stand-in on rank 1: reads its own 160-row ring (seeded by every target row) to propose 5 tokens."""
    def __init__(self, state):
        self.state = state
        self.calls = 0
        self.pending = None

    def _propose(self, pos, token):
        lo = max(0, pos - WINDOW)
        ctx = fold(self.state.draft[np.arange(lo, pos) % WINDOW_RING], 21) if pos else 0
        out, t = [], int(token)
        for i in range(5):
            r = int(mix(u(ctx + i)))
            t = easy_next(t) if r % 8 else 100 + r % 120000
            out.append(t)
        return np.asarray(out, np.int32)

    def launch(self, pos, token, slot=0, begin=False):
        """slot, begin: as draft.Draft takes them. This one has one sequence, and no layers to hold back."""
        self.pending = (pos, token, self._propose(pos, token))

    def discard(self):
        self.pending = None

    def propose(self, pos, token):
        pending, self.pending = self.pending, None
        self.calls += 1
        if pending is not None and pending[:2] == (pos, token):
            return pending[2]
        return self._propose(pos, token)

    def close(self):
        pass


class ToyExecutor(Executor):
    """``Executor`` with a host toy step. Construct with ``ToyExecutor.create``."""

    @classmethod
    def create(cls, link, *, ngram_ahead=0, dspark=True, step_delay=0.0, eos=True):
        e = cls.__new__(cls)
        e.link, e.slots = link, WeakKeyDictionary()
        e.max_rows, e.slot_count, e.slot_positions, e.short_limit = e.micro, 1, MODEL.context, MODEL.context
        e.failed, e.prefetched, e.input_rows = False, None, 0
        e.prefetch_queue = ()
        e.recorded = e.replays = 0
        e.engram = None
        e.dspark, e.draft_block = dspark, BLOCK if dspark else 0
        e.state = ToyState(link.rank, eos=eos)
        e.draft = ToyDraft(e.state) if (dspark and link.rank == 1) else None
        e.ngram_ahead = ngram_ahead
        e.step_delay = step_delay
        e.last_ids = []
        e.runs = []          # (positions, predict, full) per step, for tests
        return e

    def prefetch(self, prompts, start, stop):
        return None

    def _draft_page(self, pos, token, slot):
        """On the cards both ranks read a proposal from their own hubs. Here only rank 1 has the draft model, and the link brings it to rank 0."""
        if self.draft is None:
            return np.frombuffer(bytes(self.link.recv(IDS, 43, BLOCK, 4 * BLOCK)), '<i4')
        ids = self.draft.propose(pos, token)
        self.link.send(IDS, 43, BLOCK, ids.tobytes())
        return ids

    def run(self, seq, chunks, predict, full=False, *, group=0, tree=None, short=None):
        n = sum(map(len, chunks))
        if n > 32 or (n > self.micro and (not predict or n != len(seq))):
            raise ValueError('oversized causal group')
        if self.failed:
            raise RuntimeError('cannot reuse a failed executor')
        self.failed = True
        link = self.link
        positions, tokens, histories = [], [], []
        for s, chunk in zip(seq, chunks, strict=True):
            s.failed = True
            for token in chunk:
                positions.append(len(s.tokens))
                s.tokens.append(int(token))
                tokens.append(int(token))
                histories.append(s.tokens[-4:])
        data = np.asarray([positions, [0] * n, tokens], '<u4')
        signature = hashlib.sha256(bytes([predict, full]) + data.tobytes()).digest()
        link.send(HELLO, 42, n, signature)
        if bytes(link.recv(HELLO, 42, n, 32)) != signature:
            raise RuntimeError('peer failed staging or sequence identities differ')
        st = self.state
        if link.rank == 0:
            hs = np.asarray([st.row(p, t, hist[:-1], 0) for p, t, hist in zip(positions, tokens, histories)],
                            np.uint64)
            link.send(IDS, 60, 2 * n, hs.view('<i4').tobytes())
            ids = np.frombuffer(bytes(link.recv(IDS, 40, n, 4 * n)), '<i4')
            logits = None
        else:
            hs = np.frombuffer(bytes(link.recv(IDS, 60, 2 * n, 8 * n)), np.uint64)
            out = [st.row(p, t, None, int(h)) for p, t, h in zip(positions, tokens, hs)]
            rows = np.stack([st.logits(h, t) for h, t in zip(out, tokens)]) if predict else None
            ids = rows.argmax(axis=-1).astype('<i4') if predict else np.zeros(n, '<i4')
            if self.step_delay:
                time.sleep(self.step_delay)
            link.send(IDS, 40, n, ids.tobytes())
            logits = rows if full else None
        self.runs.append((positions, predict, full))
        self.last_ids = ids.tolist() if predict else []
        self.failed = False
        self.input_rows += n
        link.step += 1
        for s in seq:
            s.failed = False
        return logits if full else self.last_ids

    def drain(self):
        return 0

    def gauges(self):
        return []

    def snapshot(self):
        """Every position-indexed array of this rank (for exactness tests)."""
        st = self.state
        out = {f'window.{l}': w.copy() for l, w in st.window.items()}
        for k, s in st.sources.items():
            out.update({f'values.{k}': s.values.copy(), f'tiles.{k}': s.tiles.copy(),
                        f'ring.{k}': s.ring.copy(), f'carry.{k}': s.carry.copy()})
        out['draft'] = st.draft.copy()
        return out

    def close(self):
        pass
