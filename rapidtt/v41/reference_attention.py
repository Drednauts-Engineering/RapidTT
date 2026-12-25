"""The attention as the CPU computes it, for the reference: a sliding window, compressed records of all rows, and the index in two levels that
chooses 512 of them."""
from functools import lru_cache
import math
import numpy as np
from ..ops import PageTable, backend, gather, index_scores
from ..spec import MODEL
from ..timing import mark, start

WINDOW, DEPTH, SOURCES = MODEL.attention.window, MODEL.depth, MODEL.sources
ROPE, RECORD_ROPE = MODEL.attention.rope, MODEL.index.rope


def rms(x, scale):
    return (x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-20)) * scale


@lru_cache(maxsize=2)
def frequencies(compressed):
    rope = RECORD_ROPE if compressed else ROPE
    pairs = rope.dims // 2
    dims = np.arange(pairs, dtype=np.float32)
    freq = np.float32(rope.theta) ** (-dims / pairs)
    if rope.factor != 1:
        def band(turns):
            return pairs * math.log(rope.original_context / (2 * math.pi * turns)) / math.log(rope.theta)
        lo, hi = math.floor(band(rope.beta_fast)), math.ceil(band(rope.beta_slow))
        ramp = np.clip((dims - lo) / (hi - lo), 0, 1)
        freq *= 1 - ramp + ramp / rope.factor
    return freq


@lru_cache(maxsize=2048)
def phases(position, compressed, inverse):
    """In FP32, but from 65,536 on in FP64 (backwards from 32,769 on): as NumPy 1 multiplies FP32 by one integer. NumPy 2 would always stay in FP32."""
    turns = -position if inverse else position
    phase = frequencies(compressed).astype(np.result_type('f', np.min_scalar_type(turns))) * turns
    return np.cos(phase), np.sin(phase)


@lru_cache(maxsize=4096)
def turns(position):
    """What a row of controls has for the token at a position: the phases of its query and key, of its record, and backwards of the record before it. 192 words."""
    return np.concatenate((*phases(position, False, False), *phases(position, True, False), *phases(max(0, position-1), True, False))).astype('f').view(np.uint32)


def all_phases(positions, compressed):
    """The cosines and sines of phases() for an array of positions, in FP32, the same to the last bit."""
    out = np.empty((2, len(positions), len(frequencies(compressed))), 'f')
    for some, dtype in (positions < 65536, 'f'), (positions >= 65536, 'd'):
        if some.any():
            phase = positions[some, None].astype(dtype)*frequencies(compressed)
            out[0, some], out[1, some] = np.cos(phase), np.sin(phase)
    return out


def rotary(x, position, compressed, inverse=False):
    return _rotate(x.copy(), position, compressed, inverse)


def _rotate(x, position, compressed, inverse=False):
    if not x.flags.writeable:
        x = x.copy()
    c, s = phases(position, compressed, inverse)
    # Fuse the strided operations on Q/output only. Large positions can
    # promote the phases to float64, in which case retain NumPy arithmetic.
    if x.shape[-2:] == (64, 512) and x.size and x.dtype == c.dtype == np.float32:
        if x.flags.c_contiguous:
            if backend().rapid_rotate(x.size//512, x.ctypes.data, c.ctypes.data, s.ctypes.data):
                raise ValueError('invalid rotary heads')
            return x
        if (x.ndim == 3 and x.strides[1:] == (2048, 4) and x.strides[0] >= 4*32768
                and x.strides[0] % 4 == 0):
            if backend().rapid_rotate_batch(len(x), x.strides[0]//4, x.ctypes.data,
                                            c.ctypes.data, s.ctypes.data):
                raise ValueError('invalid rotary batch')
            return x
    a, b = x[..., -64::2], x[..., -63::2]
    a[...], b[...] = a*c-b*s, a*s+b*c
    return x


def best(scores, k):
    if len(scores) <= k:
        return np.arange(len(scores))
    # Break ties by absolute position without sorting the full million rows.
    cutoff = np.partition(scores, -k)[-k]
    winners = np.flatnonzero(scores > cutoff)
    equal = np.flatnonzero(scores == cutoff)
    return np.sort(np.concatenate((winners, equal[:k-len(winners)])))


def candidates(scores):
    if len(scores) <= 2048 * 8:
        return np.arange(len(scores))
    # Preserve the partial block containing the latest visible position.
    maxima = np.maximum.reduceat(scores, np.arange(0, len(scores), 8))
    maxima[-1] = np.inf
    idx = (best(maxima, 2048)[:, None] * 8 + np.arange(8)).ravel()
    return idx[idx < len(scores)]


class Pages:
    """Append-only FP16 CPU cache. Allocate only touched pages."""
    def __init__(self):
        self.count = 0
        self.pages = PageTable()
        self.partial = None
        self.keys = None
        self.widened = 0

    def append(self, value, key):
        if self.count % 256 == 0:
            self.pages.append(np.empty((256, 640), np.float16))
        row = self.pages[-1][self.count % 256]
        row[:512], row[512:] = value, key
        self.count += 1

    def prefix_keys(self, n):
        # Before block selection starts all queries share a contiguous prefix.
        if not 0 < n <= min(self.count, 16384):
            raise IndexError('invalid KV prefix')
        if self.keys is None or len(self.keys) < n:
            keys = np.empty((1 << (int(n)-1).bit_length(), 128), np.float32)
            if self.widened:
                keys[:self.widened] = self.keys[:self.widened]
            self.keys = keys
        while self.widened < n:
            page, row = divmod(self.widened, 256)
            end = min(n, (page+1)*256)
            self.keys[self.widened:end] = self.pages[page][row:end-256*page, 512:]
            self.widened = end
        return self.keys[:n]

    def gather(self, ids, cols, out=None):
        ids = np.asarray(ids, dtype=np.int64)
        if np.any(ids >= self.count) or np.any(ids < 0):
            raise IndexError("invisible KV")
        if out is None:
            out = np.empty((len(ids), len(range(640)[cols])), np.float32)
        if not len(ids):
            return out
        # Top-k keys are in position order. Keep the general gather stable
        # without rescanning the whole 16K candidate list for each page.
        if self.count <= 256:
            out[:] = self.pages[0][ids, cols]
            return out
        page = ids // 256
        order = np.argsort(page, kind='stable')
        sorted_page = page[order]
        cuts = np.flatnonzero(np.diff(sorted_page)) + 1
        for positions in np.split(order, cuts):
            out[positions] = self.pages[page[positions[0]]][ids[positions] % 256, cols]
        return out

    def scores(self, q, weights, subset=None, keys=None):
        if subset is not None:
            if keys is None:
                keys = (gather(self.pages, self.count, subset, 512, 128) if len(subset) >= 8192
                        else self.gather(subset, slice(512, None)))
            return np.maximum(keys @ q.T, 0) @ weights
        result = np.empty(self.count, np.float32)
        prefix = self.prefix_keys(self.count) if 0 < self.count < 8192 else None
        for start in range(0, self.count, 256):
            chunk = result[start:start+256]
            keys = (prefix[start:start+256] if prefix is not None else
                    self.pages[start//256][:len(chunk), 512:].astype(np.float32))
            chunk[:] = np.maximum(keys @ q.T, 0) @ weights
        return result


class Window:
    """Chronological ring of WINDOW rows. Reserve another turn only for verification."""
    def __init__(self):
        self.data = None
        self.end = 0
        self.capacity = WINDOW

    def __len__(self):
        return min(WINDOW, self.end)

    def __getitem__(self, i):
        n = len(self)
        if not -n <= i < n:
            raise IndexError('invalid window index')
        return self.data[(self.end-n+i % n) % self.capacity]

    def __eq__(self, other):
        return len(self) == len(other) and all(np.array_equal(x, y) for x, y in zip(self, other))

    def append(self, row):
        if self.data is None:
            self.data = np.empty((self.capacity, *np.shape(row)), np.float32)
        self.data[self.end % self.capacity] = row
        self.end += 1

    def extend(self, rows):
        for row in rows:
            self.append(row)

    def read(self, out=None):
        n = len(self)
        start = (self.end-n) % self.capacity
        first = min(n, self.capacity-start)
        if out is None:
            if first == n:
                return self.data[start:start+n]
            out = np.empty_like(self.data[:n])
        out[:first] = self.data[start:start+first]
        if first < n:
            out[first:] = self.data[:n-first]
        return out

    def copy(self):
        other = Window()
        if self.end:
            other.data = np.empty_like(self.data[:WINDOW])
            other.end = len(self)
            self.read(other.data[:other.end])
        return other

    def checkpoint(self):
        if self.capacity == WINDOW:
            self.capacity = 2*WINDOW
            if self.data is not None:
                rows = np.empty((2*WINDOW, *self.data.shape[1:]), self.data.dtype)
                rows[:WINDOW] = rows[WINDOW:] = self.data
                self.data = rows
        return self.end


class Cache:
    def __init__(self):
        self.window = [Window() for _ in range(DEPTH)]
        self.global_kv = {i: Pages() for i in SOURCES}
        self.selected = None
        self.subset = None
        self.values = None
        self.candidate_keys = {}
        self.checkpoints = None

    def begin_verify(self):
        if self.checkpoints is not None:
            raise RuntimeError("nested speculative verification")
        self.saved_windows = [w.checkpoint() for w in self.window]
        self.checkpoints = {l: [] for l in self.global_kv}

    def accept(self, width, keep):
        """Drop the unaccepted suffix, including partial compressor pairs."""
        if self.checkpoints is None or not 1 <= keep <= width <= 128:
            raise ValueError('invalid verification boundary')
        if keep < width:
            for window, end in zip(self.window, self.saved_windows):
                if window.end != end:
                    window.end = end + keep
            for layer, states in self.checkpoints.items():
                if states:
                    if len(states) != width:
                        raise RuntimeError('incomplete compressor history')
                    pages = self.global_kv[layer]
                    pages.count, pages.partial = states[keep-1]
                    pages.widened = min(pages.widened, pages.count)
                    del pages.pages[(pages.count+255)//256:]
            self.candidate_keys.clear()
            self.selected = self.subset = self.values = None
        self.saved_windows = self.checkpoints = None

    def compress(self, device, layer, x, pos):
        prefix = f'blk.{layer}.'
        pages = self.global_kv[layer]
        latent = device.linear(prefix+'attn_compressor_kv.weight', x)
        gate = device.linear(prefix+'attn_compressor_gate.weight', x) if layer < 20 else None
        origin = pos
        if layer < 20:
            if pos % 2 == 0:
                pages.partial = latent, gate
                if self.checkpoints is not None:
                    self.checkpoints[layer].append((pages.count, pages.partial))
                return
            first, prev = pages.partial
            p = 1 / (1 + np.exp(np.clip(gate-prev, -80, 80)))
            latent = p * first + (1-p) * latent
            pages.partial = None
            origin -= 1
        latent = rms(latent, device.weight(prefix+'attn_compressor_norm.weight'))
        key = rms(device.linear(prefix+'indexer.attn_k.weight', latent),
                  device.weight(prefix+'indexer.k_norm.weight'))
        pages.append(_rotate(latent, origin, True), _rotate(key, origin, True))
        if self.checkpoints is not None:
            self.checkpoints[layer].append((pages.count, pages.partial))

    def index(self, device, layer, x, qr, pos):
        prefix = f'blk.{layer}.indexer.'
        source = max(s for s in self.global_kv if s <= layer)
        pages = self.global_kv[source]
        # A later layer can see physical pages populated by future tokens in
        # this chunk. Enforce the logical prefix and query-local candidates.
        visible = (pos+1)//2 if source < 20 else pos+1
        if visible <= 512:
            self.selected = np.arange(visible)
            return
        q = device.linear(prefix+'attn_q_b.weight', qr).reshape(32, 128)
        q = _rotate(q, pos, True)
        w = device.linear(prefix+'proj.weight', x) / 64
        subset = self.subset if layer > 20 else None
        if subset is None and pages.count != visible:
            raise RuntimeError('unbounded sparse lookup outside the visible prefix')
        if (layer < 20 and visible >= 8192) or (layer == 36 and visible > 16384):
            pages.keys = None
            pages.widened = 0
        if subset is None and visible >= 8192:
            scores = index_scores(pages.pages, visible, q, w)
        elif subset is None:
            scores = pages.scores(q, w)
        else:
            if visible <= 16384 and len(subset) == visible:
                keys = pages.prefix_keys(visible)
            else:
                # Keep query-local blocks for one normal prefill tile, not an
                # unbounded chunk. Excess rows use the ordinary subset gather.
                keys = self.candidate_keys.get(pos)
                if layer == 24 and len(subset) >= 8192 and len(self.candidate_keys) < 16:
                    keys = gather(pages.pages, pages.count, subset, 512, 128)
                    self.candidate_keys[pos] = keys
                if layer == 36:
                    self.candidate_keys.pop(pos, None)
            scores = pages.scores(q, w, subset, keys)
        if layer == 20:
            self.subset = candidates(scores)
        ids = best(scores, 512)
        self.selected = subset[ids] if subset is not None else ids

    def attend(self, device, layer, x, pos):
        return attend_batch(device, layer, x[None], [self], [pos])[0]

    def context(self, device, layer, x, pos, qr, kv):
        window = self.window[layer]
        window.append(kv)
        if layer < 2:
            return window, None
        if layer in self.global_kv:
            self.compress(device, layer, x, pos)
        # Until pruning starts, L20 and all four later lookups select the same rows.
        if layer in self.global_kv or (layer in (24, 28, 32, 36) and
                                       (pos >= 512 or self.values is None or len(self.values) != pos+1)):
            self.index(device, layer, x, qr, pos)
            pages = self.global_kv[min(layer, 20)]
            shape = (WINDOW+len(self.selected), 512)
            rows = self.values.base if self.values is not None else None
            if rows is None or rows.shape != shape:
                rows = np.empty(shape, np.float32)
            self.values = rows[WINDOW:]
            pages.gather(self.selected, slice(512), self.values)
        return window, self.values

    def attend_row(self, device, layer, x, pos, qr, q, kv, sink, out=None):
        rotate = rotary if out is None else _rotate
        q = rotate(q, pos, layer >= 2)
        window, extra = self.context(device, layer, x, pos, qr, rotate(kv, pos, layer >= 2))
        if extra is None or not len(extra):
            values = window.read()
        else:
            # Each query owns its selected suffix. Refill only the SWA prefix.
            rows = extra.base
            if rows is None or rows.shape != (WINDOW+len(extra), 512):
                rows = np.empty((WINDOW+len(extra), 512), np.float32)
                rows[WINDOW:] = extra
                self.values = rows[WINDOW:]
            values = rows[WINDOW-len(window):]
            window.read(values[:len(window)])
        logits = (q @ values.T) * (512 ** -0.5)
        peak = np.maximum(logits.max(axis=1, keepdims=True), sink)
        attn = np.exp(logits - peak)
        attn /= attn.sum(axis=1, keepdims=True) + np.exp(sink - peak)
        return _output(attn, values, pos, layer >= 2, out)


def _output(attn, values, pos, compressed, out):
    if out is not None and out.dtype == attn.dtype == np.float32:
        np.matmul(attn, values, out=out)
        return _rotate(out, pos, compressed, inverse=True)
    result = _rotate(attn @ values, pos, compressed, inverse=True)
    if out is None:
        return result
    out[...] = result
    return out


def attend_batch(device, layer, x, caches, positions, selections=None, timing=None):
    # Read and decode the large projections once per step. The visible history,
    # compressor state and sparse selection of each row are independent.
    t = start(timing)
    prefix = f'blk.{layer}.attn_'
    qr = device.linear(prefix+'q_a.weight', x)
    kv = device.linear(prefix+'kv.weight', x)
    t = mark(timing, 'q_kv', t)
    qr = rms(qr, device.weight(prefix+'q_a_norm.weight'))
    t = mark(timing, 'q_norm', t)
    q = device.linear(prefix+'q_b.weight', qr).reshape(len(x), 64, 512)
    t = mark(timing, 'q_b', t)
    kv = rms(kv, device.weight(prefix+'kv_a_norm.weight'))
    sink = device.weight(prefix+'sinks.weight')[:, None]
    out = np.empty_like(q)
    for i, cache in enumerate(caches):
        if selections is not None:
            cache.selected, cache.subset, cache.values = selections[i]
        cache.attend_row(device, layer, x[i], positions[i], qr[i], q[i], kv[i], sink, out[i])
        if selections is not None:
            selections[i] = cache.selected, cache.subset, cache.values
    t = mark(timing, 'attend_rows', t)
    grouped = device.grouped(prefix+'output_a.weight', out.reshape(len(x), 8, 4096))
    result = device.linear(prefix+'output_b.weight', grouped)
    mark(timing, 'output', t)
    return result
