"""The parts of rapidtt/nn that have kernels of their own, made once more of operations of TT-NN, for tests: a graph can run on them
before the kernels are there, and the kernels are compared with them afterwards.

They are made to be right, not to be fast, and nothing here can be recorded: every step goes through the host. The cards compute the
products with the matrices, the recurrence of linear attention, and attention itself, with HiFi4 and in FP32. The host computes what goes
number by number, and keeps what a sequence leaves for its next step. Weights are in bfp4, bfp8 or bf16. A chunk goes the way of a step.

    net = graph(self, ['Delta', 'Lookup']).Mistral5.of(model)(cards, weights, None)       # cards: whole() of the Cards of a test
"""
from collections import namedtuple
from types import SimpleNamespace

import numpy as np

from rapidtt.nn import delta, lookup, moe
from rapidtt.nn.cards import Cards
from rapidtt.nn.matrix import Block, Matrix
from rapidtt.nn.next import follow as move_on
from rapidtt.nn.rows import NONE, everywhere as spread, line
from rapidtt.nn.weights import Part
from tests.qwen4_reference import rms, rotate, sigmoid, silu, softplus, turns, unit


# ---- number by number ------------------------------------------------------------------------------------------------
def bf16(x):
    """The nearest number of BF16, of two the even one, as the cards round."""
    u = np.ascontiguousarray(x, '<f4').view('<u4')
    return ((u+0x7fff+(u >> 16 & 1)) & 0xffff0000).view('<f4')


def layer_norm(x, scale, bias, eps):
    return rms(x-x.mean(-1, keepdims=True), scale, eps)+bias


# ---- to and from the cards. Numbers on the host: [cards of this host, ...] ------------------------------------------------
def read(cards, x):
    """The numbers of a tensor or of a line, which can have tiles of 8 rows: FP32 [cards, ...] without the first dimension, a 1."""
    tt = cards.tt
    if x.dtype not in (tt.float32, tt.bfloat16):
        x = tt.typecast(x, tt.float32)
    parts, out = x.cpu().to(tt.ROW_MAJOR_LAYOUT).host_buffer(), []
    for i in range(cards.first, cards.first+cards.per_host):
        a = np.asarray(parts.get_shard(tt.MeshCoordinate(*divmod(i, cards.shape[1]))).__array__())
        out.append(a.view('<f4') if x.dtype == tt.float32 else (a.view('<u2').astype('<u4') << 16).view('<f4'))
    return np.stack(out).reshape(cards.per_host, *tuple(x.shape)[1:])


def there(cards, x, rows):
    """The rows of a line that the step has, [cards, rows of the tile, columns], and zeros for the others, which can hold anything."""
    x = read(cards, x)[:, 0]
    x[:, int(rows.words[0]):] = 0
    return x


def put(cards, a, format=None, memory=None, tile=32):
    """a: [cards, ...]. A tensor [1, ...] in FP32 on every card, each with its own."""
    tt = cards.tt
    mine = [tt.Tensor(np.array(part[None], 'f', order='C'), format or tt.float32, layout=tt.TILE_LAYOUT, tile=tt.Tile((tile, 32))) for part in a]
    # The cards of the other host get theirs from there. Here any tensor of this shape stands for them.
    whole = tt.from_host_shards([mine[(i-cards.first) % cards.per_host] for i in range(cards.n)], tt.MeshShape(*cards.shape))
    return whole.to(cards.mesh, memory or tt.DRAM_MEMORY_CONFIG)


def everywhere(cards, a):
    """The same on every card."""
    return put(cards, np.broadcast_to(a, (cards.per_host, *a.shape)))


def line_of(cards, a):
    """[cards, rows of the tile, columns] as a line, the rows of a chunk as they are between its parts: in GDDR."""
    rows, width = a.shape[1:]
    place = (line(cards, width, rows), rows) if rows <= 32 else ()
    return put(cards, bf16(a)[:, None], cards.tt.bfloat16, *place)


def exact(cards):
    tt = cards.tt
    return tt.init_device_compute_kernel_config(cards.mesh.arch(), math_fidelity=tt.MathFidelity.HiFi4, math_approx_mode=False,
                                                fp32_dest_acc_en=True)


def times(cards, x, *matrices):
    """x [cards, rows, inputs] times each of the matrices on the cards, which have as many inputs: [cards, rows, outputs]."""
    x = put(cards, x[:, None])
    out = [read(cards, cards.tt.linear(x, m, dtype=cards.tt.float32, compute_kernel_config=exact(cards)))[:, 0] for m in matrices]
    return out if len(out) > 1 else out[0]


def own(cards, a, axis):
    """What all cards have between them -> [cards of this host, ...]: the part of each along an axis."""
    return np.stack(np.split(a, cards.n, axis)[cards.first:cards.first+cards.per_host])


def total(cards, x, rows=None):
    """Cards.sum() for lines, also with tiles of 8 rows."""
    if cards.n == 1:
        return x
    a = there(cards, x, rows) if rows else read(cards, x)[:, 0]
    cards.tt.synchronize_device(cards.mesh)             # the simulator needs that: the sum does not wait for what runs
    return line_of(cards, read(cards, Cards.sum(cards, put(cards, a[:, None])))[:, 0])


def whole(cards):
    """Cards whose sum() takes lines with tiles of 8 rows, and the rows of the step."""
    cards.sum = lambda x, rows=None: total(cards, x, rows)
    return cards


# ---- what the rows of a step are ---------------------------------------------------------------------------------------------
def runs(rows):
    """(slot, position of the first row, its rows as a slice) of every run, as the table on the cards says it."""
    n = int(rows.words[0])
    if rows.chunk:
        return [(int(rows.words[2]), int(rows.words[3]), slice(0, n))]
    position, slot, first = (rows.words[rows.at[f]:][:n].tolist() for f in ('position', 'slot', 'first'))
    found = []
    for a in sorted(set(first)):
        mine = [r for r in range(n) if first[r] == a and position[r] != NONE]
        if mine:
            found.append((slot[a], position[mine[0]], slice(mine[0], mine[-1]+1)))
    return found


def follow(rows, by, tokens=None):
    """follow() of nn/next.py. It makes the table on the cards: the parts here have to read it."""
    after = move_on(rows, by, tokens)
    after.words = rows.cards.read(after.table)[0][0]
    return after


# ---- linear attention (nn/delta.py) ------------------------------------------------------------------------------------------
# What a slot keeps of its last step. first: the position of its first row, rows: how many they were. past: the projections of the taps-1
# rows before them and of them. tokens: what recur() got for them. before, after: the state before the first and behind the last.
Kept = namedtuple('Kept', 'first rows past tokens before after')


class Delta:
    def __init__(self, cards, weights, name, shape, state, loose=False, last=False, brought=False, early_out=False):
        """All but state: as delta.Delta, and none of them makes a difference here."""
        s = shape
        self.cards, self.shape, self.slots = cards, s, {}
        self.wide = [cards.load(weights, f'{name}.{m}', 'outputs') for m in 'qkvz']
        self.small = [cards.load(weights, f'{name}.{m}') for m in 'ab']     # a tile has the numbers of several heads: all on every card
        self.out = cards.load(weights, name+'.out', 'inputs')
        taps, decay, norm = (weights.values(f'{name}.{m}') for m in ('taps', 'decay', 'norm'))
        self.taps = self.heads(*(own(cards, t, 1) for t in np.split(taps, [s.q, s.q+s.k], 1)))
        self.decay, self.norm = self.heads(own(cards, decay, 1)), self.heads(own(cards, norm, 1))

    def heads(self, *parts):
        """[cards, rows, numbers of a card] -> [cards, rows, value heads of a card, numbers]. Of q, k and v: a head has them behind each
        other, and `fans` heads have the same q and k."""
        cards, rows, count = *parts[0].shape[:2], self.shape.values//self.cards.n
        if len(parts) == 1:
            return parts[0].reshape(cards, rows, count, -1)
        q, k, v = parts
        q, k = (np.repeat(t.reshape(cards, rows, count//self.shape.fans, -1), self.shape.fans, 2) for t in (q, k))
        return np.concatenate([q, k, v.reshape(cards, rows, count, -1)], -1)

    def step(self, x, rows):
        s, cards, x = self.shape, self.cards, there(self.cards, x, rows)
        *raw, gate = times(cards, x, *self.wide)
        raw, gate = self.heads(*raw), dict(silu=silu, sigmoid=sigmoid)[s.gate](self.heads(gate))
        a, b = (self.heads(own(cards, m[0], 1)) for m in times(cards, x, *self.small))
        decay = -np.exp(self.decay[:, :1])*softplus(a+self.decay[:, 1:])
        decay, beta = decay if s.floor is None else np.maximum(decay, s.floor), sigmoid(b)
        out = np.zeros(gate.shape, 'f')
        for slot, position, at in runs(rows):
            past, state = self.behind(slot, position)
            past = np.concatenate([past, raw[:, at]], 1)
            tokens = self.tokens(past, decay[:, at], beta[:, at])
            found, after = self.recur(state, tokens)
            out[:, at] = found[:, s.updates-1::s.updates]
            self.slots[slot] = Kept(position, at.stop-at.start, past, tokens, state, after)
        out = rms(out, self.norm, s.eps)*gate if s.norm_first else rms(out*gate, self.norm, s.eps)
        return line_of(cards, times(cards, out.reshape(*out.shape[:2], -1), self.out))

    chunk = step

    def behind(self, slot, position):
        """The projections of the last rows before a position, and the state there."""
        s, taps = self.shape, self.shape.taps-1
        if position == 0:
            return np.zeros((self.cards.per_host, taps, *self.taps.shape[2:]), 'f'), None
        kept = self.slots[slot]
        n = position-kept.first
        if not 0 < n <= kept.rows:
            raise ValueError(f'slot {slot} goes on at {position}, but its last step had {kept.rows} rows from {kept.first} on')
        after = kept.after if n == kept.rows else self.recur(kept.before, [t[:, :n*s.updates] for t in kept.tokens])[1]
        return kept.past[:, n:n+taps], after

    def tokens(self, past, decay, beta):
        """What the recurrence takes, [cards, tokens, heads, ...]. It has one update for a token. So a row is as many tokens as it has
        updates: the first one decays the state, and what the last one reads is what the row reads."""
        s, n = self.shape, beta.shape[1]
        mixed = silu(sum(past[:, i:i+n]*self.taps[:, i:i+1] for i in range(s.taps)))
        q, k, v = np.split(mixed, [s.key, s.key*(1+s.updates)], -1)

        def turned(t):
            """[cards, rows, heads, updates x numbers] -> [cards, rows x updates, heads, numbers]"""
            cards, rows, heads, _ = t.shape
            return t.reshape(cards, rows, heads, s.updates, -1).swapaxes(2, 3).reshape(cards, rows*s.updates, heads, -1)
        first = np.zeros((*decay.shape[:-1], s.updates), 'f')
        first[..., 0] = decay[..., 0]
        return [np.repeat(unit(q), s.updates, 1), unit(turned(k)), turned(v), turned(first)[..., 0], turned(beta)[..., 0]]

    def recur(self, state, tokens):
        """What every token reads, and the state behind the last one. state: a tensor, None for zeros."""
        run = self.cards.tt.transformer.fused_recurrent_gated_delta_rule
        out, state = run(*(put(self.cards, t) for t in tokens), initial_state=state, output_final_state=True, compute_kernel_config=exact(self.cards))
        return read(self.cards, out), state


# ---- attention to what an index chooses (nn/lookup.py) ---------------------------------------------------------------------------
class Lookup:
    def __init__(self, cards, weights, name, shape, state, loose=False, chunks='bf16', apart=False):
        """loose, chunks, apart: as lookup.Lookup, and none of them makes a difference here."""
        s = self.shape = shape
        self.cards, self.slots = cards, {}      # of a slot K, V and the projections for the keys of the index, a row for every position
        self.q, self.out = cards.load(weights, name+'.q', 'outputs'), cards.load(weights, name+'.out', 'inputs')
        self.rest = [cards.load(weights, f'{name}.{m}') for m in ('kv', 'iq', 'ik', *['share']*s.share)]     # the same on all cards
        self.norms = {m: weights.values(f'{name}.{m}') for m in ('iq_norm', 'ik_norm', *('q_norm', 'k_norm')*s.norm)}
        self.kv = max(1, s.kv//cards.n)                                     # heads of keys and values on a card
        self.fans = s.heads//cards.n//self.kv                               # its queries for each of them

    def turn(self, x, positions):
        """x [rows, ..., dim] at these positions."""
        s = self.shape
        return rotate(x, *(t.astype('f') for t in turns(positions, s.theta, s.rope))) if s.rope else x

    def key(self, x):
        """The keys of the index for the projections of all whole groups of positions."""
        s = self.shape
        x = x[:len(x)//s.every*s.every].reshape(-1, s.every, s.index_dim).mean(1)
        x = rms(x, self.norms['ik_norm'], s.eps) if s.index_norm == 'rms' else layer_norm(x, *self.norms['ik_norm'], s.eps)
        return self.turn(x, np.arange(len(x))*s.every)

    def note(self, x, rows):
        """Write what the later rows of the sequences need of these. Returns the position of every row, and the queries of the index and their
        weights. They are the same on all cards."""
        s, x = self.shape, there(self.cards, x, rows)
        position = np.zeros(x.shape[1], int)
        for slot, first, at in runs(rows):
            position[at] = np.arange(first, first+at.stop-at.start)
        kv, iq, ik, *share = (m[0] for m in times(self.cards, x, *self.rest))
        k, v = kv.reshape(len(kv), s.kv, 2, s.dim).swapaxes(0, 2).swapaxes(1, 2)               # [rows, kv, dim] each
        k = self.turn(rms(k, self.norms['k_norm'], s.eps) if s.norm else k, position)
        new = k, v, ik
        for slot, first, at in runs(rows):
            old = self.slots[slot] if first else [t[:0] for t in new]
            if len(old[0]) < first:
                raise ValueError(f'slot {slot} goes on at {first}, but it has only {len(old[0])} rows')
            self.slots[slot] = [np.concatenate([t[:first], u[at]]) for t, u in zip(old, new)]
        return position, iq, share

    def step(self, x, rows):
        tt, s, cards, (position, iq, share) = self.cards.tt, self.shape, self.cards, self.note(x, rows)
        x = there(cards, x, rows)
        n = x.shape[1]
        p = times(cards, x, self.q).reshape(len(x), n, -1, 1+s.gate, s.dim)
        q = p[:, :, :, 0]
        q = np.stack([self.turn(t, position) for t in (rms(q, self.norms['q_norm'], s.eps) if s.norm else q)])
        if s.index_norm == 'layer':             # the norm comes before the projection
            iq = times(cards, layer_norm(x, *self.norms['iq_norm'], s.eps), self.rest[1])[0]
        iq = iq.reshape(n, s.index_heads, s.index_dim)
        iq = self.turn(iq if s.index_norm == 'layer' else rms(iq, self.norms['iq_norm'], s.eps), position)
        # The rows of all sequences attend to the positions of all of them, one behind the other. The mask says what a row sees.
        mask, keys, values, end = [], [], [], 0
        self.seen = {}                          # of the rows that do not see all positions: which
        for slot, first, at in runs(rows):
            k, v, raw = self.slots[slot]
            index_keys = self.key(raw)
            for row in range(at.start, at.stop):
                see = np.arange(position[row]+1)
                groups = len(see)//s.every
                if groups > s.budget//s.every:
                    score = np.maximum(iq[row] @ index_keys[:groups].T, 0)
                    score = share[0][row] @ score if s.share else score.sum(0)
                    best = np.sort(np.argsort(-score, kind='stable')[:s.budget//s.every])
                    see = self.seen[row] = np.concatenate([(best[:, None]*s.every+np.arange(s.every)).ravel(), see[groups*s.every:]])
                mask.append((row, end+see))
            keys.append(k), values.append(v)
            end += len(k)
        size = 32
        while size < end:
            size *= 2
        allowed = np.full((n, size), -1e9, 'f')
        for row, see in mask:
            allowed[row, see] = 0

        def mine(parts):
            """[positions, kv, dim] of the sequences -> [1, kv, size, dim] on every card, each with its heads."""
            t = np.pad(np.concatenate(parts), ((0, size-end), (0, 0), (0, 0))).swapaxes(0, 1)
            first = [(cards.first+i)*s.kv//cards.n for i in range(cards.per_host)]
            return put(cards, np.stack([t[f:f+self.kv] for f in first]))
        # The queries that share a key stand below each other.
        q = q.swapaxes(1, 2).reshape(len(q), self.kv, self.fans*n, s.dim)
        how = dict(dtype=tt.float32, compute_kernel_config=exact(cards))
        score = tt.matmul(put(cards, q/np.sqrt(s.dim, dtype='f')), mine(keys), transpose_b=True, **how)
        weight = tt.softmax(tt.add(score, everywhere(cards, np.tile(allowed, (self.kv, self.fans, 1)))), dim=-1, numeric_stable=True,
                            compute_kernel_config=exact(cards))
        out = read(cards, tt.matmul(weight, mine(values), **how)).reshape(len(q), self.kv*self.fans, n, s.dim).swapaxes(1, 2)
        out = out*sigmoid(p[:, :, :, 1]) if s.gate else out
        return line_of(cards, times(cards, out.reshape(len(out), n, -1), self.out))

    def widen(self):
        pass

    def chunk(self, x, rows, own=None):
        """For the rows of this card, like that of nn/lookup.py"""
        return self.cards.part(self.cards.sum(self.step(x, rows), rows), 2)


# ---- experts (nn/moe.py) -----------------------------------------------------------------------------------------------------
# [rows of the step, experts of each], and for each row the weight of an expert that all of them use, if there is one
Chosen = namedtuple('Chosen', 'ids weights shared', defaults=(None,))


def pages_of(cards, x):
    """uint32 [pages, words] of every card of this host: a tensor in GDDR as it stands there."""
    host = x.cpu().host_buffer()
    return [np.asarray(host.get_shard(cards.tt.MeshCoordinate(*divmod(i, cards.shape[1]))).__array__()).view('<u4').reshape(-1, 1024)
            for i in range(cards.first, cards.first+cards.per_host)]


def rows_of(cards, choices, rows, k, shared=False):
    """uint32 [rows, words]: what the router of nn/moe.py has chosen for each of so many rows of a chunk (kernels/nn_route_chunk.hpp), for every card of
    this host. k: experts of a row. If the cards have chosen for a part of the rows each, their pages stand behind each other."""
    words = -(-(4*k+(k+1)//2*4+4*shared)//64)*16
    together, pages = 1024//words, pages_of(cards, choices)
    own = rows if len(pages[0]) == -(-rows//together) else rows//cards.n
    return [np.concatenate([part.reshape(-1, words)[:own] for part in np.split(p, rows//own)]) for p in pages]


def choices_of(cards, rows, ids, weights, shared=None):
    """What the router of nn/moe.py gives for a chunk of so many rows, if it has chosen these experts for the first ones, [n, k], with these weights.
    shared: [n], the weights of the expert that all rows take, if there is one."""
    order, (n, k) = np.argsort(ids, 1), ids.shape
    ids, weights = (np.take_along_axis(a, order, 1) for a in (ids, weights))
    words = -(-(4*k+(k+1)//2*4+4*(shared is not None))//64)*16
    page = np.zeros((-(-rows//(1024//words)), 1024//words, words), '<u4')
    of = page.reshape(-1, words)[:n]
    of[:, :k] = weights.astype('<f4').view('<u4')
    of[:, k:k+(k+1)//2] = np.ascontiguousarray(np.pad(ids, ((0, 0), (0, k % 2))), '<u2').view('<u4')
    if shared is not None:
        of[:, k+(k+1)//2] = np.asarray(shared, '<f4').view('<u4')
    return cards.put(page.reshape(1, 1, len(page), 1024), cards.tt.uint32, layout=cards.tt.ROW_MAJOR_LAYOUT)


def chosen_of(cards, chosen, rows, k=0):
    """What a router chose, also that of nn/moe.py, which gives a table on the cards. k: for a chunk, whose rows have an entry each: experts of a row."""
    if isinstance(chosen, Chosen):
        return chosen
    if k:
        words = rows_of(cards, chosen, rows.most, k)[0][:int(rows.words[0])]
        return Chosen(words[:, k:k+(k+1)//2].copy().view('<u2')[:, :k].astype(int), words[:, :k].copy().view('<f4'))
    words = cards.read(chosen)[0][0]
    count, most = words[:2].tolist()
    entries = words[4:4+count*(4+most)].reshape(count, 4+most)
    weights = entries[:, 4:].view('<f4').T[:int(rows.words[0])]
    here = [np.flatnonzero(w) for w in weights]
    return Chosen(entries[:, 1].astype(int)[np.stack(here)], np.stack([w[h] for w, h in zip(weights, here)]))


def table_of(cards, chosen, experts, rows):
    """The table for the experts of nn/moe.py, if they are the ones that shall compute this choice in a step."""
    if isinstance(experts, Experts):
        return chosen
    used, places = np.unique(chosen.ids), cards.read(experts.places)[0].reshape(-1, 2)
    entries = np.zeros((len(used), 4+rows.most), '<u4')
    entries[:, 0], entries[:, 1], entries[:, 2] = places[used, 0], used, places[used, 1]
    for row, (ids, weights) in enumerate(zip(*chosen[:2])):
        entries[np.searchsorted(used, ids), 4+row] = weights.astype('<f4').view('<u4')
    words = np.concatenate([np.array([len(used), rows.most, 0, 0], '<u4'), entries.ravel()])
    words = np.pad(words, (0, -len(words) % 16))
    table = spread(cards, len(words))
    spread(cards, words, table)
    return table


class Router:
    """The matrix can have a column behind those of the experts: the logit of the weight of the expert that all rows share."""
    def __init__(self, cards, weights, name, shape):
        self.cards, self.shape = cards, shape
        self.matrix, self.bias = cards.load(weights, name+'.router'), weights.values(name+'.bias')[0] if shape.bias else 0

    def step(self, x, rows, experts):
        s, logits = self.shape, times(self.cards, there(self.cards, x, rows), self.matrix)[0, :int(rows.words[0])]
        logits, shared = logits[:, :s.experts], logits[:, s.experts:]
        score = sigmoid(logits) if s.score == 'sigmoid' else np.exp(logits-logits.max(1, keepdims=True))
        ids = np.argsort(-((score if s.bias == 'score' else logits)+self.bias), 1, kind='stable')[:, :s.chosen]
        weights = np.take_along_axis(score, ids, 1)
        return Chosen(ids, weights/weights.sum(1, keepdims=True)*s.scale, sigmoid(shared[:, 0]) if shared.size else None)

    def chunk(self, x, rows, beside=None):
        """What is chosen for all rows. Each card can have only its own ones. beside: as nn/moe.py has it"""
        def every(x):
            return x if x.shape[2] == rows.most else self.cards.gather(x, 2)
        choices = self.step(every(x), SimpleNamespace(words=[rows.most]), None)
        return choices if beside is None else (every(beside), choices)


class Some:
    """Some of the experts of a set, for Cards.load: every card gets a part of the inner values of each. halves: 2 if a gate stands beside
    the outputs, which is divided like them."""
    def __init__(self, weights, experts, which, halves):
        self.weights, self.experts, self.which, self.halves, self.format = weights, experts, which, halves, weights.format

    def part(self, name, split, i, n):
        tiles = self.weights.tiles(name)
        tiles = tiles.reshape(self.experts, -1, *tiles.shape[1:])[self.which]       # [experts, down, across, bytes]
        if split == 'inputs':
            tiles = np.split(tiles, n, 1)[i]
        else:
            count, down, across, page = tiles.shape
            tiles = np.split(tiles.reshape(count, down, self.halves, -1, page), n, 3)[i].reshape(count, down, across//n, page)
        return Part((tiles.shape[0]*tiles.shape[1]*32, tiles.shape[2]*32), np.ascontiguousarray(tiles).reshape(-1))


class Experts:
    TOGETHER = 32                   # as many are computed at a time if any row has chosen one of them

    def __init__(self, cards, weights, name, shape, shared=None, homes=None, apart=True):
        """shared: the name of the expert that all rows use."""
        if homes:
            raise ValueError('all of these experts are on the cards')
        self.cards, self.shape = cards, shape
        self.groups = [self.load(weights, name, shape.experts, range(first, min(first+self.TOGETHER, shape.experts)))
                       for first in range(0, shape.experts, self.TOGETHER)]
        self.shared = self.load(weights, shared, 1, range(1)) if shared else None

    def fetch(self, chosen):
        pass

    def load(self, weights, name, experts, which):
        some = Some(weights, experts, slice(which.start, which.stop), 1+self.shape.gated)
        matrices = self.cards.load(some, name+'.up', 'outputs'), self.cards.load(some, name+'.down', 'inputs')
        return which, *(self.cards.tt.reshape(m, (1, len(which), m.shape[-2]//len(which), m.shape[-1])) for m in matrices)

    def step(self, z, chosen, rows):
        tt, cards, z = self.cards.tt, self.cards, there(self.cards, z, rows)
        # What every group counts in every row, [experts, rows, 1]
        table, tall = np.zeros((self.shape.experts, z.shape[1], 1), 'f'), z.shape[1]
        for row, (ids, w) in enumerate(zip(chosen.ids, chosen.weights)):
            table[ids, row, 0] = w
        work = [(group, table[group[0].start:group[0].stop]) for group in self.groups]
        if self.shared:
            work.append((self.shared, np.pad(chosen.shared, (0, tall-len(chosen.shared)))[None, :, None]))
        how, out, z = dict(dtype=tt.float32, compute_kernel_config=exact(cards)), None, put(cards, z[:, None])
        for (which, up, down), weights in work:
            if not weights.any():
                continue
            h = tt.matmul(tt.repeat(z, (1, len(which), 1, 1)), up, **how)
            if self.shape.gated:
                gate, h = tt.split(h, h.shape[-1]//2, dim=3)
                h = tt.multiply(tt.silu(gate), h)
            elif self.shape.activation == 'relu2':
                h = tt.square(tt.relu(tt.multiply(tt.tanh(tt.multiply(h, 1/16)), 16.)))
            else:
                h = tt.silu(h)
            y = tt.multiply(tt.matmul(h, down, **how), everywhere(cards, weights))
            y = tt.sum(y, dim=1, keepdim=True, compute_kernel_config=exact(cards))
            out = y if out is None else tt.add(out, y)
        return line_of(cards, read(cards, out)[:, 0])

    def pairs(self, choices, rows):
        """For a chunk: what is chosen for the rows of every part that are there, and these rows"""
        return [(Chosen(*(a if a is None else a[:int(r.words[0])] for a in c)), r) for c, r in zip(choices, rows)]

    def compute(self, z, table):
        self.kept = z

    def gather(self, table, part=0):
        return self.step(self.kept[part], *table[part])

    def chunk(self, z, choices, rows):
        table = self.pairs([choices], [rows])
        self.compute([z], table)
        return self.gather(table)


class Early:
    """nn/early.py, one after the other: so a test can look at what goes from one part to the next."""
    def __init__(self, cards, weights, name, router, streams=None):
        self.router, self.into = router, Matrix(cards, weights, Block(name+'.into', None))

    def expect(self, rows, others=0, behind=None):
        """Nothing comes before its time."""

    def cores(self, rows, others=0):
        return None

    def step(self, x, rows, experts, apart=None):
        return self.router.step(x, rows, experts), self.into.step(x)


# ---- a graph on these parts -----------------------------------------------------------------------------------------------------
REAL = dict(Delta=delta.Delta, Lookup=lookup.Lookup, Router=moe.Router, Experts=moe.Experts)


def graph(test, names=tuple(REAL)):
    """The module rapidtt.nets.mistral5 with those parts of this file, and the ones of rapidtt/nn for the others. Router and Experts go
    together. At the end of the test it has its own parts again: the next one in this process can be another one."""
    from rapidtt.nets import mistral5
    parts = {name: globals()[name] if name in names else real for name, real in REAL.items()}
    for name, part in dict(parts, follow=follow, Early=Early).items():
        test.addCleanup(setattr, mistral5, name, getattr(mistral5, name))
        setattr(mistral5, name, part)
    return mistral5
