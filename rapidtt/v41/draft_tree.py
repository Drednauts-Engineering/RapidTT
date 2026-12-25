"""A drafted block of six rows can be a tree: a chain of proposals, and for some of its places the second or third choice of the draft
model as leaves. Which tree a block becomes is chosen from the margins between the choices. A row that is not worth its experts repeats one of
the chain: then it has the same ones, and the step is as short as without it."""
from bisect import bisect_left
from dataclasses import dataclass, field
import json
from pathlib import Path
import struct

import numpy as np

from ..spec import LAYOUT, MODEL, STATE

CONFIG = Path(__file__).resolve().parents[2]/'config'/'draft_tree.json'
STEPS = MODEL.draft.block
WIDTH = STEPS+1
# The tokens that a row has to bring, for its experts take time: PRICE in a block of one person, WORTH in a step of several, whose rows have fewer experts in common. The fewer cards and hosts, the
# more experts come from the RAM: on one host a row is a tenth of the step, on four cards a twentieth (docs/optimization/deepseek-v4.1-flash-1214.md).
PRICE, WORTH = {'2x2': (.1, .2), '2x1': (.15, .4)}.get(LAYOUT.name, (.3, .5))
EOS, VOCAB = MODEL.eos, MODEL.vocab
HISTORY = MODEL.ngram.order         # tokens each row carries for the n-gram table
PAIR = STATE.grain                  # row and position of a leaf differ by a multiple, so both write the same planes
SCAN4 = 1 << 18
_NOMINATED = MODEL.candidates
BLOCK = _NOMINATED.block


def _band(records, ratio=1):
    """Starts of tree blocks that may have rows on both sides of so many visible records."""
    return ratio*(records-8), ratio*(records+8)-1


# There the lookup changes its algorithm and a block stays a plain chain: more records than a query keeps, at each
# ratio; the end of the short index; more records than the nominated blocks hold.
BANDS = (*(_band(MODEL.index.keep, r) for r in sorted({MODEL.layers[s].mixer.lookup.ratio for s in MODEL.sources})),
         (2040, 2047),
         _band(_NOMINATED.blocks*BLOCK))
BLOCK8 = BANDS[-1][1]+1             # from here on a leaf stays in the candidate block of its position

_U32x2 = struct.Struct('<II')
_F32x2 = struct.Struct('<ff')
_U32x3 = struct.Struct('<III')
_F32x3 = struct.Struct('<fff')
_model_fast = None
TOP3 = True                     # leaves can be third choices, too
# Indices into the 672-word draft output page: 5 proposals + 5 steps x 4 pairs x (score, id) = 45 words.
_PAIR_IDX = np.array(
    [0, 1, 2, 3, 4]
    + [32 * (1 + 4 * j) + off for j in range(STEPS) for off in (0, 1, 32, 33, 64, 65, 96, 97)],
    dtype=np.intp,
)
# Same 45 words plus global 3rd (r3_s, r3_id) embedded in words 2..3 of page (1 + 4*j + 0) = 55 words.
_PAIR_TOP3_IDX = np.array(
    [0, 1, 2, 3, 4]
    + [32 * (1 + 4 * j) + off for j in range(STEPS) for off in (0, 1, 32, 33, 64, 65, 96, 97, 2, 3)],
    dtype=np.intp,
)


@dataclass(frozen=True)
class Settings:
    enabled: bool = False
    model: dict = field(default_factory=dict, hash=False, compare=False)
    sha256: str = ''


OFF = Settings()
_cache = {}


def settings(path=None):
    path = Path(CONFIG if path is None else path)
    if path not in _cache:
        if not path.is_file():
            _cache[path] = OFF
        else:
            import hashlib
            cfg = json.loads(path.read_bytes())
            if set(cfg) - {'enabled', 'policy', 'policy_sha256'} or not isinstance(cfg.get('enabled'), bool):
                raise ValueError('invalid draft_tree config')
            model = {}
            if cfg['enabled']:
                raw = (path.parent/cfg['policy']).read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                if digest != cfg.get('policy_sha256'):
                    raise ValueError('draft_tree policy SHA-256 mismatch')
                model = json.loads(raw)['model']
                _check_model(model)
            _cache[path] = Settings(cfg['enabled'], model, cfg.get('policy_sha256', ''))
    return _cache[path]


def _check_model(model):
    for kind in ('margin',):
        groups = model.get(kind)
        if not isinstance(groups, dict):
            raise ValueError('draft_tree model needs margin tables')
        for rank in (0, 1):
            for depth in (1, 2, 3):
                g = groups.get(f'{rank},{depth}')
                if g is None:
                    raise ValueError(f'draft_tree model lacks group {rank},{depth}')
                edges, values = g['edges'], g['values']
                if (len(edges) != len(values) or not values or any(b < a for a, b in zip(edges, edges[1:]))
                        or any(not 0.0 <= v <= 1.0 for v in values) or not 0.0 <= g.get('mean', 0.0) <= 1.0):
                    raise ValueError('invalid draft_tree isotonic table')


def _fast_table(model):
    global _model_fast
    if _model_fast is not None and _model_fast[0] is model:
        return _model_fast[1]
    groups = model['margin']
    tbl = {}
    for r in (0, 1, 2):
        for d in (1, 2, 3):
            g = groups.get(f'{r},{d}')
            if g is not None:
                edges = tuple(g['edges'])
                values = tuple(float(v) for v in g['values'])
                tbl[r, d] = (edges, values, float(g['mean']), len(edges) - 1)
    _model_fast = (model, tbl)
    return tbl


def rate(model, rank, depth, margin):
    r = 2 if rank > 2 else rank
    d = 3 if depth > 3 else depth
    entry = _fast_table(model).get((r, d))
    if entry is None:
        g = model['margin'][f'{r},{d}']
        edges = g['edges']
        if margin is None or margin != margin:
            return 0.0 if rank else float(g['mean'])
        i = bisect_left(edges, margin)
        return float(g['values'][i if i < len(edges) else len(edges) - 1])
    edges, values, mean, last = entry
    if margin is None or margin != margin:
        return 0.0 if rank else mean
    i = bisect_left(edges, margin)
    return values[i if i <= last else last]


@dataclass(frozen=True)
class Comb:
    """k rows of the chain behind the first one, then leaves (row, depth, token). One with the token that the chain has there repeats that row. dead: rows that nobody needs."""
    k: int
    chain: tuple
    leaves: tuple
    dead: tuple = ()
    tokens: tuple = ()

    @property
    def is_tree(self):
        return bool(self.leaves)

    def depth(self, row):
        for r, d, _ in self.leaves:
            if r == row:
                return d
        return row

    def link(self, row):
        if not row:
            return 0
        for r, d, _ in self.leaves:
            if r == row:
                return d
        return row

    def layout(self):
        return tuple((self.depth(r), self.link(r)) for r in range(WIDTH))

    def words(self):
        w = [0] * 16
        w[0] = self.k
        toks = self.tokens
        w[1:1+len(toks)] = toks
        for r, d, _ in self.leaves:
            w[6+r] = d
        mask = 0
        for r in self.dead:
            mask |= 1 << r
        w[12] = mask
        w[13] = len(self.leaves)
        return np.array(w, np.uint32)

    @staticmethod
    def from_words(w):
        wl = w.tolist() if isinstance(w, np.ndarray) else [int(x) for x in w]
        k, tokens = wl[0], tuple(wl[1:6])
        leaves = tuple((r, wl[6+r], tokens[r-1]) for r in range(1, WIDTH) if wl[6+r])
        dead_mask = wl[12]
        dead = tuple(r for r in range(1, WIDTH) if (dead_mask >> r) & 1) if dead_mask else ()
        comb = Comb(k, tokens[:k], leaves, dead, tokens)
        if wl[13] != len(leaves) or not 0 <= k <= STEPS:
            raise ValueError('inconsistent tree layout message')
        comb.check()
        return comb

    def check(self):
        if not 0 <= self.k <= STEPS or len(self.tokens) != STEPS or tuple(self.tokens[:self.k]) != tuple(self.chain):
            raise ValueError('invalid tree chain')
        rows, own = {r for r, _, _ in self.leaves}, [(d, t) for _, d, t in self.leaves if t not in self.chain[d-1:d]]
        if (any(not self.k < r < WIDTH or not 1 <= d <= self.k+1 or (r-d) % PAIR or not 0 <= t < VOCAB or t == EOS
                for r, d, t in self.leaves) or len(rows) != len(self.leaves)
                or len(set(own)) != len(own)
                or set(self.dead) & rows or any(not self.k < r < WIDTH for r in self.dead)
                or rows | set(self.dead) != set(range(self.k+1, WIDTH))
                or any(self.tokens[r-1] != t for r, _, t in self.leaves)):
            raise ValueError('invalid tree layout')

    def histories(self, committed, last):
        base = list(committed[1-HISTORY:]) + [last]
        if not self.leaves:
            toks = self.tokens
            return [(base + list(toks[:r]))[-HISTORY:] for r in range(WIDTH)]
        leaf_by_row = {row: (dd, t) for row, dd, t in self.leaves}
        chain = self.chain
        toks = self.tokens
        out = []
        for r in range(WIDTH):
            info = leaf_by_row.get(r)
            if info is not None:
                out.append((base + list(chain[:info[0]-1]) + [info[1]])[-HISTORY:])
            else:
                out.append((base + list(toks[:r]))[-HISTORY:])
        return out

    def accept(self, ids):
        m = 0
        while m < self.k and ids[m] != EOS and ids[m] == self.chain[m]:
            m += 1
        if ids[m] == EOS:
            return m+1, tuple(range(m+1)), None
        for r, d, t in self.leaves:
            if d == m+1 and t == ids[m]:
                return m+2, tuple(range(m+1))+(r,), (r, d, t)
        return m+1, tuple(range(m+1)), None


def chain(tokens):
    tokens = tuple(int(t) for t in tokens)
    return Comb(len(tokens), tokens, (), (), tokens)


def likely(pages, depth, room, least=0):
    """What a step verifies behind the last tokens of several sequences if it has room for so many proposals: those that are most likely right, whoever they are of, and never one without the
    one before it. Behind the least of them each has to be WORTH its row. pages: for each sequence five IDs, then the best two scores of every step (draft_head.chains). Both hosts have the
    same ones. An EOS needs no row, for the step says it itself."""
    model, order, ids = settings().model, [], pages.tolist()
    for i, (row, scores) in enumerate(zip(ids, pages.view('<f4').tolist())):
        right = 1.
        for d in range(depth):
            if row[d] == EOS:
                break
            right *= rate(model, 0, d+1, scores[STEPS+2*d]-scores[STEPS+2*d+1]) if model else 1.
            order.append((-right, d, i))
    counts = [0]*len(ids)
    for right, _, i in sorted(order)[:room]:
        if sum(counts) >= least and -right < WORTH:
            break
        counts[i] += 1
    return [row[:n] for row, n in zip(ids, counts)]


def allowed(start):
    end = start+WIDTH-1
    if start < 1 or end >= SCAN4:
        return False
    return not any(a <= start <= b for a, b in BANDS)


def build(model, start, proposals, runners, margins, *, thirds=None, margins2=None, allow_eos=False):
    """The block that says the most tokens by the rates of its rows, less the PRICE of each that does not repeat another one."""
    proposals = tuple(int(t) for t in proposals)
    end = proposals.index(EOS) if EOS in proposals else STEPS
    if len(proposals) != STEPS or not allowed(start) or end < STEPS and (not allow_eos or end == 0):
        return chain(proposals)
    tbl, near = _fast_table(model), start >= BLOCK8
    choices = [(1, runners, margins)]
    if thirds is not None and margins2 is not None and (2, 1) in tbl:
        choices.append((2, thirds, margins2))
    right, others, said = [], [[] for _ in range(PAIR)], 1.     # the rates of the chain, and by the rows where they can stand (rate, -depth, token) of the other choices that are worth one
    for i in range(min(end+1, STEPS)):
        depth, seen = min(i+1, 3), {EOS, proposals[i]}
        for rank, ids, by in choices:
            t, m = int(ids[i]), by[i]
            if m is None or m != m or not 0 <= t < VOCAB or t in seen:
                break
            seen.add(t)
            edges, values, _, last = tbl[rank, depth]
            rate = values[min(bisect_left(edges, -float(m)), last)]*said
            if rate > PRICE:
                others[(i+1) % PAIR].append((rate, -i-1, t))
        if i < end:
            edges, values, mean, last = tbl[0, depth]
            m = margins[i]
            said *= mean if m is None or m != m else values[min(bisect_left(edges, float(m)), last)]
            right.append(said)
    for some in others:
        some.sort(reverse=True)
    best, before = None, 0.
    for k in range(1, end+1):
        before += right[k-1]-PRICE
        worth, leaves, dead, free = before, [], [], [[x for x in some if -x[1] <= k+1] for some in others]
        for row in range(k+1, WIDTH):
            some, same = free[row % PAIR], k-(row-k) % PAIR         # same: the last row of the chain that writes the same planes
            leaf = next((x for x in some if not near or (start-x[1])//BLOCK == (start+row)//BLOCK), None)
            if leaf:
                some.remove(leaf)
                leaves.append((row, -leaf[1], leaf[2]))
                worth += leaf[0]-PRICE
            elif same > 0 and (not near or (start+same)//BLOCK == (start+row)//BLOCK):
                leaves.append((row, same, proposals[same-1]))
            else:
                dead.append(row)
                worth -= PRICE
        if best is None or worth > best[0]+1e-12:
            best = worth, k, tuple(leaves), tuple(dead)
    _, k, leaves, dead = best
    tokens = [*proposals[:k], *[0]*(STEPS-k)]
    for row, _, t in leaves:
        tokens[row-1] = t
    return Comb(k, proposals[:k], leaves, dead, tuple(tokens))


def controls(start, comb, slot, context):
    from .reference_attention import turns
    from .kv_plan import slot_count, slot_positions
    if not 0 <= slot < slot_count(context) or not 0 <= start or start+WIDTH > slot_positions(context):
        raise ValueError('invalid tree controls')
    data = np.zeros((WIDTH, 256), np.uint32)
    for row, (depth, link) in enumerate(comb.layout()):
        pos, lpos = start+row, start+depth
        data[row, 0], data[row, 1], data[row, 2], data[row, 4] = pos, slot, link, pos-lpos
        data[row, 16:208] = turns(lpos)
    # The next row of the slot, whether the text goes on there or not. The one without is the last: it alone builds the panels of the index again, for all rows (v41_index_keys_io.cpp).
    data[:-1, 3] = range(2, WIDTH+1)
    return data


def check_controls(ctrl, context):
    from .kv_plan import slot_positions
    limit = slot_positions(context)
    rows = ctrl[:, :16].tolist()
    n = len(rows)
    lpos = []
    slot0 = rows[0][1] if n else 0
    for i, meta in enumerate(rows):
        pos, slot, link, nxt, hole = meta[0], meta[1], meta[2], meta[3], meta[4]
        if not 0 <= pos < limit or hole > pos or hole % PAIR or hole >= 32 or any(meta[5:16]):
            raise ValueError('invalid tree row')
        if i and (pos != rows[i-1][0]+1 or slot != slot0):
            raise ValueError('tree rows must be consecutive in one slot')
        lpos.append(pos-hole)
        if link:
            if not 1 <= link <= i:
                raise ValueError('broken tree link')
            if hole and (lpos[link-1]+1 != lpos[i] or rows[link-1][4]):
                raise ValueError('a leaf must link the chain row before its logical position')
            if not hole and link != i:
                raise ValueError('a continuation row links its previous row')
        elif i:
            raise ValueError('tree row without a parent')
        if nxt != (i+2 if i+1 < n else 0):
            raise ValueError('broken tree next link')
    return lpos


def _moves():
    """Planes that put every position into the same row move together, as a group with the name of its first plane.

    Returns {group: names of its planes} and, for each position modulo PAIR, what such a position writes: [(group,
    positions per record, rows before it wraps)] and the layers whose index panels are then built again."""
    order = sorted(STATE, key=lambda p: p.ratio)            # planes that every position writes come first
    groups = {}
    for p in order:
        if not p.paneled:
            groups.setdefault(p.addressing, []).append(p)
    first = [g[0] for g in groups.values()]
    moves = [([(p.name, p.ratio, p.rows or MODEL.context) for p in first if p.record(l) is not None],
              [p.layer for p in order if p.paneled and p.record(l) is not None]) for l in range(PAIR)]
    return {g[0].name: tuple(p.name for p in g) for g in groups.values()}, moves


GROUPS, MOVES = _moves()


def relocation(s, l):
    """How a leaf stored at s moves to its position l: [(source row, target row, group)] as Plane.row() gives them, and
    the [(layer, position)] of the index panels to build again afterwards."""
    if not 0 < l < s or (s-l) % PAIR:
        raise ValueError('invalid leaf relocation')
    groups, layers = MOVES[l % PAIR]
    return ([(s//ratio % rows, l//ratio % rows, group) for group, ratio, rows in groups],
            [(layer, l) for layer in layers])


POISON = 0x7f800000


def parse_pairs(out):
    """The 5 proposals, 5 runner-ups and 5 margins of the draft's output page of 672 words."""
    arr = out if (isinstance(out, np.ndarray) and out.dtype == np.uint32 and out.ndim == 1) else np.asarray(out, np.uint32).reshape(-1)
    if arr.size != (1+4*STEPS)*32:
        raise ValueError('draft output has no runner-up pages')
    sel = arr[_PAIR_IDX].tolist()
    proposals = sel[:STEPS]
    runners = [-1] * STEPS
    margins = [float('nan')] * STEPS
    pack2, unpack2 = _U32x2.pack, _F32x2.unpack
    for j in range(STEPS):
        off = STEPS + 8 * j
        s0, i0, s1, i1, s2, i2, s3, i3 = sel[off:off+8]
        k0 = 0x7fffffff - (s0 & 0x7fffffff) if s0 >> 31 else 0x80000000 + (s0 & 0x7fffffff)
        k1 = 0x7fffffff - (s1 & 0x7fffffff) if s1 >> 31 else 0x80000000 + (s1 & 0x7fffffff)
        if k0 > k1 or (k0 == k1 and i0 <= i1):
            ts, ti = s0, i0
        else:
            ts, ti = s1, i1
        k2 = 0x7fffffff - (s2 & 0x7fffffff) if s2 >> 31 else 0x80000000 + (s2 & 0x7fffffff)
        k3 = 0x7fffffff - (s3 & 0x7fffffff) if s3 >> 31 else 0x80000000 + (s3 & 0x7fffffff)
        if k2 > k3 or (k2 == k3 and i2 <= i3):
            rs, ri = s2, i2
        else:
            rs, ri = s3, i3
        if (ti == proposals[j] and ts != POISON and rs != POISON and ri != ti
                and rs != 0xff800000 and 0 <= ri < VOCAB):
            f0, f1 = unpack2(pack2(ts, rs))
            runners[j] = ri
            margins[j] = f0 - f1
    return proposals, runners, margins


def parse_pairs_top3(out):
    """Extract 5 proposals, runner-ups, margins, global 3rds, and rank-2 margins (s0 - s2) from the 672-word page."""
    arr = out if (isinstance(out, np.ndarray) and out.dtype == np.uint32 and out.ndim == 1) else np.asarray(out, np.uint32).reshape(-1)
    if arr.size != (1+4*STEPS)*32:
        raise ValueError('draft output has no runner-up pages')
    sel = arr[_PAIR_TOP3_IDX].tolist()
    proposals = sel[:STEPS]
    runners = [-1] * STEPS
    margins = [float('nan')] * STEPS
    thirds = [-1] * STEPS
    margins2 = [float('nan')] * STEPS
    pack2, unpack2 = _U32x2.pack, _F32x2.unpack
    pack3, unpack3 = _U32x3.pack, _F32x3.unpack
    for j in range(STEPS):
        off = STEPS + 10 * j
        s0, i0, s1, i1, s2, i2, s3, i3, r3s, r3i = sel[off:off+10]
        k0 = 0x7fffffff - (s0 & 0x7fffffff) if s0 >> 31 else 0x80000000 + (s0 & 0x7fffffff)
        k1 = 0x7fffffff - (s1 & 0x7fffffff) if s1 >> 31 else 0x80000000 + (s1 & 0x7fffffff)
        if k0 > k1 or (k0 == k1 and i0 <= i1):
            ts, ti, kt = s0, i0, k0
        else:
            ts, ti, kt = s1, i1, k1
        k2 = 0x7fffffff - (s2 & 0x7fffffff) if s2 >> 31 else 0x80000000 + (s2 & 0x7fffffff)
        k3 = 0x7fffffff - (s3 & 0x7fffffff) if s3 >> 31 else 0x80000000 + (s3 & 0x7fffffff)
        if k2 > k3 or (k2 == k3 and i2 <= i3):
            rs, ri, kr = s2, i2, k2
        else:
            rs, ri, kr = s3, i3, k3
        if (ti == proposals[j] and ts != POISON and rs != POISON and ri != ti
                and rs != 0xff800000 and 0 <= ri < VOCAB):
            kr3 = 0x7fffffff - (r3s & 0x7fffffff) if r3s >> 31 else 0x80000000 + (r3s & 0x7fffffff)
            if (r3s != POISON and r3s != 0xff800000 and 0 <= r3i < VOCAB
                    and r3i != ti and r3i != ri and kr >= kr3 and (kr > kr3 or ri < r3i)):
                f0, f1, f2 = unpack3(pack3(ts, rs, r3s))
                runners[j] = ri
                margins[j] = f0 - f1
                thirds[j] = r3i
                margins2[j] = f0 - f2
            else:
                f0, f1 = unpack2(pack2(ts, rs))
                runners[j] = ri
                margins[j] = f0 - f1
    return proposals, runners, margins, thirds, margins2
