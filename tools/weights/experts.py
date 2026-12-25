"""The routed experts in BFP2 and BFP4, fitted to recorded inputs. One card of the host does the long products.

Gate and Up see the input in the basis of H32 (expert_store.rotate). They share the second moment of all recorded rows of the layer.
Down sees the hidden layer: its second moment is weighted by the share of the expert in the scores of a row, and more where
the row chose it. BFP2 Down gets the hidden layer with signs and in the basis of H32, BFP4 Down with the signs only. The
signs are in the pages of Up.

A layer becomes rank<r>/layer-LL.* in two directories: the pages of source.experts (expert_store.Store), with only the formats that
the profile gives to each expert, and those of the experts in BFP2 in the order and packing of packing.files
(rocket.NativeStore).
"""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import io
from itertools import product
import json
import time

import numpy as np

from rapidtt.spec import LAYOUT, MACHINE, MODEL, PRECISION
from rapidtt.v41 import bfp, expert_packets, expert_store
from rapidtt.v41.draft_weights import _FP4, _UE8M0

from . import ldlq
from .card import Card, FeedBack
from .make import New, recorded, room
from .pages import exact, packed, signs

HIDDEN, INNER, EXPERTS = MODEL.hidden, MODEL.moe.inner, MODEL.moe.experts
THREADS = 6             # of BLAS, see ldlq.threads
TOGETHER = 8            # experts
ROWS, CHOSEN = 8192, 16.        # rows of an expert for the moment of Down, and their weight if they chose it
GATE_UP, DOWN = .01, .3         # damping
H32, SCALE = np.sign(expert_store.hadamard()).astype(np.float32), np.float32(1/np.sqrt(32))


def decode(weight, scale):
    """Official MXFP4: two values in a byte, one scale for 32 of them."""
    values = _FP4[weight].reshape(len(weight), -1)
    values.reshape(len(scale), -1, 32)[:] *= _UE8M0[scale][:, :, None]
    return values


@ldlq.alone()
def rotate(w):
    """w . blockdiag(H32) of official values, rounded once: the sums of 32 with one scale are exact."""
    return (w.reshape(-1, 32) @ H32).reshape(w.shape)*SCALE


def turn(a):
    """The same for any numbers, in the products of BLAS."""
    return (a.reshape(-1, 32) @ expert_store.hadamard()).reshape(a.shape)


def swiglu(a, b):
    a = np.minimum(a, 10)
    return a/(1+np.exp(-a))*np.clip(b, -10, 10)


class Calibration:
    """The recorded inputs of the experts and the experts that every row chose, without the requests that are held out.
    recorded: file name -> binary file. counts: [layer, expert] of the profile's calibration, to decide between equal ones."""
    def __init__(self, recorded, counts):
        with recorded('rows.json') as f:
            meta = json.load(f)
        self.recorded, self.counts, self.fit = recorded, counts, np.ones(meta['rows'], np.bool_)
        for request in meta['requests']:
            if request['split'] == 'held':
                self.fit[slice(*request['rows'])] = False
        with recorded('routes.npy') as f:
            self.routes = np.load(f)[self.fit].astype(np.int64)

    def order(self, layer):
        """The place of every expert, the most often chosen first."""
        return ranking(self.routes[:, layer], self.counts[layer])

    def inputs(self, layer):
        with self.recorded(f'ffn-{layer:02d}.bin') as f:
            x = np.frombuffer(f.read(), '<u2').reshape(-1, HIDDEN)[self.fit]
        return (x.astype('<u4') << 16).view(np.float32)


def ranking(routes, counts):
    chosen = np.bincount(routes.ravel(), minlength=EXPERTS)
    place = np.empty(EXPERTS, np.int64)
    place[np.lexsort((-counts, -chosen))] = np.arange(EXPERTS)
    return place


def heaviest(chosen, share):
    """The rows for the moment of Down: those that chose the expert, by weight, then those with the largest shares."""
    rows = np.flatnonzero(chosen > 0)
    if len(rows) >= ROWS:
        return np.sort(rows[np.argsort(-chosen[rows], kind='stable')[:ROWS]])
    rest = np.flatnonzero(chosen <= 0)
    left = ROWS-len(rows)
    if left < len(rest):
        rest = rest[np.argpartition(-share[rest], left-1)[:left]]
    return np.sort(np.concatenate([rows, rest]))


def quantize(w, u, bits, card):
    """ldlq.quantize for matrices [matrices, n, k], with the bits of every row [matrices, n] and one u or one for each. The
    errors of all columns before meet the next 128 in one product on the card."""
    k = w.shape[2]
    q, taken = np.empty_like(w), None
    with FeedBack(card, u) as feed_back:
        for first in range(0, k, ldlq.BLOCK):
            last = min(first+ldlq.BLOCK, k)
            errors = np.empty((*w.shape[:2], last-first), np.float32)
            for i in range(len(w)):
                ldlq.step(w[i, :, first:last], None if taken is None else taken[i],
                          (u if u.ndim == 2 else u[i])[first:last, first:last], bits[i], q[i, :, first:last], errors[i])
            if last < k:
                taken = feed_back(errors, last, min(last+ldlq.BLOCK, k))
    return q


class Layer:
    """What the experts of a layer share."""
    @ldlq.alone()
    def __init__(self, layer, x, routes, router, card):
        self.card, self.x = card, x
        self.routes, n = routes, len(x)
        scores = np.sqrt(np.logaddexp(0, self.x @ router.T))
        self.share = scores/scores.sum(1, keepdims=True)
        weights = np.take_along_axis(scores, self.routes, 1)
        self.weights = 1.5*weights/weights.sum(1, keepdims=True)
        self.signs = signs(layer, INNER)
        moment = card.gram(np.concatenate([self.x, np.zeros((-n % 32, HIDDEN), np.float32)]))/n
        self.moment = turn(turn(moment.astype(np.float32)).T)
        self.factor = ldlq.card_factor(f'layer {layer} experts Gate/Up', self.moment.T.astype(np.float64), GATE_UP, ldlq.by_halves)

    def moments(self, experts, gate, up):
        """The rows that every expert is fitted to, their weights, and the moments of its hidden layer."""
        chosen = [(self.weights*(self.routes == e)).sum(1) for e in experts]
        rows = [heaviest(c, self.share[:, e]) if len(self.x) > ROWS else np.arange(len(self.x))
                for c, e in zip(chosen, experts)]
        weights = [self.share[r, e]+CHOSEN*c[r] for r, c, e in zip(rows, chosen, experts)]
        most = -(-max(map(len, rows))//32)*32
        x, w = np.zeros((len(experts), most, HIDDEN), np.float32), np.zeros((len(experts), most), np.float32)
        for i, r in enumerate(rows):
            x[i, :len(r)], w[i, :len(r)] = self.x[r], weights[i]
        return rows, weights, self.card.hidden_grams(gate, up, x, w)

    def basis(self, h):
        """The moments of hidden layers with the signs, as BFP2 Down gets them (rotated) and as BFP4 Down does."""
        half = turn(h.astype(np.float32)*self.signs)
        return turn(np.swapaxes(half, -1, -2)*self.signs), h*np.outer(self.signs, self.signs)

    @ldlq.alone()
    def down_factors(self, bits, gate, up, rows, weights, moments):
        """The factor for Down of every expert, in the basis that its format has."""
        def fit(h, mean):
            return ldlq.factor(h.T, DOWN, ldlq.by_halves, mean)
        both = self.basis(moments/np.array([w.sum() for w in weights], np.float32)[:, None, None])
        try:
            return [fit(both[b != 2][i], ldlq.running_mean) for i, b in enumerate(bits)]
        except np.linalg.LinAlgError:
            pass
        # The rounding of the card was too much for a moment of low rank. The experts of 1214 beside such a one got the other
        # mean, and that one itself a moment from the CPU.
        out = []
        for i, b in enumerate(bits):
            try:
                out.append(fit(both[b != 2][i], ldlq.paired_mean))
            except np.linalg.LinAlgError:
                x = self.x[rows[i]]
                h = swiglu(x @ gate[i].T, x @ up[i].T)
                h = (h*weights[i][:, None]).T.astype(np.float64) @ h/np.float64(weights[i].sum())
                out.append(fit(self.basis(h[None].astype(np.float32))[b != 2][0], ldlq.paired_mean))
        return out

    def convert(self, experts, bits, gate, up, down):
        """[((gate, up, down), aims)] of up to TOGETHER experts, rounded. bits: of Gate and Up and of Down, for each expert.
        aims(): the same three as they should be, each with the moment of its inputs."""
        # Always the same number of rows and of matrices, with zeros for those that are missing.
        w, v = np.zeros((TOGETHER, 2, INNER, HIDDEN), np.float32), np.zeros((2*TOGETHER, HIDDEN, INNER), np.float32)
        w_bits, v_bits = (np.full(a.shape[:-1], 2, np.uint8) for a in (w, v))
        for i, (b, c) in enumerate(bits):
            w[i], w_bits[i] = (rotate(gate[i]), rotate(up[i])), b
            v[i], v_bits[i] = rotate(down[i]*self.signs) if c == 2 else down[i]*self.signs, c
        rows, weights, moments = self.moments(experts, gate, up)
        with ThreadPoolExecutor(1) as other:            # the only one that uses BLAS until it is ready
            factors = other.submit(self.down_factors, [b for _, b in bits], gate, up, rows, weights, moments)
            q = quantize(w.reshape(1, -1, HIDDEN), self.factor, w_bits.reshape(1, -1), self.card).reshape(w.shape)
            u = np.stack(factors.result())
        d = quantize(v, np.concatenate([u, np.repeat(u[:1], len(v)-len(u), 0)]), v_bits, self.card)

        def aims(i, b):
            matrices = rotate(gate[i]), rotate(up[i])*self.signs[:, None], rotate(down[i]*self.signs) if b == 2 else down[i]*self.signs
            return list(zip(matrices, (self.moment, self.moment, self.basis(moments[i:i+1])[b != 2][0])))
        return [((q[i, 0], q[i, 1]*self.signs[:, None], d[i]), partial(aims, i, b)) for i, (_, b) in enumerate(bits)]


def keys(bits):
    """Names of the pages of an expert in source.experts: of Gate and Up together, and of Down."""
    gate_up, down = bits
    return f'gu{gate_up}', 'dn2' if down == 2 else 'dn4i'


def to_pages(matrices, bits):
    """[(name, pages)] of an expert, Gate and Up after each other."""
    name, (gate, up, down) = keys(bits), matrices
    return [(name[0], np.concatenate([exact('Gate', gate, bits[0]), exact('Up', up, bits[0])])),
            (name[1], exact('Down', down, bits[1]))]


def wanted(bits):
    """The same in packing.files."""
    return () if expert_packets.card_only(*bits) else ('gu2', 'dn2')


def pack(data, bits):
    """[(name for packing.files, format, bytes)] of the pages of an expert."""
    if names := wanted(bits):
        (_, gate_up), (_, down) = data
        for name, pages, blocks in zip(names, (np.split(gate_up, 2), [down]), expert_packets.WIDTHS[1:], strict=True):
            form, parts = packed(pages, blocks)
            yield name, form, b''.join(parts)


def convert(layer, experts, bits, calibration, router, official, card):
    """Yield (expert, its place, [(name, pages)], [(name, format, bytes)], aims), in order. bits: expert -> of Gate and Up, of
    Down. official(expert, name) -> weight and scale of w1 (Gate), w3 (Up) or w2 (Down)."""
    with ldlq.threads(THREADS):
        shared = Layer(layer, calibration.inputs(layer), calibration.routes[:, layer], router, card)
        yield from batches(shared, calibration.order(layer), experts, bits, official)


def batches(shared, place, experts, bits, official, advance=None):
    """If calibrating now, also use the very same decoded matrices to advance to the next layer."""
    with ThreadPoolExecutor(2) as ahead, ThreadPoolExecutor(3) as packers:
        groups = [experts[i:i+TOGETHER] for i in range(0, len(experts), TOGETHER)]

        def fetch(group):
            return [np.stack([decode(*official(e, w)) for e in group]) for w in ('w1', 'w3', 'w2')]

        def finish(e, matrices, aims):
            data = to_pages(matrices, bits[e])
            return e, int(place[e]), data, list(pack(data, bits[e])), aims
        coming, done = [ahead.submit(fetch, g) for g in groups[:1]], []
        for i, group in enumerate(groups):
            coming += [ahead.submit(fetch, g) for g in groups[i+1:i+2]]
            weights = coming.pop(0).result()
            if advance is not None:
                advance(group, *weights)
            matrices = shared.convert(group, [bits[e] for e in group], *weights)
            del weights
            yield from (f.result() for f in done)
            done = [packers.submit(finish, e, *m) for e, m in zip(group, matrices)]
        yield from (f.result() for f in done)


# The two directories ----------------------------------------------------------------------------------------------------
def read(folder, layer, record, bits):
    """[(name, pages)] of an expert, as to_pages() made them."""
    return [(key, np.fromfile(folder/f'layer-{layer:02d}.{key}.bin', '<u4', record[key][1]//4, offset=record[key][0]).reshape(
        -1, expert_store.PAGE[b]//4)) for key, b in zip(keys(bits), bits)]


def stored(folder, layer, bits):
    """What convert() yields, from the pages of a layer that is there."""
    index = json.loads((folder/f'layer-{layer:02d}.json').read_text())['experts']

    def one(e):
        data = read(folder, layer, index[str(e)], bits[e])
        return e, index[str(e)]['calib_rank'], data, list(pack(data, bits[e])), None
    with ThreadPoolExecutor(THREADS) as pool:
        yield from pool.map(one, bits)


def size(bits, folder, pages):
    """Bytes of a layer in one of the directories. In the packed one an expert with too many exponents takes 3 MB more."""
    if folder == pages:
        return sum(2*expert_store.matrix_bytes('gate', g)+expert_store.matrix_bytes('down', d) for g, d in bits.values())
    return sum(3*expert_packets.matrix_bytes(expert_packets.TI) for pair in bits.values() if 4 not in pair)


def others(index, needed):
    """The experts that the index of a layer has in other formats than needed: {expert: names}."""
    return [e for e, names in needed.items() if not index.get(str(e), {}).keys() >= {*names}]


def lacking(folder, layer, bits, names):
    """Whether a directory lacks a layer. bits: of the experts. names(bits): what the profile needs of one."""
    if not (folder/f'layer-{layer:02d}.sha256').is_file():
        return True
    index = json.loads((folder/f'layer-{layer:02d}.json').read_text())['experts']
    for e in others(index, {e: names(b) for e, b in bits.items()}):
        raise ValueError(f'{folder} has expert {layer}/{e} in other formats than precision {PRECISION.name}. A set is '
                         'never changed: give the new one another name in the profile')
    return False


def write(layer, shard, made, pages, packets):
    """The files of a layer, with the experts of a shard. pages, packets: the directories that lack it, or None."""
    name, files, index = f'layer-{layer:02d}', {}, {pages: {}, packets: {}}

    def add(path, data):
        if path not in files:
            files[path] = New(path)
        at = files[path].size
        files[path].write(data)
        return at
    if packets:
        add(packets/f'{name}.bin', b'')         # it is there, too, if no expert of the layer is in BFP2
    for e, place, data, wire, _ in made:
        if pages:
            index[pages][e] = dict(calib_rank=place, **{k: [add(pages/f'{name}.{k}.bin', p), p.nbytes] for k, p in data})
        if packets:
            index[packets][e] = dict(calib_rank=place, **{k: [form, add(packets/f'{name}.bin', b)] for k, form, b in wire})
    for folder in filter(None, (pages, packets)):
        head = dict(layer=layer, rank=shard)
        if folder == packets:
            head.update(format='t1792-i-v1', bytes=files[folder/f'{name}.bin'].size)
        listing = files[folder/f'{name}.json'] = New(folder/f'{name}.json')
        listing.write(json.dumps(dict(head, experts=index[folder])).encode())
        sums = ''.join(f'{f.close()}  {path.name}\n' for path, f in files.items() if path.parent == folder)
        last = New(folder/f'{name}.sha256')             # with it the layer is complete
        last.write(sums.encode())
        last.close()


@ldlq.alone()
def differences(old, new, aim, moment):
    """How far two sets of pages of a matrix are apart: how many of its values, in how many of them the sign and in how many
    groups of 16 the exponent, and the error of both on the recorded inputs, relative to the output."""
    a, b = (bfp.unpack(p, *aim.shape) for p in (old, new))
    exponents = [p.view(np.uint8).reshape(-1, 8, p.shape[1]//2)[..., :64] for p in (old, new)]
    power = (aim @ moment*aim).sum(dtype=np.float64)
    return dict(values=int((a != b).sum()), signs=int((a*b < 0).sum()), exponents=int((exponents[0] != exponents[1]).sum()),
                error=[float(f'{((q-aim) @ moment*(q-aim)).sum(dtype=np.float64)/power:.6g}') for q in (a, b)])


def compare(layer, bits, made, pages, packets, tell):
    """How many experts of the two directories are the same, byte for byte. What differs in the others, matrix by matrix."""
    name, count = f'layer-{layer:02d}', [0, 0, 0]
    old, wired = (json.loads((folder/f'{name}.json').read_text())['experts'] for folder in (pages, packets))

    def same(path, at, data):
        data = memoryview(data).cast('B')
        with path.open('rb') as f:
            f.seek(at)
            return f.read(len(data)) == data
    for e, place, data, wire, aims in made:
        a, b = old[str(e)], wired[str(e)]
        count[0] += 1
        equal = a['calib_rank'] == place and all(a[k][1] == p.nbytes and same(pages/f'{name}.{k}.bin', a[k][0], p) for k, p in data)
        count[1] += equal
        if not equal and aims is not None:
            three = [[*np.split(p[0][1], 2), p[1][1]] for p in (read(pages, layer, a, bits[e]), data)]
            tell(layer=layer, expert=e, bits=bits[e], place=[a['calib_rank'], place], **{
                role: differences(x, y, *aim) for role, x, y, aim in zip(('gate', 'up', 'down'), *three, aims(), strict=True)
                if not np.array_equal(x, y)})
        count[2] += b['calib_rank'] == place and all(b[k][0] == form and same(packets/f'{name}.bin', b[k][1], p)
                                                     for k, form, p in wire)
    return dict(zip(('experts', 'same_pages', 'same_packets'), count))


def run(rank, layers, plan, check, source):
    # The engine finds an expert by its shard. The only host has both, in the same files as two hosts.
    sets = {s: [MACHINE.weights/name/expert_store.folder(s) for name in (PRECISION.source['experts'], PRECISION.packing['files'])]
            for s in LAYOUT.shards_of(rank)}
    both = [*product(layers, sets)]
    bits = {(l, s): {e: tuple(int(t[l, e]) for t in PRECISION.experts) for e in LAYOUT.experts(rank) if expert_store.folder(e) == expert_store.folder(s)}
            for l, s in both}
    lacks = {(l, s): [f for f, names in zip(sets[s], (keys, wanted)) if lacking(f, l, bits[l, s], names)] for l, s in both}
    todo = both if check else [which for which in both if lacks[which]]
    if not check and not room(source.tell, sum(size(bits[l, s], f, sets[s][0]) for l, s in todo for f in lacks[l, s]), plan,
                              part='experts', rank=rank, layers=len({l for l, _ in todo}), of=len(layers)):
        return
    place = recorded('experts')

    def recording(name):
        """Of this host, or else of the other one."""
        path = place.path/name
        return path.open('rb') if path.is_file() else io.BytesIO(source.recorded(str(path.relative_to(MACHINE.weights))))
    card = calibration = None
    try:
        for l, s in todo:
            start, (pages, packets), its, lack = time.monotonic(), sets[s], bits[l, s], lacks[l, s]
            if check or pages in lack:
                if card is None:
                    counts = np.zeros((MODEL.depth, EXPERTS))
                    if PRECISION.calibration is not None:
                        with np.load(PRECISION.calibration) as z:
                            counts = z['counts']
                    calibration, card = Calibration(recording, counts), Card()
                router = (source.tensor(f'layers.{l}.ffn.gate.weight').astype('<u4') << 16).view(np.float32)
                made = convert(l, list(its), its, calibration, router, lambda e, w: tuple(
                    source.tensor(f'layers.{l}.ffn.experts.{e}.{w}.{part}') for part in ('weight', 'scale')), card)
            else:
                made = stored(pages, l, its)
            done = compare(l, its, made, pages, packets, partial(source.tell, rank=rank)) if check else \
                write(l, s, made, *(f if f in lack else None for f in (pages, packets))) or {}
            source.tell(rank=rank, layer=l, shard=s, **done, seconds=round(time.monotonic()-start, 1))
    finally:
        if card is not None:
            card.close()
