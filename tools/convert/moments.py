"""Second moments of what the matrices of a model multiply, H = E[x x'], for fit.py: from texts, on one card.

All texts go through a layer before any goes through the next one. So the card has the weights of one layer, the residuals of all texts and
the moments of that layer, and nothing is kept for later tokens. The operations are those of TT-NN. Texts are at most ROWS tokens long and
stand side by side in groups of so many rows. A group goes through a layer at once.

What a model brings is one class, as glimmer_layers.py has it for Muse Glimmer 1.5:

    class Glimmer(Layers):
        depth                       how many layers it has
        reads(l)                    what the matrices of layer l multiply: {name in the set: part}. A part is a name for some inputs, and
                                    matrices with the same inputs have the same one. A matrix that has several below each other, as experts
                                    are stored, has a list with a part for each. l = depth is what comes behind the last layer: the head
        begin(i)                    the residual of group i in front of the first layer, [1, streams, ROWS, hidden] in FP32
        layer(l)                    puts the weights of layer l on the card. Returns step(i, x, see), which takes the residual of group i
                                    through it, and on the way tells see(part, inputs) what is multiplied: [1, 1, ROWS, inputs]. Of an
                                    expert see(part, inputs, share): the root of what a row counts for it, 0 where it was not chosen

Everything else is here: the groups, the sums, the files. collect() can be stopped after any layer, and goes on there when it is called
again.
"""
from dataclasses import dataclass
import json
import os
from pathlib import Path
from queue import Queue
from threading import Thread
import time

import numpy as np

from rapidtt.nn.weights import TILE, TILE_BYTES, unpack

ROWS = 2048                         # tokens that go through a layer together
TOGETHER = 4                        # groups whose rows are in one product for a moment


def packed(sizes):
    """Which texts go together. Each takes the first place that is large enough, the longest ones first."""
    out = []
    for i in sorted(range(len(sizes)), key=lambda i: -sizes[i]):
        for group in out:
            if sum(sizes[j] for j in group)+sizes[i] <= ROWS:
                group.append(i)
                break
        else:
            out.append([i])
    return out


def rows_of(weights, name, rows):
    """Some rows of a matrix in BF16, in FP32. Only they are read."""
    tiles = weights.tiles(name)
    down, across, _ = tiles.shape
    x = tiles.view('<u2').reshape(down, across, 2, 2, 16, 16)[rows//TILE, :, rows % TILE//16, :, rows % 16]
    return (x.reshape(len(rows), -1)[:, :weights.shape(name)[1]].astype('<u4') << 16).view('f')


@dataclass(frozen=True)
class Group:
    """Texts side by side."""
    tokens: np.ndarray              # of its rows, and behind the last text zeros
    rows: np.ndarray                # which rows of all texts they are. None behind the last text
    position: np.ndarray            # of each row in its text
    count: object                   # on the card, [1, 1, ROWS, 1]: the root of what a row counts, 0 behind the last text
    cuts: object                    # on the card: where the texts begin and end, for scaled_dot_product_attention(cu_window_seqlens=...)


class Layers:
    """What the classes of all models have in common: the groups, and the operations of a layer."""
    def __init__(self, cards, weights, ids, ends, counts):
        """weights: a set, in BFP8 if it can be. ids: the tokens of all texts, one text behind the other. ends: where each of them ends.
        counts: what every row counts."""
        self.cards, self.tt, self.weights, self.groups = cards, cards.tt, weights, []
        tt, sizes = self.tt, np.diff(ends, prepend=0)
        self.exact = tt.init_device_compute_kernel_config(cards.mesh.arch(), math_fidelity=tt.MathFidelity.HiFi4, math_approx_mode=False,
                                                          fp32_dest_acc_en=True)
        together = packed(sizes)
        most = 2+max(map(len, together))
        for group in together:
            rows = np.concatenate([np.arange(ends[i]-sizes[i], ends[i]) for i in group])
            position = np.concatenate([np.arange(sizes[i]) for i in group])
            fill = lambda a: np.pad(a, (0, ROWS-len(a)))
            cuts = np.cumsum([0, *(sizes[i] for i in group)])
            cuts = np.pad(cuts, (0, most-len(cuts)), constant_values=ROWS).astype('<i4')
            self.groups.append(Group(fill(ids[rows]), rows, fill(position), self.put(fill(np.sqrt(counts[rows]))[:, None]),
                                     cards.put(cuts, tt.int32, layout=tt.ROW_MAJOR_LAYOUT)))

    def put(self, rows):
        """[rows, columns] as [1, 1, rows, columns] in FP32 on the card."""
        return self.cards.put(rows[None, None], self.tt.float32)

    def half(self, x):
        """In BF16: of FP32 the matrix unit cuts off the lowest bits."""
        return x if x.dtype == self.tt.bfloat16 else self.tt.typecast(x, self.tt.bfloat16)

    def product(self, a, b):
        return self.tt.experimental.minimal_matmul(self.half(a), self.half(b), dtype=self.tt.float32, compute_kernel_config=self.exact)

    def matrix(self, *names):
        """Matrices of the set that share their inputs, side by side."""
        tiles, shapes = [self.weights.tiles(name) for name in names], [self.weights.shape(name) for name in names]
        shape = tiles[0].shape[0]*TILE, sum(t.shape[1] for t in tiles)*TILE
        assert all(n % TILE == 0 for s in shapes for n in s), f'{names} do not consist of whole tiles'
        return self.half(self.cards.tiles([np.concatenate(tiles, 1).reshape(-1)]*self.cards.per_host, shape, self.weights.format(names[0])))

    def scales(self, name):
        """The rows of a matrix, each as the scale of a norm."""
        return [self.cards.put(row[None, None, None], self.tt.bfloat16) for row in self.weights.values(name)]

    def rms(self, x, eps, scale=None):
        return self.tt.rms_norm(x, epsilon=eps, weight=scale, compute_kernel_config=self.exact)


class Moment:
    """The sum of w x x' over rows x, on the card."""
    def __init__(self, layers):
        self.layers, self.rows, self.sum = layers, [], None

    def add(self, x, count):
        """Every row counts as if all were of the same size. A norm behind the matrix, or behind the one after it, makes them so, and
        otherwise a few large rows would decide alone. On texts that were not used (Glimmer, layer 3) this left less of the error than rows
        as they are, and than rows by the size of what the matrix gives."""
        tt = self.layers.tt
        w = tt.multiply(count, tt.rsqrt(tt.add(tt.mean(tt.square(x), dim=3, keepdim=True), 1e-12)))
        self.rows.append(self.layers.half(tt.multiply(x, w)))
        if len(self.rows) == TOGETHER:
            self.flush()

    def flush(self):
        """Also waits for the card, whose operations have a time limit in the queue as well."""
        tt = self.layers.tt
        x, self.rows = tt.concat(self.rows, 2) if len(self.rows) > 1 else self.rows[0], []
        more = self.layers.product(tt.transpose(x, 2, 3), x)
        self.sum = more if self.sum is None else tt.add(self.sum, more)
        tt.synchronize_device(self.layers.cards.mesh)

    def read(self):
        """Its tiles, in FP32, on the host."""
        if self.rows:
            self.flush()
        return tiles_of(self.layers.cards, self.sum)


def tiles_of(cards, x):
    """The tiles of a tensor on the host, as they are on the card."""
    return np.asarray(x.cpu().host_buffer().get_shard(cards.tt.MeshCoordinate(0, 0)).__array__()).view(np.uint8).reshape(
        -1, TILE_BYTES['bf16' if x.dtype == cards.tt.bfloat16 else 'fp32'])


def collect(layers, folder, about, minutes=60):
    """The moments of all layers in a directory that fit.Moments reads. After every layer it leaves the residuals there too, rows-L.npy, in
    front of layer L in BF16. Called again, it goes on with them. It begins no layer that could last longer than `minutes` from now, but
    always one. True when it is done. about: what the texts are. All calls must say the same."""
    folder, start, todo, broken = Path(folder), time.monotonic(), Queue(3), []
    depth, files = layers.depth, {}
    for l in range(depth+1):
        file = lambda part: f'layers.{l}.{part}.npy' if l < depth else f'{part}.npy'
        files |= {name: [*map(file, part)] if isinstance(part, list) else file(part) for name, part in layers.reads(l).items()}
    index = json.loads(json.dumps(dict(about=about, files=files)))
    folder.mkdir(exist_ok=True)
    if not (folder/'index.json').exists():
        (folder/'part.json').write_text(json.dumps(index))
        os.replace(folder/'part.json', folder/'index.json')
    elif json.loads((folder/'index.json').read_text()) != index:
        raise ValueError(f'{folder} has the moments of other texts, or of another model')
    begun = max((int(p.stem.split('-')[1]) for p in folder.glob('rows-*.npy') if p.stem[5:].isdigit()), default=0)
    if begun > depth:
        return True
    tt, cards, xs = layers.tt, layers.cards, [layers.begin(0)]
    if begun:
        shape, saved = tuple(xs[0].shape), np.load(folder/f'rows-{begun}.npy', 'r')
        flat = [cards.tiles([np.array(x)]*cards.per_host, (shape[1]*shape[2], shape[3]), 'bf16') for x in saved]
        xs = [tt.typecast(tt.reshape(x, shape), tt.float32) for x in flat]
    else:
        xs += [layers.begin(i) for i in range(1, len(layers.groups))]

    def write():
        while (job := todo.get()) is not None:
            name, make = job
            try:
                np.save(folder/'part.npy', make())
                os.replace(folder/'part.npy', folder/name)
                if name.startswith('rows-'):            # the ones before are not needed any more
                    for p in folder.glob('rows-*.npy'):
                        if p.name != name:
                            p.unlink()
            except Exception as e:
                broken.append(e)
    writer, slowest, l = Thread(target=write), 0, begun
    writer.start()
    try:
        while l <= depth and (l == begun or time.monotonic()-start+1.5*slowest < 60*minutes):
            now, step, moments = time.monotonic(), layers.layer(l), {}
            for i, g in enumerate(layers.groups):
                def see(part, x, share=None):
                    count = g.count if share is None else tt.multiply(g.count, share)
                    moments.setdefault(part, (Moment(layers), x.shape[3]))[0].add(x, count)
                xs[i] = step(i, xs[i], see)
            for part, (moment, n) in moments.items():
                todo.put((f'layers.{l}.{part}.npy' if l < depth else f'{part}.npy', lambda t=moment.read(), n=n: unpack(t, 'fp32', (n, n))))
            l += 1
            rows = [tiles_of(cards, layers.half(x)) for x in xs]
            todo.put((f'rows-{l}.npy', lambda rows=rows: np.stack(rows)))
            if l > begun+1:                             # the first one also compiles
                slowest = max(slowest, time.monotonic()-now)
            print(f'{time.monotonic()-start:6.1f} s  layer {l-1}, {len(xs)} x {ROWS} rows', flush=True)
            if broken:
                raise broken[0]
    finally:
        todo.put(None)
        writer.join()
    if broken:
        raise broken[0]
    return l > depth


def behind(layers, folder):
    """What the head multiplies, for all rows of the texts, when collect() is done."""
    saved = np.load(Path(folder)/f'rows-{layers.depth+1}.npy', 'r')
    out = np.empty((sum(len(g.rows) for g in layers.groups), layers.weights.shape('embed')[1]), 'f')
    for g, x in zip(layers.groups, saved, strict=True):
        out[g.rows] = unpack(np.array(x), 'bf16', (ROWS, out.shape[1]))[:len(g.rows)]
    return out
