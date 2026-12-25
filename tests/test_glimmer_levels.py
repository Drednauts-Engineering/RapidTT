"""Which matrices of Muse Glimmer 1.5 should have 8 bits, if not all can: on the cards, with the sets `high` (8 bits) and `standard` (4).

    bin/rapidtt python -m tests.on_cards tests.test_glimmer_levels.Alone.test_attention

Alone: one part of the model in 4 bits and all others in 8. That says more about a part than the other way round, 8 bits for one part of a
model in 4: there the errors of all other parts are in the difference, too. A matrix in BFP8 can have every value of BFP4, so the programs
stay as they are and only the memory gets other numbers. A run makes what is not there yet, and stops in time.
Sets: whole sets, or two of them mixed in their own formats.

What a run finds goes to answers/found/ beside the sets, for every position: NAME.npz of a set, alone/PART.npz of a part.
"""
from fnmatch import fnmatchcase
from itertools import chain
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.engine import Sequence
from rapidtt.nn.matrix import Block, Matrix
from rapidtt.nn.weights import TILE_BYTES, Part, Weights, pack, unpack
from tests import nn_glimmer as ours, on_cards, test_glimmer_release as release
from tests.test_glimmer_release import HOME, divergence
from tools.convert.tiles import workers

PARTS = dict(project=('mixer.q', 'mixer.gate', 'mixer.k', 'mixer.v'), out=('mixer.out',), up=('ffn.gate', 'ffn.up'), down=('ffn.down',))
OF = {name: part for part, names in PARTS.items() for name in names}
SYSTEM = slice(862, 1007)           # rows of the answers: the text of the system in the conversation. Every model is bad at it
# Four codes of BFP4 as four of BFP8: the sign stays on top, three bits become the upper ones of seven
_CODES = np.arange(1 << 16, dtype='<u4')
_WIDE = sum(((_CODES >> 4*i & 8) << 4 | (_CODES >> 4*i & 7) << 4) << 8*i for i in range(4))


def widened(tiles):
    """Tiles in BFP4 as tiles in BFP8 that have the same values."""
    t = tiles.reshape(-1, TILE_BYTES['bfp4'])
    out = np.empty((len(t), TILE_BYTES['bfp8']), np.uint8)

    def some(at):
        out[at, :64] = t[at, :64]
        np.take(_WIDE, t[at, 64:].view('<u2'), out=out[at, 64:].view('<u4'), mode='clip')
    list(workers().map(some, (slice(i, i+4096) for i in range(0, len(t), 4096))))
    return out.reshape(-1)


class Mixed:
    """The set `high` with some matrices from the set `low`. wide: in BFP8 all the same."""
    def __init__(self, high, low, names, wide=False):
        self.high, self.low, self.names, self.wide = high, low, frozenset(names), wide

    def __getattr__(self, name):
        """shape() of all, and values() of the norms, which are never in `names`."""
        return getattr(self.high, name)

    def format(self, name):
        return self.low.format(name) if name in self.names and not self.wide else self.high.format(name)

    def part(self, name, *split):
        if name not in self.names:
            return self.high.part(name, *split)
        p = self.low.part(name, *split)
        return Part(p.shape, widened(p.tiles)) if self.wide and self.low.format(name) != self.high.format(name) else p


class Refill:
    """Cards whose tiles() writes into matrices that are there already."""
    def __init__(self, cards, matrices):
        self.cards, self.matrices = cards, iter(matrices)

    def __getattr__(self, name):
        return getattr(self.cards, name)

    def tiles(self, mine, shape, format, piece=None):
        c, page, old = self.cards, TILE_BYTES[format], next(self.matrices)
        tt = c.tt
        spec = tt.TensorSpec(tt.Shape((mine[0].size//page, page//4)), tt.uint32, tt.ROW_MAJOR_LAYOUT)
        mine = [tt.host_tensor_from_bytes(np.ascontiguousarray(t).reshape(-1), spec) for t in mine]
        words = tt.from_host_shards([mine[(i-c.first) % c.per_host] for i in range(c.n)], tt.MeshShape(*c.shape))
        words = words.to(c.mesh, tt.DRAM_MEMORY_CONFIG)
        c._pages(words, old, page)
        return old


def refill(net, weights, names):
    """Give the products in which these matrices are the numbers that they have in `weights`."""
    for l, part in sorted({(-1, 'head') if name == 'head' else (int(name.split('.')[1]), OF[name.split('.', 2)[2]]) for name in names}):
        _refill(net, weights, l, part)


def _refill(net, weights, l, part):
    if part == 'head':
        old, blocks, act = net.head, 'head', None
    else:
        old, act = getattr(net.layers[l], part), 'swiglu' if part == 'up' else None
        kv = min(net.cards.n, net.model.layers[l].mixer.kv_heads)
        split = 'inputs' if part in ('out', 'down') else 'outputs'
        blocks = [Block(f'layers.{l}.{name}', split, kv if name in ('mixer.k', 'mixer.v') else 0) for name in PARTS[part]]
    Matrix(Refill(net.cards, chain.from_iterable(run.matrices for run in old.runs)), weights, blocks, act)


def feed(e, texts):
    """The logits of all rows of the texts, up to 32 at a time."""
    for ids in texts:
        s = Sequence()
        e.reserve([s])
        e.paged_kv.allocate_for_slot(e.slots[s], len(ids))
        for at in range(0, len(ids), 32):
            yield e.run([s], [ids[at:at+32].tolist()], True, full=True)
        e.paged_kv.free_slot(e.slots[s])
        e.retire([s])


def best_of(got):
    """Logits in the form of the answers: the numbers and the logits of the 20 best tokens, and the logsumexp of all."""
    best, most = np.argpartition(got, -20)[:, -20:], got.max(-1)
    return best, np.take_along_axis(got, best, -1), most+np.log(np.exp(got-most[:, None]).sum(-1, dtype=float))


class Small(unittest.TestCase):
    def test_widened(self):
        a = np.random.default_rng(1).standard_normal((64, 96), 'f')
        four = pack(a, 'bfp4')
        np.testing.assert_array_equal(unpack(widened(four).reshape(-1, 1088), 'bfp8', a.shape), unpack(four, 'bfp4', a.shape))

    def test_refill(self):
        """A model whose memory gets other weights is the model that has them from the start, to the last bit."""
        from rapidtt.nets.glimmer import Glimmer
        from rapidtt.nn.engine import StepEngine
        from tests.test_nn_glimmer import link
        folder, m = Path(self.enterContext(tempfile.TemporaryDirectory())), ours.small()
        w = ours.weights(m)
        ours.write(folder/'high', w), ours.write(folder/'low', w, 'bfp4')
        high, low = Weights(folder/'high'), Weights(folder/'low')
        c = on_cards.cards(trace_bytes=128 << 20)
        self.addCleanup(c.close)
        texts, got = [np.random.default_rng(2).integers(0, m.vocab, 60)], {}
        chosen = ['head', *(f'layers.{x}' for x in ('0.mixer.out', '1.mixer.q', '1.mixer.v', '2.ffn.gate', '2.ffn.up', '3.ffn.down'))]
        mixed = Mixed(high, low, chosen, wide=True)
        for what in ('high', 'mixed'):
            net = type('Small', (Glimmer,), dict(model=m, vocab=m.vocab, context=m.context, widths=(8, 32)))
            e = StepEngine(c, link(c), net, dict(high=high, mixed=mixed)[what], slots=8, pool_tokens=12*4096)
            got[what] = np.concatenate(list(feed(e, texts)))
            if what == 'high':
                refill(e.net, mixed, chosen)
                got['refilled'] = np.concatenate(list(feed(e, texts)))
                refill(e.net, high, chosen)
                np.testing.assert_array_equal(np.concatenate(list(feed(e, texts))), got['high'])
            e.close()
        self.assertGreater(np.abs(got['mixed']-got['high']).max(), 0)
        np.testing.assert_array_equal(got['refilled'], got['mixed'])


@unittest.skipIf(on_cards.JOB is None, 'a host with cards')
class Found(release.Release):
    """What a run finds, for every position."""
    def both(self):
        """The sets in 8 bits and in 4, the latter with error feedback."""
        high, low = Weights(HOME/'high'), Weights(HOME/'standard')
        self.assertEqual(low.about['rounding'], 'fitted')
        return high, low

    def engine_of(self, name, weights):
        with patch.object(release, 'Weights', lambda path: weights):
            return self.engine(name)

    def compare(self, name, weights):
        """A set against the official answers, with the text of the system and without."""
        e, a = self.engine_of(name, weights), dict(np.load(HOME/'answers/texts.npz'))
        kl, same, at = [], [], 0
        for got in feed(e, np.split(a['ids'], a['ends'][:-1])):
            rows = slice(at, at+len(got))
            kl += divergence(got, *(a[x][rows] for x in ('top', 'logits', 'all'))).tolist()
            same += (got.argmax(-1) == a['top'][rows, 0]).tolist()
            at += len(got)
        kl, same, others = np.array(kl), np.array(same), np.ones(len(kl), bool)
        others[SYSTEM] = False
        folder = HOME/'answers/found'
        folder.mkdir(exist_ok=True)
        np.savez(folder/f'{name}.npz', kl=kl.astype('f'), same=same)
        s = Sequence()
        e.reserve([s])
        e.paged_kv.allocate_for_slot(e.slots[s], 100)
        for i in range(8+64):                           # the first ones to warm up
            if i == 8:
                start = time.perf_counter()
            e.run([s], [[1000]], True)
        ms = (time.perf_counter()-start)/64*1e3
        say = dict(set=name, cards=self.cards.n, ms_of_a_step=round(ms, 2), positions=len(kl))
        for what, some in dict(all=slice(None), without_system=others).items():
            say |= {f'same_{what}': round(same[some].mean(), 4), f'kl_{what}': round(kl[some].mean(), 5)}
        print(json.dumps(say), flush=True)


def parts_of(model):
    """What to put into 4 bits alone: {name: matrices}. Kinds of matrices in a quarter of the layers each, and finer ones for a level with
    little more than 4 bits."""
    layers = np.arange(model.depth)
    quarters = np.array_split(layers, 4)
    some = lambda ls, names: [f'layers.{l}.{name}' for l in ls for name in names]
    out = dict(nothing=[], head=['head'], everything=['head', *some(layers, OF)], kv=some(layers, ['mixer.k', 'mixer.v']))
    for what, names in dict(attention=[*PARTS['project'], *PARTS['out']], down=PARTS['down'], up=PARTS['up'], out=PARTS['out']).items():
        out |= {f'{what} {q[0]}-{q[-1]}': some(q, names) for q in quarters}
    return out


@unittest.skipIf(on_cards.JOB is None, 'a host with cards')
class Alone(Found):
    def test_whole(self):
        """One card alone has no room to change the head, and all matrices take two minutes."""
        self.parts(4, 'nothing', 'head', 'everything')

    def test_attention(self):
        self.parts(2.4, 'kv', 'attention')

    def test_down(self):
        self.parts(2.4, 'down', 'out')

    def test_up(self):
        self.parts(2.4, 'up')

    def parts(self, minutes, *kinds):
        """On the eight short texts of the answers. kl: from what the cards say with all in 8 bits, so what they round themselves is not in
        it."""
        start, folder = time.monotonic(), HOME/'answers/found/alone'
        folder.mkdir(parents=True, exist_ok=True)
        todo = {name: matrices for name, matrices in parts_of(ours.OFFICIAL).items()
                if name.split()[0] in kinds and not (folder/f'{name}.npz').exists()}
        if not todo:
            return print('all parts are done')
        high, low = self.both()
        e, a = self.engine_of('high', high), dict(np.load(HOME/'answers/texts.npz'))
        texts = np.split(a['ids'], a['ends'][:-1])[:-1]
        logits, slowest = list(feed(e, texts)), 0
        base, first = [best_of(got) for got in logits], np.concatenate([got.argmax(-1) for got in logits])
        begin = logits[:-(-len(texts[0])//32)]
        for name, matrices in todo.items():
            now = time.monotonic()
            if now-start+1.3*slowest > 60*minutes:
                print('not done yet: run it again', flush=True)
                break
            refill(e.net, Mixed(high, low, matrices, wide=True), matrices)
            logits = list(feed(e, texts))
            refill(e.net, high, matrices)
            kl = np.concatenate([divergence(got, *b) for got, b in zip(logits, base, strict=True)])
            choice = np.concatenate([got.argmax(-1) for got in logits])
            size = sum(high.tiles(x).size-low.tiles(x).size for x in matrices)
            np.savez(folder/f'{name}.npz', kl=kl.astype('f'), same=choice == first, right=choice == a['top'][:len(choice), 0], bytes=size)
            slowest = max(slowest, time.monotonic()-now)
            print(json.dumps(dict(four_bits=name, kl=float(f'{kl.mean():.4g}'), same=round(float((choice == first).mean()), 4),
                                  right=round(float((choice == a['top'][:len(choice), 0]).mean()), 4), saves_gb=round(size/1e9, 3),
                                  s=round(time.monotonic()-now, 1))), flush=True)
        # Every matrix has its 8 bits again
        np.testing.assert_array_equal(np.concatenate(list(feed(e, texts[:1]))), np.concatenate(begin))


@unittest.skipIf(on_cards.JOB is None, 'a host with cards')
class Sets(Found):
    def test_standard(self):
        self.compare('standard', Weights(HOME/'standard'))

    def test_high(self):
        self.compare('high', Weights(HOME/'high'))

    def test_mixes(self):
        """mixes.json, beside the sets: {name: patterns of the matrices of `standard` that are in 8 bits}, each in its own format. A run of three
        minutes makes what is not there yet, and stops in time."""
        (high, low), start, slowest = self.both(), time.monotonic(), 0
        for name, wide in json.loads((HOME/'mixes.json').read_text()).items():
            now = time.monotonic()
            if (HOME/f'answers/found/{name}.npz').exists():
                continue
            if now-start+1.2*slowest > 60*2.4:
                return print('not done yet: run it again', flush=True)
            four = [x for x in low.tensors if low.format(x) != high.format(x) and not any(fnmatchcase(x, w) for w in wide)]
            size = sum((low if x in four else high).tiles(x).size for x in high.tensors if not x.startswith(('draft.', 'embed')))
            print(f'{name}: {size/1e9:.2f} GB beside the embedding and the drafts')
            self.compare(name, Mixed(high, low, four))
            self.doCleanups()                           # closes the cards for the next one
            slowest = max(slowest, time.monotonic()-now)


if __name__ == '__main__':
    unittest.main()
