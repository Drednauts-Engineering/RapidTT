"""The attention of a sequence has the same words in the only slot and in any of eight, alone in its step or with others, and in steps
of any width.

    cd "$(python3 -B tools/layout.py 1x2)" && tools/sim 2 -m unittest tests.test_v41_small_slots"""
from contextlib import closing
import unittest

import numpy as np

from rapidtt.spec import MODEL, STATE
from rapidtt.v41 import kv_plan, parallel
from rapidtt.v41.executor import SHORT, controls
from rapidtt.v41.kv_plan import LONG_CONTEXT
from tests import v41_small
from tests.kv_formats import bf16
from tests.test_v41_small_attention import PAST, Attention

HALVES = (0, 2, 3), (20, 21, 24)                        # layers of the first rank, and of the second if there is one
STARTS = 1, 40, 66, 101, 157, 300, 1100, 6000


def random(rng, rows):
    """Inputs of the attention and of its gates for so many positions."""
    return [rng.standard_normal((rows, k), 'f') for k in (MODEL.hidden, MODEL.streams_dim)]


class Slotted(Attention):
    def step(self, start, slots, inputs):
        """The same inputs for the rows of every slot."""
        n = self.rows//len(slots)
        x, h = [np.tile(a, (len(slots), 1)) for a in inputs]
        x = bf16(x)
        at = [p for _ in slots for p in range(start, start+n)]
        for group in self.groups:
            v41_small.write(group.g.ctrl, controls(at, np.repeat(slots, n).tolist(), LONG_CONTEXT))
            v41_small.write(group.x, x)
            v41_small.write(group.activation, (x.view('I') >> 16).astype('<u2'))
            v41_small.write(group.h, h)
        self.run()

    def result(self):
        """The output of the last layer's attention, the gates and all heads: {name: a number for each row or page}."""
        return {name: value for name, value in self.results()}


def offset(plane, slot):
    return slot*(plane.rows if plane.rows else plane.rows_of(kv_plan.SLOT_CONTEXT//plane.ratio))


def tiles(keys):
    """Rows of the learned index [n, 128] as BFP8 tiles, 32 rows in four of them."""
    faces = keys.reshape(-1, 2, 16, 4, 2, 16).transpose(0, 3, 1, 4, 2, 5).reshape(-1, 4, 16, 16)      # [tile, face, row, column]
    exponent = np.frexp(np.abs(faces).max(-1))[1]-1
    size = np.abs(faces)*np.exp2(6-exponent)[..., None]
    assert (size == size.round()).all() and size.max() < 128
    top = np.where(np.abs(faces).max(-1) > 0, exponent+127, 0).astype('B')
    return np.concatenate([top.reshape(-1, 64), (size.astype('B') | (faces < 0).astype('B') << 7).reshape(-1, 1024)], 1).view('I')


def numbers(words):
    """Such tiles as FP32."""
    raw = np.ascontiguousarray(words).view('B').reshape(-1, 1088)
    size = (raw[:, 64:] & 127).reshape(-1, 4, 16, 16)*np.exp2(raw[:, :64].reshape(-1, 4, 16, 1).astype('f')-127-6)
    return np.where(raw[:, 64:].reshape(-1, 4, 16, 16) >> 7, -size, size).reshape(len(raw), -1)


def begin(engines, slots):
    """The same past for all slots. The tiles of the index are those of the keys: a step builds some of them again."""
    for engine in engines:
        for g, plane, tensor in v41_small.planes(engine):
            data = v41_small.past(plane, PAST)
            if '.tiles.' in plane.name:
                keys = v41_small.past(STATE[plane.name.replace('tiles', 'keys')], PAST).view('f')
                data = tiles(keys)[np.arange(len(data)) % (len(keys)//8)]
            for slot in slots:
                v41_small.rows(g, tensor, offset(plane, slot), len(data), data)


def written(engine, slot, start, n):
    for g, plane, tensor in v41_small.planes(engine):
        if plane.rows:
            yield (g.card, plane.name), v41_small.rows(g, tensor, offset(plane, slot), plane.rows)
        else:
            per = plane.ratio*plane.panel[0]//plane.panel[1]
            first = max(0, start//per-plane.panel[1])
            yield (g.card, plane.name), v41_small.rows(g, tensor, offset(plane, slot)+first, n//per+3*plane.panel[1])


@v41_small.all_cards
class Slots(unittest.TestCase):
    def one(self, layers, rows, config, slots, solo):
        """What every start gives: the results of the step and the planes of each slot."""
        kv_plan.configure(*config)
        self.addCleanup(kv_plan.configure)
        rng, out = np.random.default_rng(rows), []
        with v41_small.ranks(layers) as engines:
            for engine in engines:
                engine.solo_slot = solo
                for role in 'attn_q_a.weight', 'attn_q_b.weight', 'attn_output_a.weight', 'attn_output_b.weight':
                    engine.storage.dev.load(*(f'blk.{layer}.{role}' for layer in layers))
            begin(engines, slots)
            for short in True, False:
                for engine in engines:
                    engine.small_index = short
                with closing(Slotted(engines, layers, rows*len(slots))) as attention:
                    for start in STARTS:
                        if (start < SHORT) == short:
                            attention.step(start, slots, random(rng, rows))
                            out.append((start, attention.result(), [dict(p for e in engines for p in written(e, s, start, rows)) for s in slots]))
        kv_plan.configure()
        return out

    def check(self, layers, rows, slots, solo):
        want = self.one(layers, rows, (), [0], False)
        got = self.one(layers, rows, (8, 1 << 17), slots, solo)
        for (start, a, planes), (_, b, others) in zip(want, got):
            for name, value in a.items():
                if name[1] in ('y', 'gates'):
                    for i, slot in enumerate(slots):
                        with self.subTest(start=start, name=name, slot=slot):
                            np.testing.assert_array_equal(b[name][i*rows:(i+1)*rows], value)
                elif len(slots) == 1:
                    with self.subTest(start=start, name=name):
                        np.testing.assert_array_equal(b[name], value)
            for slot, other in zip(slots, others):
                for name, value in planes[0].items():
                    with self.subTest(start=start, plane=name, slot=slot):
                        a, b = (numbers(x) if '.tiles.' in name[1] else x for x in (value, other[name]))
                        np.testing.assert_array_equal(v41_small.digest(b), v41_small.digest(a))


for _rows, _slots in (6, [5]), (8, [3]), (1, [0, 1, 2, 3, 4, 5, 6, 7]), (2, [6]), (6, [0]):
    for _half, _layers in enumerate(HALVES):
        setattr(Slots, f'test_{_rows}_rows_of_{len(_slots)}_from_{_slots[0]}_half_{_half}',
                lambda self, args=(_layers, _rows, _slots, len(_slots) == 1): self.check(*args))


# How the server and the single decoder cut texts of 64 and of 50 positions into steps, and the blocks behind them.
PLANS = {'eights': [8]*9, 'seven': [8]*7+[7, 1, 8], 'fifteen': [16, 16, 16, 15, 1, 6, 2], 'two': [16, 16, 16, 2, 6, 6, 8, 2],
         'six': [16, 16, 6, 6, 6, 6, 6, 6, 2, 2], 'ten': [16, 16, 10, 1, 6, 6, 6, 6, 2, 2, 1], 'five': [5]*13+[7]}


@v41_small.all_cards
class Widths(unittest.TestCase):
    def play(self, layers, config, slot, solo, plans):
        """{plan: (what the attention of every layer gives for each position, the planes behind the last one)}"""
        kv_plan.configure(*config)
        self.addCleanup(kv_plan.configure)
        rows, out, graphs = 72, {}, {}
        x, h = random(np.random.default_rng(1), rows)
        with v41_small.ranks(layers) as engines:
            for engine in engines:
                for role in 'attn_q_a.weight', 'attn_q_b.weight', 'attn_output_a.weight', 'attn_output_b.weight':
                    engine.storage.dev.load(*(f'blk.{layer}.{role}' for layer in layers))
                engine.small_index = True
            try:
                for name in plans:
                    begin(engines, [slot])
                    start, y = 0, {layer: [] for layer in layers}
                    for n in PLANS[name]:
                        if n not in graphs:
                            for engine in engines:          # Executor.step_key()
                                engine.solo_slot = solo and 2 <= n <= 6
                            graphs[n] = Slotted(engines, layers, n)
                        graphs[n].step(start, [slot], (x[start:start+n], h[start:start+n]))
                        for (layer, what), kept in ((at, v41_small.read(t)) for at, t in graphs[n].kept.items() if len(at) == 2):
                            if what == 'y':
                                y[layer].append(kept)
                        start += n
                    assert start == rows
                    out[name] = {k: np.concatenate(v) for k, v in y.items()}, {
                        (g.card, plane.name): v41_small.rows(g, tensor, offset(plane, slot), min(plane.rows or 1 << 30, max(4, plane.live(rows))))
                        for e in engines for g, plane, tensor in v41_small.planes(e) if plane.live(rows)}
            finally:
                for graph in graphs.values():
                    graph.close()
        kv_plan.configure()
        return out

    def check(self, layers, config, slot):
        want = self.play(layers, (), 0, False, ['eights'])['eights']
        for name, got in self.play(layers, config, slot, bool(config), PLANS).items():
            for layer, value in want[0].items():
                with self.subTest(plan=name, layer=layer):
                    bad = np.flatnonzero((got[0][layer] != value).any(1))
                    self.assertFalse(len(bad), f'positions {bad.tolist()}')
            for at, value in want[1].items():
                with self.subTest(plan=name, plane=at):
                    a, b = (numbers(x) if '.tiles.' in at[1] else x for x in (value, got[1][at]))
                    bad = np.flatnonzero((a != b).any(1))
                    self.assertFalse(len(bad), f'rows {bad.tolist()}')


for _half, _layers in enumerate(HALVES):
    for _config, _slot in ((), 0), ((8, 1 << 17), 0), ((8, 1 << 17), 5):
        setattr(Widths, f'test_{_config[0] if _config else 1}_slots_{_slot}_half_{_half}',
                lambda self, args=(_layers, _config, _slot): self.check(*args))
