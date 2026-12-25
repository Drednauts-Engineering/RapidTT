"""Stand-ins for the parts of rapidtt/nn that Qwen4 is made of: NumPy on the host computes them (tests/qwen4_reference.py). With them the graph
can run before all kernels are there, and a kernel can be tried in the whole model by itself. Nothing here can be recorded.

    net = graph(own=('Delta',))(spec, table)(cards, weights, state)      # own: the parts that are those of rapidtt/nn
"""
from collections import namedtuple
from contextlib import ExitStack
from copy import deepcopy
import importlib
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from rapidtt.nn.cards import FORMATS
from rapidtt.nn.engine import State
from rapidtt.nn.rows import NONE, Rows, Run, everywhere, line
from tests import qwen4_reference as reference
from tests.reference.qwen4 import Sequence
from tests.test_nn_gated import bf16, off

PAGE = 4096


# ---- to and from the cards ---------------------------------------------------------------------------------------------------
def read(cards, x):
    """The numbers of a line on every card of this host [cards, rows of the tile, columns]."""
    tt = cards.tt
    parts = x.cpu().to(tt.ROW_MAJOR_LAYOUT).host_buffer()
    out = [np.asarray(parts.get_shard(tt.MeshCoordinate(*divmod(i, cards.shape[1]))).__array__()) for i in range(cards.first, cards.first+cards.per_host)]
    return np.stack([a.view('<f4') if x.dtype == tt.float32 else (a.view('<u2').astype('<u4') << 16).view('<f4') for a in out]).reshape(
        cards.per_host, x.shape[-2], x.shape[-1])


def put(cards, a, memory=None):
    """a [cards of this host, rows of the tile, columns], in BF16: as a line."""
    tt, (_, rows, width) = cards.tt, a.shape
    mine = [tt.Tensor(np.array(bf16(p)[None, None], order='C'), tt.bfloat16, layout=tt.TILE_LAYOUT, tile=tt.Tile((rows, 32))) for p in a]
    whole = tt.from_host_shards([mine[(i-cards.first) % cards.per_host] for i in range(cards.n)], tt.MeshShape(*cards.shape))
    return whole.to(cards.mesh, memory or line(cards, width, rows))


def part_of_sum(cards, y):
    """y [rows, columns] as something that all cards have a part of: the first one has all."""
    return put(cards, np.stack([y if i == 0 else np.zeros_like(y) for i in range(cards.first, cards.first+cards.per_host)]))


def runs(rows):
    """(slot, position of the first row, its rows as a slice) of every run, as the table on the cards says it."""
    position, slot, first = (rows.words[rows.at[f]:][:int(rows.words[0])].tolist() for f in ('position', 'slot', 'first'))
    return [(slot[a], position[a], slice(a, a+first.count(a))) for a in sorted(set(first))]


# ---- parts -------------------------------------------------------------------------------------------------------------------
class Mixer:
    """Of any kind: what a slot has kept before every row that its last step can be cut at. loose, gives: how exact a real part has to be."""
    def __init__(self, cards, weights, name, shape, state, loose=False, gives=None):
        self.cards, self.shape, self.slots = cards, shape, {}
        self.w = {m: weights.values(f'{name}.{m}').astype('d') for m in self.names if f'{name}.{m}' in weights.tensors}

    def step(self, x, rows):
        x = read(self.cards, x)[0].astype('d')
        y = np.zeros_like(x)
        for slot, position, at in runs(rows):
            states = self.slots.setdefault(slot, {}) if position else self.slots.setdefault(slot, {}) and {}
            state = states[position] if position else self.fresh(self.shape)
            self.slots[slot] = kept = {}
            for i, r in enumerate(range(at.start, at.stop)):
                y[r], state = self.row(x[r:r+1], dict(state))
                kept[position+i+1] = state
        return part_of_sum(self.cards, y)


class Delta(Mixer):
    names, fresh = ('q', 'k', 'v', 'z', 'a', 'b', 'taps', 'decay', 'norm', 'out'), staticmethod(reference.fresh_delta)

    def row(self, x, state):
        w = dict(self.w, **{'in': np.concatenate([self.w[m] for m in 'qkvzab'], 1)})
        return reference.delta(self.shape, x, w, state), state


class Lookup(Mixer):
    names, fresh = ('q', 'kv', 'iq', 'ik', 'share', 'out', 'q_norm', 'k_norm', 'iq_norm', 'ik_norm'), staticmethod(reference.fresh_lookup)

    def row(self, x, state):
        return reference.lookup(self.shape, x, self.w, state)[0], state


Chosen = namedtuple('Chosen', 'ids weights shared')         # [rows of the step, experts of each], and the weight of the shared one


class Router:
    def __init__(self, cards, weights, name, shape):
        self.cards, self.shape, self.matrix = cards, shape, weights.values(name+'.router').astype('d')

    def step(self, x, rows, experts):
        x = read(self.cards, x)[0][:int(rows.words[0])].astype('d')
        return Chosen(*reference.route(self.shape, x, dict(router=self.matrix[:, :self.shape.experts])),
                      reference.sigmoid(x @ self.matrix[:, self.shape.experts:]))


class Experts:
    def __init__(self, cards, weights, name, shape, shared=None):
        self.cards, self.shape = cards, shape
        self.up, self.down = (weights.values(f'{name}.{m}').reshape(shape.experts, -1, weights.shape(f'{name}.{m}')[1]) for m in ('up', 'down'))
        self.shared = [weights.values(f'{shared}.{m}') for m in ('up', 'down')]

    def step(self, z, chosen, rows):
        z, s = read(self.cards, z)[0].astype('d'), self.shape
        y, n = np.zeros_like(z), len(chosen.ids)
        y[:n] = reference.experts(s, z[:n], chosen.ids, chosen.weights, dict(up=self.up, down=self.down))
        y[:n] += chosen.shared*reference.feed(z[:n], *self.shared, s.activation, s.gated)
        return part_of_sum(self.cards, y)


class Head:
    def __init__(self, cards, weights, name):
        self.cards, self.matrix = cards, weights.values(name)
        self.words = self.matrix.shape[1]

    def step(self, x):
        return read(self.cards, x)[0] @ self.matrix

    def _from_line(self, y):
        return y

    def pick(self, x):
        return self.step(x).argmax(-1)


# ---- what the parts of a graph do ----------------------------------------------------------------------------------------------
class Watch:
    """What goes into the parts of a net and comes out of them in a step, by the names of the notes in reference/qwen4.py. Of the experts it
    keeps {expert: weight} for every row. All of it is read from the cards, so no step can be recorded any more."""
    def __init__(self, net, cards):
        self.cards, self.seen = cards, {}
        for l, layer in enumerate(net.layers):
            for name, part in (('mixer', layer.mixer), ('moe', layer.experts)):
                part.step = self._values(f'layers.{l}.{name}', part.step)
            layer.router.step = self._chosen(f'layers.{l}.experts', layer.router.step, layer.router.shape.experts)

    def _values(self, name, step):
        def watched(x, *rest):
            self.seen[name+'_x'] = read(self.cards, x)[0]
            y = step(x, *rest)
            self.seen[name+'_y'] = read(self.cards, y).sum(0)               # every card has a part of it
            return y
        return watched

    def _chosen(self, name, step, experts):
        def watched(x, rows, places):
            chosen = step(x, rows, places)
            self.seen[name] = choices(self.cards, chosen, rows, experts)
            return chosen
        return watched


def choices(cards, chosen, rows, experts):
    """{expert: weight} for every row that is there, from what a router gives. experts: how many there are."""
    if isinstance(chosen, Chosen):
        return [dict(zip(ids, weights)) for ids, weights in zip(chosen.ids.tolist(), chosen.weights.tolist())]
    part = chosen.cpu().host_buffer().get_shard(cards.tt.MeshCoordinate(*divmod(cards.first, cards.shape[1])))
    words = np.asarray(part.__array__()).view('<u4').reshape(-1)            # the table of kernels/nn_experts.hpp
    table = words[4:4+int(words[0])*(4+rows.most)].reshape(-1, 4+rows.most)
    table = table[table[:, 1] < experts]                # without the one that all rows use
    weights = np.ascontiguousarray(table[:, 4:]).view('<f4')
    return [{int(e): float(w) for e, w in zip(table[:, 1], weights[:, r]) if w} for r in range(int(rows.words[0]))]


class Both:
    """A net on the cards and the same model in NumPy side by side: every part of every step has to give the same."""
    def __init__(self, test, cards, net, weights, model, slots=3):
        """net: its class. model: tests.reference.qwen4.Model with the weights of the set."""
        self.test, self.cards, self.model, self.notes = test, cards, model, {}
        model.note = lambda name, value: self.notes.setdefault(name, []).append(value)
        self.state = state = State(cards, slots, slots+1, 4*PAGE)
        self.pages = pages = np.full((slots, state.table.shape[-1]//slots), NONE, '<u4')
        pages[:, 0] = (np.arange(slots)+2) % (slots+1)      # every slot has one, and none that of another
        everywhere(cards, pages.ravel(), state.table)
        self.net, self.rows = net(cards, weights, state), {n: Rows(cards, n) for n in (1, 8, 16, 32)}
        self.net.extra(1 << 40)                             # copies for the chunks on several cards, as with an engine that has room for them
        self.watch = Watch(self.net, cards)
        self.routers = [model.w(f'layers.{l}.moe.router')[:, :-1] for l in range(len(model.spec.layers))]
        self.texts, self.sequences, self.streams, self.others = {}, {}, {}, set()      # of every slot. others: see step()
        self.rough = set()                              # the slots that a chunk has read something into
        self.tiles = {}                                 # of a chunk: the beginning of its last tile, and the sequence there

    def _go_to(self, slot, start):
        """The sequence goes on at this position: at the beginning of the last tile of a chunk, or behind some row of it."""
        text = self.texts[slot][:start]
        if len(text) == len(self.texts[slot]):
            return
        first, sequence = self.tiles[slot]
        self.texts[slot], self.sequences[slot], self.streams[slot] = text, deepcopy(sequence), [np.concatenate(self.streams[slot])[:start]]
        if start > first:
            self.model([self.sequences[slot]], [text[first:]])

    def copy(self, source, target):
        """All that is kept for a slot, over the memory of the host to another one."""
        from rapidtt.nn.copies import Copies
        copies = Copies(self.cards, self.state, self.net.planes())
        copies.restore(copies.save(source, [int(self.pages[source, 0])]), target, [int(self.pages[target, 0])])
        for of in self.texts, self.sequences, self.streams, self.tiles:
            of[target] = deepcopy(of[source])
        for of in self.others, self.rough:
            (of.add if source in of else of.discard)(target)

    def step(self, most, *runs, part=None, end=None):
        """runs: (slot, position of the first row, tokens). part, end: how far a row may be off, behind a part and at the end. What a chunk
        leaves has the rounding of BFP8 in it, so the rows behind one may be off by more. Returns the logits of the cards of this host: those of
        the words `here`."""
        test, model, notes, some, want = self.test, self.model, self.notes, [], []
        for slot, start, _ in runs:
            if start:
                self._go_to(slot, start)
        notes.clear()
        for slot, start, tokens in runs:
            if not start:
                self.texts[slot], self.sequences[slot], self.streams[slot] = [], Sequence(model), []
                self.others.discard(slot)
                self.rough.discard(slot)
            self.texts[slot] += np.asarray(tokens).tolist()
            some.append(Run(slot, start, self.texts[slot][start:], self.texts[slot]))
            self.streams[slot].append(model([self.sequences[slot]], [self.texts[slot][start:]]))
            want.append(model.read(self.streams[slot][-1]))
        rows, want, notes = self.rows[most], np.concatenate(want), {name: np.concatenate(value) for name, value in notes.items()}
        self.net.send(rows, some)
        x = self.net.step(rows)
        error = np.array([off(g, w) for g, w in zip(read(self.cards, x)[0], want)])
        logits, best, whole, self.here = self.net.logits(x), self.net.pick(x), model.logits(want), slice(None)
        self.net.behind()
        if not isinstance(logits, np.ndarray):              # they are those of the stand-in otherwise
            parts, first = read(self.cards, logits), self.cards.first
            self.here = slice(first*parts.shape[2], (first+len(parts))*parts.shape[2])
            logits, best = np.concatenate(parts, 1), self.cards.read(best)[0].ravel()
        right, words = whole[:, self.here], np.arange(whole.shape[1])[self.here]
        logits, best = logits[:len(want), :len(words)], best[:len(want)].astype(int)

        # Where the cards choose another expert than the reference, the two have to be as good as each other but for the rounding. From that
        # layer on the row, and all behind it in its sequence, have other numbers.
        until, ties, wrong, r = [], [], [], 0
        for slot, _, tokens in runs:
            last = -1 if slot in self.others else len(self.routers)
            for r in range(r, r+len(tokens)):
                for l, router in enumerate(self.routers):
                    ids, mine = set(notes[f'layers.{l}.experts'][r].tolist()), set(self.watch.seen[f'layers.{l}.experts'][r])
                    if mine != ids:
                        self.others.add(slot)
                        if l < last:
                            score = notes[f'layers.{l}.moe_x'][r] @ router
                            gap = (min(score[list(ids-mine)])-max(score[list(mine-ids)], default=-np.inf))/score.std()
                            last = l
                            (ties if gap < .05 else wrong).append(f'row {r}, layer {l}: {mine-ids} for {ids-mine}, {gap:.4f} deviations apart')
                until.append(last)
            r += 1
        until, rough = np.array(until), any(slot in self.rough for slot, _, _ in runs)
        part, end = part or (.08 if rough else .05), end or (.04 if rough else .02)
        same = until == len(self.routers)
        print(f'{most} rows, {len(want)} of them used, {same.sum()} with the experts of the reference: x {error[same].max(initial=0):.1e} at most, '
              f'logits {off(logits[same], right[same]) if same.any() else 0:.1e}. The others: x {np.sort(error[~same])[::-1].round(3)}',
              *ties, *wrong, sep='\n  ')
        worst, middle = {}, []
        for name, made in self.watch.seen.items():
            if name[-2:] in ('_x', '_y'):
                _, l, kind = name.split('.')
                there = np.array([off(g, w) for g, w in zip(made, notes[name])])
                fair = until > int(l) if kind == 'moe_y' else until >= int(l)
                worst[kind] = max(worst.get(kind, (0, '')), (there[fair].max(initial=0), l))
                if kind == 'mixer_x' and fair.any():
                    middle.append((int(l), np.median(there[fair])))
                bad = np.flatnonzero(~(there < part) & fair)
                test.assertFalse(len(bad), f'{name}: rows {bad} are off by {there[bad]}')
        print('  the worst rows of a part:', ', '.join(f'{kind} {e:.1e} in layer {l}' for kind, (e, l) in worst.items()), flush=True)
        if len(self.routers) > 8:                           # how it goes on: the row in the middle, of those with the same experts so far
            print('  what the mixer reads is off by', *(f'{l}: {m:.1e},' for l, m in middle if l % 4 == 0), flush=True)
        test.assertFalse(wrong)
        # The choice is made in FP32, the logits here are in BF16: some can be equal.
        mine = np.isin(best, words)
        np.testing.assert_array_equal(logits[mine, best[mine]-words[0]], logits[mine].max(1))
        if same.any():
            test.assertLess(max(error[same].max(), off(logits[same], right[same])), end)
        sure = np.diff(np.sort(whole)[:, -2:])[:, 0] > .1*whole.std()
        test.assertTrue((best == whole.argmax(-1))[same & sure].all())
        return logits

    def chunk(self, most, slot, start, tokens, after=None, own=False, middle=3.5e-2, end=7e-2):
        """Rows of one sequence. after: the token behind them. own: the cards choose the experts and compute them. Then a row where two are as
        good as each other can be far off, and so can those behind it. Otherwise the reference computes them from what the cards have for
        them, and takes those that it has chosen for its own numbers. That x and y are in BFP8 is half of the error. middle, end: how far the
        row in the middle and the worst one may be off."""
        net, model, notes, tt = self.net, self.model, self.notes, self.cards.tt
        if start:
            self._go_to(slot, start)
        notes.clear()
        if not start:
            self.texts[slot], self.sequences[slot], self.streams[slot] = [], Sequence(model), []
            self.others.discard(slot)
        self.rough.add(slot)
        tokens = np.asarray(tokens).tolist()
        self.texts[slot] += tokens
        n, rows, choices_ = len(tokens), self.rows.get(most) or Rows(self.cards, most), {}
        top = (n-1)//32*32
        parts = [model([self.sequences[slot]], [tokens[:top]])] if top else []
        self.tiles[slot] = start+top, deepcopy(self.sequences[slot])
        self.streams[slot].append(np.concatenate([*parts, model([self.sequences[slot]], [tokens[top:]])]))
        self.rows[most] = rows
        run = Run(slot, start, tokens, self.texts[slot], after=after)
        net.send(rows, [run])
        for l in range(len(net.layers)):
            choices_[l] = tuple(np.concatenate(notes[f'layers.{l}.{what}']) for what in ('experts', 'weights'))

        def experts(l):
            def compute(z, chosen, rows, out):
                y = np.zeros((self.cards.per_host, 1, 1, most, z.shape[-1]), 'f')
                if not self.cards.first:                    # the first card has all of the sum
                    x = self.cards.read(z)[0].reshape(most, -1)[:n]
                    with patch.object(reference, 'route', lambda *args: choices_[l]):
                        y[0, 0, 0, :n] = model.experts(f'layers.{l}', model.shapes[l][1], x)
                mine = [tt.Tensor(np.array(bf16(p), order='C'), tt.bfloat16, layout=tt.TILE_LAYOUT) for p in y]
                y = tt.from_host_shards([mine[(i-self.cards.first) % self.cards.per_host] for i in range(self.cards.n)], tt.MeshShape(*self.cards.shape))
                return tt.typecast(y.to(self.cards.mesh, tt.DRAM_MEMORY_CONFIG), getattr(tt, FORMATS[out]))
            return compute
        behind = []

        def drafted(room, y, *more, chunk=net.drafts and net.drafts.chunk):
            chunk(room, y, *more)
            behind.append((room, y))
        if own:
            self.others.add(slot)
        with ExitStack() as those:
            if net.drafts:
                those.enter_context(patch.object(net.drafts, 'chunk', drafted))
            for l, layer in enumerate(net.layers) if not own else ():
                those.enter_context(patch.object(layer.router, 'chunk', lambda x, rows, whole: (self.cards.gather(x, 2), None)))
                those.enter_context(patch.object(layer.experts, 'chunk', experts(l)))
            pieces = sum(1 for _ in net.prefill(rows))+1
        # What the head reads of the last row, as the step that the scheduler does not need then
        one = self.rows[8] = self.rows.get(8) or Rows(self.cards, 8)
        one.send([Run(slot, start+n-1, tokens[-1:], self.texts[slot])])
        head = off(read(self.cards, net.tail(one, rows))[0][0], model.read(self.streams[slot][-1])[-1])
        for room, y in behind:                          # for the comparison: nobody else reads these streams
            net.gates.pass_on(room, y, None)
        got = self.cards.read(self.cards.gather(net.rooms[most].streams, 2))[0][0].swapaxes(0, 1)[:n]
        error = np.array([off(g, w) for g, w in zip(got, self.streams[slot][-1])])
        print(f'a chunk of {n} rows of {most}, slot {slot} at {start}, in {pieces} pieces: the streams are off by {np.median(error):.1e}, '
              f'{error.max():.1e} at most, {error[-1]:.1e} in the last row, and what the head reads of it by {head:.1e}', flush=True)
        # Where the cards have taken another expert, of two that are as good, the rows have other numbers from there on, and in this small model most have.
        self.test.assertLess(np.median(error), .1 if slot in self.others else middle)
        if slot not in self.others:
            self.test.assertLess(max(error.max(), head), end)

    def draft(self, most, *entries, depth=4, end=4e-2):
        """entries: (slot, the token that comes next). What the draft layer proposes, and what it has read at the end each time, up to where it
        takes another expert than the reference."""
        net, model, read_, route, mine, ids = self.net, self.model, self.model.read, reference.route, [], []
        rows = self.rows[most] = self.rows.get(most) or Rows(self.cards, most)
        rows.send([Run(slot, len(self.texts[slot]), [token]) for slot, token in entries])
        head, router, choose = net.drafts.head, net.drafts.layer.router, net.drafts.layer.router.step

        def chosen(x, at, places):
            table = choose(x, at, places)
            ids.append(choices(self.cards, table, rows, router.shape.experts))
            return table
        with patch.object(net.drafts, 'head', SimpleNamespace(pick=lambda x: mine.append(read(self.cards, x)[0]) or head.pick(x))), \
                patch.object(router, 'step', chosen):
            found = self.cards.read(net.draft(rows, depth))[0].reshape(-1, depth)[:len(entries)]
        errors, equal, ties = [], [], 0
        for i, (slot, token) in enumerate(entries):
            streams, seen, theirs = np.concatenate(self.streams[slot]), [], []

            def routed(*args):
                made = route(*args)
                theirs.append(set(made[0][-1].tolist()))
                return made
            with patch.object(model, 'read', lambda h, name='read': seen.append(read_(h, name)) or seen[-1]), patch.object(reference, 'route', routed):
                right = model.proposals([[*self.texts[slot], token]], np.concatenate([streams, streams[-1:]]), depth)[-1]
            for d in range(depth) if slot not in self.others else ():
                if set(ids[d][i]) != theirs[d]:
                    ties += 1
                    break
                errors.append(off(mine[d][i], seen[d][-1]))
                logits, same = seen[d][-1] @ model.w('draft.head'), found[i, d] == right[d]
                if same or np.diff(np.sort(logits)[-2:])[0] > .1*logits.std():      # or else nobody can be sure, as in step()
                    equal.append(same)
                if not same:                            # it goes on from its own proposals
                    break
        print(f'{most} drafts of {depth}, {len(entries)} used, {ties} with another expert somewhere: what they read is off by '
              f'{np.sort(errors)[::-1].round(4)}, {sum(equal)} of {len(equal)} proposals the same', flush=True)
        self.test.assertLess(max(errors, default=0), end)
        self.test.assertGreaterEqual(sum(equal), .75*len(equal))
        return len(equal)


# ---- a graph on these parts ----------------------------------------------------------------------------------------------------
def graph(own=()):
    """rapidtt.nets.qwen4.Qwen4.of with the parts of this file. own: names of those that it takes from rapidtt/nn instead."""
    from rapidtt.nets import qwen4
    with ExitStack() as those:
        for part in (Delta, Lookup, Router, Experts, Head):
            if part.__name__ not in own:
                module = 'moe' if part in (Router, Experts) else part.__name__.lower()
                those.enter_context(patch.object(importlib.import_module('rapidtt.nn.'+module), part.__name__, part))
        return importlib.reload(qwen4).Qwen4.of
