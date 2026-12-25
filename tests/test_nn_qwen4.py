"""The graph of Qwen4 (nets/qwen4.py) as a small model with random weights, against the whole model in NumPy (tests/reference/qwen4.py):
tools/sim 1 -m unittest tests.test_nn_qwen4"""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rapidtt.nets.ngrams import NGrams
from rapidtt.nn.rows import Rows, Run
from rapidtt.spec import CONFIG
from rapidtt.spec.precision import load
from tests.on_cards import cards, soil
from tests.qwen4_plain import PAGE, Both, graph, read
from tests.reference.qwen4 import Model, Set, toy, write_set
from tests.test_nn_gated import bf16, off


KERNELS = 'Delta', 'Lookup', 'Router', 'Experts', 'Head'


def packed(x):
    """The nearest number of BF16, of two the larger one, as the packer makes it of FP32."""
    return ((np.ascontiguousarray(x, '<f4').view('<u4')+0x8000) & 0xffff0000).view('<f4')


# What the draft layer reads behind a chunk is off by as much as the streams that this leaves: 6 % in this small model (test_left). Behind steps it is 2 %.
BEHIND = 8e-2


class Graph(unittest.TestCase):
    def small(self, own, chunks=0, **options):
        """Cards, the class of the net, the weights on the disk, and the model in NumPy. own: the parts that are those of rapidtt/nn. The
        others are stand-ins. chunks: rows of a chunk, but a card has 64 at least. options: of the cards."""
        from rapidtt.nn.weights import Weights
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))/'set'
        spec, exact = toy()
        write_set(folder, exact, load(CONFIG/'precision/qwen4-35b-a3b/standard.json', spec))
        model = Model(Set(folder, folder), spec)
        table = NGrams(folder, model.hash)
        self.addCleanup(table.close)
        mesh = cards(**options)
        self.addCleanup(mesh.close)
        soil(mesh)
        # The stand-ins have no draft, and no weights on the cards that the memory could bring.
        more = dict(block=4) if 'Lookup' in own else dict(block=0, brought=0)
        return mesh, graph(own)(spec, table, chunks=(max(chunks, 64*mesh.n),) if chunks else (), together=2, **more), Weights(folder), model

    def steps(self, *own):
        mesh, net, weights, model = self.small(own)
        both, rng = Both(self, mesh, net, weights, model), np.random.default_rng(1)

        def some(n):
            return rng.integers(0, model.spec.vocab, n)
        both.step(8, (0, 0, some(5)), (2, 0, some(3)))
        both.step(1, (0, 5, some(1)))
        both.step(16, (0, 6, some(2)), (2, 3, some(9)))
        both.step(32, (2, 12, some(18)), (0, 8, some(9)), (1, 0, some(4)))

    def test_stand_ins(self):
        self.steps()

    def test_kernels(self):
        self.steps(*KERNELS)

    def test_draft(self):
        """The proposals of the draft layer behind some steps, one of which takes rows back."""
        mesh, net, weights, model = self.small(KERNELS)
        both, rng = Both(self, mesh, net, weights, model), np.random.default_rng(4)

        def some(n):
            return rng.integers(0, model.spec.vocab, n)
        both.step(8, (0, 0, some(5)), (2, 0, some(1)))
        n = both.draft(2, (0, some(1)[0]), (2, some(1)[0]))
        both.step(16, (2, 1, some(3)), (0, 5, some(6)), (1, 0, some(5)))
        both.step(32, (2, 4, some(9)), (0, 11, some(6)), (1, 5, some(4)))
        n += both.draft(4, *((slot, some(1)[0]) for slot in (1, 0, 2)))
        both.step(1, (1, 9, some(1)))
        n += both.draft(1, (1, some(1)[0]))
        both.step(8, (0, 0, some(3)), (1, 0, some(2)), (2, 0, some(2)))
        n += both.draft(8, *((slot, some(1)[0]) for slot in (0, 1, 2)))
        both.step(16, (0, 3, some(4)), (1, 2, some(2)), (2, 2, some(5)))
        n += both.draft(8, *((slot, some(1)[0]) for slot in (2, 0, 1)))
        self.assertGreater(n, 12)

    def test_chunks(self):
        """Chunks, and what goes on behind them: steps, drafts and other chunks."""
        mesh, net, weights, model = self.small(KERNELS, chunks=128)
        both, rng, most = Both(self, mesh, net, weights, model), np.random.default_rng(6), net.chunks[0]

        def some(n):
            return rng.integers(0, model.spec.vocab, n)
        both.chunk(most, 0, 0, some(most), after=int(some(1)[0]))
        both.step(8, (0, most, some(5)))
        both.chunk(most, 2, 0, some(70))
        both.draft(2, (0, some(1)[0]), (2, some(1)[0]), end=BEHIND)
        both.step(32, (2, 70, some(26)), (0, most+5, some(3)))
        both.chunk(most, 2, 96, some(40), after=int(some(1)[0]))
        both.step(1, (2, 136, some(1)))
        both.draft(1, (2, some(1)[0]), end=BEHIND)
        both.chunk(most, 1, 0, some(most), own=True)
        both.step(32, (1, most, some(20)))
        both.chunk(most, 0, 0, some(50), own=True)

    def test_left(self):
        """A chunk leaves for steps and drafts what steps would have left: K and V of the trunk and of the draft layer, and the streams that this one
        goes on with. Not to the last bit, for a chunk has BFP8 where a step has BF16. The row in the middle counts: the cards can take another
        expert than the reference, of two that are as good, and then some rows have other numbers."""
        mesh, net, weights, model = self.small(KERNELS, chunks=128)
        both, n, rng = Both(self, mesh, net, weights, model), 70, np.random.default_rng(9)
        text = rng.integers(0, model.spec.vocab, n+1)
        for at in range(0, n, 32):
            both.step(32, (0, at, text[at:min(at+32, n)]))
        both.chunk(net.chunks[0], 2, 0, text[:n], after=int(text[n]))
        both.step(1, (0, n, text[n:]))                      # The draft layer lags a row behind the trunk.
        planes, pages = both.state.planes, both.state.pages
        for name in 'keys.2', 'values.2', 'draft.keys.0', 'draft.values.0':
            b = np.ascontiguousarray(mesh.read(planes[name])[0]).view(np.uint8).reshape(-1, 1088)          # four positions each: nn_lookup_write.hpp
            size = 2.**(b[:, :64].reshape(-1, 16, 4).swapaxes(1, 2).astype(int).clip(0, 200)-133)
            m = b[:, 64:].reshape(-1, 16, 4, 16).swapaxes(1, 2)
            a = ((m & 127)*np.where(m & 128, -1, 1)*size[..., None]).reshape(pages, PAGE//4, -1, 4, 256).swapaxes(2, 3).reshape(pages, PAGE, -1)
            want, got = (a[both.pages[slot, 0], :n] for slot in (0, 2))
            self.near(name, got, want)
        rings = mesh.read(planes['draft.hidden'])[0].reshape(3, -1, 64*4*16)
        want, got = ((np.ascontiguousarray(rings[slot]).view('<u2').astype('<u4') << 16).view('<f4').reshape(-1, 64, 128).swapaxes(0, 1) for slot in (0, 2))
        last = np.arange((n-1)//32*32-1, n) % 64            # the last tile of the chunk, and the row before it
        self.near('draft.hidden', got[last].reshape(len(last), -1), want[last].reshape(len(last), -1))

    def near(self, name, got, want):
        error = np.array([off(g, w) for g, w in zip(got, want)])
        print(f'{name}: behind a chunk the rows are off by {np.median(error):.1e} from those behind steps, {error.max():.1e} at most', flush=True)
        self.assertLess(np.median(error), .1, name)

    def test_back(self):
        """A sequence goes on at the beginning of the last tile of a chunk, or behind one of its rows. So does a copy of it in another slot."""
        mesh, net, weights, model = self.small(KERNELS, chunks=128)
        both, rng, most = Both(self, mesh, net, weights, model), np.random.default_rng(7), net.chunks[0]

        def some(n):
            return rng.integers(0, model.spec.vocab, n)
        both.chunk(most, 0, 0, some(most))
        both.copy(0, 2)
        both.step(8, (0, most-32, some(5)), (2, most-11, some(3)))
        both.draft(2, (0, some(1)[0]), (2, some(1)[0]), end=BEHIND)
        both.chunk(most, 1, 0, some(70))
        both.copy(1, 2)
        both.chunk(most, 1, 64, some(90), after=int(some(1)[0]))
        both.step(32, (2, 69, some(9)), (1, 154, some(2)))
        both.draft(2, (1, some(1)[0]), (2, some(1)[0]), end=BEHIND)

    def test_company(self):
        """A sequence gets the same bits beside others as alone, behind a chunk of its text, where the lists of the sparse attention are long and the index
        begins to choose. If not, the first part that gives others is named, and how far off it is."""
        chunk = 256
        mesh, net, weights, model = self.small(KERNELS, chunks=chunk)
        both, rng = Both(self, mesh, net, weights, model), np.random.default_rng(8)
        texts = [rng.integers(0, model.spec.vocab, chunk+60).tolist() for _ in range(3)]

        def go(rows, runs):
            """runs: (slot, position of the first row, tokens, the token behind them)"""
            some = [Run(slot, start, tokens, texts[slot][:start+len(tokens)], after=after) for slot, start, tokens, after in runs]
            both.net.send(rows, some)
            return rows

        def play(plan):
            """plan: (rows of the program, rows of sequence 0, those of 1 before it, those of 2 behind it) for every step. What the rows of 0 are."""
            many, at, seen = both.rows.setdefault(chunk, Rows(mesh, chunk)), [chunk]*3, []
            for slot in range(3) if any(before+behind for _, _, before, behind in plan) else [0]:
                for _ in both.net.prefill(go(many, [(slot, 0, texts[slot][:chunk], texts[slot][chunk])])):
                    pass
            for most, own, before, behind in plan:
                runs = []
                for slot, n in (1, before), (0, own), (2, behind):
                    if n:
                        runs.append((slot, at[slot], texts[slot][at[slot]:at[slot]+n], None))
                        at[slot] += n
                x = read(mesh, both.net.step(go(both.rows[most], runs)))[0]
                seen.append({name: made[before:before+own] for name, made in [*both.watch.seen.items(), ('the end_y', x)] if name[-2:] in ('_x', '_y')})
            return {name: np.concatenate([step[name] for step in seen]) for name in seen[0]}
        alone = play([(8, 5, 0, 0), (1, 1, 0, 0), (1, 1, 0, 0), (32, 10, 0, 0), (8, 4, 0, 0), (1, 1, 0, 0)])
        beside = play([(8, 5, 3, 0), (8, 1, 0, 4), (8, 1, 2, 5), (32, 10, 12, 0), (8, 4, 1, 3), (8, 1, 1, 6)])
        other = [f'{name} by {off(beside[name], x):.1e}' for name, x in alone.items() if not np.array_equal(x, beside[name])]
        print(f'beside others {len(other)} of {len(alone)} are not the same: {", ".join(other)}' if other else
              f'beside others the same bits in {len(alone["the end_y"])} rows, {len(alone)} times each', flush=True)
        self.assertFalse(other)

    def test_engine(self):
        """What the engine has recorded gives the same as the programs one by one, to the last bit: sequences side by side, and alone. The programs
        give logits in BF16, the engine has all of their digits."""
        from rapidtt.engine import Sequence as Text
        from rapidtt.link import Alone
        from rapidtt.nn.engine import StepEngine
        from rapidtt.nn.link import MeshLink
        mesh, net, weights, model = self.small(KERNELS, trace_bytes=64 << 20)
        both, rng, want = Both(self, mesh, net, weights, model), np.random.default_rng(2), []
        texts, done, steps = [rng.integers(0, model.spec.vocab, n).tolist() for n in (60, 50)], [0, 0], []
        for most, *counts in (32, 20, 12), (8, 5, 3), (1, 1, 0), (1, 0, 1), (8, 4, 4), (8, 0, 8), (32, 30, 0), (32, 0, 22):
            steps.append([(i, done[i], texts[i][done[i]:done[i]+n]) for i, n in enumerate(counts) if n])
            want.append(both.step(most, *steps[-1]))
            done = [a+n for a, n in zip(done, counts)]
        here = both.here
        del both
        soil(mesh, 1)
        link = MeshLink(mesh, None, None) if mesh.hosts > 1 else Alone()
        engine, sequences = StepEngine(mesh, link, net, weights, slots=3, pool_tokens=4*PAGE), [Text() for _ in texts]
        self.addCleanup(engine.close)
        engine.reserve(sequences)
        for s, text in zip(sequences, texts):
            engine.paged_kv.allocate_for_slot(engine.slots[s], len(text))
        for step, right in zip(steps, want):
            logits = engine.run([sequences[i] for i, _, _ in step], [tokens for _, _, tokens in step], True, full=True)
            np.testing.assert_array_equal(packed(logits)[:, here], right)
            np.testing.assert_array_equal(np.take_along_axis(logits, np.array(engine.last_ids)[:, None], 1)[:, 0], logits.max(1))


if __name__ == '__main__':
    unittest.main()
