"""What must hold for the cards of nn/cards.py, for any number of them. test_nn_cards.py runs it on one host."""
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from rapidtt.nn.cards import FORMATS
from rapidtt.nn.weights import Weights, Writer, pack, unpack


def check(test, cards, say=print):
    tt, n, rng = cards.tt, cards.n, np.random.default_rng(3)
    mine = range(cards.first, cards.first+cards.per_host)

    def is_part(got, whole, axis):
        """got: of the cards here. whole: divided over all cards along axis, or on each of them (None)."""
        test.assertEqual(len(got), cards.per_host)
        for i, g in zip(mine, got):
            want = whole if axis is None else np.array_split(whole, n, axis)[i]
            np.testing.assert_array_equal(g.reshape(want.shape), want)

    a = rng.integers(-60, 60, (4, 64, 128)).astype('f')          # sums of four are exact in BF16
    x = cards.put(a[None], tt.float32, split=1)
    is_part(cards.read(x), a, 0)
    is_part(cards.read(cards.put(a[None], tt.bfloat16)), a, None)
    parts = cards.put(a[None, :n], tt.bfloat16, split=1)
    is_part(cards.read(cards.sum(parts)), a[:n].sum(0), None)
    is_part(cards.read(cards.gather(x, 1)), a, None)
    wide = cards.put(a.reshape(1, 1, 128, 256), tt.bfloat16, split=3)
    is_part(cards.read(cards.gather(wide, 3)), a.reshape(128, 256), None)

    with tempfile.TemporaryDirectory() as folder:
        w, made = Writer(Path(folder)/'set', {}), {}
        for format in FORMATS:
            made[format] = rng.standard_normal((512, 1024), 'f')
            w.add(format, made[format], format)
        w.close()
        weights = Weights(Path(folder)/'set')
        for format, m in made.items():
            whole = unpack(pack(m, format), format, m.shape)
            for split, axis in ((None, None), ('inputs', 0), ('outputs', 1)):
                x = cards.load(weights, format, split)
                if format != 'bfp2':                        # TT-NN has no such tiles. They stand there as words, and only kernels of ours read them (nn/dense.py)
                    is_part(cards.read(x), whole, axis)
        # A product in two ways: the outputs divided and gathered, the inputs divided and summed
        rows = rng.standard_normal((32, 512), 'f')
        want = rows @ unpack(pack(made['bfp8'], 'bfp8'), 'bfp8', (512, 1024))
        exact = tt.init_device_compute_kernel_config(cards.mesh.arch(), math_fidelity=tt.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        def times(x, split):
            return tt.linear(x, cards.load(weights, 'bfp8', split), dtype=tt.float32, compute_kernel_config=exact)
        one = cards.gather(times(cards.put(rows[None, None], tt.float32), 'outputs'), 3)
        two = cards.sum(times(cards.put(rows[None, None], tt.float32, split=3), 'inputs'))
        for got in (one, two):
            for g in cards.read(got):
                np.testing.assert_allclose(g.reshape(want.shape), want, atol=.02*np.abs(want).max())
    if n > 1:
        many, again = (2, 1) if os.environ.get('RAPIDTT_SIMULATED') else (50, 4)        # a simulator tells no time
        for width in (2048, 6656):
            y = cards.put(rng.standard_normal((1, n, 32, width), 'f')/8, tt.bfloat16, split=1)
            for name, f in (('sum', cards.sum), ('gather of a part', lambda t: cards.gather(t, 1))):
                f(y)
                tid = tt.begin_trace_capture(cards.mesh, cq_id=0)
                for _ in range(many):
                    f(y)
                tt.end_trace_capture(cards.mesh, tid, cq_id=0)
                tt.execute_trace(cards.mesh, tid, cq_id=0, blocking=True)
                start = time.monotonic()
                for _ in range(again):
                    tt.execute_trace(cards.mesh, tid, cq_id=0, blocking=True)
                say(f'{n} cards, 32 rows of {width} in BF16: {name} {1e6*(time.monotonic()-start)/many/again:.1f} us')
                tt.release_trace(cards.mesh, tid)
