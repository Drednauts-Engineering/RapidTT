"""CPU parity for the official page-packed Engram table and BF16 staging."""
from ctypes import POINTER, c_int32, c_int64
import json
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from rapidtt.v41 import engram as eng, release_weights
from rapidtt.v41.graph import Storage
from rapidtt.v41.reference_model import engram_ids
from tests import test_v41_engram as plan


def table(folder, rows):
    path = Path(folder) / 'rows.bin'
    buf = np.zeros(release_weights.table_bytes(len(rows)), np.uint8)
    view = np.ndarray((len(buf)//4096, 15, 264), np.uint8, buffer=buf, strides=(4096, 264, 1))
    view[:len(rows)//15] = rows[:len(rows)//15*15].reshape(-1, 15, 264)
    if len(rows) % 15:
        view[-1, :len(rows) % 15] = rows[len(rows)//15*15:]
    buf.tofile(path)
    config = path.with_suffix('.json')
    config.write_text(json.dumps(dict(revision='test', repo='test', directory=str(folder), archives={}, tensors={}, engram_table=dict(
        file=path.name, name='per_layer_token_embd.weight', rows=len(rows)))))
    return release_weights.Store(config)


def read(src, keys):
    """These rows, as the thread of a step reads them, but each to a place of its own from the last one down."""
    ids, places = (np.asarray(x, np.uint64).astype(t) for x, t in (([k % 2**64 for k in keys], np.int64), (range(len(keys))[::-1], np.int32)))
    out = np.empty((len(ids), 256), np.uint16)
    at = (x.ctypes.data_as(POINTER(t)) for x, t in ((ids, c_int64), (places, c_int32)))
    eng._checked(eng._reader()(src._fd(), *at, len(ids), src.engram['rows'], out.ctypes.data))
    return out[::-1].copy()


def sample(n):
    rng = np.random.default_rng(1214)
    rows = rng.integers(256, size=(n, 264), dtype=np.uint8)
    rows[(rows & 127) == 127] = 126
    rows[:, 256:] = rng.integers(115, 140, size=(n, 8), dtype=np.uint8)
    return rows


class OfficialReader(unittest.TestCase):
    def source(self, rows):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        src = table(tmp.name, rows)
        self.addCleanup(os.close, src._fd())
        return src

    def test_all_products(self):
        # Classify each product independently, then batch only like outcomes.
        # A single NaN must not hide failures at other (byte, scale) pairs.
        pairs = np.arange(65536, dtype=np.uint32)
        values = release_weights._E4M3FN[pairs & 255]
        with np.errstate(all='ignore'):
            values = values * release_weights._UE8M0[pairs >> 8]
            finite = np.isfinite(values)
            exact = (values.view('u4') & 65535) == 0
            rows = np.empty((len(pairs), 264), np.uint8)
            rows[:, :256] = (pairs & 255)[:, None]
            rows[:, 256:] = (pairs >> 8)[:, None]
            src = self.source(rows)
            ok = finite & exact
            keys = pairs[ok].tolist()
            for start in range(0, len(keys), 4096):
                group = keys[start:start+4096]
                self.assertEqual(read(src, group).tobytes(), src.rows_bf16(group).tobytes())
            for key in pairs[~ok].tolist():
                for reader in (src.rows_bf16, lambda keys: read(src, keys)):
                    with self.assertRaisesRegex(ValueError, 'inexact BF16' if finite[key] else 'nonfinite'):
                        reader([key])

    def test_layout_order_and_errors(self):
        src = self.source(sample(512))
        for keys in ([9], [511, 15, 0, 29, 14, 15, 1, 30]):
            self.assertEqual(read(src, keys).tobytes(), src.rows_bf16(keys).tobytes())
        for bad in (-1, 512, 2**64-1):
            with self.assertRaisesRegex(ValueError, 'out of bounds'):
                read(src, [0, bad])
        os.truncate(src.place.path/'rows.bin', release_weights.row_offset(15)+263)
        with self.assertRaisesRegex(ValueError, 'short Engram read'):
            read(src, [14, 15])

    def test_rows_of_a_chunk(self):
        """Many rows at once, some of them several times, in the order of the keys; also where the system gives no io_uring."""
        rows = sample(4096)
        rows[7, 0] = 127                # not a number
        src = self.source(rows)
        rng = np.random.default_rng(1223)
        keys = rng.choice(np.delete(np.arange(4096), 7), (400, 24)).astype(np.uint64)
        want = src.rows_bf16(keys.ravel().tolist())
        stop, distinct = np.zeros(1, np.int32), len(np.unique(keys))

        def read(keys, count=4096):
            out = np.full((keys.size, 256), 0xffff, np.uint16)
            return eng.table_rows(src._fd(), keys, count, stop, out), out
        self.assertLess(distinct, keys.size)
        for few in (1, 3, 200, 400):    # fewer than there are rings, and more than one keeps on the way
            count, out = read(keys[:few])
            self.assertEqual((count, out.tobytes()), (len(np.unique(keys[:few])), want[:24*few].tobytes()))
        one = np.full(5, 9, np.uint64)
        self.assertEqual(read(one)[0], 1)
        for bad, error in (4096, 'out of bounds'), (2**64-1, 'out of bounds'), (7, 'nonfinite'):
            with self.assertRaisesRegex(ValueError, error):
                read(np.append(keys.ravel(), np.uint64(bad)))
        lowest = os.dup(src._fd())
        os.close(lowest)
        limits = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (lowest, limits[1]))         # a ring is a file, and there may be no more
        try:
            with self.assertRaises(OSError):
                os.dup(src._fd())
            count, out = read(keys)
        finally:
            resource.setrlimit(resource.RLIMIT_NOFILE, limits)
        self.assertEqual((count, out.tobytes()), (distinct, want.tobytes()))
        stop[0] = 1
        self.assertIsNone(read(keys)[0])
        stop[0] = 0
        os.truncate(src.place.path/'rows.bin', release_weights.row_offset(4000))
        with self.assertRaisesRegex(ValueError, 'short Engram read'):
            read(keys)

    def test_official_staging(self):
        """The rows of steps that the thread of the engine reads from the file, on their way to the card."""
        src = self.source(sample(plan.ROWS))
        src.ngram, card = plan.HASH, plan.Card()
        e = eng.Engram(Storage(SimpleNamespace(tt=card, cards=[SimpleNamespace(), None], store=src), 0, 32))
        self.addCleanup(e.close)
        g = plan.Plan(e.storage, 0, 3, [])
        for layer in plan.LAYERS:
            e.output(g, layer)
        e.warm([[1]])
        for histories in [[1], [2], [1]], [[1], [2], [1]], [[3], [2], [4]]:
            e.begin_step(histories)
            e.stage(g)
            for (_, (commands, cache, _), _), layer in zip(g.ops, plan.LAYERS, strict=True):
                out = np.empty((3*24, 256), np.uint16)
                card.gather(commands, cache, out)
                self.assertEqual(out.tobytes(), src.rows_bf16([k for h in histories for k in engram_ids(plan.HASH, layer, h)]).tobytes())
        self.assertEqual({k: e.stats()[k] for k in ('hits', 'misses', 'coalesced', 'host_hits', 'host_misses')},
                         dict(hits=4*48, misses=4*48, coalesced=48, host_hits=48, host_misses=4*48))

    @unittest.skipUnless(os.getenv('RAPIDTT_WEIGHTS'), 'requires rank-0 official table')
    def test_real_table(self):
        from concurrent.futures import ThreadPoolExecutor
        from time import perf_counter_ns
        import ttnn as tt
        src = release_weights.Store()
        self.addCleanup(os.close, src._fd())
        print([s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith(('MemTotal:', 'MemAvailable:'))])
        rng = np.random.default_rng(1214)
        with ThreadPoolExecutor(12) as pool, ThreadPoolExecutor(1) as worker:
            def baseline(keys):
                return np.concatenate(list(pool.map(src.rows_f32, [keys[i:i+20] for i in range(0,231,20)])))

            for name, reader in [('Python12',baseline), ('native64',lambda keys: worker.submit(read,src,keys).result())]:
                times = []
                for _ in range(33):
                    keys = rng.integers(src.engram['rows'], size=231).tolist()
                    start = perf_counter_ns()
                    data = reader(keys)
                    times.append((perf_counter_ns()-start)/1e6)
                    expected = src.rows_f32(keys)
                    if name == 'native64':
                        self.assertEqual(data.tobytes(), src.rows_bf16(keys).tobytes())
                    else:
                        self.assertEqual(data.tobytes(), expected.tobytes())
                print(name, 'random 231 ms p50/p95', np.percentile(times[3:], [50,95]))
        spec = tt.TensorSpec(tt.Shape(data.shape), tt.bfloat16, tt.ROW_MAJOR_LAYOUT)
        host = tt.host_tensor_from_bytes(data.view(np.uint8).ravel(), spec)
        old = tt.Tensor(expected, tt.bfloat16)
        self.assertEqual(tt.to_dtype(host, tt.float32).to_numpy().tobytes(),
                         tt.to_dtype(old, tt.float32).to_numpy().tobytes())
