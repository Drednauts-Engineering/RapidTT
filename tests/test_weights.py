"""tools/weights: rounding with error feedback, and the files that it makes for the engine.

That the weights of today come out again byte for byte needs the release and the recordings (docs/build.md). Here only
small matrices are made, and NumPy computes what a card would.
"""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from dataclasses import replace
from functools import partial
import hashlib
import io
from itertools import product
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.spec import MACHINE, MODEL, PRECISION, PRECISIONS
from rapidtt.spec.layout import Layout
from rapidtt.v41 import bfp, release_weights, expert_packets, trits, expert_store
from tests.test_ttsnapshot import put
from tools.weights import __main__ as command, allocate, card, experts, ldlq, make, pages, release

ROOT = Path(__file__).resolve().parents[1]


def put_release(root, **arrays):
    """A release of one file in a directory."""
    head, at = {}, 0
    for name, a in arrays.items():
        head[name] = dict(dtype={'<f4': 'F32', '<u2': 'BF16', '|u1': 'F8_E8M0'}[a.dtype.str], shape=a.shape,
                          data_offsets=[at, at+a.nbytes])
        at += a.nbytes
    text, file = json.dumps(head).encode(), 'model-1.safetensors'
    put(root, file, struct.pack('<Q', len(text))+text+b''.join(a.tobytes() for a in arrays.values()))
    put(root, 'model.safetensors.index.json', json.dumps(dict(weight_map=dict.fromkeys(arrays, file))).encode())
    return root


def cards():
    """The part of TT-NN that card.py uses."""
    class Tensor:
        def __init__(self, a, *_):
            self.a = np.asarray(a, np.float32)

        def to(self, _):
            return self

        def cpu(self):
            return self

        def to_numpy(self):
            return self.a

        def deallocate(self):
            self.a = None

    def from_bytes(data, spec):
        bits = data.view(np.uint16).astype('<u4') << 16 if spec.dtype == 'bfloat16' else data.view('<u4')
        *_, n, k = spec.shape
        faces = bits.view(np.float32).reshape(-1, n//32, k//32, 2, 2, 16, 16)
        return Tensor(faces.transpose(0, 1, 3, 5, 2, 4, 6).reshape(spec.shape))
    tt = NS(float32='float32', bfloat16='bfloat16', TILE_LAYOUT=0, ROW_MAJOR_LAYOUT=1, MathFidelity=NS(HiFi4=0), open=0,
            Tensor=Tensor, Shape=list, MeshShape=lambda *shape: shape, TensorSpec=lambda shape, dtype, _: NS(shape=shape, dtype=dtype),
            init_device_compute_kernel_config=lambda *_, **__: None, host_tensor_from_bytes=from_bytes,
            to_layout=lambda t, _: Tensor(t.a), transpose=lambda t, *_: Tensor(np.swapaxes(t.a, -1, -2)),
            matmul=lambda a, b, **_: Tensor(a.a @ b.a), multiply=lambda a, b: Tensor(a.a*b.a),
            concat=lambda ts, dim: Tensor(np.concatenate([t.a for t in ts], dim)),
            clamp=lambda t, min, max: Tensor(np.clip(t.a, min, max)), silu=lambda t: Tensor(t.a/(1+np.exp(-t.a))))

    def opened(mesh_shape):
        tt.open += 1
        return NS(arch=lambda: 'blackhole')

    def closed(_):
        tt.open -= 1
    tt.open_mesh_device, tt.close_mesh_device = opened, closed
    return tt


class Rounding(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(12)
        x = rng.standard_normal((2000, 256)) @ (np.eye(256)+.3*rng.standard_normal((256, 256)))
        self.h, self.w = x.T @ x/len(x), rng.standard_t(4, (96, 256)).astype('f')

    def test_error_feedback_beats_plain_rounding(self):
        def error(q):
            d = (q-self.w).astype('d')
            return ((d @ self.h)*d).sum()
        for bits in (2, 4):
            plain = error(ldlq.quantize(self.w, np.eye(256, dtype='f'), bits))
            for inverse, h in ((ldlq.by_halves, self.h), (ldlq.by_lu, self.h), (ldlq.by_lapack, self.h.astype('f'))):
                with self.subTest(bits=bits, inverse=inverse.__name__):
                    q = ldlq.quantize(self.w, ldlq.factor(h, .01, inverse), bits)
                    self.assertLess(error(q), .7*plain)
                    np.testing.assert_array_equal(bfp.unpack(pages.exact('w', q, bits), 96, 256), q)

    def test_card_roundoff_in_a_short_recording(self):
        # Five rows gave a negative eigenvalue of 7.6% of the mean diagonal of a draft Gram matrix.
        h = np.array([[1, 1.076], [1.076, 1]])
        for inverse in ldlq.by_lu, ldlq.by_lapack, ldlq.by_halves:
            with self.assertRaises(np.linalg.LinAlgError):
                ldlq.factor(h, .04, inverse)
            with redirect_stderr(io.StringIO()) as said:
                repaired = ldlq.card_factor('mtp.0.shared', h, .04, inverse)
                unchanged = ldlq.card_factor('other', self.h, .04, inverse)
            np.testing.assert_array_equal(unchanged, ldlq.factor(self.h, .04, inverse))
            np.testing.assert_array_equal(repaired, ldlq.factor(h, .1, inverse))
            self.assertEqual(len(said.getvalue().splitlines()), 1)
            self.assertRegex(said.getvalue(), r'mtp.0.shared: .*4% to 10%')

    def test_a_card_rounds_like_the_cpu(self):
        with patch.dict(sys.modules, ttnn=cards()):
            one = card.Card()
        u = ldlq.factor(self.h, .01, ldlq.by_halves)
        for factor in (u, np.stack([u, u])):
            q = experts.quantize(np.stack([self.w, self.w]), factor, np.repeat(np.uint8([[2], [4]]), 96, 1), one)
            for a, bits in zip(q, (2, 4)):
                self.assertGreater((a == ldlq.quantize(self.w, u, bits)).mean(), .999)
        w = np.round(self.w*8)          # as BF16 holds it
        np.testing.assert_allclose(one.gram(w, 32), w.T @ w, atol=1e-2)

    def test_two_threads_do_not_use_blas_at_once(self):
        """They would damage each other's results. While the factors for Down are computed, rotate() must not start."""
        with ldlq.alone(), self.assertRaisesRegex(RuntimeError, 'two threads'):
            experts.rotate(self.w)
        experts.rotate(self.w)

    def test_a_numpy_with_another_blas_is_refused(self):
        ldlq._blas.cache_clear()
        self.addCleanup(ldlq._blas.cache_clear)
        with patch.object(np.linalg._umath_linalg, '__file__', None), \
                self.assertRaisesRegex(RuntimeError, 'not linked with OpenBLAS'), ldlq.threads(1):
            pass

    @unittest.skipUnless(any((Path(np.__file__).parents[1]/'numpy.libs').glob('*openblas*')),
                         'the sets were made with the OpenBLAS in the wheels of NumPy, and others round other bits')
    def test_the_last_bits(self):
        """The sets of 1214 come out byte for byte as they are only as long as these do."""
        code = '''import hashlib, numpy as np
from tools.weights import ldlq
rng = np.random.default_rng(7)
w, x = rng.integers(-99, 99, (64, 512)).astype('f')/64, rng.integers(-9, 9, (560, 512)).astype('d')
h = x.T @ x
with ldlq.threads(2):
    for inverse, t, mean in ((ldlq.by_halves, 'd', ldlq.mean), (ldlq.by_halves, 'f', ldlq.running_mean),
                             (ldlq.by_lu, 'd', ldlq.mean), (ldlq.by_lapack, 'f', ldlq.mean)):
        u = ldlq.factor(h.astype(t), 1e-4, inverse, mean)
        print(hashlib.sha256(b''.join(a.tobytes() for a in (u, *(ldlq.quantize(w, u, b) for b in (2, 4))))).hexdigest()[:12])
'''
        out = subprocess.run([shutil.which('python3'), '-B', '-c', code], cwd=ROOT, stdout=subprocess.PIPE, text=True, check=True,
                             env=dict(os.environ, OPENBLAS_CORETYPE='Prescott', OPENBLAS_NUM_THREADS='1'))
        self.assertEqual(out.stdout.split(), ['39b56b8b1ff3', '6aa23b55727e', '39b56b8b1ff3', '2beddbd75a90'])

    def test_packets(self):
        rng = np.random.default_rng(3)
        for scales, form in ((2, expert_packets.TI), (18, 2)):          # more exponents need a longer table than T1792-I has
            w = rng.choice(np.float32([-1, 0, 1]), (2304, 5120))*np.exp2(rng.integers(0, scales, (2304, 320))).repeat(16, 1).astype('f')
            p = pages.exact('w', w, 2)
            got, (data, table) = pages.packed([p], 20)
            data = data[expert_packets.swizzle(20)]
            if form == expert_packets.TI:
                data = trits.native(*trits.from_t1792(data), table)
            self.assertEqual(got, form)
            np.testing.assert_array_equal(data.reshape(72, 20, -1), p.view(np.uint8).reshape(72, 21, -1)[:, :20])


class Release(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_a_host_gets_what_the_release_has(self):
        a, b, told = np.arange(12, dtype='<f4').reshape(4, 3), np.arange(5, dtype=np.uint8), []
        here, there = release.Release(put_release(self.root, a=a, b=b)), release.Channel.__new__(release.Channel)
        ends = [os.fdopen(fd, mode) for _ in range(2) for fd, mode in zip(os.pipe(), ('rb', 'wb'))]
        there.inp, there.out, there.lock = ends[2], ends[1], threading.Lock()
        server = threading.Thread(target=release.serve, args=(
            here, ends[0], ends[3], lambda name: nullcontext((3, io.BytesIO(name.encode()))), told.append))
        server.start()
        for name, *rows in (('a',), ('a', 1, 3), ('b', 3, 99)):
            np.testing.assert_array_equal(there.tensor(name, *rows), here.tensor(name, *rows))
        np.testing.assert_array_equal(there.tensor('a', 1, 3), a[1:3])
        self.assertEqual(there.recorded('abcdef').tobytes(), b'abc')
        self.assertEqual(there.file('model-1.safetensors').tobytes(), (self.root/'model-1.safetensors').read_bytes())
        with self.assertRaisesRegex(OSError, 'KeyError'):
            there.tensor('c')
        there.tell(layer=3)
        there.out.close()
        server.join()
        self.assertEqual(told, [dict(layer=3)])
        for f in ends:
            f.close()

    def test_both_ranks_have_one_manifest(self):
        put(self.root, 'old.json', b'{"damp": 1, "layers": {"0": {"qa.8": "x"}}}')
        told = [('new.json', dict(directory='new', layers={str(rank): {'qa.4': rank}})) for rank in (0, 1)]
        self.assertEqual(release.save([*told, ('old.json', dict(layers={'0': {'qa.8': 'x'}}))], self.root), ['new.json'])
        self.assertEqual(json.loads((self.root/'new.json').read_text()),
                         dict(directory='new', layers={'0': {'qa.4': 0}, '1': {'qa.4': 1}}))

    def test_ngram_rows(self):
        """As official.Store reads them, also in the page where the table of the first layer ends."""
        layer = MODEL.ngram_layers[0]
        end = MODEL.layers[layer].ngram.table
        first = end//release_weights.ROWS_PER_PAGE*release_weights.ROWS_PER_PAGE-release_weights.ROWS_PER_PAGE

        def row(r, part):
            return np.uint8([(r*7+i) % 120 for i in range({'weight': release_weights.ROW, 'scale': release_weights.SCALES}[part])])

        def tensor(name, a, b):
            words = name.split('.')
            return np.stack([row(r+end*(int(words[1]) != layer), words[-1]) for r in range(a, b)])
        out = make.ngram_rows(NS(tensor=tensor), first, first+47)
        self.assertEqual((out.shape, first < end < first+47), ((4, release_weights.PAGE), True))
        for r in range(first, first+47):
            at = release_weights.row_offset(r)-release_weights.row_offset(first)
            np.testing.assert_array_equal(out.reshape(-1)[at:at+release_weights.ROW_BYTES], np.concatenate([row(r, 'weight'), row(r, 'scale')]))


class Processes(unittest.TestCase):
    def test_order_and_timeout(self):
        files = [make.File('L0.bin', 3, (partial(bytes, 1), partial(bytes, 2))), make.File('L1.bin', 0, (partial(time.sleep, 60),))]
        with patch.object(make, 'LIMIT', 5), make.results(files, 2) as parts:
            self.assertEqual([next(parts), next(parts)], [bytes(1), bytes(2)])
            with self.assertRaisesRegex(RuntimeError, 'L1.bin part 1'):
                next(parts)

    def test_open_draft_in_the_child(self):
        from tools.weights import draft
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        tensors = {'output.weight': dict(shape=[32, 256], kind=30, op='bf16', src=[['head', 'matrix']])}
        np.savez(root/'head.npz', matrix=np.full((32, 256), 0x3f80, '<u2'))
        np.savez(root/'dense_head.npz', head=np.eye(256))
        path = root/'head.npz'
        archive = dict(file=path.name, size=path.stat().st_size, sha256=release_weights.file_sha256(path))
        config = root/'official.json'
        config.write_text(json.dumps(dict(revision='test', repo='test', directory=str(root), tensors=tensors, archives=dict(head=archive))))
        with patch.object(draft, 'dense', return_value=draft.dense()[:1]):
            files = [make.File(*file) for file in draft.files(config, MACHINE.place(root, 'test'))[-2:]]
        with make.results(files, 2) as parts:
            head, index = list(parts)
        with make.results(files, 0) as parts:
            self.assertEqual(head.tobytes(), next(parts).tobytes())
            self.assertEqual(index, next(parts))


class Files(unittest.TestCase):
    """What the program makes, compares and leaves alone."""
    def setUp(self):
        self.root, self.made, self.free = Path(self.enterContext(tempfile.TemporaryDirectory())), [], 1 << 40
        here = put_release(self.root/'release', x=np.zeros(1, '<f4'))
        self.enterContext(patch.object(make, 'MACHINE', replace(MACHINE, weights=self.root, releases=dict.fromkeys(MACHINE.releases, here))))
        self.enterContext(patch.object(shutil, 'disk_usage', lambda _: NS(free=self.free)))

        def part(i):
            self.made.append(i)
            return np.full(3, i, np.uint8)
        self.files = [make.File(f'set/{name}', 3*len(parts), tuple(lambda i=i: part(i) for i in parts), hashlib.sha256(data).hexdigest())
                      for name, parts, data in (('a', (1, 2), b'\1\1\1\2\2\2'), ('b', (3,), b'\3\3\3'))]
        self.enterContext(patch.object(make, 'official_files', lambda *_: self.files))

    def make(self, plan=False, check=False):
        with redirect_stdout(io.StringIO()) as out:
            make.run('official', 0, None, plan, check)
        return [json.loads(line) for line in out.getvalue().splitlines()]

    def there(self):
        return {p.name: p.read_bytes() for p in (self.root/'set').iterdir()} if (self.root/'set').exists() else {}

    def test_it_makes_what_is_missing(self):
        self.assertEqual(self.make(plan=True), [dict(part='official', rank=0, files=2, of=2, write=9, free=1 << 40)])
        self.assertEqual((self.made, self.there()), ([], {}))
        put(self.root, 'set/b', b'\3\3\3')
        put(self.root, 'set/a.part', b'cut short')
        self.make()
        self.assertEqual((self.made, self.there()), ([1, 2], dict(a=b'\1\1\1\2\2\2', b=b'\3\3\3')))
        self.assertEqual([line['write'] for line in self.make()], [0])
        self.assertEqual(self.made, [1, 2])

    def test_check_compares_and_writes_nothing(self):
        put(self.root, 'set/a', b'\1\1\1\2\2\7')
        self.assertEqual(self.make(check=True), [dict(part='official', rank=0, compared=2, same=1, differ=['set/a'])])
        self.files.clear()
        self.assertEqual(self.make(check=True), [dict(part='official', rank=0, compared=0, same=0, differ=[])])
        self.assertEqual(self.there(), dict(a=b'\1\1\1\2\2\7'))

    def test_it_says_that_there_is_no_room(self):
        self.free = make.RESERVE+8
        with self.assertRaisesRegex(SystemExit, 'Nothing was written'):
            self.make()
        self.assertEqual((self.made, self.there()), ([], {}))

    def test_a_copy_of_the_release_that_differs_gets_no_name(self):
        self.files[0] = replace(self.files[0], sha256='0'*64)
        with self.assertRaisesRegex(ValueError, 'came out different'):
            self.make()
        self.assertEqual(list(self.there()), ['a.part'])

    def test_layers(self):
        self.assertEqual(command.layers('0-2,39'), [0, 1, 2, 39])


class Experts(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(shutil, 'disk_usage', lambda _: NS(free=1 << 40)))        # room() wants more than a small disk has

    def test_a_layer_from_the_release_to_the_engine(self):
        """Three experts: with BFP4 Gate and Up, with BFP4 Down, and all BFP2. The last one is packed, too, although the layer uses it
        most. The engine's own store reads them."""
        root, rng, layer, known, told = Path(self.enterContext(tempfile.TemporaryDirectory())), np.random.default_rng(8), 2, {}, []

        def bf16(*shape):
            return (rng.standard_normal(shape).astype('f').view('<u4') >> 16).astype('<u2')

        def tensor(name):
            if name not in known:
                n, k = (5120, 2304) if '.w2.' in name else (2304, 5120)
                known[name] = bf16(384, 5120) if '.gate.' in name else \
                    np.full((n, k//32), 120, np.uint8) if name.endswith('scale') else rng.integers(0, 256, (n, k//2), np.uint8)
            return known[name]
        requests = [dict(split='cal', rows=[0, 90]), dict(split='held', rows=[90, 96])]
        put(root, 'recorded/rows.json', json.dumps(dict(rows=96, requests=requests)).encode())
        np.save(root/'recorded/routes.npy', np.tile(np.arange(6, dtype='<u2'), (96, 40, 1)))
        bf16(96, 5120).tofile(root/f'recorded/ffn-{layer:02d}.bin')
        bits = {1: (4, 2), 3: (2, 4), 5: (2, 2)}
        tables = np.full((2, 40, 384), 2)
        for e, pair in bits.items():
            tables[:, layer, e] = pair
        precision = replace(PRECISION, source=dict(PRECISION.source, experts='pages'), experts=tuple(tables), calibration=None,
                            packing=dict(PRECISION.packing, files='packets'), recordings=dict(experts='recorded'))
        for module in (experts, make, expert_store, expert_packets):
            self.enterContext(patch.object(module, 'MACHINE', replace(MACHINE, weights=root)))
        self.enterContext(patch.object(make, 'PRECISION', precision))
        # Fewer rows than columns, and less to compute. The calibration chose expert 5 most often.
        layout = NS(experts=lambda _: list(bits), shards_of=lambda rank: [rank])
        for name, value in dict(PRECISION=precision, LAYOUT=layout, TOGETHER=3, ROWS=64, GATE_UP=1.).items():
            self.enterContext(patch.object(experts, name, value))
        self.enterContext(patch.object(experts.Calibration, 'order', lambda *_: np.where(np.arange(384) == 5, 0, 200)))
        tt, source = cards(), NS(tensor=tensor, tell=lambda **line: told.append(line))
        with patch.dict(sys.modules, ttnn=tt):
            experts.run(1, [layer], False, False, source)
        folders = root/'pages/rank1', root/'packets/rank1'
        self.assertEqual((told[0]['layers'], told[1]['layer'], tt.open), (1, layer, 0))
        self.assertLessEqual(sum(p.stat().st_size for f in folders for p in f.glob('*.bin')), told[0]['write'])

        store = expert_packets.NativeStore(precision, 1)
        self.assertEqual([store.wire_formats(layer, e) for e in bits], [(4, 2), (2, 4), (expert_packets.TI, expert_packets.TI)])
        self.assertEqual(store.wire[layer]['1'], dict(calib_rank=200))
        for native, (form, at) in zip(store.matrices(layer, 5), store._record(layer, 5), strict=True):
            packets = store._image(layer, 5, at, form)
            packets = trits.native(*trits.from_t1792(packets[:-1024].reshape(expert_packets.PAGES, -1)), packets[-1024:].view('<u4'))
            np.testing.assert_array_equal(native.view(np.uint8).reshape(-1), packets.reshape(-1))
        store.converted = {'rank1': False}          # a host without the pages makes them from the packets
        for native, pages in zip(store.matrices(layer, 5), expert_packets.NativeStore(precision, 1).matrices(layer, 5), strict=True):
            np.testing.assert_array_equal(native, pages)
        gate = experts.rotate(experts.decode(*(tensor(f'layers.{layer}.ffn.experts.1.w1.{part}') for part in ('weight', 'scale'))))
        rounded = bfp.unpack(expert_store.Store.matrices(store, layer, 1)[0], *gate.shape)
        self.assertLess(np.square(rounded-gate).mean(), .05*np.square(gate).mean())

        # The packets alone are made again from the pages, without a card. compare() finds one that is not the same.
        before = {p.name: p.read_bytes() for p in folders[1].iterdir()}
        shutil.rmtree(folders[1])
        experts.run(1, [layer], False, False, source)
        self.assertEqual({p.name: p.read_bytes() for p in folders[1].iterdir()}, before)

        def same():
            return experts.compare(layer, bits, experts.stored(folders[0], layer, bits), *folders, source.tell)
        self.assertEqual(same(), dict(experts=3, same_pages=3, same_packets=3))
        with (folders[1]/f'layer-{layer:02d}.bin').open('r+b') as f:
            f.write(b'\xff')
        self.assertEqual(same(), dict(experts=3, same_pages=3, same_packets=2))
        # Another sign and another exponent in Down of expert 3. The comparison says how far that is from the matrix it is
        # to be: here from itself, for inputs that do not depend on each other.
        made = [*experts.stored(folders[0], layer, bits)]
        aims = {e: [(bfp.unpack(p, *shape), np.eye(shape[1], dtype='f')) for p, shape in zip(
            expert_store.Store.matrices(store, layer, e), ((2304, 5120), (2304, 5120), (5120, 2304)))] for e in bits}
        with (folders[0]/f'layer-{layer:02d}.dn4i.bin').open('r+b') as f:
            tile = bytearray(f.read(576))
            tile[0] += 1
            tile[64+100] ^= 8
            f.seek(0)
            f.write(tile)
        changed = np.count_nonzero(aims[3][2][0][0, :16])+(aims[3][2][0][12, 8] != 0)
        experts.compare(layer, bits, ((*m[:4], lambda e=m[0]: aims[e]) for m in made), *folders, source.tell)
        self.assertEqual({k: told[-1][k] for k in ('layer', 'expert', 'bits', 'place')}, dict(layer=layer, expert=3, bits=(2, 4), place=[200, 200]))
        self.assertEqual({k: told[-1]['down'][k] for k in ('values', 'signs', 'exponents')}, dict(values=changed, signs=1, exponents=1))
        self.assertGreater(told[-1]['down']['error'][0], 0)
        self.assertEqual((told[-1]['down']['error'][1], 'gate' in told[-1]), (0, False))
        tables[0, layer, 3] = 4
        with self.assertRaisesRegex(ValueError, 'expert 2/3 in other formats .* another name'):
            experts.run(1, [layer], True, False, source)

    def test_one_host_makes_the_files_of_two(self):
        """The engine finds an expert by its number, not by the host that made it."""
        def convert(layer, ids, bits, *_):
            for e in ids:
                data = [('gu4', np.full(4, e, '<u4')), ('dn4i', np.full(2, layer, '<u4'))]
                yield e, 200, data, list(experts.pack(data, bits[e])), None
        root, told, files = Path(self.enterContext(tempfile.TemporaryDirectory())), [], []
        precision = replace(PRECISION, experts=(np.full((40, 384), 4),)*2, calibration=None)
        source = NS(tensor=lambda _: np.zeros((1, 1), '<u2'), tell=lambda **line: told.append(line))
        for ranks in (2, 1):
            (home := root/str(ranks)).mkdir()
            layout = Layout(MODEL, ranks, 1)
            with (patch.multiple(experts, PRECISION=precision, LAYOUT=layout, MACHINE=replace(MACHINE, weights=home), convert=convert,
                                 Card=lambda: NS(close=lambda: None), recorded=lambda _: None, Calibration=lambda *_: None),
                  patch.object(make, 'MACHINE', replace(MACHINE, weights=home))):
                for rank in range(ranks):
                    experts.run(rank, [7, 8], False, False, source)
            files.append({p.relative_to(home): p.read_bytes() for p in home.rglob('*') if p.is_file()})
        self.assertEqual(files[0], files[1])
        for shard in (0, 1):
            index = json.loads(files[1][Path(PRECISION.source['experts'], expert_store.folder(shard), 'layer-08.json')])
            self.assertEqual((index['rank'], [*map(int, index['experts'])]), (shard, [*range(shard, 384, 2)]))
        self.assertEqual([(line['rank'], line['shard'], line['layer']) for line in told if 'layer' in line],
                         [(0, 0, 7), (0, 0, 8), (1, 1, 7), (1, 1, 8), (0, 0, 7), (0, 1, 7), (0, 0, 8), (0, 1, 8)])
        self.assertEqual([line['layers'] for line in told if 'write' in line], [2, 2, 2])

    def test_the_only_host_gets_the_whole_release(self):
        names = {}
        for ranks in (2, 1):
            with patch.object(make, 'LAYOUT', Layout(MODEL, ranks, 1)):
                names[ranks] = [{f.name for f in make.official_files(rank, None)} for rank in range(ranks)]
        self.assertEqual(names[1], [names[2][0] | names[2][1]])
        self.assertNotIn(names[1][0], names[2])

    def test_a_layer_without_experts_for_host_ram(self):
        """As with a small model that is all BFP4. The set for host RAM is there, and empty."""
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        data = [('gu4', np.arange(4, dtype='<u4')), ('dn4i', np.arange(2, dtype='<u4'))]
        experts.write(7, 0, [(2, 200, data, list(experts.pack(data, (4, 4))), None)], root/'pages', root/'packets')
        self.assertEqual((root/'packets/layer-07.bin').read_bytes(), b'')
        self.assertEqual(json.loads((root/'packets/layer-07.json').read_text())['experts'], {'2': dict(calib_rank=200)})
        self.assertEqual([experts.lacking(root/folder, 7, {2: (4, 4)}, names) for folder, names in (
            ('packets', experts.wanted), ('pages', experts.keys))], [False, False])


class Allocation(unittest.TestCase):
    def test_no_table_of_its_size_is_better(self):
        """Six experts, one without BFP4 Gate and Up, one never measured. The room is that of all homes."""
        rng = np.random.default_rng(5)
        error = -np.sort(-rng.random((1, 6, 4)))
        error[0, 4, 2:] = error[0, 5] = np.nan
        path = Path(self.enterContext(tempfile.TemporaryDirectory()))/'measured.npz'
        np.savez(path, seen=[[900, 40, 700, 30, 80, 0]], error=error, thinking=[[50, 60, 10, 800, 90, 20]])
        a = allocate.Allocation(path)
        every = np.array([*product(range(4), repeat=6)])
        lost, size = np.take_along_axis((a.use[..., None]*a.error)[0][None], every[..., None], -1)[..., 0].sum(1), allocate.BYTES[every].sum(1)
        lost[((every[:, 4] > 1) | (every[:, 5] > 0))] = np.inf
        sizes = set()
        for price in np.geomspace(1e-11, 1e-6, 60):
            i, = np.flatnonzero((every == a.at(price)).all(1))
            self.assertEqual(lost[i], lost[size <= size[i]].min())
            sizes.add(a.on_cards(a.at(price)))
        self.assertGreater(len(sizes), 5)
        for room in sizes:
            self.assertEqual(a.on_cards(a.within(room)), room)
        self.assertEqual(min(sizes), 0)

    def test_the_tables_of_the_profiles(self):
        """The tool expects the KL that was measured at every level. The tables are older than the packets of the busiest experts, which
        had to be on the cards then also in BFP2: a new one of the same size would be a little better."""
        a = allocate.Allocation()
        chosen = dict(compact=a.at(1))
        for name in ('standard', 'high'):
            with np.load(PRECISIONS/f'{name}.npz') as z:
                chosen[name] = allocate.choice(z['gu'], z['dn'])
            new = a.within(a.on_cards(chosen[name]))
            self.assertAlmostEqual(a.kl(chosen[name])-a.kl(new), .01, delta=.003)
        self.assertEqual({name: round(a.on_cards(c)/1e9) for name, c in chosen.items()}, dict(compact=0, standard=23, high=66))
        for name, c in chosen.items():
            measured = json.loads((PRECISIONS/f'{name}.json').read_text())['quality']['kl']
            self.assertAlmostEqual(a.kl(c), measured, delta=.01)


if __name__ == '__main__':
    unittest.main()
