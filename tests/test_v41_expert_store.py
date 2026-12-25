"""TFMT-H routed experts: the store and the dispatch of the jobs (the real v41_expert_jobs.cpp on the host), and on Blackhole
(RAPIDTT_TTNN=1) the rotation of the experts' input and the experts themselves against a model on the CPU."""
from dataclasses import replace
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rapidtt.spec import HUB, LEAF, PRECISION
from rapidtt.spec.kernels import choose
from rapidtt.v41 import expert_fold, expert_packets, weight_stream, trits, expert_store, expert_products
from rapidtt.v41.expert_jobs import dispatch
from rapidtt.v41.graph import Graph, Storage
from rapidtt.v41.host_pages import WeightPages
from rapidtt.v41.reference_experts import swiglu
from tests import v41_expert_pages as C
from tests.test_v41_expert_jobs import resident, store
from tests.v41_graph import execute
from tools.weights.pages import packed


class StoreTests(unittest.TestCase):
    def fixture(self, root, hot_ranks=(0, 1)):
        d = Path(root) / 'rank0'
        d.mkdir(parents=True)
        experts = {}
        files = {k: bytearray() for k in ('gu2', 'gu4', 'dn2', 'dn4i')}
        for rank, eid in enumerate((0, 2, 4, 6)):
            rec = dict(calib_rank=rank)
            for key, role, bits in (('gu2', 'gate', 2), ('gu4', 'gate', 4), ('dn2', 'down', 2), ('dn4i', 'down', 4)):
                if key == 'gu4' and rank not in hot_ranks:
                    continue
                size = (2 if role == 'gate' else 1) * expert_store.matrix_bytes(role, bits)
                rec[key] = [len(files[key]), size]
                files[key] += bytes([eid + bits]) * size
            experts[str(eid)] = rec
        for key, data in files.items():
            (d / f'layer-00.{key}.bin').write_bytes(bytes(data))
        (d / 'layer-00.json').write_text(json.dumps(dict(experts=experts)))

    def store(self, root, gate_up, down):
        """The set with these bits for the experts 0, 2, 4, 6."""
        tables = [np.repeat([row], 2, 1) for row in (gate_up, down)]
        return expert_store.Store(replace(PRECISION, source=dict(PRECISION.source, experts=root), experts=tables), 0)

    def test_formats_parts_and_pages(self):
        with tempfile.TemporaryDirectory() as root:
            self.fixture(root)
            for table in ((2, 2, 2, 2), (2, 2, 2, 2)), ((4, 4, 2, 2), (4, 4, 2, 2)), ((4, 4, 2, 2), (4, 4, 4, 4)):
                s = self.store(root, *table)
                for eid, gu, dn in zip((0, 2, 4, 6), *table):
                    self.assertEqual(s.formats(0, eid), (gu, dn))
                    gate, up, down = s.matrices(0, eid)
                    self.assertEqual((gate.nbytes, up.nbytes, down.nbytes), s.parts(0, eid))
                    self.assertTrue((gate.view(np.uint8) == eid + gu).all() and (down.view(np.uint8) == eid + dn).all())
                    self.assertEqual(gate.shape[1]*4, expert_store.PAGE[gu])
                    bits = s.bits(0, eid)
                    self.assertEqual(((bits >> 4) & 3, (bits >> 6) & 3), (2 if gu == 4 else 1, 2 if dn == 4 else 1))
            with self.assertRaisesRegex(ValueError, 'no gu4 pages of expert 0/4'):
                self.store(root, (4, 4, 4, 2), (2, 2, 2, 2)).matrices(0, 4)

    def test_hadamard_tile(self):
        t = expert_store.hadamard_tile().view(np.uint16).reshape(2, 2, 16, 16).transpose(0, 2, 1, 3).reshape(32, 32)
        h = (t.astype(np.uint32) << 16).view(np.float32)
        np.testing.assert_array_equal(h, C.hadamard32())
        np.testing.assert_allclose(h @ h, np.eye(32) * float(h[0, 0])**2 * 32, atol=1e-6)


@unittest.skipUnless(shutil.which('c++'), 'requires C++ for the CPU dataflow fixture')
class DispatchKernelTests(unittest.TestCase):
    """The actual v41_expert_jobs.cpp on host-backed pages: bank format bits ->
    job words 69/70, GDDR/RAM entries (segment word 71), rows, coefficients, inverse map."""
    BATCH = 6
    FMT = {1: (2, 2), 3: (4, 4), 5: (2, 4), 7: (4, 2)}       # eid -> (Gate/Up, Down) bits
    RAM = {5: 1, 7: 2}                                         # eid -> one-based segment

    def setUp(self):
        import ctypes as ct
        import subprocess
        from rapidtt.kernel_files import KERNELS
        from tests.test_v41_expert_replacement import _KERNEL, build
        dev = self.dev = resident(expert_set=store(self.FMT.__getitem__))
        bank = dev.plan.bank[2]
        base = 0
        self.expect = {}
        for eid in self.FMT:
            bits, (a, b, c) = dev.expert_set.bits(2, eid), dev.expert_set.parts(2, eid)
            if eid in self.RAM:
                seg = self.RAM[eid]
                dev.ram[2, eid] = seg-1, base
                bank[eid] = ((1 | bits) + 256*seg, base, base+a, base+a+b)
                self.expect[eid] = ((base, base+a, base+a+b), seg, self.FMT[eid])
                base += a+b+c
            else:
                ptrs = (0x1000000*eid, 0x1000000*eid+0x800000, 0x1000000*eid+0xc00000)
                bank[eid] = (1 | bits, *ptrs)
                self.expect[eid] = (ptrs, 0, self.FMT[eid])
        self.tensors, self.op, self.jobs = build(Storage(dev, 1, self.BATCH), batch=self.BATCH)
        np.testing.assert_array_equal(self.tensors[1].reshape(384, 4)[[1, 3, 5, 7, 9], 0],
                                      [2 | 0x50, 2 | 0xa0, 5 | 0x90, 5 | 0x60, 0])
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        api = tmp/'api/dataflow/dataflow_api.h'
        api.parent.mkdir(parents=True)
        api.touch()
        lib = tmp/'dispatch.so'
        # Without the panel cache the kernel uses its CB base directly (64-byte aligned on device).
        source = _KERNEL.replace('return uintptr_t(l1)+16;', 'return uintptr_t(l1)+64;')
        assert source != _KERNEL
        subprocess.run(['c++', '-std=c++20', '-O2', '-shared', '-fPIC', '-I', tmp, '-I', KERNELS,
                        *(f'-D{k}={v}' for k, v in self.op['defines'].items()), '-x', 'c++', '-', '-o', lib],
                       input=source, text=True, check=True)
        self.kernel = ct.CDLL(str(lib)).run
        self.kernel.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_uint32, ct.c_uint32]

    def test_wrong_and_missing_codes_rejected(self):
        from tests.test_v41_expert_replacement import build
        for code in (0x30 | 0x40, 0x10 | 0xc0, 0x10):     # not the store's Gate/Up, not its Down, no Down
            self.dev.plan.bank[2, 1] = (1 | code, 0x1000000, 0x1800000, 0x1c00000)
            with self.subTest(code=hex(code)), self.assertRaisesRegex(ValueError, 'wrong transport for expert 1'):
                build(Storage(self.dev, 1, self.BATCH), batch=self.BATCH)

    def test_formats_addresses_and_rows(self):
        route, inverse, stats = self.tensors[0], self.tensors[5], self.tensors[-1][0]
        route[:, :6] = 11                                   # absent expert in every unused slot
        route[:, 6:12] = np.arange(100, 136).reshape(6, 6)
        layout = {0: [1, 3, 5, 7, 9], 1: [7, 1], 3: [3, 5], 5: [5]}
        for r, eids in layout.items():
            route[r, :len(eids)] = eids
        edges = np.asarray([(t.ctypes.data, len(t), t.strides[0]) for t in self.tensors], np.uintp)
        args = np.asarray([*range(64, 64*len(self.tensors)+1, 64), *self.op['args']], 'I')
        self.assertEqual(self.kernel(edges.ctypes.data, args.ctypes.data, len(args), self.op['scratch']), 0)
        jobs = {int(job[3]): job for job in self.jobs[:int(self.jobs[0, 77])]}
        order = list(dict.fromkeys(e for r in sorted(layout) for e in layout[r] if e != 9))
        self.assertEqual(len(jobs), len(order))
        expected = np.full((self.BATCH, 16), 0xffffffff, 'I')
        first = 0
        for eid in order:
            rows = [r for r in sorted(layout) if eid in layout[r]]
            job = jobs[first]
            ptrs, seg, fmt = self.expect[eid]
            np.testing.assert_array_equal(job[:3], ptrs)
            self.assertEqual(int(job[4]), len(rows))
            self.assertEqual(tuple(int(v) for v in job[69:71]), fmt)
            self.assertEqual(int(job[71]), seg)
            np.testing.assert_array_equal(job[37:37+len(rows)], rows)
            slots = [layout[r].index(eid) for r in rows]
            np.testing.assert_array_equal(job[5:13][rows], route[rows, [6+s for s in slots]])     # in the lanes of the rows
            expected[rows, slots] = first + np.arange(len(rows))
            first += len(rows)
        np.testing.assert_array_equal(inverse, expected)
        self.assertEqual(list(stats[:4]), [2, 0, 2, 0])     # two GDDR and two RAM experts


@unittest.skipUnless(os.getenv('RAPIDTT_TTNN') == '1', 'requires an isolated Blackhole')
class TfmtKernelTests(unittest.TestCase):
    """What a card computes. Exact where the arithmetic is exact. The products of random data are checked at the precision of
    the FPU, which a float64 model cannot match bit for bit."""
    @classmethod
    def setUpClass(cls):
        import ttnn as tt
        cls.tt = tt
        cls.device = tt.open_mesh_device(mesh_shape=tt.MeshShape(1, 1), trace_region_size=32 << 20)
        cls.addClassCleanup(tt.close_mesh_device, cls.device)
        cls.h = weight_stream.place(tt, cls.device, expert_store.hadamard_tile())

    def upload(self, host):
        return self.tt.Tensor(np.ascontiguousarray(host, np.float32), self.tt.bfloat16).to(self.device)

    def rotate(self, x):
        src, dst = self.upload(x), self.upload(np.zeros_like(x))
        self.tt.generic_op([src, dst, self.h], expert_store.rotate_program(self.tt, self.device, src, dst, self.h, *x.shape))
        result = self.tt.to_dtype(dst.cpu(), self.tt.float32).to_numpy().copy()
        if x.shape == (1, 5120):
            row = self.upload(np.zeros_like(x))
            self.tt.generic_op([src, row], expert_store.rotate_program(self.tt, self.device, src, row, None, *x.shape))
            np.testing.assert_array_equal(self.tt.to_dtype(row.cpu(), self.tt.float32).to_numpy().view('I'), result.view('I'))
        return result

    def test_rotation(self):
        h = C.hadamard32()
        rng = np.random.default_rng(5)
        for rows, cols in ((1, 5120), (6, 5120), (32, 5120), (48, 2304)):
            with self.subTest(rows=rows, cols=cols):
                # exact design: integer inputs, products and FP32 sums exact; packer rounds to BF16
                xi = rng.integers(-4, 5, (rows, cols)).astype(np.float32)
                got = C.bf16_bits(self.rotate(xi))
                got = np.where(got == 0x8000, 0, got).astype(np.uint16)            # -0 == +0
                exact = (xi.reshape(rows, -1, 32).astype(np.float64) @ h).reshape(rows, cols)
                e32 = exact.astype(np.float32)
                self.assertTrue(np.array_equal(e32.astype(np.float64), exact))
                u = e32.view(np.uint32).astype(np.uint64)
                rne = ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)
                rha = ((u + 0x8000) >> 16).astype(np.uint16)
                bad = (got != rne) & (got != rha)
                print('TFMT2 rotate-exact %dx%d mismatches=%d ties=%d (rha %d)' % (
                    rows, cols, int(bad.sum()), int((rne != rha).sum()), int(((got == rha) & (rne != rha)).sum())), flush=True)
                self.assertFalse(bad.any(), 'rotation of exact integer inputs')
                # random data: HiFi4 FPU precision
                xr = C.bf16(rng.standard_normal((rows, cols)).astype(np.float32))
                got = self.rotate(xr).astype(np.float64)
                want = (xr.reshape(rows, -1, 32).astype(np.float64) @ h).reshape(rows, cols)
                rel = float(np.linalg.norm(got-want)/np.linalg.norm(want))
                same = float((C.bf16_bits(got.astype(np.float32)) == C.bf16_bits(want.astype(np.float32))).mean())
                print('TFMT2 rotate-random %dx%d rel_rms=%.3g identical=%.4f' % (rows, cols, rel, same), flush=True)
                self.assertLess(rel, 4e-3)        # BF16 output rounding alone is ~1.5e-3
                self.assertGreater(same, 0.8)

    def compact(self, w, k):
        """A BFP2 matrix as T1792-I packets, for one bank after the other, and their table (expert_packets.py)."""
        kind, (packets, table) = packed([C.pages(w, 2)], k)
        self.assertEqual(kind, expert_packets.TI)
        return packets, table.view('u1')

    def home(self, w, form, k):
        """A matrix as it is in GDDR. 1: compact, as TB1920 packets."""
        if form == expert_packets.TI:
            packets, table = self.compact(w, k)
            image = np.zeros((expert_packets.PAGES+8, 1920), 'u1')
            image[:expert_packets.PAGES] = trits.transcode(packets).view('u1').reshape(expert_packets.PAGES, -1)
            image[expert_packets.PAGES:, :expert_packets.LUT] = table
        else:
            image = expert_packets.native(C.pages(w, form), k)
        return weight_stream.place(self.tt, self.device, image.view('<u4'))

    def test_experts(self):
        """One to eight rows, as each card runs them: the rotation of the input, dispatch, Gate with Up, and Down, which on the
        leaf writes to the packet for the hub. The experts have every pair of formats, and two are compact. The hub reads one of
        these from host RAM."""
        tt, h, rng = self.tt, C.hadamard32(), np.random.default_rng(1017)
        box, mid = weight_stream.allocate_expert_mailbox(tt, self.device), expert_products.allocate_mid(tt, self.device)
        for t in box, mid:
            self.addCleanup(tt.deallocate, t)
        compact = expert_packets.TI, expert_packets.TI
        formats = {0: (2, 2), 2: (4, 4), 4: (2, 4), 6: (4, 2), 8: compact, 10: compact}     # of Gate and Up, and of Down
        layers = {LEAF: 0, HUB: 1}
        dev = resident(tt=tt, cards=[self.device]*2, expert_mailboxes=[box]*2, weight_pages=WeightPages(tt, self.device),
                       expert_set=store(formats.get, mid=[mid.buffer_address()]*2, warm_packet=1920, warm_layers={*layers.items()}))
        self.addCleanup(dev.weight_pages.close)
        bank, experts, homes = dev.plan.bank, {}, []
        for eid, (gu, dn) in formats.items():
            experts[eid] = [C.quantize(np.clip(rng.standard_normal(shape, 'f')*.03, -.06, .06), max(form, 2))
                            for shape, form in (((2304, 5120), gu), ((2304, 5120), gu), ((5120, 2304), dn))]
            homes += [self.home(w, form, k) for w, form, k in zip(experts[eid], (gu, gu, dn), expert_packets.WIDTHS, strict=True)]
            for card, layer in layers.items():
                bank[layer, eid] = card+1 | dev.expert_set.bits(layer, eid), *(t.buffer_address() for t in homes[-3:])
        # The hub reads expert 10 from host RAM, where the packets are in the order of the matrix.
        ram = []
        for w, k in zip(experts[10], expert_packets.WIDTHS, strict=True):
            packets, table = self.compact(w, k)
            ram += [packets[expert_packets.swizzle(k)].ravel(), table]
        dev.weight_pages.reserve([sum(map(len, ram))])
        segment, base = dev.ram[layers[HUB], 10] = dev.weight_pages.add(np.concatenate(ram).view('<u4'))
        dev.weight_pages.finish()
        size = expert_packets.matrix_bytes(expert_packets.TI)
        bank[layers[HUB], 10] = HUB+1 | dev.expert_set.bits(0, 10) | segment+1 << 8, base, base+size, base+2*size

        storage = Storage(dev, 0, 1)
        self.addCleanup(storage.close)
        for rows in (1, 3, 5, 8):
            x, coeff = C.bf16(rng.standard_normal((rows, 5120), 'f')), rng.uniform(.05, .9, (rows, 6)).astype('f')
            ids = np.array([rng.permutation([*formats, 1])[:6] for _ in range(rows)])       # 1 belongs to the other rank
            info = np.zeros((rows, 32), 'I')
            info[:, :6], info[:, 6:12] = ids, coeff.view('I')
            want = {}
            for r, slot in np.ndindex(rows, 6):
                if (eid := int(ids[r, slot])) in experts:
                    gate, up, down = experts[eid]
                    y = self.turned(x[r:r+1], h)
                    y = swiglu(y @ gate.T, y @ up.T)*coeff[r, slot]
                    want[r, slot] = (y if formats[eid][1] == 4 else self.turned(y, h)) @ down.T
            for card, layer in layers.items():
                got, places = self.run_layer(Graph(storage, card, rows, []), layer, x, info)
                for r, slot in np.ndindex(rows, 6):
                    eid = int(ids[r, slot])
                    with self.subTest(card=card, rows=rows, row=r, expert=eid, formats=formats.get(eid)):
                        self.assertEqual(places[r, slot] == 0xffffffff, eid not in experts)
                        if eid in experts:
                            y = got[r, slot] if card == LEAF else got[places[r, slot]]
                            self.assertLess(np.linalg.norm(y-want[r, slot]), 1e-2*np.linalg.norm(want[r, slot]))

    @staticmethod
    def turned(x, h):
        return (x.reshape(len(x), -1, 32).astype('d') @ h).reshape(x.shape)

    def run_layer(self, g, layer, x, info):
        """What the experts give, on the leaf for [row, slot], on the hub for [place], and the table of the places."""
        self.addCleanup(g.close)
        tt, rows, g.layer = self.tt, g.batch, layer
        source = g.bf16(rows, 5120)
        tt.copy_host_to_device_tensor(tt.Tensor(x, tt.bfloat16), source)
        if choose('experts.gate', rows=rows) != 'multicast':        # which rotates its input itself
            source, plain = g.bf16(rows, 5120), source
            expert_store.rotate(g, plain, source)
        hidden, out, places = g.bf16(6*rows, 2304), g.empty(6*rows, 5120), g.empty(rows, 16)
        if g.card == LEAF:
            expert_fold.prepare_return(g, places, None)
        expert_products.append(g, source, hidden, out, dispatch(g, g.const(info), source, hidden, out, places))
        execute(g)
        if g.card == LEAF:          # behind a page with the places
            return g.ep_tx[0].cpu().to_numpy()[1:].view('f').reshape(rows, 6, 5120), places.cpu().to_numpy()
        return out.cpu().to_numpy().view('f'), places.cpu().to_numpy()


if __name__ == '__main__':
    unittest.main()
