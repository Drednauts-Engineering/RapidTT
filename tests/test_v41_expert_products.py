"""Routed experts on the card: the programs of Gate and Down, their dispatch, and the panel cache.

CPU only: descriptors and graph wiring (mock TT-NN), the dispatch kernel's TFMT cache class (host
fixture), and a host model that runs the real movers and compute kernels on three threads (tfmt_ep_host.cpp).
"""
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

import numpy as np

from rapidtt.v41 import weight_stream, expert_products
from rapidtt.v41.weight_stream import DOWN, EXPERT, GATE

HERE = Path(__file__).resolve().parent


def mock_tt():
    tt = MagicMock()
    tt.RuntimeArgs.side_effect = lambda: defaultdict(dict)
    tt.CBDescriptor.side_effect = lambda size, cores, formats: (size, formats)
    tt.CBFormatDescriptor.side_effect = lambda i, dtype, page, tile=None: (i, page, dtype, tile)
    tt.ProgramDescriptor.side_effect = SimpleNamespace
    tt.KernelDescriptor.side_effect = SimpleNamespace
    tt.ComputeConfigDescriptor.side_effect = SimpleNamespace
    tt.DataMovementConfigDescriptor.side_effect = lambda *args: args
    tt.TensorAccessorArgs.return_value.get_compile_time_args.return_value = [0]
    return tt


def buf(addr=4096, rows=48):
    return SimpleNamespace(buffer_address=lambda: addr, shape=(rows, 16))


def program(dims, m, *, cold, middle=0, xcast=False, slots=36, workers=110, early=False, **options):
    tt = mock_tt()
    device = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=workers//10, y=10))
    gate = dims[3] == GATE
    return tt, expert_products.descriptor(tt, device, dims, buf(), buf(), buf(), m, slots=slots,
                                  pages=buf() if cold else None, middle=middle, hadamard=8192 if gate else 0,
                                  mailbox=0x40000 if xcast or early or (gate and m == 1) else 0, xcast=xcast, early=early, **options)


def cb_table(desc):
    caps, sizes = [0]*32, [0]*32
    for size, formats in desc.cbs:
        for i, page, _, _ in formats:
            assert size % page == 0
            caps[i], sizes[i] = size//page, page
    return caps, sizes


class DescriptorTests(unittest.TestCase):
    def test_cbs_defines_and_budget(self):
        for dims in EXPERT:
            gate = dims[3] == GATE
            for m in (1, 2, 4, 8):
                for cold in (False, True):
                    for xcast in (False, True) if gate and m == 8 else (False,):
                        with self.subTest(gate=gate, m=m, cold=cold, xcast=xcast):
                            tt, desc = program(dims, m, cold=cold, xcast=xcast, slots=48)
                            total = sum(size for size, _ in desc.cbs)
                            self.assertLessEqual(total, weight_stream.EXPERT_CB_BYTES)
                            caps, sizes = cb_table(desc)
                            blocks = dims[1]//256
                            tiles = blocks*8
                            hot = 2
                            self.assertEqual((caps[1], sizes[1], caps[4]), (hot*tiles, 576, hot*tiles))
                            self.assertEqual((caps[6], sizes[6], caps[14]), (hot*tiles, 320, hot*tiles))
                            self.assertEqual((caps[0], sizes[0]), (dims[1]//32*(1 if gate else 2), 64*m))
                            self.assertEqual(sizes[16], 64*m if gate else 128*m)
                            c4, c2 = expert_products.COLD_SLOTS[dims[3]]
                            self.assertEqual((caps[12], caps[13]), (tiles*c4, tiles*c2) if cold else (0, 0))
                            self.assertEqual(caps[19], tiles*(2 if gate else 1) if cold else 0)
                            self.assertEqual((caps[17], caps[20]), (caps[19], 2*expert_products.burst(blocks)) if cold else (0,0))
                            if cold:
                                self.assertEqual(sizes[15], 1792*blocks+1088)
                            self.assertEqual(bool(caps[25]), xcast)
                            defines = [dict(k.defines) for k in desc.kernels]
                            d = defines[0]
                            self.assertEqual(d['EXPERT_COLD'], str(int(cold)))
                            self.assertEqual(d.get('EXPERT_XCAST'), '1' if xcast else None)
                            self.assertEqual(d.get('EXPERT_XROT'), '1' if xcast else None)
                            self.assertEqual(d.get('EXPERT_XONE'), '1' if gate and m == 1 else None)
                            self.assertEqual(d['RAPIDTT_ROWS'], str(m))
                            compute = desc.kernels[2]
                            self.assertEqual(compute.config.math_fidelity, tt.MathFidelity.HiFi4)
                            self.assertTrue(compute.config.fp32_dest_acc_en)

    def test_the_variant_that_serves(self):
        """The draft uses the same scheduling options and split window but receives a rotated X."""
        served = dict(EP_FAST='7323783', EP_W3='1', EP_W4='63', EP_W5='1', EP_W7='1')
        options = lambda desc: {k: v for k, v in desc.kernels[0].defines if k in served or k in ('EP_W6', 'EP_W8')}
        for dims in EXPERT:
            for m in (1, 2, 4, 8):
                self.assertEqual(options(program(dims, m, cold=True)[1]), served)
            draft = program(dims, 8, cold=False, slots=15, middle=128, swizzled=False, draft=True, xcast=dims[3] == GATE)[1]
            self.assertEqual(options(draft), served)
            self.assertIn('EP_SOON', dict(draft.kernels[0].defines))
            self.assertEqual(cb_table(draft)[0][28], int(dims[3] == DOWN))
            self.assertNotIn('EXPERT_XROT', dict(draft.kernels[0].defines))

    def test_first_projection(self):
        """The target asks for no weights ahead of its input or its window."""
        for dims in EXPERT:
            for rows, slots, cast in [(1, 6, False), (4, 24, False), (8, 36, True), (8, 48, True), (8, 96, False)]:
                _, desc = program(dims, rows, cold=True, warm=2, slots=slots, middle=128, xcast=dims[3] == GATE and cast)
                self.assertNotIn('EP_SOON', dict(desc.kernels[0].defines))

    def test_rejects_bad_geometry(self):
        with self.assertRaises(ValueError):
            program(EXPERT[0], 4, cold=False, xcast=True)
        with self.assertRaises(ValueError):
            program(EXPERT[1], 8, cold=False, xcast=True)
        with self.assertRaises(ValueError):
            program(EXPERT[0], 8, cold=False, xcast=True, workers=70)


GATE2, GATE4 = 72*21*2560, 72*21*4608          # one Gate (or Up) matrix, BFP2 / BFP4 pages
DOWN2, DOWN4 = 160*9*2560, 160*9*4608


def fmt_bits(gu, dn):
    return ({2: 1, 4: 2}[gu] << 4) | ({2: 1, 4: 2}[dn] << 6)


class EngineWiringTests(unittest.TestCase):
    """One layer through execution.Group on mock cards: dispatch, programs, rotation."""

    def group(self, rank, batch):
        from unittest.mock import patch
        from rapidtt.v41.executor import Group
        from tests import v41_graph
        e = v41_graph.engine(rank)
        e.storage.dev.expert_set.parts = lambda layer, eid: (GATE2, GATE2, DOWN4)
        with patch('rapidtt.v41.executor.Graph', v41_graph.Census):
            group = Group(e, batch, [])
        return group

    def programs(self, ops, name):
        found = []
        for _, _, desc in ops:
            for k in getattr(desc, 'kernels', ()):
                if str(getattr(k, 'kernel_source', '')).endswith(name):
                    found.append(desc)
                    break
        return found

    def test_two_programs_per_card_and_fused_rotation(self):
        from unittest.mock import patch
        for batch in (1, 3, 6, 8):
            with self.subTest(batch=batch):
                group = self.group(1, batch)
                g, p = group.g, group.peer
                i, j = len(g.ops), len(p.ops)
                with patch('rapidtt.v41.parallel.qdsao'):
                    group.begin_layer(20)
                group.distribute(1)
                group.experts()
                fused = weight_stream.tile_m(batch) == 8
                for card, ops in ((g, g.ops[i:]), (p, p.ops[j:])):
                    ep = self.programs(ops, 'v41_expert_products_io.cpp')
                    self.assertEqual(len(ep), 2)
                    rotation = self.programs(ops, 'v41_expert_rotate_io.cpp')
                    self.assertEqual(len(rotation), 0 if fused else 1)
                    gate, down = (dict(d.kernels[0].defines) for d in ep)
                    self.assertEqual(gate['RAPIDTT_STRIPES'], '72')
                    self.assertEqual(down['RAPIDTT_STRIPES'], '160')
                    self.assertEqual(gate.get('EXPERT_XROT'), '1' if fused else None)
                    self.assertEqual(gate['EXPERT_COLD'], str(int(card.card == 0)))
                    self.assertEqual(down['EXPERT_COLD'], str(int(card.card == 0)))
                    disp = self.programs(ops, 'v41_expert_jobs.cpp')
                    self.assertEqual(len(disp), 1)
                    if not fused:
                        self.assertEqual(rotation[0] is disp[0], batch == 1)
                    d = dict(disp[0].kernels[0].defines)
                    self.assertEqual(d['RAPIDTT_EP_TILE'], str(weight_stream.tile_m(batch)))


def tfmt_device(capacity=2, seeds=None):
    """Layer 2 of rank 1: eid 1 a cold-class card-0 home, eid 3 on card 1, odd eids >= 5 in RAM; every
    seventh RAM expert has the hot class (BFP4 Gate/Up). Seeds: the first cold-class RAM experts, or given."""
    from tests.test_v41_expert_jobs import resident, store
    hot = lambda eid: eid % 7 == 0 or eid == 3                  # noqa: E731
    dev = resident(panel_cache=True, expert_set=store(lambda eid: (4 if hot(eid) else 2, 4)))
    parts = dev.expert_set.parts
    bank = dev.plan.bank[2]
    bank[1] = (1 | fmt_bits(2, 4), 0x1000000, 0x1800000, 0x2000000)
    bank[3] = (2 | fmt_bits(4, 4), 0x1000000, 0x1800000, 0x2000000)
    used = [0]*128
    for i, eid in enumerate(range(5, 384, 2)):
        segment = i % 128
        a, b, c = parts(2, eid)
        base = used[segment]
        used[segment] += (a+b+c+63)//64*64
        dev.ram[2, eid] = segment, base
        bank[eid] = ((1 | fmt_bits(*((4, 4) if hot(eid) else (2, 4)))) + 256*(segment+1), base, base+a, base+a+b)
    seeds = seeds or [eid for eid in range(5, 384, 2) if not hot(eid)][:capacity]          # 5, 9, ...
    dev.panel_slots = {2: tuple((eid, *(0x10000000+(3*i+j)*0x800000 for j in range(3)))
                                for i, eid in enumerate(seeds))}
    return dev


@unittest.skipUnless(sys.platform == 'linux' and shutil.which('c++'), 'Linux host kernel fixture')
class DispatchCacheTests(unittest.TestCase):
    """v41_expert_jobs.cpp with RAPIDTT_EP_TILE and RAPIDTT_PANEL_CACHE (host graph ABI)."""
    batch = 6

    seeds = None

    @classmethod
    def setUpClass(cls):
        import ctypes as ct
        from rapidtt.v41.graph import Storage
        from tests import test_v41_expert_replacement as panel
        tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        api = tmp/'api/dataflow/dataflow_api.h'
        api.parent.mkdir(parents=True)
        api.touch()
        cls.panel = panel
        _, op, _ = panel.build(Storage(tfmt_device(), 1, cls.batch), batch=cls.batch)
        lib = tmp/'dispatch.so'
        subprocess.run(['c++', '-std=c++20', '-O2', '-shared', '-fPIC', '-I', tmp, '-I', panel.KERNELS,
                        *(f'-D{k}={v}' for k, v in op['defines'].items()), '-x', 'c++', '-', '-o', lib],
                       input=panel._KERNEL, text=True, check=True)
        cls.kernel = ct.CDLL(str(lib)).run
        cls.kernel.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_uint32, ct.c_uint32]

    def setUp(self):
        from rapidtt.v41.graph import Storage
        dev = tfmt_device(seeds=self.seeds)
        self.tensors, self.op, self.jobs = self.panel.build(Storage(dev, 1, self.batch), batch=self.batch)
        self.route, self.inverse = self.tensors[0], self.tensors[5]
        self.stats, self.state, self.failed = [t[0] for t in self.tensors[-3:]]
        self.flag_address = 64*len(self.tensors)
        self.dest = [s[1:] for s in dev.panel_slots[2]]
        self.ram = dev.plan.bank[2]

    def replay(self):
        edges = np.asarray([(t.ctypes.data, len(t), t.strides[0]) for t in self.tensors], np.uintp)
        args = np.asarray([*range(64, self.flag_address+1, 64), *self.op['args']], 'I')
        self.assertEqual(self.kernel(edges.ctypes.data, args.ctypes.data, len(args), self.op['scratch']), 0)
        return self.jobs

    def test_class_fills_hits_and_bypass(self):
        if self.seeds:
            self.skipTest('two small slots only')
        self.assertEqual(self.op['defines']['RAPIDTT_EP_TILE'], '8')
        self.assertEqual(self.state[656], 0b1010)                                  # both slots: BFP4 Down only
        self.route[:, :6] = 384
        self.route[:, 6:12] = np.arange(100, 136).reshape(6, 6)
        # Row 0: seed 5 (hit), 11 (cold miss: evicts the idle seed 9), 7 (hot class: bypass), 1 (card-0 home).
        self.route[0, :4] = [5, 11, 7, 1]
        self.route[2, :2] = [11, 7]
        jobs = self.replay()
        self.assertEqual(jobs[0, 77], 4)
        np.testing.assert_array_equal(jobs[:4, 69:71], [[2, 4], [2, 4], [4, 4], [2, 4]])
        np.testing.assert_array_equal(jobs[0, :3], self.dest[0])                 # seed hit
        np.testing.assert_array_equal(jobs[0, [71, 72, 73, 78, 79]], 0)
        np.testing.assert_array_equal(jobs[1, [72, 73, 78, 79]],                # fill into the free slot
                                      [*self.dest[1][:2], self.flag_address, self.dest[1][2]])
        self.assertEqual(jobs[1, 71], int(self.ram[11, 0]) >> 8)
        self.assertEqual(jobs[2, 71], int(self.ram[7, 0]) >> 8)                        # hot class bypasses
        np.testing.assert_array_equal(jobs[2, [72, 73, 78, 79]], 0)
        np.testing.assert_array_equal(jobs[1, 5:13], [101, 0, 112, 0, 0, 0, 0, 0])   # EP lane coefficients
        np.testing.assert_array_equal(jobs[:4, 3:5], [[0, 1], [1, 2], [3, 2], [5, 1]])
        np.testing.assert_array_equal(jobs[:4, 14:16], [[0, 6]]*4)                 # one Down window
        np.testing.assert_array_equal(self.state[:4], [1, 1, 1, 1])                # hit, fill, bypass (7), eviction
        again = self.replay()
        np.testing.assert_array_equal(again[1, :3], self.dest[1])                # the fill is now a hit
        np.testing.assert_array_equal(again[1, [71, 72, 73, 78, 79]], 0)
        self.assertEqual(again[2, 71], int(self.ram[7, 0]) >> 8)


class DispatchCapacityTests(DispatchCacheTests):
    """Slots of both sizes: seeds 5 and 9 (BFP2 Gate/Up) and 7 (BFP4 Gate/Up and Down)."""
    seeds = [5, 7, 9]

    def test_capacity_bits_and_fitting_slots(self):
        self.assertEqual(self.state[656], 0b10 | 0b11 << 2 | 0b10 << 4)
        self.route[:, :6] = 384
        self.route[:, 6:12] = np.arange(100, 136).reshape(6, 6)
        # 11 and 13 (BFP2 Gate/Up) evict the oldest fitting slots 0 and 1 (the big one); 21 (BFP4 Gate/Up)
        # then finds the only big slot protected and bypasses, without blocking later small fills.
        self.route[0, :4] = [11, 13, 21, 1]
        jobs = self.replay()
        np.testing.assert_array_equal(jobs[:4, 69:71], [[2, 4], [2, 4], [4, 4], [2, 4]])
        np.testing.assert_array_equal(jobs[0, [72, 73, 79]], self.dest[0])
        np.testing.assert_array_equal(jobs[1, [72, 73, 79]], self.dest[1])
        np.testing.assert_array_equal(jobs[2, [72, 73, 78, 79]], 0)
        self.assertEqual(jobs[2, 71], int(self.ram[21, 0]) >> 8)
        np.testing.assert_array_equal(self.state[:4], [0, 2, 1, 2])
        # Next dispatch: only 21 is routed; the big slot (13) is free to evict, the small ones never fit.
        self.route[0, :4] = [21, 384, 384, 384]
        jobs = self.replay()
        np.testing.assert_array_equal(jobs[0, [72, 73, 79]], self.dest[1])
        np.testing.assert_array_equal(self.state[:4], [0, 3, 1, 3])
        jobs = self.replay()
        np.testing.assert_array_equal(jobs[0, :3], self.dest[1])                  # and now hits
        np.testing.assert_array_equal(self.state[:4], [1, 3, 1, 3])


class TableStoreTests(unittest.TestCase):
    """With a per-expert format table the real expert_store.Store drives the bank bits and the sizes."""

    def test_store_table_drives_bits_and_parts(self):
        from rapidtt.v41 import expert_store
        from rapidtt.spec import PRECISION
        rng = np.random.default_rng(3)
        gu = np.full((40, 384), 2, np.int8)
        dn = np.where(rng.random((40, 384)) < 0.1, 4, 2).astype(np.int8)
        hot = rng.random((40, 384)) < 0.05
        gu[hot], dn[hot] = 4, 4
        store = expert_store.Store(replace(PRECISION, experts=(gu, dn)), 0)
        for layer, eid in ((0, 0), (7, 42), (39, 382)):
            want = (int(gu[layer, eid]), int(dn[layer, eid]))
            self.assertEqual(store.formats(layer, eid), want)
            self.assertEqual(store.bits(layer, eid), (expert_store.CODES[want[0]] << 4) | (expert_store.CODES[want[1]] << 6))
            self.assertEqual(store.parts(layer, eid), (expert_store.matrix_bytes('gate', want[0]),)*2 +
                             (expert_store.matrix_bytes('down', want[1]),))


@unittest.skipUnless(sys.platform == 'linux' and shutil.which('c++'), 'Linux host kernel model')
class HostModel(unittest.TestCase):
    """Real movers and compute on three threads per worker, all workers in turn (tfmt_ep_host.cpp), compiled as they serve."""
    warm = 0                # EXPERT_WARM: compact homes on the card
    middle = 128            # 0: Gate and Down exchange their rows through DRAM
    workers = 110
    fills = False           # EXPERT_FILL_TB: compact homes are filled
    aside = None            # the cores that bring experts beside the program
    options = ()            # of the model itself

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        for h in ('api/dataflow/dataflow_api.h', 'internal/firmware_common.h', 'api/compute/matmul.h',
                  'api/compute/compute_kernel_hw_startup.h', 'api/compute/clamped_silu_glu.h',
                  'api/compute/tile_move_copy.h', 'api/compute/reconfig_data_format.h'):
            (cls.tmp/h).parent.mkdir(parents=True, exist_ok=True)
            (cls.tmp/h).touch()
        cls.built = {}

    def exe(self, dims, m, cold, xcast=False, early=False):
        key = (dims, m, cold, xcast, early, self.warm, self.fills, self.aside is None, self.middle, self.workers, self.options)
        if key not in self.built:
            native = dims[3] == DOWN and not cold and self.middle       # card 1 writes into the packet of the hub
            _, desc = program(dims, m, cold=cold, xcast=xcast, slots=48, middle=self.middle, warm=self.warm, workers=self.workers,
                              early=early, reply=(buf(),)*3 if native else None, fills=self.fills and cold,
                              aside=self.aside if cold else None)
            caps, sizes = cb_table(desc)
            defines = dict(desc.kernels[0].defines)
            defines.pop('GRAPH_REV')
            path = self.tmp/f'model{len(self.built)}'
            subprocess.run(['c++', '-std=c++20', '-O2', '-g', '-pthread', '-no-pie', '-I', self.tmp, '-I', weight_stream.KERNELS,
                            *(f'-D{k}={v}' for k, v in defines.items()), f'-DTEST_GATE={int(dims[3] == GATE)}', *self.options,
                            '-DCAPS='+','.join(map(str, caps)), '-DPSIZE='+','.join(map(str, sizes)),
                            str(HERE/'tfmt_ep_host.cpp'), '-o', str(path)], check=True)
            self.built[key] = path
        return self.built[key]

    def run_model(self, batch, jobs, *, cold, seed=1, early=False):
        """Gate, then Down with its output. The model compares every page, credit and output word."""
        m = weight_stream.tile_m(batch)
        head = np.asarray([batch, len(jobs), seed], 'I').tobytes()
        body = b''.join(np.asarray([gu, dn, kind, n, *rows, *coeff], 'I').tobytes()
                        for gu, dn, kind, n, rows, coeff in jobs)
        gate = subprocess.run([self.exe(EXPERT[0], m, cold, xcast=m == 8)], input=head+body,
                              stdout=subprocess.PIPE, check=True, timeout=600).stdout
        counts = np.frombuffer(gate[:16], 'I')
        mid = gate[16:]
        down = subprocess.run([self.exe(EXPERT[1], m, cold, early=early)], input=head+body+mid,
                              stdout=subprocess.PIPE, check=True, timeout=600).stdout
        rows = sum(j[3] for j in jobs)
        bad = sum(j[3] for j in jobs if j[2] in (3, 4, 6))
        np.testing.assert_array_equal(counts[:2], [rows*72*2, bad*72*2])
        np.testing.assert_array_equal(np.frombuffer(down[:16], 'I')[:2], [rows*160*2, bad*160*2])
        return counts


class HostModelTests(HostModel):
    def scenario(self, rng, batch, cold, pool=None, kinds=None):
        """Jobs as the EP dispatch forms them: each source row picks min(6, pool) distinct experts;
        one job per distinct expert in encounter order, with its source rows."""
        pool = int(rng.integers(1, 6*batch+1)) if pool is None else pool
        rows = {}
        for r in range(batch):
            for e in rng.choice(pool, size=min(6, pool), replace=False):
                rows.setdefault(int(e), []).append(r)
        jobs = []
        for e, rs in rows.items():
            kind = int(rng.choice(kinds or ([0, 0, 1, 2, 3, 4] if cold else [0, 0, 0, 3])))
            formats = [2,4] if kind in (0,2,3) else [1,2,4]     # who comes in TI fills compact homes: test_v41_expert_homes_compact.py
            jobs.append((int(rng.choice(formats)), int(rng.choice(formats)), kind, len(rs), rs,
                         rng.integers(1, 1 << 31, len(rs))))
        return jobs

    def test_ti_channels(self):
        # Exact TI packet decode, natives, valid fills, truncated segments,
        # nonfinite coefficients (moved without sanitizing), both orderings.
        jobs = [(g,d,k,1,[j%6],[0x7fc00000 if j==1 else 0x3f800000])
                for j,(g,d,k) in enumerate([(2,2,0),(2,4,0),(4,2,0),(1,1,1),(4,4,2),
                                             (1,2,1),(2,1,1),(2,2,3),(1,1,4),(2,4,4),(4,4,3)])]
        for self.middle in (128, 0):
            self.run_model(6,jobs,cold=True)
            self.run_model(6,jobs[:3],cold=True)

    def test_gddr_fallback(self):
        self.middle = 0
        rng = np.random.default_rng(1214)
        self.run_model(6, [], cold=True)
        self.run_model(6, self.scenario(rng,6,True,pool=36), cold=True)
        self.run_model(8, self.scenario(rng,8,False,pool=48), cold=False)
        for batch in (1,2,4):
            self.run_model(batch, self.scenario(rng,batch,True), cold=True)

    def test_b6_cold(self):
        rng = np.random.default_rng(6)
        for seed in range(2):
            self.run_model(6, self.scenario(rng, 6, True), cold=True, seed=seed)

    def test_b8_full_card1(self):
        rng = np.random.default_rng(8)
        self.run_model(8, self.scenario(rng, 8, False, pool=48), cold=False)

    def test_narrow_batches(self):
        rng = np.random.default_rng(9)
        for batch, cold in ((1, True), (2, False), (3, True), (4, False), (5, True), (7,True)):
            with self.subTest(batch=batch, cold=cold):
                self.run_model(batch, self.scenario(rng, batch, cold), cold=cold)

    def test_cold_card_without_ram_jobs_splits_pages(self):
        rng = np.random.default_rng(11)
        self.run_model(6, self.scenario(rng, 6, True, pool=20, kinds=[0, 0, 3]), cold=True)
        self.run_model(6, self.scenario(rng, 6, True, pool=20, kinds=[1, 2]), cold=True)

    def test_empty_and_single(self):
        rng = np.random.default_rng(10)
        self.run_model(6, [], cold=True)
        self.run_model(6, self.scenario(rng, 6, True, pool=1), cold=True)


if __name__ == '__main__':
    unittest.main()
