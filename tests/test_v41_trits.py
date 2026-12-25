"""The compact homes of experts on a card: packets of three trits in five bits (TB1920, "card": "tb1920" of a precision profile). CPU only.

1. Codec (rapidtt/v41/trits.py): exact round trips, every codeword of three trits in every position, the conversion from the packets of the disk
   (T1792-I) against a plain one in base 3, and inputs with a negative zero or other digits are refused.
2. The program for the SFPU (kernels/v41_home_sfpu.hpp): its instructions on a model with 32 lanes, for both places of the result and for both
   kinds of right shift, against the codec. The program for T1792-I on the same model shows that the model is right. 174 instructions
   against 926.
3. The store: every packet of a compact home is converted in place. What the RAM of the host has stays as it is.
4. Descriptors: EXPERT_WARM = 2 only changes the define. Every circular buffer has the size that it has with EXPERT_WARM = 1.
5. A model of the host with three threads (tests/tfmt_ep_host.cpp) and EXPERT_WARM = 2: the real movers and the compute kernel with jobs of
   compact homes, of native pages and of RAM, fills, invalid homes, 1 to 8 rows, Gate and Down.
6. With EXPERT_WARM 0 or 1 no kernel contains code for TB1920."""
from dataclasses import replace
import errno
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from rapidtt.spec import PRECISION
from rapidtt.v41 import expert_packets, weight_stream, trits, expert_products, expert_homes
from rapidtt.v41.weight_stream import DOWN, EXPERT, GATE
from tests import test_v41_expert_products as fast

HERE = Path(__file__).resolve().parent
KERNELS = Path(weight_stream.KERNELS)
CXX = shutil.which('c++')
needs_cxx = unittest.skipUnless(sys.platform == 'linux' and CXX, 'Linux host kernel model')


def pages(rng, n, p0=.45):
    tr = rng.choice([0, 1, 3], size=(n, 8192), p=[p0, (1-p0)/2, (1-p0)/2]).astype('u1')
    by = (tr[:, 0::4] | tr[:, 1::4] << 2 | tr[:, 2::4] << 4 | tr[:, 3::4] << 6).astype('u1')
    return by.view('<u4').reshape(n, 512), rng.integers(0, 256, (n, 128), dtype='u1')


def t1792(rng, n):
    p = np.empty((n, 1792), 'u1')
    p[:, :1536] = rng.integers(0, 243, (n, 1536))
    p[:, 1536:] = rng.integers(0, 256, (n, 256))
    return p


class Codec(unittest.TestCase):
    def test_round_trip_and_every_codeword(self):
        rng = np.random.default_rng(3)
        for p0 in (0., .3, .45, .9, 1.):
            mant, idx = pages(rng, 40, p0)
            pk = trits.encode(mant, idx)
            self.assertEqual(pk.shape, (40, trits.WORDS))
            m2, i2 = trits.decode(pk)
            np.testing.assert_array_equal(m2, mant)
            np.testing.assert_array_equal(i2, idx)
            np.testing.assert_array_equal(trits.decode(pk.view('u1'))[0], mant)      # u8 packets as stored in an image
        tri = [(a, b, c) for a in (0, 1, 3) for b in (0, 1, 3) for c in (0, 1, 3)]
        ex = np.zeros((27*16, 512), '<u4')
        for k, t3 in enumerate(tri):
            for i in range(16):
                for r in range(5):
                    for j, t in enumerate(t3):
                        trits._vec(ex[k*16+i][None], 3*r+j)[:] = t << (2*i)
        np.testing.assert_array_equal(trits.decode(trits.encode(ex, np.zeros((len(ex), 128), 'u1')))[0], ex)
        self.assertEqual((trits.PACKET, trits.INDEX, trits.VECTORS), (1920, 1792, 14))

    def test_refuses_what_it_cannot_carry(self):
        bad = np.zeros((1, 512), '<u4')
        bad[0, 7] = 2 << 10                                  # negative zero in a coded vector
        with self.assertRaises(ValueError):
            trits.encode(bad, np.zeros((1, 128), 'u1'))
        ok = np.zeros((1, 512), '<u4')
        ok[0, 449] = 0xaaaaaaaa                              # the literal vector carries any bytes
        np.testing.assert_array_equal(trits.decode(trits.encode(ok, np.zeros((1, 128), 'u1')))[0], ok)
        p = t1792(np.random.default_rng(1), 2)
        p[1, 9] = 243
        with self.assertRaises(ValueError):
            trits.transcode(p)
        both = np.zeros((1, 480), '<u4')
        both[0, 0] = both[0, 1] = 2                          # W1 and W2 both escape: never produced
        with self.assertRaises(ValueError):
            trits.decode(both)

    def test_t1792_transcode_against_plain_base3(self):
        rng = np.random.default_rng(5)
        p = t1792(rng, 48)
        mant, idx = trits.from_t1792(p)

        def off(v, j):
            return 256*(v//2)+8*(j//4)+4*(v % 2)+j % 4
        data = np.zeros((48, 2048), 'u1')
        for j in range(128):
            for v in range(12):
                x = p[:, off(v, j)].astype(int)
                for d in range(5):
                    code = x % 3
                    code = np.where(code == 2, 3, code)
                    x //= 3
                    data[:, off(12+v//4 if d == 4 else v, j)] |= (code << (2*(v % 4 if d == 4 else d))).astype('u1')
            data[:, off(15, j)] = p[:, off(12, j)]
            np.testing.assert_array_equal(idx[:, j], p[:, off(13, j)])
        np.testing.assert_array_equal(mant.view('u1').reshape(48, 2048), data)
        np.testing.assert_array_equal(trits.transcode(p), trits.encode(mant, idx))                      # C++ and NumPy
        room = np.empty((48, 1920), 'u1')
        self.assertIs(trits.transcode(p, room), room)
        np.testing.assert_array_equal(room.view('<u4'), trits.transcode(p))
        for bad in (room[1:], np.empty((48, 3840), 'u1')[:, ::2]):
            with self.assertRaisesRegex(ValueError, 'not the room'):
                trits.transcode(p, bad)
        m2, i2 = trits.decode(trits.transcode(p))
        np.testing.assert_array_equal(m2, mant)
        np.testing.assert_array_equal(i2, idx)
        lut = rng.integers(0, 2**32, 256, dtype=np.uint64).astype('<u4')
        native = trits.native(m2, i2, lut)
        self.assertEqual(native.shape, (48, 2560))
        m3, words = trits.split_native(native)
        np.testing.assert_array_equal(m3, mant)
        np.testing.assert_array_equal(words.reshape(48, 128), lut[idx])


@needs_cxx
class Sfpu(unittest.TestCase):
    def test_device_program_on_the_lane_model(self):
        rng = np.random.default_rng(7)
        src = (KERNELS/'v41_packet_sfpu.hpp').read_text()
        block = src[src.index('#ifdef TRISC_MATH\nnamespace trits {'):src.index('#include "v41_expert_short_pack.hpp"')]
        sets = [pages(rng, 60, p0)[0] for p0 in (0., .3, .45, .9)]
        lit = pages(rng, 16)[0]
        trits._vec(lit, 15)[:] = rng.integers(0, 2**32, (16, 32), dtype=np.uint64).astype('<u4')
        tri = [(a, b, c) for a in (0, 1, 3) for b in (0, 1, 3) for c in (0, 1, 3)]
        ex = np.zeros((27*16, 512), '<u4')
        for k, t3 in enumerate(tri):
            for i in range(16):
                for r in range(5):
                    for j, t in enumerate(t3):
                        trits._vec(ex[k*16+i][None], 3*r+j)[:] = t << (2*i)
        mant = np.concatenate(sets+[lit, ex, np.zeros((2, 512), '<u4')])

        def cb20(packets, size):
            p = rng.integers(0, 256, (len(packets), 4096), dtype='u1')      # stale tail (page 0 carries a LUT there)
            p[:, :size] = np.ascontiguousarray(packets).view('u1').reshape(len(packets), size)
            return p
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            (tmp/'trits_only.hpp').write_text(block)
            for arithmetic in (0, 1):
                exe = tmp/f'sim{arithmetic}'
                subprocess.run([CXX, '-std=c++20', '-O2', f'-DSHIFT_ARITHMETIC={arithmetic}', '-I', str(KERNELS), '-I', str(tmp),
                                str(HERE/'tb_sfpu_sim.cpp'), '-o', str(exe)], check=True)

                def run(mode, data):
                    n = len(data)
                    out = subprocess.run([str(exe)], input=np.array([mode, n], '<u4').tobytes()+data.tobytes(),
                                         stdout=subprocess.PIPE, check=True).stdout
                    return np.frombuffer(out[:n*2048], 'u1').reshape(n, 2048), int(np.frombuffer(out[n*2048:], '<u8')[0])
                pk = trits.encode(mant, rng.integers(0, 256, (len(mant), 128), dtype='u1'))
                for mode in (0, 1):
                    got, count = run(mode, cb20(pk, 1920))
                    np.testing.assert_array_equal(got, mant.view('u1').reshape(len(mant), 2048))
                    self.assertEqual(count, 174)
                p = t1792(rng, 64)
                got, count = run(2, cb20(p, 1792))
                np.testing.assert_array_equal(got, trits.from_t1792(p)[0].view('u1').reshape(64, 2048))
                self.assertEqual(count, 926)
        print(f'TB1920 SFPU program: {len(mant)} pages exact, slots and contiguous, logical and arithmetic >>; '
              '174 instructions/page (frozen T1792-I program on the same model: 926)', flush=True)


def mapped(test, data):
    """Bytes as the store has them: a file that is mapped."""
    file = test.enterContext(tempfile.NamedTemporaryFile())
    data.tofile(file)
    file.flush()
    return np.memmap(file.name, 'u1', 'r')


class Image(unittest.TestCase):
    def store(self, packing):
        store = expert_packets.NativeStore(replace(PRECISION, packing=dict(PRECISION.packing, card=packing)), 0)
        store.warm = {(17, 10)}
        store.index[17, 'rank0'] = {'10': {'calib_rank': 200}}
        n = 1440*1792+1024
        store.wire[17] = {'10': {'calib_rank': 200, 'gu2': (1, 0), 'dn2': (1, n*2)}}
        rng = np.random.default_rng(17)
        data = rng.integers(0, 256, n*3, dtype='u1')
        for i in range(3):   # valid five-trit bytes; literal, index and LUT bytes stay arbitrary
            data[i*n:(i+1)*n-1024].reshape(1440, 448, 4)[:, :384] = rng.integers(0, 243, (1440, 384, 4), dtype='u1')
        store.stream[17, 'rank0'] = mapped(self, data)
        return store, n

    def test_compact_home_is_transcoded_in_place(self):
        store, n = self.store('tb1920')
        self.assertEqual((store.warm_packet, store.bits(17, 10)), (1920, 0xf0))
        self.assertEqual(store.parts(17, 10), (1448*1920,)*3)
        for i, (g, h, k) in enumerate(zip(store.matrices(17, 10), store.wire_matrices(17, 10), (20, 20, 9), strict=True)):
            src = store.stream[17, 'rank0'][i*n:(i+1)*n]
            self.assertEqual((g.shape, g.dtype), ((1448, 480), np.dtype('<u4')))     # DRAM page = one 1,920-byte packet
            a = g.view('u1')
            mant, index = trits.decode(a[:1440])
            want, ids = trits.from_t1792(src[:-1024].reshape(1440, 1792))
            np.testing.assert_array_equal(mant, want)
            np.testing.assert_array_equal(index, ids)
            for replica in a[1440:]:
                np.testing.assert_array_equal(replica[:1024], src[-1024:])
                self.assertFalse(replica[1024:].any())
            stripe, block = np.divmod(np.arange(1440), k)
            offset = block*(1440//k)+8*(stripe//8)+(stripe+3*block+5) % 8
            np.testing.assert_array_equal(h.view('u1')[:-1024], src[:-1024].reshape(1440, 1792)[offset].ravel())
        bad = np.array(store.stream[17, 'rank0'])
        bad[5] = 250                       # not a five-trit byte: the compact tier refuses the home
        store.stream[17, 'rank0'] = bad
        with self.assertRaises(ValueError):
            store.matrices(17, 10)

    def test_host_ram_is_read_past_the_page_cache(self):
        """Or through it, where the file system has no other way. A file that got shorter is found."""
        store, _ = self.store('tb1920')
        want = [h.tobytes() for h in store.wire_matrices(17, 10)]
        for refuses in 'open', 'preadv':
            with patch.object(expert_packets.os, refuses, side_effect=OSError(errno.EINVAL, '')):
                self.assertEqual([h.tobytes() for h in store.wire_matrices(17, 10)], want)
        with patch.multiple(expert_packets.os, O_DIRECT=0, preadv=lambda *_: 0), self.assertRaisesRegex(OSError, 'ended early'):
            [*store.wire_matrices(17, 10)]

    def test_switch_off_is_the_frozen_image(self):
        store, n = self.store('t1792-i')
        self.assertEqual(store.warm_packet, 1792)
        self.assertEqual(sum(store.parts(17, 10)), 7784448)
        for i, g in enumerate(store.matrices(17, 10)):
            a = g.view('u1')
            self.assertEqual(a.shape, (1448, 1792))
            np.testing.assert_array_equal(a[:1440].ravel(), store.stream[17, 'rank0'][i*n:(i+1)*n-1024])

    def test_warm_mode(self):
        st = NS(warm_layers={(1, 5)})
        self.assertEqual([expert_packets.warm_mode(st, *k) for k in ((1, 5), (0, 5), (1, 6))], [1, 0, 0])
        st.warm_packet = 1920
        self.assertEqual([expert_packets.warm_mode(st, *k) for k in ((1, 5), (0, 5))], [2, 0])
        self.assertEqual(expert_packets.warm_mode(NS(), 0, 0), 0)


class Descriptors(unittest.TestCase):
    def test_tb_changes_one_define_and_no_circular_buffer(self):
        dev = NS(compute_with_storage_grid_size=lambda: NS(x=11, y=10))
        peak = [0, 0]
        for card in (0, 1):
            for dims in EXPERT:
                gate = dims[3] == GATE
                for m in (1, 2, 4, 8):
                    for cast in range(2 if gate and m == 8 else 1):
                        out = []
                        for warm in (1, 2):
                            tt = fast.mock_tt()
                            d = expert_products.descriptor(tt, dev, dims, fast.buf(), fast.buf(), fast.buf(), m, slots=48, warm=warm,
                                                   hadamard=0x1000 if gate else 0, mailbox=0x2000, middle=0x3000,
                                                   pages=fast.buf() if not card else None, xcast=bool(cast))
                            defines = [dict(k.defines) for k in d.kernels]
                            self.assertTrue(all(x['EXPERT_WARM'] == str(warm) for x in defines))
                            for x in defines:
                                x.pop('EXPERT_WARM')
                            # same kernels, compile-time and per-core runtime arguments: no program, core, socket or
                            # queue command differs, so every 4-queue / zero-credit replay of the suite applies unchanged
                            shape = [(str(k.kernel_source), list(k.compile_time_args), {x: dict(y) for x, y in k.runtime_args.items()})
                                     for k in d.kernels]
                            out.append((defines, fast.cb_table(d), sum(b for b, _ in d.cbs), shape))
                        self.assertEqual(out[0], out[1])
                        peak[card] = max(peak[card], out[1][2])
                        self.assertLessEqual(out[1][2], expert_products.CB_LIMIT[card])
        self.assertEqual(peak, [1013632, 1010432])          # TB1920 adds no L1
        print(f'TB1920 EP programs: CB bytes per worker c0 {peak[0]} <= {expert_products.CB_LIMIT[0]}, c1 {peak[1]} <= {expert_products.CB_LIMIT[1]} '
              '(identical to EXPERT_WARM = 1)', flush=True)


@needs_cxx
class HostModel(fast.HostModelTests):
    """tests/tfmt_ep_host.cpp with EXPERT_WARM = 2: kinds 0 / 3 of wire 1 are TB1920 GDDR homes, kinds 1 / 2 / 4 PCIe."""
    warm, fills = 2, True

    def jobs(self, rng, batch, cold, pool):
        rows = {}
        for r in range(batch):
            for e in rng.choice(pool, size=min(6, pool), replace=False):
                rows.setdefault(int(e), []).append(r)
        out = []
        for e, rs in rows.items():
            kind = int(rng.choice([0, 0, 0, 1, 2, 3, 4] if cold else [0, 0, 0, 3]))
            formats = [1, 1, 2, 4] if kind in (0, 3) else [1, 2, 4]      # wire 1 on GDDR = TB1920
            if kind in (0, 3) and rng.random() < .6:
                gu = dn = 1                                              # a compact home is TB1920 on every role
            else:
                gu, dn = int(rng.choice(formats)), int(rng.choice(formats))
            out.append((gu, dn, kind, len(rs), rs, rng.integers(1, 1 << 31, len(rs))))
        return out

    def test_tb_homes_beside_native_and_pcie(self):
        rng = np.random.default_rng(1920)
        ti = lambda k, r=0: (1, 1, k, 1, [r], [0x3f800000])
        # all tiers in one queue, both orders; a lone TB1920 job; six TB1920 jobs (every worker decodes)
        mixed = [ti(0), (2, 2, 0, 1, [1], [0x3f800000]), ti(2, 2), (4, 4, 0, 1, [3], [0x7fc00000]), ti(0, 4), ti(1, 5), ti(3, 0), ti(4, 1)]
        self.run_model(6, mixed, cold=True)
        self.run_model(6, mixed[::-1], cold=True, seed=3)
        self.run_model(6, [ti(0)], cold=True)
        self.run_model(6, [ti(0, r) for r in range(6)], cold=False)
        for seed in range(2):
            self.run_model(6, self.jobs(rng, 6, True, 30), cold=True, seed=seed)
            self.run_model(6, self.jobs(rng, 6, False, 30), cold=False, seed=seed)
        self.run_model(8, self.jobs(rng, 8, False, 48), cold=False)
        self.run_model(8, self.jobs(rng, 8, True, 40), cold=True)
        self.run_model(6, [], cold=False)

    def test_tb_narrow_batches(self):
        rng = np.random.default_rng(19)
        for batch, cold in ((1, True), (1, False), (2, False), (3, True), (4, False), (5, True), (7, False)):
            with self.subTest(batch=batch, cold=cold):
                self.run_model(batch, self.jobs(rng, batch, cold, 6*batch), cold=cold)

    # The scenarios of the class above run again with EXPERT_WARM = 2: native pages and those of RAM take the same way.


class SwitchOff(unittest.TestCase):
    PATCHED = ('v41_expert_products_io.cpp', 'v41_expert_products_compute.cpp')

    @needs_cxx
    def test_tb_code_is_only_in_the_tb_build(self):
        # Without the switch the kernels have no code for these packets.
        tb = re.compile(r'\b(?:tbio|home_trits)\b')              # the namespaces of tb_io and tb_sfpu
        checked = 0
        with tempfile.TemporaryDirectory() as t:
            stubs = Path(t)
            for h in ('api/dataflow/dataflow_api.h', 'internal/firmware_common.h', 'api/compute/matmul.h', 'internal/tt-1xx/cache.h',
                      'api/compute/compute_kernel_hw_startup.h', 'api/compute/clamped_silu_glu.h', 'sfpu/ckernel_sfpu_converter.h',
                      'api/compute/tile_move_copy.h', 'api/compute/reconfig_data_format.h', 'api/compute/eltwise_unary/eltwise_unary.h',
                      'api/compute/common.h', 'api/compute/pack.h', 'api/compute/cb_api.h', 'api/compute/compute_kernel_api.h'):
                (stubs/h).parent.mkdir(parents=True, exist_ok=True)
                (stubs/h).touch()
            for name in self.PATCHED:
                found = set()                             # (EXPERT_WARM, in a TB header); not every thread decodes weights
                for warm in (0, 1, 2):
                    for cold in (0, 1):
                        for trisc in ((), ('-DTRISC_MATH=1',), ('-DTRISC_UNPACK=1',), ('-DTRISC_PACK=1',)):
                            for gate in ('-DEXPERT_XCAST=1', '-DNOXCAST=1'):
                                d = [f'-DEXPERT_WARM={warm}', f'-DEXPERT_COLD={cold}', '-DARCH_BLACKHOLE=1', '-DRAPIDTT_BFP_PHASE=2',
                                     '-DEXPERT_L1_MID=1', '-DRAPIDTT_WORKERS=110', '-DRAPIDTT_STRIPES=72', '-DRAPIDTT_BURST=5',
                                     '-DEXPERT_HOT_SLOTS=8', '-DEXPERT_SWIZZLED=1', *trisc, gate]
                                r = subprocess.run([CXX, '-std=c++20', '-E', '-I', str(stubs), '-I', str(KERNELS), *d,
                                                    str(KERNELS/name)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                                self.assertEqual(r.returncode, 0, (name, r.stderr[-2000:]))
                                self.assertGreater(len(r.stdout), 1000)
                                for line in r.stdout.splitlines():
                                    if line.startswith('# '):
                                        header = 'tb_' in Path(line.split('"')[1]).name
                                    elif tb.search(line):
                                        found.add((warm, header))
                                checked += 1
                self.assertEqual({warm for warm, _ in found}, {2}, name)
                self.assertIn((2, False), found, name)    # and the kernel calls it
        print(f'switch off: TB1920 code only with EXPERT_WARM = 2 in {checked} preprocessed kernel texts', flush=True)

    def test_frozen_numbers(self):
        self.assertEqual((expert_homes.NATIVE, expert_packets.PITCH[expert_packets.TI]), (11059200, 1792))
        self.assertEqual(expert_packets.WARM_PACKETS, {'t1792-i': 1792, 'tb1920': trits.PACKET})


if __name__ == '__main__':
    unittest.main()
