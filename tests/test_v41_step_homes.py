"""Steps with compact homes of experts in every layer (ProductionSteps.engine), and the input of the planner (three_tier). CPU only.

1. A model of the state of the MATH thread in v41_expert_products_compute.cpp, compiled with the defines of every program of the experts: every product
   with a weight runs at HiFi2 in the phases 0 and 2, also the first one after a T1792-I page was decoded and after an H32 rotation; the
   rotations stay at HiFi4.
2. BFP2 and BFP4 significands lose nothing in the phases 0 and 2 that hifi2.hpp selects. The masks and the words of the registers are those
   of TT-Metal's LLK.
3. The steps with 1 to 8 rows on both ranks: which programs decode compact homes, and which take the phases above. The twelve plans that a
   session keeps."""
from functools import lru_cache
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from rapidtt.spec import MODEL, PRECISIONS
from rapidtt.spec.precision import load
from rapidtt.v41 import weight_stream, expert_loading, expert_store, expert_products
from rapidtt.v41.weight_stream import EXPERT, GATE
from tests import test_v41_expert_products as fast
from tests import test_v41_step_draft_work as w

ROOT = Path(__file__).resolve().parents[1]
WARM_LAYERS = {(c, l) for c in (0, 1) for l in range(40)}       # every card has compact homes in every layer


# Experts [layer*384 + expert] whose weights do not fit T1792-I packets: a matrix has more than 256 exponent words.
FALLBACK = [13671, 14159, 14194, 14331, 14496, 14498, 14692, 14713, 14975, 14983, 14987, 15063, 15164, 15205, 15289]


@lru_cache(maxsize=None)
def experts_1214(level):
    """The calibration, the formats of Gate/Up and Down at a level of precision, and the experts that no T1792-I packet holds."""
    precision = load(PRECISIONS/f'{level}.json', MODEL)
    prior, (gate_up, down) = np.load(precision.calibration), precision.experts
    permanent = (gate_up == 4) | (down == 4)
    permanent.ravel()[FALLBACK] = True
    return prior['counts'], prior['routes'], gate_up, down, permanent


def three_tier(r, budgets, chunked=False, level='standard', host_budget=1 << 36, meet=lambda line: line):
    """The production expert_loading.prepare up to the host pages, or to its end if there are none."""
    prior, routes, gate_up, down, permanent = experts_1214(level)
    keys = {(l, e) for l in range(40) for e in range(r, 384, 2)}
    parts = {k: (1440*expert_store.PAGE[gate_up[k]],)*2+(1440*expert_store.PAGE[down[k]],) for k in keys}
    perm = {k for k in keys if permanent[k]}
    st = NS(mid=[1, 1], warm_packet=1920, parts=lambda l, e: parts[l, e],
            wire_parts=lambda l, e: (1440*1792+1024,)*3,
            wire_formats=lambda l, e: (2, 2) if (l, e) in perm else (1, 1))
    dev = NS(tt=None, cards=[0, 1], expert_set=st, budgets=budgets, chunked=chunked, prior=prior,
             routes=routes, host_budget=host_budget)

    class Stop(Exception):
        pass
    with patch('rapidtt.v41.expert_loading.pin_copies'), patch('rapidtt.v41.host_pages.WeightPages', side_effect=Stop):
        try:
            expert_loading.prepare(dev, r, meet)
        except Stop:
            pass
        else:
            assert not dev.supply_plan['ram_experts'], 'expected the host pages of the PCIe tier'
    return dev, parts, perm


# ======================================================================================== 1. the state of the MATH thread
HARNESS = r'''
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>
#define TRISC_MATH 1
#define ALWI inline
#define sfpi_inline inline
#define UNPACK(x)
#define PACK(x)
#define MATH(x) x
#define DST_ACCUM_MODE true
#define MM_THROTTLE 0
constexpr int MATH_FIDELITY = 4;  // the program's ComputeConfigDescriptor: HiFi4

[[noreturn]] void fail(const char* what) { std::fprintf(stderr, "FAIL %s\n", what); std::exit(3); }
#define CHECK(c, what) do { if (!(c)) fail(what); } while (0)

enum Mop { NONE, MATMUL, DATACOPY };
struct State { Mop mop = NONE; int fid = -1, stride = 0; unsigned in0 = 99, in1 = 99; bool sfpu = false, dst = false; };
State st;
unsigned long bfp_mm, stock_w_mm, rot_mm, copies, decode_pages, bfp_inits, stock_inits, glu;

namespace ckernel {
enum MathFidelity { LoFi = 0, HiFi2 = 2, HiFi3 = 3, HiFi4 = 4 };
enum AddrMod { ADDR_MOD_0, ADDR_MOD_1, ADDR_MOD_2, ADDR_MOD_3, ADDR_MOD_4, ADDR_MOD_5, ADDR_MOD_6, ADDR_MOD_7 };
struct addr_mod_t {
    struct Src { int incr = 0, clr = 0, cr = 0; } srca, srcb, dest;
    struct Fid { int incr = 0, clr = 0; } fidelity;
    void set(int mod) const {
        CHECK(mod == ADDR_MOD_0 || mod == ADDR_MOD_1 || mod == ADDR_MOD_2 || mod == ADDR_MOD_4, "those of a product of short tiles");
        CHECK(st.mop == MATMUL, "right after matmul_init");
        mods[mod] = *this;
    }
    static addr_mod_t mods[8];
};
addr_mod_t addr_mod_t::mods[8];
struct p_setrwc { static constexpr int CLR_NONE = 0, CLR_AB = 3; };
namespace math {
constexpr uint32_t replay_buf_offset = 16;
template<int, int> void set_dst_write_addr(uint32_t) { CHECK(st.dst && !st.sfpu, "inside tile_regs_acquire"); }
}
}  // namespace ckernel
struct DstTileShape { static constexpr int Tile32x32 = 0; };
struct UnpackDestination { static constexpr int SrcRegs = 0; };
// The instructions of one product (v41_phase_sums.hpp), and what they multiply: [phase, row of SrcA, row of SrcB, row of DST].
struct Mvmul { int clear, mod; };
std::vector<Mvmul> kept;
void TTI_MVMUL(int clear, int, int mod, int) { kept.push_back({clear, mod}); }
void check_product() {
    using ckernel::addr_mod_t;
    int a = 0, b = 0, d = 0, f = 0, a0 = 0, b0 = 0, d0 = 0;
    unsigned seen = 0;
    for (size_t i = 0; i < kept.size(); ++i) {
        // Eight instructions: the phases 0 and 2, both halves of the columns and of the inputs. A phase and a half of the columns have a place of DST of their own.
        const int half = i/4, phase = i/2%2, column = i%2;
        CHECK(f == 2*phase && b == 16*half && a == 32*column+16*half && d == 16*column+32*phase, "what an instruction of a product takes");
        seen |= 1u << (4*half+2*phase+column);
        const auto& m = addr_mod_t::mods[kept[i].mod];
        const auto next = [](const addr_mod_t::Src& s, int& at, int& from) {
            if (s.clr) at = from = 0;
            else if (s.cr) at = from = from+s.incr;
            else at += s.incr;
        };
        next(m.srca, a, a0); next(m.srcb, b, b0); next(m.dest, d, d0);
        f = m.fidelity.clr ? 0 : f+m.fidelity.incr;
        CHECK((kept[i].clear == ckernel::p_setrwc::CLR_AB) == (i+1 == kept.size()), "the unpackers bring the next tiles once");
    }
    CHECK(seen == 0xff && !a && !b && !d && !f, "a product is whole, and the next one begins as it did");
}
template<class F> void load_replay_buf(uint32_t at, uint32_t n, F f) {
    CHECK(st.mop == MATMUL && at == ckernel::math::replay_buf_offset, "behind matmul_init");
    kept.clear(); f();
    CHECK(kept.size() == n && n == 8, "two phases");
    check_product();
    st.fid = ckernel::HiFi2; st.stride = 2; ++bfp_inits;
}
void TTI_REPLAY(uint32_t at, uint32_t n, int, int load) {
    CHECK(at == ckernel::math::replay_buf_offset && n == kept.size() && !load, "one product");
    CHECK(st.mop == MATMUL && st.fid == ckernel::HiFi2 && st.stride == 2, "(0, 2) state before a Gate/Up product");
    CHECK(st.in0 == 0 && (st.in1 == 1 || st.in1 == 6), "weight operand init");
    CHECK(st.dst && !st.sfpu, "inside tile_regs_acquire");
    ++bfp_mm;
}
namespace ckernel {
namespace sfpu { struct Converter; }
}  // namespace ckernel

template<int F, int T> void llk_math_matmul_init(uint32_t in0, uint32_t in1, uint32_t transpose) {
    static_assert(T == 0);
    st.mop = MATMUL; st.fid = F; st.stride = 1; st.in0 = in0; st.in1 = in1; (void)transpose;
    if (F == ckernel::HiFi2) ++bfp_inits; else ++stock_inits;
}
template<int F, int T> void llk_math_matmul(uint32_t) { fail("no tiles of 16 rows here"); }
inline void state_configure(uint32_t, uint32_t, uint32_t) {}
inline void matmul_init(uint32_t in0, uint32_t in1, uint32_t transpose = 0, uint32_t = 0) {
    llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE>(in0, in1, transpose);
}
inline void matmul_tiles(uint32_t in0, uint32_t in1, uint32_t, uint32_t, uint32_t) {
    CHECK(st.mop == MATMUL && st.fid == MATH_FIDELITY && st.stride == 1, "stock HiFi4 state for matmul_tiles");
    CHECK(st.dst && !st.sfpu, "inside tile_regs_acquire");
    if (in1 == 24) { CHECK(st.in0 == in0 && st.in1 == 24 && (in0 == 25 || in0 == 26), "H32 rotation operands"); ++rot_mm; }
    else {
        CHECK(in0 == 0 && st.in0 == 0 && (st.in1 == 1 || st.in1 == 6), "weight operands");
        ++stock_w_mm;
    }
}
inline void copy_init(uint32_t cb) { CHECK(cb == 20, "decode source"); st.mop = DATACOPY; st.fid = -1; st.stride = 0; }
inline void copy_tile(uint32_t cb, uint32_t, uint32_t dst) {
    CHECK(st.mop == DATACOPY && cb == 20 && dst == 0 && st.dst, "TI page datacopy");
    ++copies;
}
enum class SfpuType { unused };
template<SfpuType> void _llk_math_eltwise_unary_sfpu_init_() { CHECK(st.mop == DATACOPY, "SFPU init inside the decode"); }
inline void _llk_math_eltwise_sfpu_start_(uint32_t) { CHECK(!st.sfpu && st.dst, "SFPU bracket"); st.sfpu = true; }
inline void _llk_math_eltwise_sfpu_done_() {
    CHECK(st.sfpu, "SFPU bracket"); st.sfpu = false;
    if (st.mop == DATACOPY) { ++decode_pages; CHECK(EXPERT_COLD || EXPERT_WARM, "decode only for TI jobs"); }
}
inline void sfpu_op() { CHECK(st.sfpu, "SFPU instruction inside start/done"); }
#define TTI_SFPAND(...) sfpu_op()
#define TTI_SFPENCC(...) sfpu_op()
#define TTI_SFPIADD(...) sfpu_op()
#define TTI_SFPLOAD(...) sfpu_op()
#define TTI_SFPLOADI(...) sfpu_op()
#define TTI_SFPMOV(...) sfpu_op()
#define TTI_SFPOR(...) sfpu_op()
#define TTI_SFPSHFT(...) sfpu_op()
#define TTI_SFPSTORE(...) sfpu_op()
namespace sfpi {
constexpr int SFPENCC_IMM12_BOTH = 3, SFPENCC_MOD1_EI_RI = 10, SFPIADD_MOD1_CC_NONE = 4, SFPLOADI_MOD0_LOWER = 10,
              SFPLOADI_MOD0_UPPER = 8, SFPLOAD_MOD0_FMT_INT32 = 4, SFPSTORE_MOD0_FMT_INT32 = 4;
inline unsigned vConstIntPrgm0, vConstIntPrgm1, vConstIntPrgm2;
struct vFloat { float v = 0; vFloat() = default; vFloat(float x) : v(x) {} vFloat operator*(const vFloat& o) const { sfpu_op(); return v*o.v; }
    vFloat operator+(const vFloat& o) const { sfpu_op(); return v+o.v; } };
struct vInt { int v; vInt operator>>(int s) const { return {v >> s}; } bool operator==(int o) const { return v == o; } };
inline vInt vConstTileId{0};
enum class DataLayout { F32 };
struct DReg { vFloat f; template<DataLayout> vFloat& mode() { sfpu_op(); return f; } };
inline DReg dst_reg[64];
}  // namespace sfpi
#define v_if(c) { if (c)
#define v_endif }
namespace ckernel::sfpu {
struct Converter { static sfpi::vFloat as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; } };
}
template<bool> inline void pack_reconfig_data_format(uint32_t) {}
inline void reconfig_data_format_srca(uint32_t) {}
inline void reconfig_data_format_srca(uint32_t, uint32_t) {}
inline void clamped_silu_glu_tile_init() {}
enum class VectorMode { None, R, C, RC };
inline void clamped_silu_glu_tile(uint32_t, uint32_t, uint32_t, VectorMode) { CHECK(st.dst && !st.sfpu, "GLU in DST"); ++glu; }
enum class SrcOrder { Reverse };
template<SrcOrder> inline void compute_kernel_hw_startup(uint32_t, uint32_t, uint32_t) { st = State{}; }
inline void tile_regs_acquire() { CHECK(!st.dst, "acquire"); st.dst = true; }
inline void tile_regs_commit() { CHECK(st.dst && !st.sfpu, "commit"); st.dst = false; }
inline void tile_regs_wait() {}
inline void tile_regs_release() {}
inline void pack_tile(uint32_t, uint32_t) {}
inline void cb_wait_front(uint32_t, uint32_t) {}
inline void cb_pop_front(uint32_t, uint32_t) {}
inline void cb_reserve_back(uint32_t, uint32_t) {}
inline void cb_push_back(uint32_t, uint32_t) {}
uint32_t table[80*64], header;   // CB10 job pages (80 words each), CB9 word 13 (count | hot << 16)
unsigned worker_id;
inline uint32_t read_tile_value(uint32_t cb, uint32_t i, uint32_t w) {
    if (cb == 9) { CHECK(i == 0 && w == 13, "header word"); return header; }
    CHECK(cb == 10 && w == 16, "task word");
    return table[80*i + 16];
}
inline uintptr_t get_tile_address(uint32_t cb, uint32_t i) {
    CHECK(cb == 10 && i == 0, "job table"); return reinterpret_cast<uintptr_t>(table);
}
template<class T> T get_arg_val(uint32_t i) { CHECK(i == 0, "compute arg"); return worker_id; }
constexpr uint32_t ct_args[] = {CT_BLOCKS, CT_GATE};
#define get_compile_time_arg_val(i) ct_args[i]
#include "v41_expert_products_compute.cpp"

int main() {
    unsigned count, hot;
    std::cin >> count >> hot;
    CHECK(count <= 48, "slots");
    header = count | hot << 16;
    for (unsigned j = 0; j < count; ++j) {
        unsigned wire, rot; std::cin >> wire >> rot;
        table[80*j + 16] = j | wire << 8 | rot << 12;
        for (unsigned r = 0; r < 8; ++r) { const float c = 0.5f + r; std::memcpy(&table[80*j+5+r], &c, 4); }
    }
    for (worker_id = 0; worker_id < RAPIDTT_WORKERS; ++worker_id) {
        // Word 25 of each task: the stripes of this worker, which DM0 computes. Any partition will do here.
        const unsigned all = count*RAPIDTT_STRIPES, from = worker_id*all/RAPIDTT_WORKERS, to = (worker_id+1)*all/RAPIDTT_WORKERS;
        for (unsigned e = 0; e < count; ++e) {
            const unsigned base = e*RAPIDTT_STRIPES;
            const unsigned lo = from > base ? from-base : 0, hi = to > base ? to-base : 0;
            const unsigned stop = hi < RAPIDTT_STRIPES ? hi : RAPIDTT_STRIPES;
            table[80*e + 25] = lo < stop ? lo | stop << 16 : 0;
        }
        table[26] = from < to;
        st = State{};
        kernel_main();
        CHECK(!st.dst && !st.sfpu, "worker ends with DST released");
    }
    std::printf("{\"bfp_products\": %lu, \"stock_weight_products\": %lu, \"rotations\": %lu, \"decode_copies\": %lu, "
                "\"decode_pages\": %lu, \"bfp_inits\": %lu, \"stock_inits\": %lu, \"glu\": %lu}\n",
                bfp_mm, stock_w_mm, rot_mm, copies, decode_pages, bfp_inits, stock_inits, glu);
}
'''
STUBS = ('api/compute/matmul.h', 'api/compute/compute_kernel_hw_startup.h', 'api/compute/clamped_silu_glu.h',
         'api/compute/tile_move_copy.h', 'api/compute/reconfig_data_format.h', 'sfpu/ckernel_sfpu_converter.h')
# (wire, H32 rotation bit): wire 4 / 2 native BFP4 / BFP2, wire 1 T1792-I. With hot = 3, jobs 0..2 are hot (GDDR:
# native, or TI = tier 2 in a EXPERT_WARM program) and jobs 3.. cold (PCIe: TI = tier 3, decoded once into the LRU).
JOBS = [(4, 1), (2, 0), (1, 1), (1, 0), (2, 1), (4, 0), (1, 1), (2, 0)]


def ep_program(dims, m, cold, warm, xcast):
    """The merged expert_products.descriptor of one EP program (mock TT-NN, 11 x 10 grid; native Down with the early reply)."""
    gate = dims[3] == GATE
    early = not gate and not cold
    tt = fast.mock_tt()
    card = NS(compute_with_storage_grid_size=lambda: NS(x=11, y=10))
    return tt, expert_products.descriptor(tt, card, dims, fast.buf(), fast.buf(), fast.buf(), m, slots=48,
                                  pages=fast.buf() if cold else None, hadamard=8192 if gate else 0,
                                  mailbox=0x40000 if xcast or early or (gate and m == 1) else 0, xcast=xcast, warm=warm,
                                  early=early, middle=128, reply=(fast.buf(), fast.buf(), fast.buf()) if early else None)


@unittest.skipUnless(shutil.which('c++'), 'needs a host C++ compiler')
class MathState(unittest.TestCase):
    def test_bfp_phase_state_on_every_tier(self):
        kernels = Path(weight_stream.__file__).resolve().parents[1]/'kernels'
        seen = 0
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for h in STUBS:
                (tmp/h).parent.mkdir(parents=True, exist_ok=True)
                (tmp/h).write_text('#pragma once\n')
            (tmp/'harness.cpp').write_text(HARNESS)
            built = {}
            for dims in EXPERT:
                gate = dims[3] == GATE
                for m in (1, 2, 4, 8):
                    for cold, warm in ((False, False), (False, True), (True, False), (True, True)):
                        for xcast in ((False, True) if gate and m == 8 else (False,)):
                            tt, desc = ep_program(dims, m, cold, warm, xcast)
                            compute = desc.kernels[2]
                            self.assertTrue(compute.kernel_source.endswith('v41_expert_products_compute.cpp'))
                            self.assertIs(compute.config.math_fidelity, tt.MathFidelity.HiFi4)
                            defines = dict(compute.defines)
                            defines.pop('GRAPH_REV')
                            phase = defines.get('RAPIDTT_BFP_PHASE')
                            self.assertEqual(phase, '2' if gate and m == 8 else None)
                            self.assertEqual(defines['EXPERT_WARM'], str(int(warm)))
                            key = tuple(sorted(defines.items())) + tuple(compute.compile_time_args)
                            if key not in built:
                                exe = tmp/f'math{len(built)}'
                                r = subprocess.run(['c++', '-std=c++20', '-O1', '-I', str(tmp), '-I', str(kernels),
                                                    *(f'-D{a}={b}' for a, b in defines.items()),
                                                    '-DCT_BLOCKS=%d' % compute.compile_time_args[0],
                                                    '-DCT_GATE=%d' % compute.compile_time_args[1],
                                                    str(tmp/'harness.cpp'), '-o', str(exe)],
                                                   capture_output=True, text=True)
                                self.assertEqual(r.returncode, 0, r.stderr[-3000:])
                                built[key] = exe
                            ti_ok = cold or warm
                            jobs = [j for j in JOBS if ti_ok or j[0] != 1]
                            if not gate:
                                jobs = [(wire, 0) for wire, _ in jobs]
                            spec = f'{len(jobs)} 3\n' + ''.join(f'{a} {b}\n' for a, b in jobs)
                            r = subprocess.run([str(built[key])], input=spec, capture_output=True, text=True)
                            self.assertEqual(r.returncode, 0, (dims, m, cold, warm, xcast, r.stdout, r.stderr))
                            out = json.loads(r.stdout)
                            n, k = dims[0], dims[1]
                            per_job = (n//32)*(2 if gate else 1)*(k//256)*8
                            pages = (n//32)*(k//256)*(2 if gate else 1)
                            self.assertEqual((out['bfp_products'], out['stock_weight_products']), (per_job*len(jobs), 0))
                            self.assertEqual(out['decode_pages'], pages*sum(wire == 1 for wire, _ in jobs))
                            self.assertIn(out['decode_copies'], (0, out['decode_pages']))     # EP_W7 copies pages itself
                            rot = sum(b for _, b in jobs)*(n//32) + (160 if xcast else 0)
                            self.assertEqual(out['rotations'], rot)
                            seen += 1
        self.assertEqual(seen, 36)
        print(f'MATH-thread state model: {seen} EP program variants ({len(built)} builds); every product of native, GDDR TI and '
              f'PCIe TI jobs at HiFi2 stride 2 (phases 0, 2), incl. the first after each decode and each H32 rotation; '
              f'the rotations at HiFi4', flush=True)


# ======================================================================================== 2. fidelity phases
# TT-Metal 0.84.0. The mantissa bits of SrcA and SrcB that Blackhole multiplies in phase 0..3 (tt-llk, golden_generators.py),
# and the registers of ADDR_MOD_5 after the init of a matmul (tt_llk_blackhole, llk_math_matmul.h): the resets of SrcA and
# SrcB, and that of DST with the step of the phase from bit 13 on.
MASKS = ((0b11111000000, 0b11111110000), (0b00000111110, 0b11111110000),
         (0b11111000000, 0b00000001111), (0b00000111110, 0b00000001111))
STOCK_MOD5 = 0xc0c0, 0x2c00
ADDR_MOD = r"""
#include <cstdint>
#include <cstdio>
#define TRISC_MATH 1
#define DST_ACCUM_MODE 1
#define MM_THROTTLE 0
#define RAPIDTT_BFP_PHASE 2
namespace ckernel {
constexpr int ADDR_MOD_5 = 5;
struct addr_mod_t {         // encoded as in common/inc/ckernel_addrmod.h
    struct Src { uint8_t incr, clr, cr; unsigned val() const { return (incr & 0x3f) | (cr & 1) << 6 | (clr & 1) << 7; } } srca, srcb;
    struct Dest { int16_t incr; uint8_t clr, cr; unsigned val() const { return (incr & 0x3ff) | (cr & 1) << 10 | (clr & 1) << 11; } } dest;
    struct Phase { uint8_t incr, clr; unsigned val() const { return (incr & 3) | (clr & 1) << 2; } } fidelity;
    void set(int mod) const { std::printf("%d %u %u\n", mod, srca.val() | srcb.val() << 8, dest.val() | fidelity.val() << 13); }
};
}
#include "hifi2.hpp"
int main() { bfp_second_phase(); }
"""


class FidelityPhases(unittest.TestCase):
    """HiFi2 with the phases 0 and 2 (hifi2.hpp): the low bits of a BF16 activation instead of those that BFP2 and BFP4 lack."""
    def test_the_product_is_whole(self):
        x = np.arange(128, 256)[:, None] << 3                       # every normalized significand of BF16
        for bits, lost in ((2, 64), (4, 448)):
            with self.subTest(bits=bits):
                w = np.arange(1 << (bits-1))[None] << (12-bits)     # every significand of BFP, 0 included
                z = [(w & a)*(x & b) for a, b in MASKS]
                self.assertFalse(z[1].any() or z[3].any())
                np.testing.assert_array_equal(z[0]+z[2], x*w)
                self.assertEqual(np.count_nonzero(z[0]+z[1] != x*w), lost)      # with the stock phases 0 and 1

    @unittest.skipUnless(shutil.which('c++'), 'needs a host C++ compiler')
    def test_only_the_step_of_the_phase_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(['c++', '-std=c++20', '-I', str(ROOT/'rapidtt/kernels'), '-x', 'c++', '-', '-o', tmp+'/mod5'],
                           input=ADDR_MOD, text=True, check=True)
            mod, src, dest = map(int, subprocess.run([tmp+'/mod5'], capture_output=True, text=True, check=True).stdout.split())
        self.assertEqual((mod, src, dest & 0x1fff), (5, STOCK_MOD5[0], STOCK_MOD5[1] & 0x1fff))
        self.assertEqual((dest >> 13, STOCK_MOD5[1] >> 13), (2, 1))


# ======================================================================================== 3. production steps
class ProductionSteps(unittest.TestCase):
    def engine(self, rank, mode):
        e = w.engine(rank, *w.MODES[mode])
        e.storage.dev.expert_set.warm_layers = WARM_LAYERS
        return e

    def ep_census(self, step, b):
        group, = step.groups
        for q in (group.g, group.peer):
            warm, phase, gates = 0, 0, 0
            for fn, _, desc in q.ops:
                if fn is not q.tt.generic_op:
                    continue
                for k in desc.kernels:
                    if not k.kernel_source.endswith('/v41_expert_products_compute.cpp'):
                        continue
                    d = dict(k.defines)
                    gate = bool(k.compile_time_args[1])
                    warm += d['EXPERT_WARM'] == '2'       # tb1920
                    gates += gate
                    phase += d.get('RAPIDTT_BFP_PHASE') == '2'
                    self.assertEqual(d.get('RAPIDTT_BFP_PHASE'), '2' if gate and weight_stream.tile_m(b) == 8 else None)
                    self.assertEqual(d['EXPERT_COLD'], str(1 - q.card))
            self.assertEqual(gates, 40)
            self.assertEqual(warm, 80)
            self.assertEqual(phase, 40 if weight_stream.tile_m(b) == 8 else 0)

    def test_every_step(self):
        """test_v41_step_transfers replays these Steps."""
        for mode in w.MODES:
            for rank in (0, 1):
                e = self.engine(rank, mode)
                for b in range(1, 9):
                    for predict in (True, False):
                        with self.subTest(b=b, predict=predict, mode=mode, rank=rank):
                            step = w.v.build_step(e, b, predict)
                            try:
                                self.ep_census(step, b)
                            finally:
                                step.close()

    def test_the_plans_of_a_session(self):
        from tests import test_v41_warm
        case = test_v41_warm.Dual('test_guarded_dual_warm')
        case.test_guarded_dual_warm()                 # both ranks: 12 retained, no build / eviction in session
        for rank in (0, 1):
            f = case.engine(rank)
            from rapidtt.v41 import executor
            e = case.warm_engine(rank, f)
            with patch.object(executor.gc_quiet, 'retired'):
                e.warm_verifier()
            keys = set(f.cache.plans)
            self.assertEqual(len(keys), 12)
            self.assertEqual({k[:2] for k in keys}, {(8, False), (7, False), (1, False), (1, True), (6, True), (8, True)})
            self.assertEqual(sorted(k[2:] for k in keys).count(('tp4.2048',)), 6)
            f.cache.close()


if __name__ == '__main__':
    unittest.main()
