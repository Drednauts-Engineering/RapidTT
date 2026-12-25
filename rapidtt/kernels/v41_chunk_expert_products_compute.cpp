#ifdef ARCH_BLACKHOLE
#include "internal/tt-1xx/cache.h"
#endif
#include "v41_chunk_compute_fence.hpp"
#include "api/compute/matmul.h"
#define RAPIDTT_BFP_PHASE 2
#include "hifi2.hpp"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#if !U3_GATE
#include "api/compute/pack_untilize.h"
#endif
#include "v41_chunk_expert_unpack.hpp"
#include "v41_chunk_expert_groups.hpp"
#if EXPERT_WARM == 2
#include "v41_home_sfpu.hpp"
#endif
#ifdef TRISC_MATH
namespace chunk_trits {
// Unpacks the weights of host RAM (T1792-I: five trits in a byte) with integers on the SFPU, 842 instructions for a page. All 59,049 pairs of bytes were
// checked.
// 1. The masks stay in registers (L12=0x00ff00ff, L13=0x00f000f0, L14=0x007c007c, L0=0x007f007f, L6=0x00c000c0) and are shifted with the digits.
// 2. The fifth digit of an odd pair comes from L3 = L5 ^ (L5 & L12), with the L5_lo that is needed anyway.
// 3. The digit 2 becomes 3 at the end, in one pass over 15 vectors with L14 = 0x55555555.
constexpr int sh = 5, cc = sfpi::SFPIADD_MOD1_CC_NONE;
constexpr int ui = sfpi::SFPLOAD_MOD0_FMT_INT32, uo = sfpi::SFPSTORE_MOD0_FMT_INT32;

template<int z, int i, bool odd>
sfpi_inline void pair() {
    TTI_SFPLOAD(1, ui, ADDR_MOD_7, 2*i);
    if constexpr (odd) { TTI_SFPSHFT(0xff8, 1, 1, sh); }
    TTI_SFPAND(0, 12, 1, 0);                 // L1 = n
    TTI_SFPMOV(0, 1, z, 0);
    TTI_SFPSHFT(1, 1, 2, sh);
    TTI_SFPIADD(0, 1, 2, cc);
    TTI_SFPSHFT(4, 1, 3, sh);
    TTI_SFPIADD(0, 3, 2, cc);                // L2 = 19n
    TTI_SFPSHFT(0xffb, 2, 3, sh);            // >> 5
    TTI_SFPAND(0, 13, 3, 0);                 // & 0x00f000f0 = 16 q3
    TTI_SFPIADD(0, 3, z, cc);
    TTI_SFPSHFT(1, 2, 3, sh);
    TTI_SFPIADD(0, 3, 2, cc);                // 57n
    TTI_SFPSHFT(0xff9, 2, 3, sh);            // >> 7
    TTI_SFPAND(0, 14, 3, 0);                 // & 0x007c007c = 4 q2
    TTI_SFPIADD(0, 3, z, cc);
    TTI_SFPSHFT(1, 2, 3, sh);
    TTI_SFPIADD(0, 3, 2, cc);                // 171n
    TTI_SFPSHFT(0xff7, 2, 3, sh);            // >> 9
    TTI_SFPAND(0, 0, 3, 0);                  // & 0x007f007f = q1
    TTI_SFPIADD(0, 3, z, cc);
    TTI_SFPSHFT(5, 1, 3, sh);
    TTI_SFPIADD(0, 3, 2, cc);                // 203n
    TTI_SFPSHFT(0xff8, 2, 3, sh);            // >> 8
    TTI_SFPAND(0, 6, 3, 0);                  // & 0x00c000c0 = 64 q4
    TTI_SFPIADD(0, 3, z, cc);
}

template<int i>
sfpi_inline void vector() {
    pair<4, i, false>(); pair<5, i, true>();
    // Even 5th digit: (L4 >> 8) & 0x00ff00ff -> L2.
    TTI_SFPSHFT(0xff8, 4, 2, sh);
    TTI_SFPAND(0, 12, 2, 0);
    // Odd 5th digit: L5_lo = L5 & L12, hi5 = L5 ^ L5_lo (already at bits [9:8]/[25:24]).
    TTI_SFPMOV(0, 5, 3, 0);
    TTI_SFPAND(0, 12, 5, 0);
    TTI_SFPXOR(0, 5, 3, 0);
    TTI_SFPOR(0, 3, 2, 0);
    if constexpr (i%4 == 0) {
        TTI_SFPMOV(0, 2, 7, 0);
    } else {
        TTI_SFPSHFT(2*(i%4), 2, 2, sh);
        TTI_SFPOR(0, 2, 7, 0);
    }
    if constexpr (i%4 == 3) { TTI_SFPSTORE(7, uo, ADDR_MOD_7, 2*(12+i/4)); }
    TTI_SFPAND(0, 12, 4, 0);
    TTI_SFPSHFT(8, 5, 5, sh);
    TTI_SFPOR(0, 5, 4, 0);
    TTI_SFPSTORE(4, uo, ADDR_MOD_7, 2*i);
}

template<int slot>
sfpi_inline void map2to3() {
    TTI_SFPLOAD(1, ui, ADDR_MOD_7, 2*slot);
    TTI_SFPSHFT(0xfff, 1, 2, sh);
    TTI_SFPAND(0, 14, 2, 0);                 // L14 = 0x55555555
    TTI_SFPOR(0, 2, 1, 0);
    TTI_SFPSTORE(1, uo, ADDR_MOD_7, 2*slot);
}

inline void page() {
    sfpi::vConstIntPrgm0 = 0x00ff00ffu;
    sfpi::vConstIntPrgm1 = 0x00f000f0u;
    sfpi::vConstIntPrgm2 = 0x007c007cu;
    TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);
    TTI_SFPLOAD(0, ui, ADDR_MOD_7, 2*12);     // literal tail, before writing vector 12
    TTI_SFPSTORE(0, uo, ADDR_MOD_7, 2*15);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0x007f);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0x007f);
    TTI_SFPLOADI(6, sfpi::SFPLOADI_MOD0_UPPER, 0x00c0);
    TTI_SFPLOADI(6, sfpi::SFPLOADI_MOD0_LOWER, 0x00c0);
    vector<0>(); vector<1>(); vector<2>(); vector<3>();
    vector<4>(); vector<5>(); vector<6>(); vector<7>();
    vector<8>(); vector<9>(); vector<10>(); vector<11>();
    sfpi::vConstIntPrgm2 = 0x55555555u;
    map2to3<0>();   map2to3<1>();   map2to3<2>();   map2to3<3>();
    map2to3<4>();   map2to3<5>();   map2to3<6>();   map2to3<7>();
    map2to3<8>();   map2to3<9>();   map2to3<10>();  map2to3<11>();
    map2to3<12>();  map2to3<13>();  map2to3<14>();
}
}  // namespace chunk_trits

// The pages of a chunk, each in 32 rows of a section of DST. tb: they are TB1920.
template <uint32_t pages>
__attribute__((noinline)) void mantissas(uint32_t section, [[maybe_unused]] bool tb) {
    using namespace ckernel;
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, u4short::first_row(section));
    TTI_SEMWAIT(p_stall::STALL_MATH | p_stall::STALL_SFPU | p_stall::STALL_SYNC, semaphore::t6_sem(u4short::FILLED), p_stall::STALL_ON_ZERO);
    t6_semaphore_get(u4short::FILLED);
    // That the faces are no zeros has to be said again, for a ZEROACC may have come at the same time (as _llk_math_eltwise_unary_datacopy_ does it, budabackend 2730).
#pragma GCC unroll 0
    for (uint32_t face = 0; face < 2*pages; ++face) TT_ZEROACC(p_zeroacc::CLR_16, 1, 1, ADDR_MOD_3, section%2*8+face);
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
    for (uint32_t p = 0; p < pages; ++p) {
#if EXPERT_WARM == 2
        if (tb) {
            // As home_trits::page<false>() (v41_home_sfpu.hpp), but wherever the page is
            sfpi::vConstIntPrgm0 = 0x55555555u;
            TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);
            TTI_SFPLOAD(0, home_trits::ui, ADDR_MOD_7, 2*13);
            TTI_SFPSTORE(0, home_trits::uo, ADDR_MOD_7, 2*15);
            home_trits::round<4, false>(); home_trits::round<3, false>(); home_trits::round<2, false>(); home_trits::round<1, false>(); home_trits::round<0, false>();
        } else
#endif
            chunk_trits::page();
        TTI_INCRWC(0, 8, 0, 0); TTI_INCRWC(0, 8, 0, 0); TTI_INCRWC(0, 8, 0, 0); TTI_INCRWC(0, 8, 0, 0);
    }
    _llk_math_eltwise_sfpu_done_();
    t6_semaphore_post<p_stall::MATH | p_stall::WAIT_SFPU>(u4short::MADE);
}
#endif

#ifdef TRISC_MATH
// The SFPU has one user at a time. Here the packer's thread has made the last activation (Gate and Up), and the math thread may go on with weights.
inline void take_vectors() {
    tensix_sync();
    while (semaphore_read(semaphore::MATH_PACK)) {}
}
#endif

// The unpacker (two faces to DST) and the packer (eight tiles) are set up once for all stripes of a group.
template<uint32_t pages, uint32_t projections>
inline void decode_chunk_stripes(uint32_t width, bool cold) {
    constexpr uint32_t chunk = EXPERTS_TI_CHUNK;
    MATH((take_vectors()));
    reconfig_data_format_srca(20);
    copy_init(20);
    MATH((_llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>()));
    pack_reconfig_data_format<true>(17);
#if !U3_GATE
    // On Down, pack_untilize_dest_init<2>(16) overwrites SCRATCH_SEC2 & replay_buf_offset.
    u4short::short_pack_setup();
#endif
    u4short::ti_unpack_init<chunk>();
    u4short::short_pack_init<chunk>();
#if EXPERT_WARM == 2
    [[maybe_unused]] bool is_tb = false;
#endif
    uint32_t section = 0;
    u4short::ring_begin();
    for (uint32_t s = 0; s < width; ++s) {
        for (uint32_t op = 0; op < projections; ++op) {
            for (uint32_t b = 0; b < pages; b += chunk) {
                const uint32_t from = 20+(!cold && (op*(pages/chunk)+b/chunk) % 2);       // the data movers take turns, but only one reads host RAM
                cb_wait_front(from, chunk);
#if EXPERT_WARM == 2
                if (!cold && s == 0 && op == 0 && b == 0) {
                    const uint32_t cb20_a = get_tile_address(20, 0);
                    MATH((invalidate_l1_cache()));
                    MATH((is_tb = (*reinterpret_cast<const volatile uint32_t*>(cb20_a + 2044u)) == 1u));
                }
#endif
                cb_reserve_back(17, chunk * 8);
                PACK((get_local_cb_interface(17).fifo_wr_tile_ptr = 4));
                u4short::ti_copy_pages<chunk>(section, from);
#if EXPERT_WARM == 2
                MATH((mantissas<chunk>(section, is_tb && !cold)));
#else
                MATH((mantissas<chunk>(section, false)));
#endif
                u4short::short_pack<chunk>(section);
                section = (section+1) % u4short::SECTIONS;
                cb_push_back(17, chunk * 8);
                cb_pop_front(from, chunk);
            }
            if (cold) {
                cb_reserve_back(23, 1);
                cb_push_back(23, 1);
            }
        }
    }
    u4short::ring_end();
    u4short::ti_unpack_done();
    pack_reconfig_data_format<true>(16);
}

namespace expert_store {
inline void fence_l1() {
#ifdef ARCH_BLACKHOLE
    invalidate_l1_cache();
#endif
}
// Same one-stripe K order as the M8 decoder, issued in full-tile blocks.
constexpr bool row_mop = true;
constexpr uint32_t kt = get_compile_time_arg_val(1) ? 32 : 24;
// TT-NN has no BFP2_B dtype: CB6/CB13 are declared BFP4_B with 320-byte (BFP2_B tile) pages. After the
// regular reconfig to CB6 (tile size, face geometry, dst format), reprogram only srcA's input format to
// Bfp2_b (15). MATH keeps the same register format. (v41_weight_stream_compute.cpp expert_store::use_weights, unchanged.)
#ifdef TRISC_MATH
// As in api/compute/matmul.h, but MATH has another fidelity. UNPACK, PACK and the products by H32 take the usual calls.
constexpr auto bfp_fidelity = static_cast<decltype(MATH_FIDELITY)>(ckernel::MathFidelity::HiFi2);
#endif
inline void use_weights(uint32_t fmt) {
    const uint32_t cb = fmt == 2 ? 6 : 1;
#ifdef TRISC_MATH
    state_configure(cb, 0, __builtin_LINE());
    llk_math_matmul_init<bfp_fidelity, MM_THROTTLE, row_mop>(0, cb, 1, 1, 1);
    bfp_second_phase<row_mop>();
#else
    matmul_block_init<row_mop>(0, cb, 1, 1, 1, kt);
#endif
    reconfig_data_format_srca(cb);
    if (fmt == 2) {
        UNPACK(({
            const uint32_t id = get_operand_id(cb);
            _llk_unpack_reconfig_data_format_srca_impl_<DST_ACCUM_MODE, p_dim_stride_target::IGNORE, false>(
                15u, unpack_dst_format[id], get_local_cb_interface(id).fifo_page_size,
                get_operand_face_r_dim(id), get_operand_num_faces(id));
        }));
    }
}
}  // namespace expert_store

#if U3_GATE
#ifdef TRISC_PACK
#include "ckernel_addrmod.h"
#include "ckernel_sfpu_clamped_silu_glu.h"
#include "sfpu/ckernel_sfpu_converter.h"
// ---- The activation. The packer's thread gives the SFPU its orders: it takes the half of DST that the FPU is done with, and the FPU goes on with the next products
// in the other half.
inline void vectors_from(uint32_t tile) {
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()+64*tile);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}

inline void activation_init() {
    TTI_SFPCONFIG(0, 0xf, 1);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
    ckernel::sfpu::clamped_silu_glu_init();
}

// DST[t] and DST[t+1] become their activation in DST[t], for t = 0 and 2, and then every row is times its factor. The factors are the even words from `coeff` on.
inline void activate(const volatile uint32_t* coeff) {
    TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_SYNC | p_stall::STALL_CFG | p_stall::STALL_SFPU,
                semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO);
    for (uint32_t tile = 0; tile < 4; tile += 2) {
        vectors_from(tile);
#pragma GCC unroll 0
        for (uint32_t face = 0; face < 4; ++face) {
            ckernel::sfpu::calculate_clamped_silu_glu<DST_ACCUM_MODE>(0, 1, 0);
            math::inc_dst_addr<8>();
            math::inc_dst_addr<8>();
        }
        vectors_from(tile);
        for (uint32_t r = 0; r < 32; r += 4) {
            sfpi::vFloat scale = ckernel::sfpu::Converter::as_float(coeff[2*r]);
#pragma GCC unroll 4
            for (int j = 1; j < 4; ++j) {
                const sfpi::vFloat next = ckernel::sfpu::Converter::as_float(coeff[2*(r+j)]);
                v_if ((sfpi::vConstTileId >> 4) == j) { scale = next; }
                v_endif;
            }
            const uint32_t left = (r/16)*16 + (r%16)/2;
#pragma GCC unroll 4
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t v = left + (i/2)*8 + i%2;
                const sfpi::vFloat x = sfpi::dst_reg[v].mode<sfpi::DataLayout::F32>();
                sfpi::dst_reg[v].mode<sfpi::DataLayout::F32>() = x * scale;
            }
        }
    }
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
}
#endif

// ---- Gate and Up. A pass goes over the K of a panel of X once, for both products of two stripes: the DST has room for these four tiles. It takes X in pieces
// of 32 tiles. The last pass over a panel gives the place of a piece back as soon as its products are done, and a piece of the next panel comes there meanwhile
// (v41_chunk_expert_products_io.cpp). The sum of a tile has the order of K, whatever is between its parts.
constexpr uint32_t xt = 160, kt = expert_store::kt;
static_assert(xt%kt == 0 && RAPIDTT_ROWS == 32);

// The products of the stripes h and h+1 of those that are in L1: Gate and Up of h in tiles 0 and 1, those of h+1 in 2 and 3.
inline void products(uint32_t weights, uint32_t h, bool first, bool last) {
    for (uint32_t k = 0; k < xt; k += kt) {
        if (first) cb_wait_front(0, last ? kt : k+kt);
        for (uint32_t j = 0; j < 4; ++j) {
#ifdef TRISC_MATH
            llk_math_matmul<expert_store::bfp_fidelity, MM_THROTTLE, expert_store::row_mop>(j, 1, 1, kt);
#else
            matmul_block_k<expert_store::row_mop>(0, weights, last ? 0 : k, (2*h+j)*xt+k, j, 1, 1, 1, kt, kt, 1);
#endif
        }
        if (last) cb_pop_front(0, kt);
    }
}

// The input of a Down in BFP2: every tile times H32, from CB26 to CB16. A core has four tiles for every panel, and gives them all: so four of them never go over
// the end of these buffers.
inline void rotate(uint32_t weights, uint32_t count) {
    reconfig_data_format_srca(weights, 24);
    matmul_init(26, 24, 0);
    for (; count; count -= 4) {
        cb_wait_front(26, 4);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; ++i) matmul_tiles(26, 24, i, 0, i);
        tile_regs_commit();
        cb_reserve_back(16, 4);
        tile_regs_wait();
        for (uint32_t i = 0; i < 4; ++i) pack_tile(i, 16);
        tile_regs_release();
        cb_push_back(16, 4);
        cb_pop_front(26, 4);
    }
}

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    u4short::ring_setup();
    cb_wait_front(10, 1);
    const auto* jobs = reinterpret_cast<const volatile uint32_t*>(get_tile_address(10, 0));
    expert_store::fence_l1();
    const uint32_t n = jobs[0];
    cb_wait_front(24, 1);
    matmul_init(0, 1, 1);
    u4short::short_pack_setup();
    uint32_t set_up = 0;                                        // the format whose products are set up, or 0
    for (uint32_t t = 0; t < n; ++t) {
        const uint32_t code = jobs[1+t], fmt = code & (1u << 17) ? 2 : 4;
        const bool paired = code & (1u << 16), rotated = code & (1u << 18), ti = code & (1u << 27), cold = code & (1u << 28);
        const uint32_t panels = paired ? 1 : 1+((code >> 9) & 127), runs = paired ? 8 : 4, held = u4::held(panels, fmt);
        // BFP4 weights are in the ring of the others, but their tiles are longer: CB1 has their format, and gets its place from CB6.
        const uint32_t ring = ti ? 19 : 6, weights = fmt == 4 ? 1 : ring, ring_pages = held*u4::ring_pages(fmt);
        uint32_t waiting = 0;                                   // tiles in CB26
        for (uint32_t i = 0; i < runs; i += held) {
            if (ti) {
                decode_chunk_stripes<xt/8, 2>(held, cold);
                cb_wait_front(17, ring_pages);
                set_up = 0;
            }
            for (uint32_t z = 0; z < panels; ++z) {
                cb_wait_front(22, 1);
                const auto* coeff = reinterpret_cast<const volatile uint32_t*>(get_tile_address(22, 0));
                for (uint32_t h = 0; h < held; h += 2) {
                    // One panel stays for all stripes of the expert, and each of several ones for those that are there.
                    const bool first = panels > 1 ? h == 0 : i == 0, last = panels > 1 ? h+2 == held : i+held == runs;
                    if (set_up != fmt) {
                        expert_store::use_weights(fmt);
                        PACK((activation_init()));
                        set_up = fmt;
                    }
                    if (!z) {
                        cb_wait_front(ring, ring_pages/held*(h+2));
                        if (fmt == 4) UNPACK((get_local_cb_interface(1).fifo_rd_ptr = get_local_cb_interface(6).fifo_rd_ptr));
                    }
                    // The last panel gives the weights back two stripes at a time: so the data movers begin with those of the next expert while it is computed.
                    const bool back = z+1 == panels;
                    tile_regs_acquire();
                    products(weights, back ? 0 : h, first, last);
                    if (back) {
                        if (ti) cb_pop_front(17, ring_pages/held*2);
                        cb_pop_front(ring, ring_pages/held*2);
                    }
                    tile_regs_commit();
                    const uint32_t out = rotated ? 26 : 16;
                    cb_reserve_back(out, 2);
                    PACK((invalidate_l1_cache()));
                    PACK((activate(coeff)));                    // in place of tile_regs_wait()
                    pack_tile(0, out);
                    pack_tile(2, out);
                    tile_regs_release();
                    cb_push_back(out, 2);
                    if (last) cb_pop_front(22, 1);
                    waiting += 2*rotated;
                    if (waiting && (waiting+2 > (panels > 1 ? 8 : 4) || (z+1 == panels && h+2 == held && i+held == runs))) {
                        rotate(weights, waiting);
                        waiting = set_up = 0;
                    }
                }
            }
        }
    }
    cb_pop_front(24, 1);
    cb_pop_front(10, 1);
}

#else
// ---- Down makes two stripes per tile of X, each of its own weights. No group crosses the end of an expert.
void kernel_main() {
    constexpr uint32_t xt = 72, kt = expert_store::kt;
    static_assert(xt%kt == 0 && RAPIDTT_ROWS == 32 && !get_compile_time_arg_val(1));
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    u4short::ring_setup();
    cb_wait_front(10, 1);
    const auto* jobs = reinterpret_cast<const volatile uint32_t*>(get_tile_address(10, 0));
    expert_store::fence_l1();
    const uint32_t n = jobs[0];
    matmul_init(0, 1, 1);
    pack_untilize_dest_init<2>(16);
    uint32_t current = 0;
    for (uint32_t t = 0; t < n; ++t) {
        const uint32_t code = jobs[1+t];
        const bool paired = code & (1u << 16), ti = code & (1u << 27), cold = code & (1u << 28);
        const uint32_t panels = paired ? 1 : 1+((code >> 9) & 127), runs = paired ? 8 : 4;
        const uint32_t fmt = code & (1u << 17) ? 2 : 4, w = ti ? 19 : fmt == 2 ? 6 : 1;
        const uint32_t width = u4::down(panels, ti && !cold);
        for (uint32_t i = 0; i < runs; i += width) {
            if (ti) {
                pack_untilize_uninit(16);
                decode_chunk_stripes<xt/8, 2>(width, cold);
                pack_untilize_dest_init<2>(16);
                cb_wait_front(17, width*2*xt);
                current = 0;
            }
            if (fmt != current) {
                expert_store::use_weights(fmt);
                current = fmt;
            }
            cb_wait_front(w, width*2*xt);
            for (uint32_t z = 0; z < panels; ++z) {
                for (uint32_t h = 0; h < width; ++h) {
                    const bool back = z+1 == panels;            // the last panel gives the weights back stripe by stripe
                    tile_regs_acquire();
                    for (uint32_t op = 0; op < 2; ++op) for (uint32_t k = 0; k < xt; k += kt) {
                        if (h == 0 && op == 0) cb_wait_front(0, k+kt);
#ifdef TRISC_MATH
                        llk_math_matmul<expert_store::bfp_fidelity, MM_THROTTLE, expert_store::row_mop>(op, 1, 1, kt);
#else
                        matmul_block_k<expert_store::row_mop>(0, w, k, (2*(back ? 0 : h)+op)*xt+k, op, 1, 1, 1, kt, kt, 1);
#endif
                    }
                    tile_regs_commit();
                    if (back) {
                        if (ti) cb_pop_front(17, 2*xt);
                        cb_pop_front(w, 2*xt);
                    }
                    cb_reserve_back(16, 2);
                    tile_regs_wait();
                    pack_untilize_dest<2>(16, 1);
                    tile_regs_release();
                    cb_push_back(16, 2);
                }
                if (panels != 1 || i+width == runs) cb_pop_front(0, xt);
            }
        }
    }
    cb_pop_front(10, 1);
}
#endif
