#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#ifdef ARCH_BLACKHOLE
#include "api/compute/experimental/reg_api.h"
#endif
#include "v41_kv_formats.hpp"

#ifdef TRISC_MATH
namespace {
using namespace kv_formats;

// Interleaved butterfly scale broadcast for a pair of image vectors (image, image+1) ->
// out+{1,3,5,7,9,11,13,15}. Shares predicate masks across both vectors, interleaves
// SFPSHFT2 chains to eliminate 2-cycle pipeline stalls, and keeps peak LREG <= 6.
sfpi_inline void broadcast_4_pair(uint32_t img_vec, uint32_t out_base) {
    vFloat u0 = ld(img_vec);
    vFloat u1 = ld(img_vec + 1);
    v_if ((sfpi::vConstTileId & 8) != 0) {
        u0 = 0.f;
        u1 = 0.f;
    }
    v_endif;
    {
        vFloat t0 = u0, t1 = u1;
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) {
            t0 = sfpi::subvec_shflror1(t0);
            t1 = sfpi::subvec_shflror1(t1);
        }
        u0 = u0 + t0;
        u1 = u1 + t1;
    }
    vFloat p01_0 = u0, p23_0 = u0;
    vFloat p01_1 = u1, p23_1 = u1;
    v_if ((sfpi::vConstTileId & 4) == 0) {
        p23_0 = 0.f;
        p23_1 = 0.f;
    } v_else {
        p01_0 = 0.f;
        p01_1 = 0.f;
    }
    v_endif;
    // u0, u1 are dead; 4 live LREGs + 2 shift temps = 6 peak LREGs.
    {
        vFloat a0 = sfpi::subvec_shflror1(p01_0);
        vFloat b0 = sfpi::subvec_shflror1(p23_0);
        a0 = sfpi::subvec_shflror1(a0);
        b0 = sfpi::subvec_shflror1(b0);
        p01_0 = p01_0 + a0;
        p23_0 = p23_0 + b0;
    }
    {
        vFloat a1 = sfpi::subvec_shflror1(p01_1);
        vFloat b1 = sfpi::subvec_shflror1(p23_1);
        a1 = sfpi::subvec_shflror1(a1);
        b1 = sfpi::subvec_shflror1(b1);
        p01_1 = p01_1 + a1;
        p23_1 = p23_1 + b1;
    }
    {
        vFloat s0 = p01_0, s1 = p01_0, s2 = p23_0, s3 = p23_0;
        v_if ((sfpi::vConstTileId & 2) == 0) {
            s1 = 0.f;
            s3 = 0.f;
        } v_else {
            s0 = 0.f;
            s2 = 0.f;
        }
        v_endif;
        vFloat r0 = sfpi::subvec_shflror1(s0);
        vFloat r2 = sfpi::subvec_shflror1(s2);
        st(out_base + 1, s0 + r0);
        st(out_base + 5, s2 + r2);
        vFloat r1 = sfpi::subvec_shflror1(s1);
        vFloat r3 = sfpi::subvec_shflror1(s3);
        st(out_base + 3, s1 + r1);
        st(out_base + 7, s3 + r3);
    }
    {
        vFloat s0 = p01_1, s1 = p01_1, s2 = p23_1, s3 = p23_1;
        v_if ((sfpi::vConstTileId & 2) == 0) {
            s1 = 0.f;
            s3 = 0.f;
        } v_else {
            s0 = 0.f;
            s2 = 0.f;
        }
        v_endif;
        vFloat r0 = sfpi::subvec_shflror1(s0);
        vFloat r2 = sfpi::subvec_shflror1(s2);
        st(out_base + 9, s0 + r0);
        st(out_base + 13, s2 + r2);
        vFloat r1 = sfpi::subvec_shflror1(s1);
        vFloat r3 = sfpi::subvec_shflror1(s3);
        st(out_base + 11, s1 + r1);
        st(out_base + 15, s3 + r3);
    }
}

#ifdef ARCH_BLACKHOLE
// Load 12-instruction hardware replay buffer once at kernel startup (slots [0..11] < 16).
// Decodes one nibble (LREG0 = w unmodified, LREG3 = s, LREG4 = 0x3f000000, LREG5 = 7) into
// DEST[128 + RWCR.D] with exact -0.0f sign preservation and auto-increments RWCR.D += 2.
inline void init_decode_replay() {
    using namespace ckernel;
    addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
    constexpr uint32_t SFPSHFT_MOD1_IMM_SRC_VC = 0b101;
    constexpr uint32_t SFPAND_MOD1_USE_VB = 1;
    static_assert(12 <= ckernel::math::replay_buf_offset);
    load_replay_buf(0, 12, [] {
        TTI_SFPAND(p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LREG1, SFPAND_MOD1_USE_VB);
        TTI_SFPSHFT(22, p_sfpu::LREG1, p_sfpu::LREG2, SFPSHFT_MOD1_IMM_SRC_VC);
        TTI_SFPIADD(0, p_sfpu::LREG4, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPIADD(0xFFE, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_LT0);
        TTI_SFPMOV(0, p_sfpu::LREG4, p_sfpu::LREG2, 0);
        TTI_SFPIADD(0x001, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_LT0);
        TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
        TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);
        TTI_SFPMUL(p_sfpu::LREG2, p_sfpu::LREG3, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
        TTI_SFPSHFT(28, p_sfpu::LREG0, p_sfpu::LREG1, SFPSHFT_MOD1_IMM_SRC_VC);
        TTI_SFPSETSGN(0, p_sfpu::LREG2, p_sfpu::LREG1, 0);
        TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_6, 128);
    });
}
#else
sfpi_inline vFloat e2m1_fast(vInt c) {
    vInt bits = (c << 22) + 0x3f000000;
    v_if (c < 2) { bits = (vInt(0) - c) & 0x3f000000; }
    v_endif;
    return sfpi::as<vFloat>(bits);
}
#endif

// Entries first..first+3 of the task: codes in DST tile 0 and images in tile 1
// (entry e = band e), FP32 rows into tiles 2 and 3 (two entries each).
// Products of an E2M1 value and an E4M3 scale are exact; sign is bit 3 of the
// code applied last (preserving -0.0f).
inline void decode(uint32_t first) {
    _llk_math_eltwise_sfpu_start_(0);
    const uint32_t code_base = 8u * (first >> 2);
    const uint32_t img_base = 32u + code_base;
#ifdef ARCH_BLACKHOLE
    using namespace ckernel;
    // 1. Broadcast all 4 entries' scale pairs into DEST tiles 2..3 (vectors 64..127).
#pragma GCC unroll 4
    for (uint32_t k = 0; k < 4; ++k) {
        broadcast_4_pair(img_base + 2u * k, 64u + 16u * k);
    }
    // 2. Hardware-replayed E2M1 decode + exact sign injection across all 64 half-nibbles.
    TTI_SFPLOADI(p_sfpu::LREG4, sfpi::SFPLOADI_MOD0_LOWER, 0x0000);
    TTI_SFPLOADI(p_sfpu::LREG4, sfpi::SFPLOADI_MOD0_UPPER, 0x3f00);
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_USHORT, 7);
#pragma GCC unroll 1
    for (uint32_t k = 0; k < 4; ++k) {
        const uint32_t c_off = (code_base + 2u * k) * 2u;
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
        TT_SFPLOAD(p_sfpu::LREG6, InstrModLoadStore::INT32, ADDR_MOD_7, c_off);
        TT_SFPLOAD(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_7, c_off + 2u);
        for (uint32_t s = 0; s < k; ++s) {
            TTI_INCRWC(0, 15, 0, 0);
            TTI_INCRWC(0, 15, 0, 0);
            TTI_INCRWC(0, 2, 0, 0);
        }
#pragma GCC unroll 8
        for (uint32_t t = 0; t < 8; ++t) {
            TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 130);
            TTI_SFPMOV(0, p_sfpu::LREG6, p_sfpu::LREG0, 0);
            TTI_REPLAY(0, 12, 0, 0);
            TTI_SFPMOV(0, p_sfpu::LREG7, p_sfpu::LREG0, 0);
            TTI_REPLAY(0, 12, 0, 0);
            if (t < 7) {
                TTI_SFPSHFT((-4) & 0xfff, p_sfpu::LREG6, p_sfpu::LREG6, 1);
                TTI_SFPSHFT((-4) & 0xfff, p_sfpu::LREG7, p_sfpu::LREG7, 1);
            }
        }
    }
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
#else
#pragma GCC unroll 1
    for (uint32_t k = 0; k < 4; ++k) {
        const uint32_t codes = code_base + 2u * k, image = 32u + codes;
        const uint32_t out = 64u + 16u * k;
        broadcast_4_pair(image, out);
        vInt w0 = ldi(codes);
        vInt w1 = ldi(codes + 1);
#pragma GCC unroll 8
        for (uint32_t t = 0; t < 8; ++t) {
            const vFloat s = ld(out + 2*t + 1);
            const vFloat v0 = e2m1_fast(w0 & 7) * s;
            sti(out + 2*t, sfpi::as<vInt>(v0) | ((w0 & 8) << 28));
            const vFloat v1 = e2m1_fast(w1 & 7) * s;
            sti(out + 2*t + 1, sfpi::as<vInt>(v1) | ((w1 & 8) << 28));
            if (t < 7) {
                w0 = w0 >> 4;
                w1 = w1 >> 4;
            }
        }
    }
#endif
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace
#endif

void kernel_main() {
    const uint32_t tasks = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 16);
#ifdef ARCH_BLACKHOLE
    MATH((init_decode_replay()));
#endif
    for (uint32_t task = 0; task < tasks; ++task) {
        cb_wait_front(9, 1);
        const uint32_t live = read_tile_value(9, 0, 0);
        cb_pop_front(9, 1);
        if (!live) continue;
        cb_wait_front(0, 1);
        cb_wait_front(1, 1);
#ifdef RAPIDTT_DUAL_NOC
        cb_wait_front(2, 1);
        cb_wait_front(3, 1);
#endif
        // Passes 0 and 1 load CB0/CB1 into SyncHalf DST banks A and B using
        // math-clear + non-clearing PACK release; passes 2 and 3 reuse DST[0..1]
        // directly from banks A and B with zero unpacks or reconfigs.
        for (uint32_t pass = 0; pass < 4; ++pass) {
            if (pass < 2) {
                tile_regs_acquire_math_clear();
                reconfig_data_format_srca(0);
                copy_init(0);
                copy_tile(0, 0, 0);
                reconfig_data_format_srca(1);
                copy_init(1);
                copy_tile(1, 0, 1);
                if (pass == 1) {
                    cb_pop_front(0, 1);
                    cb_pop_front(1, 1);
#ifdef RAPIDTT_DUAL_NOC
                    cb_pop_front(2, 1);
                    cb_pop_front(3, 1);
#endif
                }
            } else {
                tile_regs_acquire();
            }
            MATH((decode(4*pass)));
            tile_regs_commit();
            cb_reserve_back(16, 2);
            tile_regs_wait();
            pack_tile(2, 16);
            pack_tile(3, 16);
            tile_regs_release_math_clear();
            cb_push_back(16, 2);
        }
    }
}
