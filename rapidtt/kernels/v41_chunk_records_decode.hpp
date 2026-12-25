#include "v41_chunk_compute_fence.hpp"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#ifdef ARCH_BLACKHOLE
#include "api/compute/experimental/reg_api.h"
#endif

// Records from their official format to BF16:
// 1. The scales are unpacked with the first two passes and stay in DST[0..1] for the other two.
// 2. The scale goes to the four lanes of its block by instructions that fill each other's waiting times.
// 3. E2M1 with constants in LREG11..14 (0x3f000000, 7, 8, 4): 14 instructions for two numbers, in the replay buffer. The sign comes with SFPSHFT(28).
#ifdef TRISC_MATH
namespace {
constexpr uint32_t load_f32  = sfpi::SFPLOAD_MOD0_FMT_FP32;
constexpr uint32_t store_f32 = sfpi::SFPSTORE_MOD0_FMT_FP32;
constexpr uint32_t load_i32  = sfpi::SFPLOAD_MOD0_FMT_INT32;
constexpr uint32_t store_i32 = sfpi::SFPSTORE_MOD0_FMT_INT32;
constexpr uint32_t rot       = sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1;

inline void load_constants() {
    _llk_math_eltwise_sfpu_start_(0);
    // L11 = 0x3f000000 (0.5f E2M1 base), L12 = 7, L13 = 8, L14 = 4.
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0x3F00u);
    TTI_SFPNOP;
    TTI_SFPCONFIG(0, 11, 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_USHORT, 7u);
    TTI_SFPNOP;
    TTI_SFPCONFIG(0, 12, 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_USHORT, 8u);
    TTI_SFPNOP;
    TTI_SFPCONFIG(0, 13, 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_USHORT, 4u);
    TTI_SFPNOP;
    TTI_SFPCONFIG(0, 14, 0);
    TTI_SFPNOP;
    TTI_SFPNOP;
    _llk_math_eltwise_sfpu_done_();
}

inline void restore_constants() {
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0xBF80u);
    TTI_SFPNOP;
    TTI_SFPCONFIG(0, p_sfpu::LREG11, 0);
    TTI_SFPNOP;
    TTI_SFPNOP;
    _llk_math_eltwise_sfpu_done_();
}

// Two numbers of E2M1 without their signs in 14 instructions (L6=w0, L7=w1, L11=0x3f000000, L12=7 -> L2=b0, L3=b1).
inline __attribute__((always_inline)) void emit_e2m1_body() {
    TTI_SFPAND(6, 12, 0, 1);                              //  0: L0 = w0 & 7
    TTI_SFPAND(7, 12, 1, 1);                              //  1: L1 = w1 & 7
    TTI_SFPSHFT(22, 0, 2, 0b101);                         //  2: L2 = c0 << 22
    TTI_SFPIADD(0, 11, 2, 4);                             //  3: L2 = (c0 << 22) + 0x3f000000
    TTI_SFPSHFT(22, 1, 3, 0b101);                         //  4: L3 = c1 << 22
    TTI_SFPIADD(0, 11, 3, 4);                             //  5: L3 = (c1 << 22) + 0x3f000000
    TTI_SFPIADD(0xFFE, 0, 4, 1);                          //  6: L4 = c0 - 2; CC = (c0 < 2)
    TTI_SFPIADD(0, p_sfpu::LCONST_0, 0, 6);               //  7: L0 = 0 - c0 (predicated)
    TTI_SFPAND(0, 11, 2, 1);                              //  8: L2 = (-c0) & 0x3f000000 (predicated)
    TTI_SFPENCC(3, 0, 0, 10);                              //  9: restore CC
    TTI_SFPIADD(0xFFE, 1, 4, 1);                          // 10: L4 = c1 - 2; CC = (c1 < 2)
    TTI_SFPIADD(0, p_sfpu::LCONST_0, 1, 6);               // 11: L1 = 0 - c1 (predicated)
    TTI_SFPAND(1, 11, 3, 1);                              // 12: L3 = (-c1) & 0x3f000000 (predicated)
    TTI_SFPENCC(3, 0, 0, 10);                              // 13: restore CC
}

// The scales to all lanes of their blocks, and w0 and w1 loaded meanwhile: 66 cycles.
inline __attribute__((always_inline)) void broadcast_4_pair_and_load_codes(
    uint32_t img_row, uint32_t codes_row, uint32_t out0_row, uint32_t out1_row) {
    TT_SFPLOAD(0, load_f32, ADDR_MOD_7, img_row);
    TT_SFPLOAD(1, load_f32, ADDR_MOD_7, img_row + 2u);
    TTI_SFPAND(p_sfpu::LTILEID, 13, 6, 1);                // L6 = LTILEID & 8
    TTI_SFPSETCC(0, 6, 0, sfpi::SFPSETCC_MOD1_LREG_NE0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, 0, 0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, 1, 0);
    TTI_SFPENCC(3, 0, 0, 10);

    // ROR4(L0, L1) -> L2, L3
    TTI_SFPSHFT2(0, 0, 2, rot);
    TTI_SFPSHFT2(0, 1, 3, rot);
    TTI_SFPSHFT2(0, 2, 2, rot);
    TTI_SFPSHFT2(0, 3, 3, rot);
    TTI_SFPSHFT2(0, 2, 2, rot);
    TTI_SFPSHFT2(0, 3, 3, rot);
    TTI_SFPSHFT2(0, 2, 2, rot);
    TTI_SFPSHFT2(0, 3, 3, rot);
    TTI_SFPADD(p_sfpu::LCONST_1, 0, 2, 0, 0);             // L0 = u0 + r0 (rdy@+2)
    TTI_SFPADD(p_sfpu::LCONST_1, 1, 3, 1, 0);             // L1 = u1 + r1 (rdy@+2)

    TTI_SFPAND(p_sfpu::LTILEID, 14, 6, 1);                // L6 = LTILEID & 4
    TTI_SFPMOV(0, 0, 4, 0);                               // L4 = p0 = u0
    TTI_SFPMOV(0, 1, 5, 0);                               // L5 = p1 = u1
    // Upper halves (p23): zero where (LTILEID & 4) == 0
    TTI_SFPSETCC(0, 6, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, 4, 0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, 5, 0);
    TTI_SFPENCC(3, 0, 0, 10);
    TTI_SFPSHFT2(0, 4, 2, rot);
    TTI_SFPSHFT2(0, 5, 3, rot);
    TTI_SFPSHFT2(0, 2, 2, rot);
    TTI_SFPSHFT2(0, 3, 3, rot);
    TTI_SFPADD(p_sfpu::LCONST_1, 4, 2, 4, 0);             // L4 = p0 + r0
    TTI_SFPADD(p_sfpu::LCONST_1, 5, 3, 5, 0);             // L5 = p1 + r1

    // Lower halves (p01): zero where (LTILEID & 4) != 0 (L6 still holds LTILEID & 4)
    TTI_SFPSETCC(0, 6, 0, sfpi::SFPSETCC_MOD1_LREG_NE0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, 0, 0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, 1, 0);
    TTI_SFPENCC(3, 0, 0, 10);
    TTI_SFPSHFT2(0, 0, 2, rot);
    TTI_SFPSHFT2(0, 1, 3, rot);
    TTI_SFPSHFT2(0, 2, 2, rot);
    TTI_SFPSHFT2(0, 3, 3, rot);
    TTI_SFPADD(p_sfpu::LCONST_1, 0, 2, 0, 0);             // L0 = u0 + r0
    TTI_SFPADD(p_sfpu::LCONST_1, 1, 3, 1, 0);             // L1 = u1 + r1

    // Compute L6 = LTILEID & 2 once for all 4 final stores:
    TTI_SFPLOADI(6, sfpi::SFPLOADI_MOD0_USHORT, 2u);
    TTI_SFPAND(p_sfpu::LTILEID, 6, 6, 1);

    // Upper halves -> out+5 (s0,s1) and out+7 (p0,p1):
    TTI_SFPMOV(0, 4, 2, 0);
    TTI_SFPMOV(0, 5, 3, 0);
    TTI_SFPSETCC(0, 6, 0, sfpi::SFPSETCC_MOD1_LREG_NE0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, 2, 0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, 3, 0);
    TTI_SFPENCC(3, 0, 0, 10);
    TTI_SFPSHFT2(0, 2, 7, rot);
    TTI_SFPSETCC(0, 6, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, 4, 0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, 5, 0);
    TTI_SFPENCC(3, 0, 0, 10);
    TTI_SFPADD(p_sfpu::LCONST_1, 2, 7, 2, 0);
    TTI_SFPSHFT2(0, 3, 7, rot);
    TT_SFPSTORE(2, store_f32, ADDR_MOD_7, out0_row + 10u);
    TTI_SFPSHFT2(0, 4, 2, rot);
    TTI_SFPADD(p_sfpu::LCONST_1, 3, 7, 3, 0);
    TTI_SFPSHFT2(0, 5, 7, rot);
    TT_SFPSTORE(3, store_f32, ADDR_MOD_7, out1_row + 10u);
    TTI_SFPADD(p_sfpu::LCONST_1, 4, 2, 4, 0);
    TTI_SFPADD(p_sfpu::LCONST_1, 5, 7, 5, 0);

    // Lower halves -> out+1 (s0,s1) and out+3 (p0,p1):
    TTI_SFPMOV(0, 0, 2, 0);
    TTI_SFPMOV(0, 1, 3, 0);
    TT_SFPSTORE(4, store_f32, ADDR_MOD_7, out0_row + 14u);
    TT_SFPSTORE(5, store_f32, ADDR_MOD_7, out1_row + 14u);
    TTI_SFPSETCC(0, 6, 0, sfpi::SFPSETCC_MOD1_LREG_NE0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, 2, 0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, 3, 0);
    TTI_SFPENCC(3, 0, 0, 10);
    TTI_SFPSHFT2(0, 2, 7, rot);
    TTI_SFPSETCC(0, 6, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, 0, 0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, 1, 0);
    TTI_SFPENCC(3, 0, 0, 10);
    TTI_SFPADD(p_sfpu::LCONST_1, 2, 7, 2, 0);
    TTI_SFPSHFT2(0, 3, 7, rot);
    TT_SFPSTORE(2, store_f32, ADDR_MOD_7, out0_row + 2u);
    TTI_SFPSHFT2(0, 0, 2, rot);
    TTI_SFPADD(p_sfpu::LCONST_1, 3, 7, 3, 0);
    TTI_SFPSHFT2(0, 1, 7, rot);
    TT_SFPSTORE(3, store_f32, ADDR_MOD_7, out1_row + 2u);
    TTI_SFPADD(p_sfpu::LCONST_1, 0, 2, 0, 0);
    TTI_SFPADD(p_sfpu::LCONST_1, 1, 7, 1, 0);
    // w0 -> L6 and w1 -> L7 are loaded while the sums are on their way.
    TT_SFPLOAD(6, load_i32, ADDR_MOD_7, codes_row);
    TT_SFPLOAD(7, load_i32, ADDR_MOD_7, codes_row + 2u);
    TT_SFPSTORE(0, store_f32, ADDR_MOD_7, out0_row + 6u);
    TT_SFPSTORE(1, store_f32, ADDR_MOD_7, out1_row + 6u);
}

__attribute__((noinline)) void decode(uint32_t first, bool need_record) {
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPENCC(3, 0, 0, 10);  // Enable CC predication (EI=1, RI=1) before first SFPSETCC/SFPIADD
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t e = first + k;
        const uint32_t codes_row = 16u * (e >> 2u) + 4u * (e & 3u);
        const uint32_t img_row   = 64u + codes_row;
        const uint32_t out0_row  = 128u + 64u * (k >> 1u) + 32u * (k & 1u);
        const uint32_t out1_row  = out0_row + 16u;
        broadcast_4_pair_and_load_codes(img_row, codes_row, out0_row, out1_row);

        uint32_t ld_s = TT_OP_SFPLOAD(5, load_f32, ADDR_MOD_7, out0_row + 2u);
        uint32_t st_0 = TT_OP_SFPSTORE(0, store_i32, ADDR_MOD_7, out0_row);
        uint32_t st_1 = TT_OP_SFPSTORE(1, store_i32, ADDR_MOD_7, out0_row + 2u);
        for (uint32_t t = 0u; t < 8u; ++t) {
            if (need_record && k == 0u && t == 0u) {
                TTI_REPLAY(0, 14, 1, 1);
                emit_e2m1_body();
            } else {
                TTI_REPLAY(0, 14, 0, 0);
            }
            TT_INSN(ld_s);
            TTI_SFPAND(6, 13, 0, 1);                      // L0 = w0 & 8 (the sign)
            TTI_SFPMUL(2, 5, p_sfpu::LCONST_0, 2, 0);     // L2 = b0 * s (rdy@+2)
            TTI_SFPMUL(3, 5, p_sfpu::LCONST_0, 3, 0);     // L3 = b1 * s (rdy@+2)
            TTI_SFPSHFT(28, 0, 0, 0b101);                 // L0 = (w0 & 8) << 28
            TTI_SFPAND(7, 13, 1, 1);                      // L1 = w1 & 8
            TTI_SFPOR(2, 0, 0, 1);                        // L0 = as_i32(b0*s) | ((w0 & 8) << 28)
            TTI_SFPSHFT(28, 1, 1, 0b101);                 // L1 = (w1 & 8) << 28
            TT_INSN(st_0);
            TTI_SFPOR(3, 1, 1, 1);                        // L1 = as_i32(b1*s) | ((w1 & 8) << 28)
            if (t < 7u) {
                TTI_SFPSHFT(0xFFC, 6, 6, 0b101);          // w0 >>= 4
                TT_INSN(st_1);
                TTI_SFPSHFT(0xFFC, 7, 7, 0b101);          // w1 >>= 4
                ld_s += 4u;
                st_0 += 4u;
                st_1 += 4u;
            } else {
                TTI_SFPNOP;
                TT_INSN(st_1);
            }
        }
    }
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace
#endif

void kernel_main() {
    const uint32_t tasks = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 16);
    MATH((load_constants()));
    for (uint32_t task = 0; task < tasks; ++task) {
        cb_wait_front(9, 1);
        const uint32_t live = read_tile_value(9, 0, 0);
        cb_pop_front(9, 1);
        if (!live) continue;
        cb_wait_front(0, 1);
        cb_wait_front(1, 1);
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
                    UNPACK((ckernel::unpacker::wait_for_idle()));
                    cb_pop_front(0, 1);
                    cb_pop_front(1, 1);
                }
            } else {
                tile_regs_acquire();
            }
            // copy_tile on passes 0..1 uses REPLAY -> re-record REPLAY[0..13] on passes 0..1,
            // reuse on passes 2..3.
            MATH((decode(4u * pass, pass < 2u)));
            tile_regs_commit();
            cb_reserve_back(16, 2);
            tile_regs_wait();
            pack_tile(2, 16);
            pack_tile(3, 16);
            tile_regs_release_math_clear();
            cb_push_back(16, 2);
        }
    }
    MATH((restore_constants()));
}
