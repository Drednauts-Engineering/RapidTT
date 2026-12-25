#pragma once
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "nn_throttle.hpp"
// Products of tiles for kernels that go back and forth between two kinds of them: scores, queries x keys, where the tiles on the right come transposed,
// and weights x values. Both give up to four tiles side by side, from one tile on the left. matmul_block_init() of TT-Metal sets up the unpackers, the
// FPU and their macros each time, and waits for what is under way. Here only the way changes in which a tile on the right is read, and the FPU has no
// macro.
//
//     products::begin(left, right);                               // once, and again behind anything else that uses the FPU
//     UNPACK((products::turned(true)));  MATH((products::turned(true)));          // the tiles on the right are transposed from here on
//     tile_regs_acquire();
//     UNPACK(({ for (uint32_t k = 0; k < steps; ++k) products::left_times_right(products::tile(left, k), products::tile(right, k*stride), wide); }));
//     MATH((products::multiply<fine>(steps, wide)));              // DST tiles 0..wide-1 += the products of all steps
//
// The FPU multiplies five bits of a number on the right with seven of one on the left. fine: for the other bits of the right one it takes as long again,
// and nearly twice the current.
namespace products {
inline void begin(uint32_t left, uint32_t right) {
    matmul_block_init<true>(left, right, 1, 4, 1, 4);
    MATH((matmul_row_mop_set_next_tile_addrmod(4, 1)));
}

#ifdef TRISC_UNPACK
// Where tile i of a buffer is, as the unpackers want it
inline uint32_t tile(uint32_t cb, uint32_t i) {
    const auto& b = get_local_cb_interface(cb);
    return b.fifo_rd_ptr-1+i*b.fifo_page_size;
}

// A step: one tile on the left, `wide` on the right that stand behind each other
inline void left_times_right(uint32_t left, uint32_t right, uint32_t wide = 4) { _llk_unpack_AB_matmul_(left, right, 0, 0, 0, 0, false, false, wide); }

// The unpacker transposes each face, and the FPU takes the second and the third one in the place of the other.
inline void turned(bool yes) {
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(yes);
}
#endif

#ifdef TRISC_MATH
inline void turned(bool yes) {
    if (yes) {
        addr_mod_t{.srca = {.incr = 32}, .srcb = {.cr = 1}, .dest = {.incr = 8}}.set(ADDR_MOD_1);
        addr_mod_t{.srca = {.incr = 16, .cr = 1}, .srcb = {.incr = 48, .cr = 1}, .dest = {.cr = 1}}.set(ADDR_MOD_4);
    } else {
        addr_mod_t{.srca = {.incr = 16}, .srcb = {.cr = 1}, .dest = {.incr = 8}}.set(ADDR_MOD_1);
        addr_mod_t{.srca = {.incr = 32, .cr = 1}, .srcb = {.incr = 48, .cr = 1}, .dest = {.cr = 1}}.set(ADDR_MOD_4);
    }
}

// 16 clocks for a product of tiles, with `fine` 32
template <bool fine>
inline __attribute__((always_inline)) void multiply(uint32_t steps, uint32_t wide = 4) {
    constexpr uint32_t recorded = 15;                       // instructions of a product, all but the last one: that one goes on to the next tile
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    for (uint32_t k = 0; k < steps; ++k) {
#pragma GCC unroll 4
        for (uint32_t t = 0; t < wide; ++t) {
            if constexpr (fine) {
                TTI_REPLAY(ckernel::math::replay_buf_offset, recorded, 0, 0);
                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0);            // the same tiles again, with the lower bits of the right one
            }
            TTI_REPLAY(ckernel::math::replay_buf_offset, recorded, 0, 0);
            if (t+1 < wide) TTI_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_6, 0);   // the next tile
            else TTI_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_3, 0);             // all from the start
        }
    }
    obey_throttle(16*(1+fine)*steps*wide);
}
#endif

#ifdef TRISC_PACK
// What the packer makes of the numbers in FP32 that it finds in DST, if pack_reconfig_data_format() was last for a buffer in FP32. add: they are added
// to those in L1.
inline void packer(DataFormat to, bool add) {
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK);
    cfg_reg_rmw_tensix<THCON_SEC0_REG1_Out_data_format_RMW>(to_underlying(to));
    cfg_reg_rmw_tensix<THCON_SEC0_REG1_Pack_L1_Acc_RMW>(add);
#ifndef TT_METAL_TTSIM
    cfg_reg_rmw_tensix<PACK_GLOBAL_CFG_CTL_pack_disable_fast_tile_end_drain_RMW>(add);      // as pack_reconfig_l1_acc()
#endif
}
#endif

// DST in two halves of four tiles in FP32 within a kernel whose other parts have all of it (full), so that the thread that packs can work in one half
// while the FPU multiplies in the other one. From halves<true>() to halves<false>() commit() and release() take the place of tile_regs_commit() and
// tile_regs_release().
template <bool yes>
inline void halves() {
    [[maybe_unused]] constexpr auto sync = yes ? DstSync::SyncHalf : DstSync::SyncFull;
    MATH((_llk_math_pack_sync_init_<sync, DST_ACCUM_MODE>()));
    PACK((_llk_pack_dest_init_<sync, DST_ACCUM_MODE>()));
}
inline void commit() { MATH((_llk_math_dest_section_done_<DstSync::SyncHalf, DST_ACCUM_MODE>())); }
inline void release() { PACK((_llk_pack_dest_section_done_<DstSync::SyncHalf, DST_ACCUM_MODE>())); }
}  // namespace products
