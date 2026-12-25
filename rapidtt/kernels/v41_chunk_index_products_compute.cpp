#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"

// The products of the FP32 matrices of the index, in the order of the decoder's dot products:
// 1. strip_x<64> and <128> share one inner loop with SFPLOADMACRO, 26 cycles, which fits into the instruction cache.
// 2. run_4x3_decoupled computes 12 results at once, 4 strips by 3 groups of rows:
//    - DST[3] has 8 sums (s0..s7), DST[7] has 4 (s8..s11 at +2..+8) and a spill at 448.
//    - Four tiles of X rotate (DST[0,4,5,6]), and two of W take turns (DST[1,2]): the unpacker is faster than the SFPU, which never waits for it.
//    - CB 16 is packed in two parts: 4 tiles, then 8 in two chunks of 4.
// 3. X comes in chunks: the cores start with the first 20 tiles, and wait on CB 0 only when they come to later rows.
// 4. DST is synchronized by the hardware alone. No RISC-V looks at semaphores, and the SFPU never works while the unpacker writes to the same bank.

#ifdef TRISC_UNPACK
namespace chunk_u2d {
using namespace ckernel;
using namespace ckernel::unpacker;

inline uint32_t reg5_cache = ((4u * 16u) << 16) | (4u * 16u);

inline void begin() {
    TTI_SETC16(SRCA_SET_Base_ADDR32, 0x0);
    TT_SETDMAREG(
        0,
        LOWER_HALFWORD(canonical_unpA_z_stride(unpack_dst_format[0])
                       << UNP0_ADDR_CTRL_ZW_REG_1_Zstride_SHAMT),
        0,
        LO_16(p_gpr_unpack::TMP_LO));
    TTI_WRCFG(p_gpr_unpack::TMP_LO, p_cfg::WRCFG_32b, UNP0_ADDR_CTRL_ZW_REG_1_Zstride_ADDR32);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx0_RMW>(1);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx1_RMW>(1);
    reg5_cache = get_cfg_pointer()[THCON_SEC0_REG5_Dest_cntx0_address_ADDR32];
}

inline void end() {
    wait_for_idle();
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx0_RMW>(0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx1_RMW>(0);
    reg5_cache = ((4u * 16u) << 16) | (4u * 16u);
    get_cfg_pointer()[THCON_SEC0_REG5_Dest_cntx0_address_ADDR32] = reg5_cache;
    TTI_SETC16(SRCA_SET_Base_ADDR32, 0x4);
}

template<bool WAIT_MATH, bool SIGNAL_DONE>
inline __attribute__((always_inline)) void unpack_tile(uint32_t cb, uint32_t tile_idx, uint32_t dst_tile) {
    const uint32_t op_id = get_operand_id(cb);
    const auto& cb_if = get_local_cb_interface(op_id);
    uint32_t addr = cb_if.fifo_rd_ptr + cb_if.fifo_page_size * tile_idx;
    if (addr >= cb_if.fifo_limit) addr -= cb_if.fifo_size;
    addr -= 1u;
    const uint32_t dst_byte_addr = 16 * (4 + (dst_tile << 6));

    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    volatile std::uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    wait_for_next_context(2);
    if (unp_cfg_context == 0) {
        cfg[THCON_SEC0_REG3_Base_address_ADDR32] = addr;
        reg5_cache = (reg5_cache & 0xFFFF0000u) | dst_byte_addr;
    } else {
        cfg[THCON_SEC0_REG3_Base_cntx1_address_ADDR32] = addr;
        reg5_cache = (reg5_cache & 0x0000FFFFu) | (dst_byte_addr << 16);
    }
    cfg[THCON_SEC0_REG5_Dest_cntx0_address_ADDR32] = reg5_cache;
    semaphore_post(semaphore::UNPACK_SYNC);
    if constexpr (WAIT_MATH) {
        t6_semaphore_wait_on_zero<p_stall::STALL_UNPACK | p_stall::STALL_SYNC>(semaphore::MATH_DONE);
        t6_semaphore_get<p_stall::NONE>(semaphore::MATH_DONE);
    }
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    ckernel::ckernel_template::run();
    if constexpr (SIGNAL_DONE) {
        t6_semaphore_wait_on_max<p_stall::STALL_SYNC>(semaphore::UNPACK_TO_DEST);
        t6_semaphore_post<p_stall::UNPACK0>(semaphore::UNPACK_TO_DEST);
        t6_semaphore_get<p_stall::NONE>(semaphore::UNPACK_SYNC);
    } else {
        t6_semaphore_get<p_stall::UNPACK0>(semaphore::UNPACK_SYNC);
    }
    switch_config_context(unp_cfg_context);
}
}  // namespace chunk_u2d
#endif

namespace {
ALWI void pack_release_no_clear() {
    PACK((_llk_pack_dest_section_done_<DST_SYNC_MODE, true, false>()));
}
}  // namespace

#ifdef TRISC_MATH
namespace {
constexpr uint32_t load_f32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
constexpr uint32_t store_f32 = sfpi::SFPSTORE_MOD0_FMT_FP32;
// SyncFull DST[0..7] layout (rows 0..511):
//   DST[3] (192..255) = 8 sum slots (s0..s7 at +0..+14)
//   DST[7] (448..511) = spill at 448, plus 4 extra sum slots for run_4x3 (s8..s11 at +2..+8).
//   DST[1], DST[2] = W_even / W_odd; DST[0, 4, 5, 6] = X tiles (4-tile rotating ring in run_4x3).
constexpr uint32_t sums_base = 192u, spill = 448u, sums_hi = 450u;
#if CHUNK_INDEX_WCAST
constexpr uint32_t sums_base2 = 448u, spill82 = 320u, s15_82 = 322u;
#endif

#define TTI_SFPLM(m, lreg, addr) \
    TTI_SFPLOADMACRO(((m) << 2) | ((lreg) & 3), load_f32, ADDR_MOD_7, (addr) | (((lreg) >> 2) & 1))

inline __attribute__((always_inline)) void u2d_math_release() {
    ckernel::t6_semaphore_wait_on_max<p_stall::STALL_SYNC>(ckernel::semaphore::MATH_PACK);
    ckernel::t6_semaphore_wait_on_max<p_stall::STALL_SYNC>(ckernel::semaphore::MATH_DONE);
    ckernel::t6_semaphore_post<p_stall::MATH | p_stall::WAIT_SFPU>(ckernel::semaphore::MATH_DONE);
}

inline __attribute__((always_inline)) void u2d_math_wait() {
    ckernel::t6_semaphore_wait_on_zero<p_stall::STALL_MATH | p_stall::STALL_SFPU | p_stall::STALL_SYNC>(
        ckernel::semaphore::UNPACK_TO_DEST);
    ckernel::t6_semaphore_get<p_stall::NONE>(ckernel::semaphore::UNPACK_TO_DEST);
}

template<uint32_t DEST, uint32_t VAL>
inline void load_sfp_cfg32() {
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, VAL & 0xFFFFu);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, VAL >> 16);
    TTI_SFPCONFIG(0, DEST, 0);
}

inline void init_dot64_macros() {
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPMUL(4, 0, p_sfpu::LCONST_0, 12, 0);
    TTI_SFPMUL(5, 0, p_sfpu::LCONST_0, 13, 0);
    load_sfp_cfg32<4, 0x00008C00u>();
    load_sfp_cfg32<5, 0x00009C00u>();
    load_sfp_cfg32<6, 0x00008500u>();
    load_sfp_cfg32<7, 0x00008D00u>();
    TTI_SFPCONFIG(0x0F00u, 8, 1);
    TTI_SFPNOP;
    TTI_SFPNOP;
    _llk_math_eltwise_sfpu_done_();
}

__attribute__((noinline)) void shuffle_dst_n(uint32_t base_row, uint32_t n_tiles) {
    constexpr uint32_t rotate = sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1;
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPSHFT(28, p_sfpu::LTILEID, 6, 0b101);
    const uint32_t end_row = base_row + n_tiles * 64u;
    for (uint32_t h = base_row; h < end_row; h += 8u) {
        TT_SFPLOAD(0, load_f32, ADDR_MOD_7, h + 0u);
        TT_SFPLOAD(1, load_f32, ADDR_MOD_7, h + 2u);
        TT_SFPLOAD(4, load_f32, ADDR_MOD_7, h + 4u);
        TT_SFPLOAD(5, load_f32, ADDR_MOD_7, h + 6u);
        TTI_SFPSETCC(0, 6, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);
        TTI_SFPSWAP(0, 0, 1, sfpi::SFPSWAP_MOD1_SWAP);
        TTI_SFPSWAP(0, 4, 5, sfpi::SFPSWAP_MOD1_SWAP);
        TTI_SFPENCC(0, 0, 0, 0);
        TTI_SFPSHFT2(0, 1, 1, rotate);
        TTI_SFPSHFT2(0, 5, 5, rotate);
        TTI_SFPSHFT2(0, 1, 1, rotate);
        TTI_SFPSHFT2(0, 5, 5, rotate);
        TTI_SFPSHFT2(0, 1, 1, rotate);
        TTI_SFPSHFT2(0, 5, 5, rotate);
        TTI_SFPSHFT2(0, 1, 1, rotate);
        TTI_SFPSHFT2(0, 5, 5, rotate);
        TTI_SFPSETCC(0, 6, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);
        TTI_SFPSWAP(0, 0, 1, sfpi::SFPSWAP_MOD1_SWAP);
        TTI_SFPSWAP(0, 4, 5, sfpi::SFPSWAP_MOD1_SWAP);
        TTI_SFPENCC(0, 0, 0, 0);
        TT_SFPSTORE(0, store_f32, ADDR_MOD_7, h + 0u);
        TT_SFPSTORE(1, store_f32, ADDR_MOD_7, h + 2u);
        TT_SFPSTORE(4, store_f32, ADDR_MOD_7, h + 4u);
        TT_SFPSTORE(5, store_f32, ADDR_MOD_7, h + 6u);
    }
    _llk_math_eltwise_sfpu_done_();
}

// A step of the dot product over 64 values in 26 cycles, with SFPLOADMACRO and the replay buffer:
//   REPLAY_MODE == 0: every instruction is issued
//   REPLAY_MODE == 1: the instructions 11..18 are recorded in REPLAY[slot..slot+7] while they run
//   REPLAY_MODE == 2: TTI_REPLAY(slot, 8, 0, 0) stands for them, so that the RISC-V issues a step in 22 cycles and the SFPU never waits for it
template<uint32_t W_BASE, uint32_t NBAND, uint32_t REPLAY_MODE = 0u, uint32_t SPILL = spill>
inline __attribute__((always_inline)) void step_preshuffled_macro(
    uint32_t ld_sum_m, uint32_t st_sum_m, uint32_t nin0, uint32_t nin1) {
    constexpr uint32_t nw = W_BASE + NBAND;
    constexpr uint32_t rslot = (NBAND >> 2u) * 8u;         // 0, 8, 16, 24 -> fits 32-entry REPLAY[0..31]
    TTI_SFPTRANSP(0, 0, 0, 0);                             // 0
    TTI_SFPSTORE(7, store_f32, ADDR_MOD_7, SPILL);         // 1
    TT_INSN(ld_sum_m);                                     // 2
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 0, 7, 0);              // 3: ADD #1
    TTI_SFPLM(1, 0, nw);                                   // 4: Load nw->L0; Macro 1 (d=3) MAD L0=L4*L0 @8
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 4, 7, 0);              // 5: ADD #2
    TT_INSN(nin0);                                         // 6: Load in0->L4
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 1, 7, 0);              // 7: ADD #3
    TTI_SFPLM(0, 1, nw + 16);                              // 8: Load nw+16->L1; MAD runs L0 @8, schedules L1 @10
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 5, 7, 0);              // 9: ADD #4
    TT_INSN(nin1);                                         // 10: Load in1->L5; MAD runs L1 @10
    if constexpr (REPLAY_MODE == 2u) {
        TTI_REPLAY(rslot, 8, 0, 0);                        // 11..18 in 1 RV32 cycle
    } else {
        if constexpr (REPLAY_MODE == 1u) TTI_REPLAY(rslot, 8, 1, 1);
        TTI_SFPADD(p_sfpu::LCONST_1, 7, 2, 7, 0);          // 11: ADD #5
        TTI_SFPLM(0, 2, nw + 32);                          // 12: Load nw+32->L2; schedules L2 @14
        TTI_SFPADD(p_sfpu::LCONST_1, 7, 6, 7, 0);          // 13: ADD #6
        TTI_SFPLOAD(6, load_f32, ADDR_MOD_7, SPILL);       // 14: Load spill->L6; MAD runs L2 @14
        TTI_SFPADD(p_sfpu::LCONST_1, 7, 3, 7, 0);          // 15: ADD #7
        TTI_SFPLM(0, 3, nw + 48);                          // 16: Load nw+48->L3; schedules L3 @18
        TTI_SFPADD(p_sfpu::LCONST_1, 7, 6, 7, 0);          // 17: ADD #8 (L7 ready @19)
        TTI_SFPLM(2, 6, nw + 34);                          // 18: Load nw+34->L6; MAD runs L3 @18, schedules L6 @19
    }
    TTI_SFPLM(2, 4, nw + 2);                               // 19: Load nw+2->L4;  MAD runs L6 @19, schedules L4 @20
    TT_INSN(st_sum_m);                                     // 20: Store L7->s;    MAD runs L4 @20
    TTI_SFPLM(2, 7, nw + 50);                              // 21: Load nw+50->L7; schedules L7 @22
    TTI_SFPSTORE(3, store_f32, ADDR_MOD_7, SPILL);         // 22: Store L3->spill; MAD runs L7 @22
    TTI_SFPLOAD(3, load_f32, ADDR_MOD_7, nw + 18);         // 23: Load nw+18->L3
    TTI_SFPMUL(5, 3, p_sfpu::LCONST_0, 5, 0);              // 24: MAD L5=L5*L3 (ready @26)
    TTI_SFPLOAD(3, load_f32, ADDR_MOD_7, SPILL);           // 25: Restore L3<-spill
}

template<uint32_t W_BASE, uint32_t SPILL = spill>
__attribute__((noinline)) void strip_x(
    uint32_t prev_s_last, uint32_t s0, uint32_t x_base, bool do_prologue, bool record_replay = true) {
    uint32_t ld_sum = TT_OP_SFPLOAD(7, load_f32, ADDR_MOD_7, s0);
    uint32_t st_sum = TT_OP_SFPSTORE(7, store_f32, ADDR_MOD_7, s0);
    uint32_t in0 = TT_OP_SFPLOAD(4, load_f32, ADDR_MOD_7, x_base);
    uint32_t in1 = TT_OP_SFPLOAD(5, load_f32, ADDR_MOD_7, x_base + 2u);
    uint32_t f_start = 0u;

    if (record_replay) {
        if (do_prologue) {
            TT_INSN(in0);
            TT_INSN(in1);
            TTI_SFPLM(0, 3, W_BASE + 48);
            TTI_SFPLM(0, 0, W_BASE);
            TTI_SFPLM(0, 1, W_BASE + 16);
            TTI_SFPLM(0, 2, W_BASE + 32);
            TTI_SFPLM(3, 6, W_BASE + 34);
            TTI_SFPLM(3, 7, W_BASE + 50);
            TTI_SFPLM(3, 4, W_BASE + 2);
            TTI_SFPSTORE(3, store_f32, ADDR_MOD_7, SPILL);
            TTI_SFPLOAD(3, load_f32, ADDR_MOD_7, W_BASE + 18);
            TTI_SFPMUL(5, 3, p_sfpu::LCONST_0, 5, 0);
            TTI_SFPLOAD(3, load_f32, ADDR_MOD_7, SPILL);
            step_preshuffled_macro<W_BASE, 4, 1, SPILL>(ld_sum, st_sum, in0 + 4u, in1 + 4u);
            step_preshuffled_macro<W_BASE, 8, 1, SPILL>(ld_sum, st_sum, in0 + 8u, in1 + 8u);
            step_preshuffled_macro<W_BASE, 12, 1, SPILL>(ld_sum, st_sum, in0 + 12u, in1 + 12u);
            step_preshuffled_macro<W_BASE, 0, 1, SPILL>(ld_sum, st_sum, in0 + 16u, in1 + 16u);
        } else {
            step_preshuffled_macro<W_BASE, 0, 1, SPILL>(
                TT_OP_SFPLOAD(7, load_f32, ADDR_MOD_7, prev_s_last),
                TT_OP_SFPSTORE(7, store_f32, ADDR_MOD_7, prev_s_last),
                in0, in1);
            step_preshuffled_macro<W_BASE, 4, 1, SPILL>(ld_sum, st_sum, in0 + 4u, in1 + 4u);
            step_preshuffled_macro<W_BASE, 8, 1, SPILL>(ld_sum, st_sum, in0 + 8u, in1 + 8u);
            step_preshuffled_macro<W_BASE, 12, 1, SPILL>(ld_sum, st_sum, in0 + 12u, in1 + 12u);
            step_preshuffled_macro<W_BASE, 0, 2, SPILL>(ld_sum, st_sum, in0 + 16u, in1 + 16u);
        }
        ld_sum += 16u;
        st_sum += 16u;
        in0 += 16u;
        in1 += 16u;
        f_start = 1u;
    } else {
        step_preshuffled_macro<W_BASE, 0, 2, SPILL>(
            TT_OP_SFPLOAD(7, load_f32, ADDR_MOD_7, prev_s_last),
            TT_OP_SFPSTORE(7, store_f32, ADDR_MOD_7, prev_s_last),
            in0, in1);
    }

    for (uint32_t f = f_start; f < 4u; ++f) {
        step_preshuffled_macro<W_BASE, 4, 2, SPILL>(ld_sum, st_sum, in0 + 4u, in1 + 4u);
        step_preshuffled_macro<W_BASE, 8, 2, SPILL>(ld_sum, st_sum, in0 + 8u, in1 + 8u);
        step_preshuffled_macro<W_BASE, 12, 2, SPILL>(ld_sum, st_sum, in0 + 12u, in1 + 12u);
        if (f < 3u) {
            step_preshuffled_macro<W_BASE, 0, 2, SPILL>(ld_sum, st_sum, in0 + 16u, in1 + 16u);
            ld_sum += 16u;
            st_sum += 16u;
            in0 += 16u;
            in1 += 16u;
        }
    }
}

template<uint32_t SPILL = spill>
inline __attribute__((always_inline)) void epilogue_tail(uint32_t s_last) {
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPSTORE(7, store_f32, ADDR_MOD_7, SPILL);
    TT_SFPLOAD(7, load_f32, ADDR_MOD_7, s_last);
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 0, 7, 0);
    TTI_SFPNOP;
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 4, 7, 0);
    TTI_SFPNOP;
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 1, 7, 0);
    TTI_SFPNOP;
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 5, 7, 0);
    TTI_SFPLOAD(0, load_f32, ADDR_MOD_7, SPILL);
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 2, 7, 0);
    TTI_SFPNOP;
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 6, 7, 0);
    TTI_SFPNOP;
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 3, 7, 0);
    TTI_SFPNOP;
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 0, 7, 0);
    TTI_SFPNOP;
    TT_SFPSTORE(7, store_f32, ADDR_MOD_7, s_last);
}

inline void zero_slots(uint32_t n_slots) {
    for (uint32_t sl = 0u; sl < n_slots; ++sl) {
        const uint32_t sb = (sl < 8u) ? (sums_base + 2u * sl) : (sums_hi + 2u * (sl - 8u));
        TT_SFPSTORE(p_sfpu::LCONST_0, store_f32, ADDR_MOD_7, sb);
        TT_SFPSTORE(p_sfpu::LCONST_0, store_f32, ADDR_MOD_7, sb + 16u);
        TT_SFPSTORE(p_sfpu::LCONST_0, store_f32, ADDR_MOD_7, sb + 32u);
        TT_SFPSTORE(p_sfpu::LCONST_0, store_f32, ADDR_MOD_7, sb + 48u);
    }
}

#if !CHUNK_INDEX_WCAST
// 4-strip x 3-rowgroup (12-output) SyncFull loop with 4-tile rotating X ring + 2-tile W ping-pong.
// Cuts UNPACK0 tiles by 22%.
__attribute__((noinline)) void math_4x3_syncfull(uint32_t blocks) {
    constexpr uint32_t s0  = sums_base + 0u,  s1  = sums_base + 2u,  s2  = sums_base + 4u;
    constexpr uint32_t s3  = sums_base + 6u,  s4  = sums_base + 8u,  s5  = sums_base + 10u;
    constexpr uint32_t s6  = sums_base + 12u, s7  = sums_base + 14u, s8  = sums_hi + 0u;
    constexpr uint32_t s9  = sums_hi + 2u,    s10 = sums_hi + 4u,    s11 = sums_hi + 6u;
    constexpr uint32_t x_row[4] = {0u, 256u, 320u, 384u};

    _llk_math_eltwise_sfpu_start_(0);
    zero_slots(12u);
    u2d_math_wait();  // SIG 1: W0[0]->1, X0[0]->0

    for (uint32_t k = 0u; k < blocks; ++k) {
        const uint32_t x0 = x_row[(3u * k + 0u) & 3u];
        const uint32_t x1 = x_row[(3u * k + 1u) & 3u];
        const uint32_t x2 = x_row[(3u * k + 2u) & 3u];
        const bool has_next = (k + 1u < blocks);

        if (k == 0u) {
            strip_x<64u>(0u, s0, x0, true, true);
            u2d_math_wait();  // SIG 2: X1[0]->4
            strip_x<64u>(s0 + 48u, s1, x1, false, false);
            u2d_math_wait();  // SIG 3: X2[0]->5
            strip_x<64u>(s1 + 48u, s2, x2, false, false);
        } else {
            strip_x<64u>(s11 + 48u, s0, x0, false, true);
            u2d_math_wait();  // X1[k] ready
            strip_x<64u>(s0 + 48u, s1, x1, false, false);
            u2d_math_wait();  // X2[k] ready
            strip_x<64u>(s1 + 48u, s2, x2, false, false);
        }

        // Wait W1[k]->2; release DST[1] (W0[k] done) for W2[k].
        u2d_math_wait();
        u2d_math_release();
        strip_x<128u>(s2 + 48u, s3, x0, false, true);
        strip_x<128u>(s3 + 48u, s4, x1, false, false);
        strip_x<128u>(s4 + 48u, s5, x2, false, false);

        // Wait W2[k]->1; release DST[2] (W1[k] done) for W3[k].
        u2d_math_wait();
        u2d_math_release();
        strip_x<64u>(s5 + 48u, s6, x0, false, true);
        strip_x<64u>(s6 + 48u, s7, x1, false, false);
        strip_x<64u>(s7 + 48u, s8, x2, false, false);

        // Wait W3[k]->2; release DST[1], x0 and x1 as W3[k] takes them.
        u2d_math_wait();
        if (has_next) u2d_math_release();  // REL C: DST[1] free for W0[k+1]
        strip_x<128u>(s8 + 48u, s9, x0, false, true);
        if (has_next) u2d_math_release();  // REL D: x0 free for X1[k+1]
        strip_x<128u>(s9 + 48u, s10, x1, false, false);
        if (has_next) u2d_math_release();  // REL E: x1 free for X2[k+1]
        strip_x<128u>(s10 + 48u, s11, x2, false, false);

        if (has_next) {
            u2d_math_wait();               // W0[k+1] + X0[k+1] ready
            u2d_math_release();            // REL F: DST[2] + x2 free for W1[k+1] + X0[k+2]
        }
    }
    epilogue_tail(s11 + 48u);
    _llk_math_eltwise_sfpu_done_();
}

__attribute__((noinline)) void math_4x2_syncfull(uint32_t blocks) {
    constexpr uint32_t s0 = sums_base + 0u,  s1 = sums_base + 2u;
    constexpr uint32_t s2 = sums_base + 4u,  s3 = sums_base + 6u;
    constexpr uint32_t s4 = sums_base + 8u,  s5 = sums_base + 10u;
    constexpr uint32_t s6 = sums_base + 12u, s7 = sums_base + 14u;

    _llk_math_eltwise_sfpu_start_(0);
    zero_slots(8u);
    u2d_math_wait();  // SIG 1: W0[0]->1, X0[0]->0

    for (uint32_t k = 0u; k < blocks; ++k) {
        const uint32_t x0 = (k & 1u) ? 320u : 0u;
        const uint32_t x1 = (k & 1u) ? 384u : 256u;
        const bool has_next = (k + 1u < blocks);

        if (k == 0u) {
            strip_x<64u>(0u, s0, x0, true, true);
            u2d_math_wait();  // SIG 2: X1[0]->4
            strip_x<64u>(s0 + 48u, s1, x1, false, false);
        } else {
            strip_x<64u>(s7 + 48u, s0, x0, false, true);
            strip_x<64u>(s0 + 48u, s1, x1, false, false);
        }

        u2d_math_wait();
        u2d_math_release();
        strip_x<128u>(s1 + 48u, s2, x0, false, true);
        strip_x<128u>(s2 + 48u, s3, x1, false, false);

        u2d_math_wait();
        u2d_math_release();
        strip_x<64u>(s3 + 48u, s4, x0, false, true);
        strip_x<64u>(s4 + 48u, s5, x1, false, false);

        u2d_math_wait();
        if (has_next) u2d_math_release();
        strip_x<128u>(s5 + 48u, s6, x0, false, true);
        strip_x<128u>(s6 + 48u, s7, x1, false, false);

        if (has_next) {
            u2d_math_wait();
            u2d_math_release();
        }
    }
    epilogue_tail(s7 + 48u);
    _llk_math_eltwise_sfpu_done_();
}
#endif

#if CHUNK_INDEX_WCAST
inline void shuffle_dst_1_inline(uint32_t base_row) {
    constexpr uint32_t rotate = sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1;
    TTI_SFPSHFT(28, p_sfpu::LTILEID, 6, 0b101);
    const uint32_t end_row = base_row + 64u;
    for (uint32_t h = base_row; h < end_row; h += 8u) {
        TT_SFPLOAD(0, load_f32, ADDR_MOD_7, h + 0u);
        TT_SFPLOAD(1, load_f32, ADDR_MOD_7, h + 2u);
        TT_SFPLOAD(4, load_f32, ADDR_MOD_7, h + 4u);
        TT_SFPLOAD(5, load_f32, ADDR_MOD_7, h + 6u);
        TTI_SFPSETCC(0, 6, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);
        TTI_SFPSWAP(0, 0, 1, sfpi::SFPSWAP_MOD1_SWAP);
        TTI_SFPSWAP(0, 4, 5, sfpi::SFPSWAP_MOD1_SWAP);
        TTI_SFPENCC(0, 0, 0, 0);
        TTI_SFPSHFT2(0, 1, 1, rotate);
        TTI_SFPSHFT2(0, 5, 5, rotate);
        TTI_SFPSHFT2(0, 1, 1, rotate);
        TTI_SFPSHFT2(0, 5, 5, rotate);
        TTI_SFPSHFT2(0, 1, 1, rotate);
        TTI_SFPSHFT2(0, 5, 5, rotate);
        TTI_SFPSHFT2(0, 1, 1, rotate);
        TTI_SFPSHFT2(0, 5, 5, rotate);
        TTI_SFPSETCC(0, 6, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);
        TTI_SFPSWAP(0, 0, 1, sfpi::SFPSWAP_MOD1_SWAP);
        TTI_SFPSWAP(0, 4, 5, sfpi::SFPSWAP_MOD1_SWAP);
        TTI_SFPENCC(0, 0, 0, 0);
        TT_SFPSTORE(0, store_f32, ADDR_MOD_7, h + 0u);
        TT_SFPSTORE(1, store_f32, ADDR_MOD_7, h + 2u);
        TT_SFPSTORE(4, store_f32, ADDR_MOD_7, h + 4u);
        TT_SFPSTORE(5, store_f32, ADDR_MOD_7, h + 6u);
    }
}

// In-DST WCAST 8-strip x 1-rowgroup SyncFull loop reusing resident shuffled X[0] (DST[0]) & X[1] (DST[5])
// across contiguous octads of the same bank g (blocks == 2: k_512).
__attribute__((noinline)) void math_8x1_wcast_reuse_k512(bool first_oct) {
    _llk_math_eltwise_sfpu_start_(0);
    zero_slots(8u);
    if (first_oct) {
        u2d_math_wait();  // X[0] -> DST[0]
        shuffle_dst_1_inline(0u);
        u2d_math_wait();  // X[1] -> DST[5]
        shuffle_dst_1_inline(320u);
        u2d_math_release();  // credit #1 -> W1[0]
    } else {
        u2d_math_wait();  // W0[0] -> DST[1]
        u2d_math_release();  // credit #1 -> W1[0]
    }
    strip_x<64u>(0u, sums_base + 0u, 0u, true, true);
    for (uint32_t s = 1u; s < 8u; ++s) {
        u2d_math_wait();
        u2d_math_release();  // credits #2..#8 -> W2..W7[0], W0[1]
        const uint32_t prev_s = sums_base + 2u * (s - 1u) + 48u;
        const uint32_t cur_s = sums_base + 2u * s;
        if (s & 1u) strip_x<128u>(prev_s, cur_s, 0u, false, true);
        else        strip_x<64u>(prev_s, cur_s, 0u, false, true);
    }

    u2d_math_wait();  // W0[1] -> DST[1]
    u2d_math_release();  // credit #9 -> W1[1]
    strip_x<64u>(sums_base + 14u + 48u, sums_base + 0u, 320u, false, true);
    for (uint32_t s = 1u; s < 8u; ++s) {
        u2d_math_wait();
        if (s < 7u) u2d_math_release();  // credits #10..#15 -> W2..W7[1]
        const uint32_t prev_s = sums_base + 2u * (s - 1u) + 48u;
        const uint32_t cur_s = sums_base + 2u * s;
        if (s & 1u) strip_x<128u>(prev_s, cur_s, 320u, false, true);
        else        strip_x<64u>(prev_s, cur_s, 320u, false, true);
    }
    epilogue_tail(sums_base + 14u + 48u);
    _llk_math_eltwise_sfpu_done_();
}

// In-DST WCAST 8-strip x 1-rowgroup SyncFull loop (used by k_512 and single-rowgroup weights).
__attribute__((noinline)) void math_8x1_wcast_syncfull(uint32_t blocks) {
    u2d_math_wait();
    _llk_math_eltwise_sfpu_start_(0);
    zero_slots(8u);

    for (uint32_t k = 0u; k < blocks; ++k) {
        const uint32_t x_base = (k & 1u) ? 320u : 0u;
        const bool has_next = (k + 1u < blocks);

        u2d_math_release();
        shuffle_dst_1_inline(x_base);

        strip_x<64u>(0u, sums_base + 0u, x_base, true, true);
        for (uint32_t s = 1u; s < 8u; ++s) {
            u2d_math_wait();
            if (s < 7u || has_next) u2d_math_release();
            const uint32_t prev_s = sums_base + 2u * (s - 1u) + 48u;
            const uint32_t cur_s = sums_base + 2u * s;
            if (s & 1u) strip_x<128u>(prev_s, cur_s, x_base, false, true);
            else        strip_x<64u>(prev_s, cur_s, x_base, false, true);
        }
        epilogue_tail(sums_base + 14u + 48u);
        if (has_next) u2d_math_wait();
    }
    _llk_math_eltwise_sfpu_done_();
}

// In-DST WCAST 4-strip x 2-rowgroup (8-output) SyncFull loop.
__attribute__((noinline)) void math_4x2_wcast_indst(uint32_t blocks) {
    constexpr uint32_t s0 = sums_base + 0u,  s1 = sums_base + 2u;
    constexpr uint32_t s2 = sums_base + 4u,  s3 = sums_base + 6u;
    constexpr uint32_t s4 = sums_base + 8u,  s5 = sums_base + 10u;
    constexpr uint32_t s6 = sums_base + 12u, s7 = sums_base + 14u;

    _llk_math_eltwise_sfpu_start_(0);
    zero_slots(8u);
    u2d_math_wait();  // SIG 1: W0[0]+X0[0]

    for (uint32_t k = 0u; k < blocks; ++k) {
        const uint32_t x0 = (k & 1u) ? 320u : 0u;
        const uint32_t x1 = (k & 1u) ? 384u : 256u;
        const bool has_next = (k + 1u < blocks);

        shuffle_dst_1_inline(x0);
        if (k == 0u) u2d_math_wait();  // SIG 2: X1[0] (for k>0, X1[k] arrived before W0[k])
        shuffle_dst_1_inline(x1);

        if (k == 0u) strip_x<64u>(0u, s0, x0, true, true);
        else         strip_x<64u>(s7 + 48u, s0, x0, false, true);
        strip_x<64u>(s0 + 48u, s1, x1, false, false);

        u2d_math_wait();  // W1[k]
        u2d_math_release();
        strip_x<128u>(s1 + 48u, s2, x0, false, true);
        strip_x<128u>(s2 + 48u, s3, x1, false, false);

        u2d_math_wait();  // W2[k]
        u2d_math_release();
        strip_x<64u>(s3 + 48u, s4, x0, false, true);
        strip_x<64u>(s4 + 48u, s5, x1, false, false);

        u2d_math_wait();  // W3[k]
        if (has_next) u2d_math_release();
        strip_x<128u>(s5 + 48u, s6, x0, false, true);
        strip_x<128u>(s6 + 48u, s7, x1, false, false);

        if (has_next) {
            u2d_math_wait();  // W0[k+1] + X0[k+1] + X1[k+1]
            u2d_math_release();
        }
    }
    epilogue_tail(s7 + 48u);
    _llk_math_eltwise_sfpu_done_();
}

// chunk_index_weights_1024: 8 strips by 2 groups of rows, 16 results in one loop. X0 and X1 are unpacked and shuffled once for all of them. Three tiles of X
// rotate {0, 4, 6}, DST[5] has the spill.
inline void zero_slots_82() {
    for (uint32_t sl = 0u; sl < 8u; ++sl) {
        const uint32_t sb = sums_base + 2u * sl;
        TT_SFPSTORE(p_sfpu::LCONST_0, store_f32, ADDR_MOD_7, sb);
        TT_SFPSTORE(p_sfpu::LCONST_0, store_f32, ADDR_MOD_7, sb + 16u);
        TT_SFPSTORE(p_sfpu::LCONST_0, store_f32, ADDR_MOD_7, sb + 32u);
        TT_SFPSTORE(p_sfpu::LCONST_0, store_f32, ADDR_MOD_7, sb + 48u);
        const uint32_t sb2 = (sl == 7u) ? s15_82 : (sums_base2 + 2u * sl);
        TT_SFPSTORE(p_sfpu::LCONST_0, store_f32, ADDR_MOD_7, sb2);
        TT_SFPSTORE(p_sfpu::LCONST_0, store_f32, ADDR_MOD_7, sb2 + 16u);
        TT_SFPSTORE(p_sfpu::LCONST_0, store_f32, ADDR_MOD_7, sb2 + 32u);
        TT_SFPSTORE(p_sfpu::LCONST_0, store_f32, ADDR_MOD_7, sb2 + 48u);
    }
}

__attribute__((noinline)) void math_8x2_wcast_indst(uint32_t blocks) {
    constexpr uint32_t x_row[3] = {0u, 256u, 384u};
    constexpr uint32_t s0  = sums_base  + 0u,  s1  = sums_base  + 2u;
    constexpr uint32_t s2  = sums_base  + 4u,  s3  = sums_base  + 6u;
    constexpr uint32_t s4  = sums_base  + 8u,  s5  = sums_base  + 10u;
    constexpr uint32_t s6  = sums_base  + 12u, s7  = sums_base  + 14u;
    constexpr uint32_t s8  = sums_base2 + 0u,  s9  = sums_base2 + 2u;
    constexpr uint32_t s10 = sums_base2 + 4u,  s11 = sums_base2 + 6u;
    constexpr uint32_t s12 = sums_base2 + 8u,  s13 = sums_base2 + 10u;
    constexpr uint32_t s14 = sums_base2 + 12u, s15 = s15_82;

    _llk_math_eltwise_sfpu_start_(0);
    zero_slots_82();
    u2d_math_wait();  // SIG 1: W0[0]+X0[0]

    uint32_t x0i = 0u, x1i = 1u, xf = 2u;
    for (uint32_t k = 0u; k < blocks; ++k) {
        const uint32_t x0 = x_row[x0i];
        const uint32_t x1 = x_row[x1i];
        const bool has_next = (k + 1u < blocks);

        shuffle_dst_1_inline(x0);
        u2d_math_wait();  // X1[k]
        shuffle_dst_1_inline(x1);

        strip_x<64u, spill82>(0u, s0, x0, true, true);
        strip_x<64u, spill82>(s0 + 48u, s1, x1, false, false);

        u2d_math_wait();  // W1[k]
        u2d_math_release();  // free DST[1] -> W2[k]
        strip_x<128u, spill82>(s1 + 48u, s2, x0, false, true);
        strip_x<128u, spill82>(s2 + 48u, s3, x1, false, false);

        u2d_math_wait();  // W2[k]
        u2d_math_release();  // free DST[2] -> W3[k]
        strip_x<64u, spill82>(s3 + 48u, s4, x0, false, true);
        strip_x<64u, spill82>(s4 + 48u, s5, x1, false, false);

        u2d_math_wait();  // W3[k]
        u2d_math_release();  // free DST[1] -> W4[k]
        strip_x<128u, spill82>(s5 + 48u, s6, x0, false, true);
        strip_x<128u, spill82>(s6 + 48u, s7, x1, false, false);

        u2d_math_wait();  // W4[k]
        u2d_math_release();  // free DST[2] -> W5[k]
        strip_x<64u, spill82>(s7 + 48u, s8, x0, false, true);
        strip_x<64u, spill82>(s8 + 48u, s9, x1, false, false);

        u2d_math_wait();  // W5[k]
        u2d_math_release();  // free DST[1] -> W6[k]
        strip_x<128u, spill82>(s9 + 48u, s10, x0, false, true);
        strip_x<128u, spill82>(s10 + 48u, s11, x1, false, false);

        u2d_math_wait();  // W6[k]
        u2d_math_release();  // free DST[2] -> W7[k] (+ X0[k+1] -> xf)
        strip_x<64u, spill82>(s11 + 48u, s12, x0, false, true);
        strip_x<64u, spill82>(s12 + 48u, s13, x1, false, false);

        u2d_math_wait();  // W7[k] (+ X0[k+1])
        if (has_next) u2d_math_release();  // free DST[1] -> W0[k+1]
        strip_x<128u, spill82>(s13 + 48u, s14, x0, false, true);
        if (has_next) u2d_math_release();  // free x0 -> X1[k+1]
        strip_x<128u, spill82>(s14 + 48u, s15, x1, false, false);
        epilogue_tail<spill82>(s15 + 48u);

        if (has_next) {
            u2d_math_wait();     // W0[k+1] + X0[k+1] ready
            u2d_math_release();  // free DST[2] + x1 -> W1[k+1]
            const uint32_t nx0 = xf, nx1 = x0i, nxf = x1i;
            x0i = nx0; x1i = nx1; xf = nxf;
        }
    }
    _llk_math_eltwise_sfpu_done_();
}

__attribute__((noinline)) void math_4x1_wcast_syncfull(uint32_t blocks) {
    u2d_math_wait();
    _llk_math_eltwise_sfpu_start_(0);
    zero_slots(4u);

    for (uint32_t k = 0u; k < blocks; ++k) {
        const uint32_t x_base = (k & 1u) ? 320u : 0u;
        const bool has_next = (k + 1u < blocks);

        u2d_math_release();
        shuffle_dst_1_inline(x_base);

        strip_x<64u>(0u, sums_base + 0u, x_base, true, true);
        for (uint32_t s = 1u; s < 4u; ++s) {
            u2d_math_wait();
            if (s < 3u || has_next) u2d_math_release();
            const uint32_t prev_s = sums_base + 2u * (s - 1u) + 48u;
            const uint32_t cur_s = sums_base + 2u * s;
            if (s & 1u) strip_x<128u>(prev_s, cur_s, x_base, false, true);
            else        strip_x<64u>(prev_s, cur_s, x_base, false, true);
        }
        epilogue_tail(sums_base + 6u + 48u);
        if (has_next) u2d_math_wait();
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif


inline void fold_pair(uint32_t src0, uint32_t dst0, uint32_t src1, uint32_t dst1) {
    constexpr uint32_t rotate = sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1;
    TT_SFPLOAD(0, load_f32, ADDR_MOD_7, src0);
    TT_SFPLOAD(3, load_f32, ADDR_MOD_7, src1);
    TTI_SFPSHFT2(0, 0, 1, rotate);
    TTI_SFPSHFT2(0, 3, 4, rotate);
    TTI_SFPSHFT2(0, 1, 1, rotate);
    TTI_SFPSHFT2(0, 4, 4, rotate);
    TTI_SFPSHFT2(0, 1, 1, rotate);
    TTI_SFPSHFT2(0, 4, 4, rotate);
    TTI_SFPSHFT2(0, 1, 1, rotate);
    TTI_SFPSHFT2(0, 4, 4, rotate);
    TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LCONST_0, 0, 2, 0);
    TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LCONST_0, 3, 5, 0);
    TTI_SFPADD(p_sfpu::LCONST_1, 2, 1, 2, 0);
    TTI_SFPADD(p_sfpu::LCONST_1, 5, 4, 5, 0);
#pragma GCC unroll 3
    for (int pair = 1; pair < 4; ++pair) {
        TTI_SFPSHFT2(0, 2, 2, rotate);
        TTI_SFPSHFT2(0, 5, 5, rotate);
        TTI_SFPADD(p_sfpu::LCONST_1, 2, 0, 2, 0);
        TTI_SFPADD(p_sfpu::LCONST_1, 5, 3, 5, 0);
        TTI_SFPADD(p_sfpu::LCONST_1, 2, 1, 2, 0);
        TTI_SFPADD(p_sfpu::LCONST_1, 5, 4, 5, 0);
    }
    TT_SFPSTORE(2, store_f32, ADDR_MOD_7, dst0);
    TT_SFPSTORE(5, store_f32, ADDR_MOD_7, dst1);
}

__attribute__((noinline)) void fold_slot(uint32_t s, uint32_t dst_tile) {
    const uint32_t d = 64u * dst_tile;
    fold_pair(s + 0u, d + 0u, s + 16u, d + 16u);
    fold_pair(s + 32u, d + 32u, s + 48u, d + 48u);
}

#if CHUNK_INDEX_WCAST
inline void fold_8_to_1246_part1() {
    _llk_math_eltwise_sfpu_start_(0);
    fold_slot(sums_base + 0u, 1u);
    fold_slot(sums_base + 2u, 2u);
    fold_slot(sums_base + 4u, 4u);
    fold_slot(sums_base + 6u, 6u);
    _llk_math_eltwise_sfpu_done_();
}

inline void fold_8_to_1246_part2() {
    _llk_math_eltwise_sfpu_start_(0);
    fold_slot(sums_base + 8u,  1u);
    fold_slot(sums_base + 10u, 2u);
    fold_slot(sums_base + 12u, 4u);
    fold_slot(sums_base + 14u, 6u);
    _llk_math_eltwise_sfpu_done_();
}

inline void fold_16_part1() {
    _llk_math_eltwise_sfpu_start_(0);
    fold_slot(sums_base + 0u, 0u);
    fold_slot(sums_base + 2u, 1u);
    fold_slot(sums_base + 4u, 2u);
    fold_slot(sums_base + 6u, 4u);
    _llk_math_eltwise_sfpu_done_();
}

inline void fold_16_part2() {
    _llk_math_eltwise_sfpu_start_(0);
    fold_slot(sums_base + 8u,  0u);
    fold_slot(sums_base + 10u, 1u);
    fold_slot(sums_base + 12u, 2u);
    fold_slot(sums_base + 14u, 4u);
    _llk_math_eltwise_sfpu_done_();
}

inline void fold_16_part3() {
    _llk_math_eltwise_sfpu_start_(0);
    fold_slot(sums_base2 + 0u,  0u);
    fold_slot(sums_base2 + 2u,  1u);
    fold_slot(sums_base2 + 4u,  2u);
    fold_slot(sums_base2 + 6u,  4u);
    fold_slot(sums_base2 + 10u, 6u);
    fold_slot(sums_base2 + 12u, 3u);
    fold_slot(s15_82,           7u);
    fold_slot(sums_base2 + 8u,  5u);
    _llk_math_eltwise_sfpu_done_();
}
#endif

inline void fold_all_4() {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t slot = 0; slot < 4; ++slot) fold_slot(sums_base + 2u * slot, slot);
    _llk_math_eltwise_sfpu_done_();
}

inline void fold_all_8() {
    _llk_math_eltwise_sfpu_start_(0);
    constexpr uint32_t order[8] = {0u, 1u, 2u, 4u, 5u, 6u, 7u, 3u};
    for (uint32_t idx = 0u; idx < 8u; ++idx) {
        const uint32_t slot = order[idx];
        fold_slot(sums_base + 2u * slot, slot);
    }
    _llk_math_eltwise_sfpu_done_();
}

// Batch 1 of 12-output fold: s0..s3 -> DST[0, 1, 2, 4].
inline void fold_12_part1() {
    _llk_math_eltwise_sfpu_start_(0);
    fold_slot(sums_base + 0u, 0u);
    fold_slot(sums_base + 2u, 1u);
    fold_slot(sums_base + 4u, 2u);
    fold_slot(sums_base + 6u, 4u);
    _llk_math_eltwise_sfpu_done_();
}

// Batch 2 of 12-output fold: s4..s11 -> DST[0, 1, 2, 3, 4, 5, 6, 7] (reads all DST[3]/DST[7] slots
// before overwriting DST[3] with s7 and DST[7] with s11).
inline void fold_12_part2() {
    _llk_math_eltwise_sfpu_start_(0);
    fold_slot(sums_base + 8u,  0u);  // s4 -> DST[0]
    fold_slot(sums_base + 10u, 1u);  // s5 -> DST[1]
    fold_slot(sums_base + 12u, 2u);  // s6 -> DST[2]
    fold_slot(sums_hi   + 0u,  4u);  // s8 -> DST[4]
    fold_slot(sums_hi   + 2u,  5u);  // s9 -> DST[5]
    fold_slot(sums_hi   + 4u,  6u);  // s10 -> DST[6]
    fold_slot(sums_base + 14u, 3u);  // s7 (offset +14) -> DST[3] (writes +0)
    fold_slot(sums_hi   + 6u,  7u);  // s11 (offset +8) -> DST[7] (writes +0)
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace
#endif

void kernel_main() {
    constexpr uint32_t strips = CHUNK_INDEX_STRIPS, blocks = CHUNK_INDEX_K, rows = CHUNK_INDEX_ROWS, xt = rows / 4 * blocks;
    static_assert((CHUNK_INDEX_WCAST ? (rows == 4 && (strips == 8 || strips == 32)) : (rows % 8) == 0));
    compute_kernel_hw_startup(0, 16);
#ifdef RAPIDTT_INDEX_FIRST
    cb_wait_front(9, 1);
    const uint32_t live = read_tile_value(9, 0, 0);
    cb_pop_front(9, 1);
    if (!live) return;
#endif
    const uint32_t t = get_arg_val<uint32_t>(0), teams = get_arg_val<uint32_t>(1), stride = get_arg_val<uint32_t>(2);

    copy_init(0);
    mul_binary_tile_init();
    UNPACK((chunk_u2d::begin()));
    MATH((init_dot64_macros()));

    [[maybe_unused]] auto commit_and_pack_4 = [&]() {
        MATH((fold_all_4()));
        tile_regs_commit();
        cb_reserve_back(16, 4);
        tile_regs_wait();
        for (uint32_t g = 0u; g < 4u; ++g) pack_tile(g, 16);
        tile_regs_release();
        cb_push_back(16, 4);
    };

    [[maybe_unused]] auto commit_and_pack_8 = [&]() {
        MATH((fold_all_8()));
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(16, 4);
        for (uint32_t g = 0u; g < 4u; ++g) pack_tile(g, 16);
        cb_push_back(16, 4);
        cb_reserve_back(16, 4);
        for (uint32_t g = 4u; g < 8u; ++g) pack_tile(g, 16);
        tile_regs_release();
        cb_push_back(16, 4);
    };

    [[maybe_unused]] auto commit_and_pack_12 = [&]() {
        // Batch 1: s0..s3 -> DST[0, 1, 2, 4], release without clearing DST[3]/DST[7].
        MATH((fold_12_part1()));
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(16, 4);
        pack_tile(0u, 16);
        pack_tile(1u, 16);
        pack_tile(2u, 16);
        pack_tile(4u, 16);
        pack_release_no_clear();
        cb_push_back(16, 4);

        // Batch 2: s4..s11 -> DST[0..7], pack in two 4-tile chunks, then normal release.
        tile_regs_acquire();
        MATH((fold_12_part2()));
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(16, 4);
        for (uint32_t g = 0u; g < 4u; ++g) pack_tile(g, 16);
        cb_push_back(16, 4);
        cb_reserve_back(16, 4);
        for (uint32_t g = 4u; g < 8u; ++g) pack_tile(g, 16);
        tile_regs_release();
        cb_push_back(16, 4);
    };

    [[maybe_unused]] auto shuffle_cb0_range = [&](uint32_t start_idx, uint32_t end_idx) {
        uint32_t idx = start_idx;
        while (idx < end_idx) {
            const uint32_t batch = (end_idx - idx >= 8u) ? 8u : 4u;
            tile_regs_acquire();
            MATH((u2d_math_release()));
            UNPACK((chunk_u2d::unpack_tile<true, false>(0, idx, 0)));
            for (uint32_t g = 1u; g + 1u < batch; ++g)
                UNPACK((chunk_u2d::unpack_tile<false, false>(0, idx + g, g)));
            UNPACK((chunk_u2d::unpack_tile<false, true>(0, idx + batch - 1u, batch - 1u)));
            MATH((u2d_math_wait()));
            MATH((shuffle_dst_n(0u, batch)));
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t g = 0u; g < batch; ++g) pack_tile<true>(g, 0, idx + g);
            PACK((TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::PACK)));
            PACK((ckernel::tensix_sync()));
            tile_regs_release();
            idx += batch;
        }
    };

#if !CHUNK_INDEX_WCAST
    auto run_4x3_decoupled = [&](uint32_t w_base, uint32_t x0_base, uint32_t x1_base, uint32_t x2_base) {
        constexpr uint32_t x_slot[4] = {0u, 4u, 5u, 6u};
        tile_regs_acquire();
        MATH((u2d_math_release()));
        // Startup: W0[0]->1, X0[0]->0 (SIG1), X1[0]->4 (SIG2), X2[0]->5 (SIG3), W1[0]->2 (SIG4).
        // X0[k+1] is unpacked right after W2[k], while s3..s5 are computed, so it never delays W2[k] or W3[k].
        UNPACK((chunk_u2d::unpack_tile<true,  false>(1, w_base, 1u)));
        UNPACK((chunk_u2d::unpack_tile<false, true >(0, x0_base, 0u)));
        UNPACK((chunk_u2d::unpack_tile<false, true >(0, x1_base, 4u)));
        UNPACK((chunk_u2d::unpack_tile<false, true >(0, x2_base, 5u)));
        UNPACK((chunk_u2d::unpack_tile<false, true >(1, w_base + blocks, 2u)));

        for (uint32_t k = 0u; k < blocks; ++k) {
            const bool has_next = (k + 1u < blocks);
            // W2[k] -> DST[1] (takes REL A, and signals that W2[k] is ready)
            UNPACK((chunk_u2d::unpack_tile<true, true>(1, w_base + 2u * blocks + k, 1u)));
            // X0[k+1] -> xs(3k+3) (already free since k==0 or REL F of k-1) overlapped with s3..s5.
            if (has_next)
                UNPACK((chunk_u2d::unpack_tile<false, false>(0, x0_base + k + 1u, x_slot[(3u * k + 3u) & 3u])));
            // W3[k] -> DST[2] (takes REL B)
            UNPACK((chunk_u2d::unpack_tile<true, true>(1, w_base + 3u * blocks + k, 2u)));
            if (has_next) {
                // W0[k+1] -> DST[1] (takes REL C, and signals that W0[k+1] and X0[k+1] are ready)
                UNPACK((chunk_u2d::unpack_tile<true, true>(1, w_base + k + 1u, 1u)));
                // X1[k+1] -> xs(3k+4) (consumes REL D)
                UNPACK((chunk_u2d::unpack_tile<true, true>(0, x1_base + k + 1u, x_slot[(3u * k + 4u) & 3u])));
                // X2[k+1] -> xs(3k+5) (consumes REL E)
                UNPACK((chunk_u2d::unpack_tile<true, true>(0, x2_base + k + 1u, x_slot[(3u * k + 5u) & 3u])));
                // W1[k+1] -> DST[2] (takes REL F)
                UNPACK((chunk_u2d::unpack_tile<true, true>(1, w_base + blocks + k + 1u, 2u)));
            }
        }
        MATH((math_4x3_syncfull(blocks)));
        commit_and_pack_12();
    };

    auto run_4x2_decoupled = [&](uint32_t w_base, uint32_t x0_base, uint32_t x1_base) {
        tile_regs_acquire();
        MATH((u2d_math_release()));
        UNPACK((chunk_u2d::unpack_tile<true,  false>(1, w_base, 1u)));
        UNPACK((chunk_u2d::unpack_tile<false, true>(0, x0_base, 0u)));
        UNPACK((chunk_u2d::unpack_tile<false, true>(0, x1_base, 4u)));
        UNPACK((chunk_u2d::unpack_tile<false, true>(1, w_base + blocks, 2u)));
        for (uint32_t k = 0u; k < blocks; ++k) {
            const uint32_t x0_next = (k & 1u) ? 0u : 5u;
            const uint32_t x1_next = (k & 1u) ? 4u : 6u;
            const bool has_next = (k + 1u < blocks);
            if (k > 0u) {
                UNPACK((chunk_u2d::unpack_tile<true, true>(1, w_base + blocks + k, 2u)));
                if (has_next) UNPACK((chunk_u2d::unpack_tile<false, false>(0, x0_base + k + 1u, x0_next)));
            }
            UNPACK((chunk_u2d::unpack_tile<true, true>(1, w_base + 2u * blocks + k, 1u)));
            if (has_next) {
                if (k == 0u) UNPACK((chunk_u2d::unpack_tile<false, false>(0, x0_base + 1u, x0_next)));
                else         UNPACK((chunk_u2d::unpack_tile<false, false>(0, x1_base + k + 1u, x1_next)));
            }
            UNPACK((chunk_u2d::unpack_tile<true, true>(1, w_base + 3u * blocks + k, 2u)));
            if (has_next && k == 0u) UNPACK((chunk_u2d::unpack_tile<false, false>(0, x1_base + 1u, x1_next)));
            if (has_next) UNPACK((chunk_u2d::unpack_tile<true, true>(1, w_base + k + 1u, 1u)));
        }
        MATH((math_4x2_syncfull(blocks)));
        commit_and_pack_8();
    };
#endif

#if CHUNK_INDEX_XCAST
    constexpr uint32_t workers = CHUNK_INDEX_WORKERS;
    constexpr uint32_t root1 = workers - 1u;
    constexpr uint32_t subs_per_quad = 11u;
    constexpr uint32_t total_tasks = (strips / 4u) * subs_per_quad;
    constexpr uint32_t root_tasks = (total_tasks >= 2u * 24u + (workers - 2u) * 11u) ? 24u : (total_tasks / workers);
    constexpr uint32_t peer_total = total_tasks - 2u * root_tasks;
    constexpr uint32_t n_peers_work = workers - 2u;

    if (t == 0u || t == root1) {
        const uint32_t base_tile = (t == 0u) ? 0u : 80u;
        for (uint32_t c = 0u; c < 4u; ++c) {
            cb_wait_front(10, 1);
            cb_pop_front(10, 1);
            shuffle_cb0_range(base_tile + 20u * c, base_tile + 20u * c + 20u);
            PACK((TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::PACK)));
            PACK((ckernel::tensix_sync()));
            cb_reserve_back(11, 1);
            cb_push_back(11, 1);
        }
    }

    uint32_t start_t = 0u, end_t = 0u;
    if (t == 0u) {
        start_t = peer_total;
        end_t = peer_total + root_tasks;
    } else if (t == root1) {
        start_t = peer_total + root_tasks;
        end_t = total_tasks;
    } else {
        const uint32_t rank = t - 1u;
        const uint32_t base_cnt = peer_total / n_peers_work;
        const uint32_t rem = peer_total % n_peers_work;
        start_t = rank * base_cnt + (rank < rem ? rank : rem);
        end_t = start_t + base_cnt + (rank < rem ? 1u : 0u);
    }
    const uint32_t first_aligned = ((start_t + subs_per_quad - 1u) / subs_per_quad) * subs_per_quad;
    const uint32_t seg_beg[2] = {
        (first_aligned < end_t) ? first_aligned : start_t,
        (first_aligned < end_t) ? start_t : end_t
    };
    const uint32_t seg_end[2] = {
        end_t,
        (first_aligned < end_t) ? first_aligned : end_t
    };

    uint32_t waited_x = 0u;
    auto ensure_x = [&](uint32_t need) {
        if (need > waited_x) {
            cb_wait_front(0, need);
            waited_x = need;
        }
    };

    for (uint32_t seg = 0u; seg < 2u; ++seg) {
        for (uint32_t task = seg_beg[seg]; task < seg_end[seg]; ++task) {
            const uint32_t quad = task / subs_per_quad;
            const uint32_t sub = task % subs_per_quad;
            const bool load_w = (task == seg_beg[seg]) || (quad != ((task - 1u) / subs_per_quad));
            const bool pop_w = (task + 1u == seg_end[seg]) || (quad != ((task + 1u) / subs_per_quad));
            if (load_w) cb_wait_front(1, 4u * blocks);
            if (sub < 10u) {
                const uint32_t g0 = sub * 3u;
                ensure_x((g0 + 3u) * blocks);
                run_4x3_decoupled(0u, g0 * blocks, (g0 + 1u) * blocks, (g0 + 2u) * blocks);
            } else {
                ensure_x(xt);
                run_4x2_decoupled(0u, 30u * blocks, 31u * blocks);
            }
            if (pop_w) {
                UNPACK((ckernel::unpacker::wait_for_idle()));
                cb_pop_front(1, 4u * blocks);
            }
        }
    }
    ensure_x(xt);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(0, xt);

#elif CHUNK_INDEX_WCAST
    constexpr uint32_t workers = CHUNK_INDEX_WORKERS;
    constexpr uint32_t root1 = workers - 1u;
    constexpr uint32_t total_units = (strips == 8u) ? (CHUNK_INDEX_BANKS * 2u) : (CHUNK_INDEX_BANKS * 4u);

    uint32_t start_u = 0u, end_u = 0u;
    if constexpr (strips == 8u && blocks == 20u && total_units == 512u && workers == 110u) {
        // The roots (t=0, t=109) only send the 160 tiles of W. The 108 other cores divide the 512 units: 80 have 5, 28 have 4.
        if (t != 0u && t != root1) {
            constexpr uint32_t n_peers = workers - 2u;
            const uint32_t p_rank = t - 1u;
            const uint32_t p_base = total_units / n_peers;
            const uint32_t p_rem = total_units % n_peers;
            start_u = p_rank * p_base + (p_rank < p_rem ? p_rank : p_rem);
            end_u = start_u + p_base + (p_rank < p_rem ? 1u : 0u);
        }
    } else {
        const uint32_t rank = (t == 0u) ? (workers - 2u) : (t == root1 ? (workers - 1u) : (t - 1u));
        const uint32_t base_cnt = total_units / workers;
        const uint32_t rem = total_units % workers;
        start_u = rank * base_cnt + (rank < rem ? rank : rem);
        end_u = start_u + base_cnt + (rank < rem ? 1u : 0u);
    }

    uint32_t waited_w = 0u, waited_x = 0u;
    auto ensure_w = [&](uint32_t need) {
        if (need > waited_w) {
            cb_wait_front(1, need);
            waited_w = need;
        }
    };
    auto ensure_x = [&](uint32_t need) {
        if (need > waited_x) {
            cb_wait_front(0, need);
            waited_x = need;
        }
    };
    [[maybe_unused]] auto w_idx = [&](uint32_t w_base, uint32_t s, uint32_t k) -> uint32_t {
        if constexpr (strips == 8u && blocks == 20u) return k * 8u + w_base + s;
        else return (w_base + s) * blocks + k;
    };
    [[maybe_unused]] auto x_idx2 = [&](uint32_t gi, uint32_t k) -> uint32_t {
        if constexpr (strips == 8u && blocks == 20u) return k * 2u + gi;
        else return gi * blocks + k;
    };

    auto run_8x1_wcast = [&](uint32_t w_base_s, uint32_t pop0_tiles) {
        ensure_w((strips == 8u && blocks == 20u) ? 8u : (strips * blocks));
        if constexpr (strips == 8u && blocks == 20u) ensure_x(1u);
        tile_regs_acquire();
        MATH((u2d_math_release()));
        UNPACK((chunk_u2d::unpack_tile<true,  false>(1, w_idx(w_base_s, 0u, 0u), 1u)));
        UNPACK((chunk_u2d::unpack_tile<false, true >(0, 0u, 0u)));
        for (uint32_t k = 0u; k < blocks; ++k) {
            const uint32_t x_next = (k & 1u) ? 0u : 5u;
            const bool has_next = (k + 1u < blocks);
            for (uint32_t s = 1u; s < 8u; ++s) {
                const uint32_t w_dst = (s & 1u) ? 2u : 1u;
                UNPACK((chunk_u2d::unpack_tile<true, true>(1, w_idx(w_base_s, s, k), w_dst)));
                if (s == 7u && has_next) {
                    if constexpr (strips == 8u && blocks == 20u) ensure_x(k + 2u);
                    UNPACK((chunk_u2d::unpack_tile<false, false>(0, k + 1u, x_next)));
                }
            }
            if (has_next) {
                if constexpr (strips == 8u && blocks == 20u) ensure_w((k + 2u) * 8u);
                UNPACK((chunk_u2d::unpack_tile<true, true>(1, w_idx(w_base_s, 0u, k + 1u), 1u)));
            }
        }
        if (pop0_tiles) {
            if constexpr (strips == 8u && blocks == 20u) ensure_x(blocks);
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(0, pop0_tiles);
            if constexpr (strips == 8u && blocks == 20u) waited_x = 0u;
        }
        MATH((math_8x1_wcast_syncfull(blocks)));
        commit_and_pack_8();
    };

    [[maybe_unused]] auto run_4x2_wcast = [&](uint32_t w_base, uint32_t pop0_tiles) {
        tile_regs_acquire();
        MATH((u2d_math_release()));
        UNPACK((chunk_u2d::unpack_tile<true,  false>(1, w_base, 1u)));
        UNPACK((chunk_u2d::unpack_tile<false, true >(0, 0u, 0u)));
        UNPACK((chunk_u2d::unpack_tile<false, true >(0, blocks, 4u)));
        UNPACK((chunk_u2d::unpack_tile<false, true >(1, w_base + blocks, 2u)));
        for (uint32_t k = 0u; k < blocks; ++k) {
            const uint32_t x0_next = (k & 1u) ? 0u : 5u;
            const uint32_t x1_next = (k & 1u) ? 4u : 6u;
            const bool has_next = (k + 1u < blocks);
            if (k > 0u) {
                UNPACK((chunk_u2d::unpack_tile<true, true>(1, w_base + blocks + k, 2u)));
                if (has_next) UNPACK((chunk_u2d::unpack_tile<false, false>(0, k + 1u, x0_next)));
            }
            UNPACK((chunk_u2d::unpack_tile<true, true>(1, w_base + 2u * blocks + k, 1u)));
            if (has_next) {
                if (k == 0u) UNPACK((chunk_u2d::unpack_tile<false, false>(0, 1u, x0_next)));
                else         UNPACK((chunk_u2d::unpack_tile<false, false>(0, blocks + k + 1u, x1_next)));
            }
            UNPACK((chunk_u2d::unpack_tile<true, true>(1, w_base + 3u * blocks + k, 2u)));
            if (has_next && k == 0u) UNPACK((chunk_u2d::unpack_tile<false, false>(0, blocks + 1u, x1_next)));
            if (has_next) UNPACK((chunk_u2d::unpack_tile<true, true>(1, w_base + k + 1u, 1u)));
        }
        if (pop0_tiles) {
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(0, pop0_tiles);
        }
        MATH((math_4x2_wcast_indst(blocks)));
        commit_and_pack_8();
    };

    auto run_8x2_wcast = [&]() {
        constexpr uint32_t x_slot[3] = {0u, 4u, 6u};
        ensure_w((strips == 8u && blocks == 20u) ? 8u : (strips * blocks));
        if constexpr (strips == 8u && blocks == 20u) ensure_x(2u);
        tile_regs_acquire();
        MATH((u2d_math_release()));
        UNPACK((chunk_u2d::unpack_tile<true,  false>(1, w_idx(0u, 0u, 0u), 1u)));
        UNPACK((chunk_u2d::unpack_tile<false, true >(0, x_idx2(0u, 0u), 0u)));
        UNPACK((chunk_u2d::unpack_tile<false, true >(0, x_idx2(1u, 0u), 4u)));
        UNPACK((chunk_u2d::unpack_tile<false, true >(1, w_idx(0u, 1u, 0u), 2u)));
        uint32_t x0i = 0u, x1i = 1u, xf = 2u;
        for (uint32_t k = 0u; k < blocks; ++k) {
            const bool has_next = (k + 1u < blocks);
            for (uint32_t s = 2u; s < 8u; ++s) {
                if (s == 7u && has_next) {
                    UNPACK((chunk_u2d::unpack_tile<true, false>(1, w_idx(0u, 7u, k), 2u)));
                    if constexpr (strips == 8u && blocks == 20u) ensure_x((k + 2u) * 2u);
                    UNPACK((chunk_u2d::unpack_tile<false, true>(0, x_idx2(0u, k + 1u), x_slot[xf])));
                } else {
                    UNPACK((chunk_u2d::unpack_tile<true, true>(1, w_idx(0u, s, k), (s & 1u) ? 2u : 1u)));
                }
            }
            if (has_next) {
                if constexpr (strips == 8u && blocks == 20u) ensure_w((k + 2u) * 8u);
                UNPACK((chunk_u2d::unpack_tile<true, true>(1, w_idx(0u, 0u, k + 1u), 1u)));
                UNPACK((chunk_u2d::unpack_tile<true, true>(0, x_idx2(1u, k + 1u), x_slot[x0i])));
                UNPACK((chunk_u2d::unpack_tile<true, true>(1, w_idx(0u, 1u, k + 1u), 2u)));
                const uint32_t nx0 = xf, nx1 = x0i, nxf = x1i;
                x0i = nx0; x1i = nx1; xf = nxf;
            }
        }
        if constexpr (strips == 8u && blocks == 20u) ensure_x(2u * blocks);
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(0, 2u * blocks);
        if constexpr (strips == 8u && blocks == 20u) waited_x = 0u;
        MATH((math_8x2_wcast_indst(blocks)));
        MATH((fold_16_part1()));
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(16, 4);
        pack_tile(0u, 16); pack_tile(1u, 16); pack_tile(2u, 16); pack_tile(4u, 16);
        pack_release_no_clear();
        cb_push_back(16, 4);

        tile_regs_acquire();
        MATH((fold_16_part2()));
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(16, 4);
        pack_tile(0u, 16); pack_tile(1u, 16); pack_tile(2u, 16); pack_tile(4u, 16);
        pack_release_no_clear();
        cb_push_back(16, 4);

        tile_regs_acquire();
        MATH((fold_16_part3()));
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(16, 4);
        pack_tile(0u, 16); pack_tile(1u, 16); pack_tile(2u, 16); pack_tile(4u, 16);
        cb_push_back(16, 4);
        cb_reserve_back(16, 4);
        pack_tile(5u, 16); pack_tile(6u, 16); pack_tile(3u, 16); pack_tile(7u, 16);
        tile_regs_release();
        cb_push_back(16, 4);
    };

    auto run_4x1_wcast = [&](uint32_t w_base_s, uint32_t pop0_tiles) {
        ensure_w((strips == 8u && blocks == 20u) ? 8u : (strips * blocks));
        if constexpr (strips == 8u && blocks == 20u) ensure_x(1u);
        tile_regs_acquire();
        MATH((u2d_math_release()));
        UNPACK((chunk_u2d::unpack_tile<true,  false>(1, w_idx(w_base_s, 0u, 0u), 1u)));
        UNPACK((chunk_u2d::unpack_tile<false, true>(0, 0u, 0u)));
        for (uint32_t k = 0u; k < blocks; ++k) {
            const uint32_t x_next = (k & 1u) ? 0u : 5u;
            const bool has_next = (k + 1u < blocks);
            for (uint32_t s = 1u; s < 4u; ++s) {
                const uint32_t w_dst = (s & 1u) ? 2u : 1u;
                UNPACK((chunk_u2d::unpack_tile<true, true>(1, w_idx(w_base_s, s, k), w_dst)));
                if (s == 3u && has_next) {
                    if constexpr (strips == 8u && blocks == 20u) ensure_x(k + 2u);
                    UNPACK((chunk_u2d::unpack_tile<false, false>(0, k + 1u, x_next)));
                }
            }
            if (has_next) {
                if constexpr (strips == 8u && blocks == 20u) ensure_w((k + 2u) * 8u);
                UNPACK((chunk_u2d::unpack_tile<true, true>(1, w_idx(w_base_s, 0u, k + 1u), 1u)));
            }
        }
        if (pop0_tiles) {
            if constexpr (strips == 8u && blocks == 20u) ensure_x(blocks);
            UNPACK((ckernel::unpacker::wait_for_idle()));
            cb_pop_front(0, pop0_tiles);
            if constexpr (strips == 8u && blocks == 20u) waited_x = 0u;
        }
        MATH((math_4x1_wcast_syncfull(blocks)));
        commit_and_pack_4();
    };

    if constexpr (!(strips == 8u && blocks == 20u)) ensure_w(strips * blocks);
    uint32_t u = start_u;
    if constexpr (strips == 8u) {
        while (u < end_u) {
            if ((u & 1u) == 0u && u + 3u < end_u) {
                if constexpr (!(strips == 8u && blocks == 20u)) cb_wait_front(0, 2u * blocks);
                run_8x2_wcast();
                u += 4u;
            } else if ((u & 1u) == 0u && u + 1u < end_u) {
                if constexpr (!(strips == 8u && blocks == 20u)) cb_wait_front(0, blocks);
                run_8x1_wcast(0u, blocks);
                u += 2u;
            } else {
                if constexpr (!(strips == 8u && blocks == 20u)) cb_wait_front(0, blocks);
                run_4x1_wcast((u & 1u) * 4u, blocks);
                u += 1u;
            }
        }
    } else {
        auto commit_and_pack_8_keep05 = [&](bool keep_x) {
            MATH((fold_8_to_1246_part1()));
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(16, 4);
            pack_tile(1u, 16); pack_tile(2u, 16); pack_tile(4u, 16); pack_tile(6u, 16);
            pack_release_no_clear();
            cb_push_back(16, 4);

            tile_regs_acquire();
            MATH((fold_8_to_1246_part2()));
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(16, 4);
            pack_tile(1u, 16); pack_tile(2u, 16); pack_tile(4u, 16); pack_tile(6u, 16);
            if (keep_x) pack_release_no_clear();
            else tile_regs_release();
            cb_push_back(16, 4);
        };
        while (u < end_u) {
            const uint32_t g0 = u >> 2;
            uint32_t n_oct = 1u;
            while (u + n_oct < end_u && ((u + n_oct) >> 2) == g0) ++n_oct;
            cb_wait_front(0, blocks);
            if (n_oct == 1u || blocks != 2u) {
                for (uint32_t oi = 0u; oi < n_oct; ++oi) {
                    const uint32_t octad = (u + oi) & 3u;
                    run_8x1_wcast(octad * 8u, (oi + 1u == n_oct) ? blocks : 0u);
                }
            } else {
                for (uint32_t oi = 0u; oi < n_oct; ++oi) {
                    const uint32_t w_base = ((u + oi) & 3u) * 8u * blocks;
                    const bool first_oct = (oi == 0u);
                    const bool keep_x = (oi + 1u < n_oct);
                    tile_regs_acquire();
                    MATH((u2d_math_release()));
                    if (first_oct) {
                        UNPACK((chunk_u2d::unpack_tile<true,  false>(1, w_base, 1u)));
                        UNPACK((chunk_u2d::unpack_tile<false, true >(0, 0u, 0u)));
                        UNPACK((chunk_u2d::unpack_tile<false, true >(0, 1u, 5u)));
                    } else {
                        UNPACK((chunk_u2d::unpack_tile<true, true>(1, w_base, 1u)));
                    }
                    for (uint32_t s = 1u; s < 8u; ++s)
                        UNPACK((chunk_u2d::unpack_tile<true, true>(1, w_base + s * 2u, (s & 1u) ? 2u : 1u)));
                    UNPACK((chunk_u2d::unpack_tile<true, true>(1, w_base + 1u, 1u)));
                    for (uint32_t s = 1u; s < 8u; ++s)
                        UNPACK((chunk_u2d::unpack_tile<true, true>(1, w_base + s * 2u + 1u, (s & 1u) ? 2u : 1u)));
                    if (first_oct) {
                        UNPACK((ckernel::unpacker::wait_for_idle()));
                        cb_pop_front(0, 2u);
                    }
                    MATH((math_8x1_wcast_reuse_k512(first_oct)));
                    commit_and_pack_8_keep05(keep_x);
                }
            }
            u += n_oct;
        }
    }
    ensure_w(strips * blocks);
    UNPACK((ckernel::unpacker::wait_for_idle()));
    cb_pop_front(1, strips * blocks);

#endif
    UNPACK((chunk_u2d::end()));
}
