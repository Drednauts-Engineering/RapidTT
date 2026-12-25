#include "v41_index_select_compute.cpp"

#ifdef RAPIDTT_TREE_SHORT_L1
#ifdef TRISC_UNPACK
namespace tree_u2d {
using namespace ckernel;
using namespace ckernel::unpacker;

inline uint32_t unp_dest_base = 0;

inline void begin() {
    unp_dest_base = 0;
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
}

inline void end() {
    wait_for_idle();
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx0_RMW>(0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx1_RMW>(0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx0_address_RMW>(4 * 16);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx1_address_RMW>(4 * 16);
    TTI_SETC16(SRCA_SET_Base_ADDR32, 0x4);
}

inline void flip_bank() {
    unp_dest_base ^= DEST_REGISTER_HALF_SIZE;
}

// Direct zero-copy unpack from CB 20 leaf k (tile 0 at k*512, tile 1 at k*512+256 in 16B words).
template<bool WAIT_MATH, bool SIGNAL_DONE>
inline __attribute__((always_inline)) void unpack_cb20_tile(uint32_t word_off, uint32_t dst_tile) {
    const uint32_t op_id = get_operand_id(20);
    const uint32_t addr = get_local_cb_interface(op_id).fifo_rd_ptr - 1u + word_off;
    const uint32_t dst_byte_addr = 16u * (4u + unp_dest_base + (dst_tile << 6));

    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    volatile std::uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    wait_for_next_context(2);
    if (unp_cfg_context == 0) {
        cfg[THCON_SEC0_REG3_Base_address_ADDR32] = addr;
        cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx0_address_RMW>(dst_byte_addr);
    } else {
        cfg[THCON_SEC0_REG3_Base_cntx1_address_ADDR32] = addr;
        cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx1_address_RMW>(dst_byte_addr);
    }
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
}  // namespace tree_u2d
#endif
#endif

namespace {
constexpr bool leaf = RAPIDTT_TREE_LEAF, root = RAPIDTT_TREE_ROOT, keys = RAPIDTT_TREE_KEYS;
constexpr uint32_t tiles = leaf && keys ? 3 : 2;
constexpr int id_mask = (1 << 20) - 1;

#ifdef TRISC_MATH
#ifdef RAPIDTT_TREE_SHORT_L1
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

constexpr uint32_t load_i32  = sfpi::SFPLOAD_MOD0_FMT_INT32;
constexpr uint32_t store_i32 = sfpi::SFPSTORE_MOD0_FMT_INT32;
constexpr uint32_t rot       = sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1;

template<uint32_t DEST, uint32_t VAL>
inline void load_tree_lreg() {
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, VAL & 0xFFFFu);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, VAL >> 16);
    TTI_SFPCONFIG(0, DEST, 0);
}

inline void init_tree_const_lregs() {
    _llk_math_eltwise_sfpu_start_(0);
    load_tree_lreg<11, 0x7FFFFFFFu>();  // c_abs
    load_tree_lreg<12, 0x7F800000u>();  // c_inf
    load_tree_lreg<13, 0xFF800000u>();  // c_ninf
    TTI_SFPNOP;
    TTI_SFPNOP;
    _llk_math_eltwise_sfpu_done_();
}

inline void restore_tree_const_lregs() {
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0xBF80u);
    TTI_SFPNOP;
    TTI_SFPCONFIG(0, p_sfpu::LREG11, 0);
    TTI_SFPNOP;
    TTI_SFPNOP;
    _llk_math_eltwise_sfpu_done_();
}

// Direct zero-SFPNOP, LREG11..13-hoisted normalization (18 cy/pair = 576 cy/leaf; never touches REPLAY).
inline void prepare_short_l1(int live) {
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPENCC(3, 0, 0, 10);
    if (__builtin_expect(live == 2048, 1)) {
#pragma GCC unroll 4
        for (int i = 0; i < vectors; i += 2) {
            TTI_SFPLOAD(0, load_i32, ADDR_MOD_7, 0);
            TTI_SFPLOAD(1, load_i32, ADDR_MOD_7, 2);
            TTI_SFPAND(0, 11, 2, 1);                          // m0 = b0 & 0x7fffffff
            TTI_SFPAND(1, 11, 3, 1);                          // m1 = b1 & 0x7fffffff
            TTI_SFPSETCC(0, 2, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
            TTI_SFPMOV(0, p_sfpu::LCONST_0, 0, 0);
            TTI_SFPENCC(3, 0, 0, 10);
            TTI_SFPSETCC(0, 3, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
            TTI_SFPMOV(0, p_sfpu::LCONST_0, 1, 0);
            TTI_SFPENCC(3, 0, 0, 10);
            // (0x7f800000 - m) < 0  <==>  m > 0x7f800000 (exact NaN test; never overflows)
            TTI_SFPIADD(0, 12, 2, sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_LT0);
            TTI_SFPMOV(0, 13, 0, 0);
            TTI_SFPENCC(3, 0, 0, 10);
            TTI_SFPIADD(0, 12, 3, sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_LT0);
            TTI_SFPMOV(0, 13, 1, 0);
            TTI_SFPENCC(3, 0, 0, 10);
            TTI_SFPSTORE(0, store_i32, ADDR_MOD_6, 0);
            TTI_SFPSTORE(1, store_i32, ADDR_MOD_6, 0);
        }
    } else {
        const vInt c_abs(0x7fffffff);
        const vInt c_inf(0x7f800000);
        const vInt c_ninf(0xff800000u);
        const vInt lane = sfpi::vConstTileId;
#pragma GCC unroll 2
        for (int i = 0; i < vectors; i += 2) {
            const int lim0 = live - (i / 2) * 64;
            vInt b0 = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
            vInt b1 = sfpi::dst_reg[1].mode<sfpi::DataLayout::I32>();
            const vInt m0 = b0 & c_abs;
            const vInt m1 = b1 & c_abs;
            v_if (m0 == 0) { b0 = 0; } v_endif;
            v_if (m1 == 0) { b1 = 0; } v_endif;
            v_if (m0 > c_inf) { b0 = c_ninf; } v_endif;
            v_if (m1 > c_inf) { b1 = c_ninf; } v_endif;
            if (lim0 < 64) {
                v_if (lane >= lim0) { b0 = c_ninf; } v_endif;
                v_if (lane >= lim0 - 1) { b1 = c_ninf; } v_endif;
            }
            sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>(ADDR_MOD_6) = b0;
            sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>(ADDR_MOD_6) = b1;
        }
    }
    _llk_math_eltwise_sfpu_done_();
}

// Direct zero-SFPNOP interleaved fold<0>() for capacity==2048.
inline void fold_short_l1() {
    static_assert(capacity == 2048 && groups == 4 && columns == 4);
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPENCC(3, 0, 0, 10);
    TTI_SFPLOADI(7, sfpi::SFPLOADI_MOD0_USHORT, 14u);
    TTI_SFPAND(p_sfpu::LTILEID, 7, 7, 1);                     // L7 = col = LTILEID & 14
#pragma GCC unroll 2
    for (int i = 0; i < 16; ++i) {
        // Groups 0 & 1 interleaved:
        TTI_SFPLOAD(0, load_i32, ADDR_MOD_7, 0);
        TTI_SFPLOAD(1, load_i32, ADDR_MOD_7, 32);
        TTI_SFPSHFT2(0, 0, 4, rot); TTI_SFPSHFT2(0, 1, 5, rot);
        TTI_SFPSHFT2(0, 4, 4, rot); TTI_SFPSHFT2(0, 5, 5, rot);
        TTI_SFPSHFT2(0, 4, 4, rot); TTI_SFPSHFT2(0, 5, 5, rot);
        TTI_SFPSHFT2(0, 4, 4, rot); TTI_SFPSHFT2(0, 5, 5, rot);
        TTI_SFPSWAP(0, 0, 4, 1);                              // L0 = max(L0, L4)
        TTI_SFPLOAD(2, load_i32, ADDR_MOD_7, 64);             // hide SFPSWAP cycle 2
        TTI_SFPSWAP(0, 1, 5, 1);                              // L1 = max(L1, L5)
        TTI_SFPLOAD(3, load_i32, ADDR_MOD_7, 96);             // hide SFPSWAP cycle 2
        TTI_SFPSHFT2(0, 0, 4, rot); TTI_SFPSHFT2(0, 1, 5, rot);
        TTI_SFPSHFT2(0, 4, 4, rot); TTI_SFPSHFT2(0, 5, 5, rot);
        TTI_SFPSWAP(0, 0, 4, 1);                              // L0 = g0 winner
        TTI_SFPSWAP(0, 1, 5, 1);                              // L1 = g1 winner

        // Groups 2 & 3 interleaved:
        TTI_SFPSHFT2(0, 2, 4, rot); TTI_SFPSHFT2(0, 3, 5, rot);
        TTI_SFPSHFT2(0, 4, 4, rot); TTI_SFPSHFT2(0, 5, 5, rot);
        TTI_SFPSHFT2(0, 4, 4, rot); TTI_SFPSHFT2(0, 5, 5, rot);
        TTI_SFPSHFT2(0, 4, 4, rot); TTI_SFPSHFT2(0, 5, 5, rot);
        TTI_SFPSWAP(0, 2, 4, 1);
        TTI_SFPSWAP(0, 3, 5, 1);
        TTI_SFPSHFT2(0, 2, 4, rot); TTI_SFPSHFT2(0, 3, 5, rot);
        TTI_SFPSHFT2(0, 4, 4, rot); TTI_SFPSHFT2(0, 5, 5, rot);
        TTI_SFPSWAP(0, 2, 4, 1);                              // L2 = g2 winner
        TTI_SFPSWAP(0, 3, 5, 1);                              // L3 = g3 winner

        // Select by col = L7 in {0,2} / {4,6} / {8,10} / {12,14}:
        TTI_SFPIADD(0xFFC, 7, 6, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_GTE0);
        TTI_SFPMOV(0, 1, 0, 0);
        TTI_SFPENCC(3, 0, 0, 10);
        TTI_SFPIADD(0xFF8, 7, 6, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_GTE0);
        TTI_SFPMOV(0, 2, 0, 0);
        TTI_SFPENCC(3, 0, 0, 10);
        TTI_SFPIADD(0xFF4, 7, 6, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_GTE0);
        TTI_SFPMOV(0, 3, 0, 0);
        TTI_SFPENCC(3, 0, 0, 10);
        TTI_SFPSTORE(0, store_i32, ADDR_MOD_6, 0);
    }
    _llk_math_eltwise_sfpu_done_();
}

// Direct zero-SFPNOP interleaved 2-vector norm + compare + horizontal 16-bit bitmask pack.
// Preconditions: L11=0x7fffffff, L12=0x7f800000, L13=0xff800000, L14=cutoff_bits, L6=bit_gt, L7=bit_eq.
inline __attribute__((always_inline)) void cmp_pack_pair_full(uint32_t row0, uint32_t dst_row0) {
    TT_SFPLOAD(0, load_i32, ADDR_MOD_7, row0);
    TT_SFPLOAD(1, load_i32, ADDR_MOD_7, row0 + 2u);
    // Normalize L0, L1:
    TTI_SFPAND(0, 11, 2, 1);
    TTI_SFPAND(1, 11, 3, 1);
    TTI_SFPSETCC(0, 2, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, 0, 0);
    TTI_SFPENCC(3, 0, 0, 10);
    TTI_SFPSETCC(0, 3, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, 1, 0);
    TTI_SFPENCC(3, 0, 0, 10);
    TTI_SFPIADD(0, 12, 2, sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_LT0);
    TTI_SFPMOV(0, 13, 0, 0);
    TTI_SFPENCC(3, 0, 0, 10);
    TTI_SFPIADD(0, 12, 3, sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_LT0);
    TTI_SFPMOV(0, 13, 1, 0);
    TTI_SFPENCC(3, 0, 0, 10);

    // Compare L0, L1 against L14 (cutoff) in-place via SFPSWAP (sign-magnitude: min -> L0/L1, max -> L4/L5):
    //   b > co  <==> max(b, co) != co
    //   b == co <==> min(b, co) == co
    TTI_SFPMOV(0, 14, 4, 0);
    TTI_SFPSWAP(0, 4, 0, 1);                                  // L0 = min(b0, co), L4 = max(b0, co)
    TTI_SFPMOV(0, 14, 5, 0);
    TTI_SFPSWAP(0, 5, 1, 1);                                  // L1 = min(b1, co), L5 = max(b1, co)

    // L2 = m0, L3 = m1 (branchless: check EQ0 on min before NE0 on max so b > co wins over min == co):
    TTI_SFPIADD(0, 14, 0, 6);                                 // L0 = co - min(b0, co)
    TTI_SFPIADD(0, 14, 4, 6);                                 // L4 = co - max(b0, co)
    TTI_SFPIADD(0, 14, 1, 6);                                 // L1 = co - min(b1, co)
    TTI_SFPIADD(0, 14, 5, 6);                                 // L5 = co - max(b1, co)
    TTI_SFPMOV(0, p_sfpu::LCONST_0, 2, 0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, 3, 0);
    TTI_SFPSETCC(0, 0, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
    TTI_SFPMOV(0, 7, 2, 0);
    TTI_SFPENCC(3, 0, 0, 10);
    TTI_SFPSETCC(0, 4, 0, sfpi::SFPSETCC_MOD1_LREG_NE0);
    TTI_SFPMOV(0, 6, 2, 0);
    TTI_SFPENCC(3, 0, 0, 10);
    TTI_SFPSETCC(0, 1, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
    TTI_SFPMOV(0, 7, 3, 0);
    TTI_SFPENCC(3, 0, 0, 10);
    TTI_SFPSETCC(0, 5, 0, sfpi::SFPSETCC_MOD1_LREG_NE0);
    TTI_SFPMOV(0, 6, 3, 0);
    TTI_SFPENCC(3, 0, 0, 10);

    // Zero-SFPNOP interleaved 4 -> 2 -> 1 horizontal OR-reduce on L2, L3.
    TTI_SFPSHFT2(0, 2, 4, rot); TTI_SFPSHFT2(0, 3, 5, rot);
    TTI_SFPSHFT2(0, 4, 4, rot); TTI_SFPSHFT2(0, 5, 5, rot);
    TTI_SFPSHFT2(0, 4, 4, rot); TTI_SFPSHFT2(0, 5, 5, rot);
    TTI_SFPSHFT2(0, 4, 4, rot); TTI_SFPSHFT2(0, 5, 5, rot);
    TTI_SFPOR(2, 4, 2, 1);      TTI_SFPOR(3, 5, 3, 1);
    TTI_SFPSHFT2(0, 2, 4, rot); TTI_SFPSHFT2(0, 3, 5, rot);
    TTI_SFPSHFT2(0, 4, 4, rot); TTI_SFPSHFT2(0, 5, 5, rot);
    TTI_SFPOR(2, 4, 2, 1);      TTI_SFPOR(3, 5, 3, 1);
    TTI_SFPSHFT2(0, 2, 4, rot); TTI_SFPSHFT2(0, 3, 5, rot);
    TTI_SFPOR(2, 4, 2, 1);      TTI_SFPOR(3, 5, 3, 1);
    TT_SFPSTORE(2, store_i32, ADDR_MOD_7, dst_row0);
    TT_SFPSTORE(3, store_i32, ADDR_MOD_7, dst_row0 + 2u);
}

sfpi_inline void cmp_pack_pair_partial(uint32_t v0, uint32_t dst0,
                                       const vInt& bgt, const vInt& beq, const vInt& co,
                                       int lim0, int lim1) {
    vInt bits0 = sfpi::dst_reg[v0].mode<sfpi::DataLayout::I32>();
    vInt bits1 = sfpi::dst_reg[v0 + 1u].mode<sfpi::DataLayout::I32>();
    {
        const vInt m0 = bits0 & 0x7fffffff;
        const vInt m1 = bits1 & 0x7fffffff;
        v_if (m0 == 0) { bits0 = 0; } v_endif;
        v_if (m1 == 0) { bits1 = 0; } v_endif;
        v_if (m0 > 0x7f800000) { bits0 = 0xff800000u; } v_endif;
        v_if (m1 > 0x7f800000) { bits1 = 0xff800000u; } v_endif;
    }
    vInt m0 = 0, m1 = 0;
    const vInt lane = sfpi::vConstTileId;
    {
        const vInt peak0 = larger(bits0, co);
        v_if (lane < lim0) {
            v_if (peak0 != co) { m0 = bgt; } v_endif;
            v_if (bits0 == co) { m0 = beq; } v_endif;
        }
        v_endif;
    }
    {
        const vInt peak1 = larger(bits1, co);
        v_if (lane < lim1) {
            v_if (peak1 != co) { m1 = bgt; } v_endif;
            v_if (bits1 == co) { m1 = beq; } v_endif;
        }
        v_endif;
    }
    vInt r0 = m0, r1 = m1;
#pragma GCC unroll 4
    for (int s = 0; s < 4; ++s) {
        r0 = sfpi::subvec_shflror1(r0);
        r1 = sfpi::subvec_shflror1(r1);
    }
    m0 |= r0; m1 |= r1;
    r0 = sfpi::subvec_shflror1(m0); r1 = sfpi::subvec_shflror1(m1);
    r0 = sfpi::subvec_shflror1(r0); r1 = sfpi::subvec_shflror1(r1);
    m0 |= r0; m1 |= r1;
    r0 = sfpi::subvec_shflror1(m0); r1 = sfpi::subvec_shflror1(m1);
    m0 |= r0; m1 |= r1;
    sfpi::dst_reg[dst0].mode<sfpi::DataLayout::I32>() = m0;
    sfpi::dst_reg[dst0 + 1u].mode<sfpi::DataLayout::I32>() = m1;
}

inline void scan_mask_sfpu(int live, uint32_t cutoff_bits) {
    _llk_math_eltwise_sfpu_start_(0);
    // Load cutoff_bits into programmable LREG14 (broadcast to all 32 lanes).
    TT_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, cutoff_bits & 0xFFFFu);
    TT_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, cutoff_bits >> 16);
    TTI_SFPCONFIG(0, 14, 0);
    TTI_SFPNOP;
    TTI_SFPNOP;

    // Build bit_gt -> DST[192] (dst_reg[96]), bit_eq -> DST[194] (dst_reg[97]):
    {
        const vInt lane = sfpi::vConstTileId;
        vInt bit_gt = 1;
        v_if ((lane & 2) != 0) { bit_gt = bit_gt << 1; } v_endif;
        v_if ((lane & 4) != 0) { bit_gt = bit_gt << 2; } v_endif;
        v_if ((lane & 8) != 0) { bit_gt = bit_gt << 4; } v_endif;
        const vInt bit_eq = bit_gt << 8;
        sfpi::dst_reg[96].mode<sfpi::DataLayout::I32>() = bit_gt;
        sfpi::dst_reg[97].mode<sfpi::DataLayout::I32>() = bit_eq;
    }

    const int groups8 = (live + 255) >> 8;
#pragma GCC unroll 1
    for (int g = 0; g < groups8; ++g) {
        const int vbase = 8 * g;
        const int rem = live - 256 * g;
        if (__builtin_expect(rem >= 256, 1)) {
            TTI_SFPLOAD(6, load_i32, ADDR_MOD_7, 192u);
            TTI_SFPLOAD(7, load_i32, ADDR_MOD_7, 194u);
            const uint32_t row_base = static_cast<uint32_t>(vbase) * 2u;
#pragma GCC unroll 4
            for (uint32_t j = 0u; j < 8u; j += 2u) {
                cmp_pack_pair_full(row_base + j * 2u, 200u + j * 2u);
            }
        } else {
            const vInt bgt = sfpi::dst_reg[96].mode<sfpi::DataLayout::I32>();
            const vInt beq = sfpi::dst_reg[97].mode<sfpi::DataLayout::I32>();
            const vInt co = (vInt(static_cast<int>(cutoff_bits >> 22)) << 22)
                          | (vInt(static_cast<int>((cutoff_bits >> 11) & 0x7ffu)) << 11)
                          | vInt(static_cast<int>(cutoff_bits & 0x7ffu));
#pragma GCC unroll 4
            for (int j = 0; j < 8; j += 2) {
                const int lim0 = rem - (j >> 1) * 64;
                cmp_pack_pair_partial(vbase + j, 100u + j, bgt, beq, co, lim0, lim0 - 1);
            }
        }
        vInt a = sfpi::dst_reg[100].mode<sfpi::DataLayout::I32>();
        vInt b = sfpi::dst_reg[101].mode<sfpi::DataLayout::I32>();
        vInt c = sfpi::dst_reg[102].mode<sfpi::DataLayout::I32>();
        vInt d = sfpi::dst_reg[103].mode<sfpi::DataLayout::I32>();
        vInt e = sfpi::dst_reg[104].mode<sfpi::DataLayout::I32>();
        vInt f = sfpi::dst_reg[105].mode<sfpi::DataLayout::I32>();
        vInt h0 = sfpi::dst_reg[106].mode<sfpi::DataLayout::I32>();
        vInt h1 = sfpi::dst_reg[107].mode<sfpi::DataLayout::I32>();
        sfpi::subvec_transp(a, b, c, d, e, f, h0, h1);
        sfpi::dst_reg[104].mode<sfpi::DataLayout::I32>() = e;
        sfpi::dst_reg[105].mode<sfpi::DataLayout::I32>() = f;
        sfpi::dst_reg[106].mode<sfpi::DataLayout::I32>() = h0;
        sfpi::dst_reg[107].mode<sfpi::DataLayout::I32>() = h1;

        const vInt m8 = 0xff;
        const vInt gt03 = (a & m8) | ((b & m8) << 8) | ((c & m8) << 16) | ((d & m8) << 24);
        const vInt eq03 = (a >> 8) | ((b >> 8) << 8) | ((c >> 8) << 16) | ((d >> 8) << 24);
        sfpi::dst_reg[64 + 4 * g + 0].mode<sfpi::DataLayout::I32>() = gt03;
        sfpi::dst_reg[64 + 4 * g + 1].mode<sfpi::DataLayout::I32>() = eq03;

        a = sfpi::dst_reg[104].mode<sfpi::DataLayout::I32>();
        b = sfpi::dst_reg[105].mode<sfpi::DataLayout::I32>();
        c = sfpi::dst_reg[106].mode<sfpi::DataLayout::I32>();
        d = sfpi::dst_reg[107].mode<sfpi::DataLayout::I32>();
        const vInt gt47 = (a & m8) | ((b & m8) << 8) | ((c & m8) << 16) | ((d & m8) << 24);
        const vInt eq47 = (a >> 8) | ((b >> 8) << 8) | ((c >> 8) << 16) | ((d >> 8) << 24);
        sfpi::dst_reg[64 + 4 * g + 2].mode<sfpi::DataLayout::I32>() = gt47;
        sfpi::dst_reg[64 + 4 * g + 3].mode<sfpi::DataLayout::I32>() = eq47;
    }
    _llk_math_eltwise_sfpu_done_();
}
#else
inline void group_maxima(int live) {
    static_assert(RAPIDTT_TREE_GROUP == 64);
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 1
    for (int strip = 0; strip < vectors/2; ++strip) {
        const vInt x = sfpi::dst_reg[2*strip].mode<sfpi::DataLayout::I32>();
        const vInt y = sfpi::dst_reg[2*strip+1].mode<sfpi::DataLayout::I32>();
        vInt even = normalized(x), odd = normalized(y);
        const int left = live-strip*64;
        if (left < 64) {
            const vInt lane = sfpi::vConstTileId;
            v_if (lane >= left) { even = 0xff800000u; }
            v_endif;
            v_if (lane >= left-1) { odd = 0xff800000u; }
            v_endif;
        }
        vInt a = larger(even, odd);
        a = larger(a, rotate<4>(a));
        a = larger(a, rotate<2>(a));
        a = larger(a, rotate<1>(a));
        vInt b = a, c = a, d = a, e = a, f = a, g = a, h = a;
        sfpi::subvec_transp(a, b, c, d, e, f, g, h);
        sfpi::dst_reg[strip].mode<sfpi::DataLayout::I32>() = larger(larger(a, b), larger(c, d));
    }
    _llk_math_eltwise_sfpu_done_();
}

#ifdef RAPIDTT_TREE_FUSED
inline void prepare_fused(int live) {
    _llk_math_eltwise_sfpu_start_(0);
    const vInt lane = sfpi::vConstTileId;
    const vInt padding(0xff800000u);
#pragma GCC unroll 2
    for (int i = 0; i < vectors; ++i) {
        const int offset = (i/2)*64 + i%2;
        vInt bits = normalized(sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>());
        v_if (lane >= live-offset) { bits = padding; }
        v_endif;
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>(ADDR_MOD_6) = bits;
    }
    _llk_math_eltwise_sfpu_done_();
}
#else
inline void prepare(int live, int base) {
    _llk_math_eltwise_sfpu_start_(0);
    const vInt lane = sfpi::vConstTileId;
    const vInt padding(keys ? 0u : 0xff800000u);
    vInt cutoff = 0;
    if constexpr (leaf && keys) cutoff = sfpi::dst_reg[vectors].mode<sfpi::DataLayout::I32>();
#pragma GCC unroll 2
    for (int i = 0; i < vectors; ++i) {
        const int offset = (i/2)*64 + i%2;
        const vInt raw = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
        vInt bits = raw;
        if constexpr (leaf) bits = normalized(raw);
        if constexpr (leaf && keys) {
            const vInt peak = larger(bits, cutoff);
            vInt key = (id_mask - base - offset) - lane;
            v_if (peak == bits) { key |= 0x100000; }
            v_endif;
            v_if (peak != cutoff) { key |= 0x200000; }
            v_endif;
            v_if (peak != bits) { key = 0; }
            v_endif;
            if constexpr (RAPIDTT_TREE_RETIRED) {
                v_if (raw == -1) { key = 0; }
                v_endif;
            }
            bits = key;
        }
        v_if (lane >= live-offset) { bits = padding; }
        v_endif;
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>(ADDR_MOD_6) = bits;
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif

inline void publish_cutoff() {
    _llk_math_eltwise_sfpu_start_(0);
    const vInt cutoff = broadcast_cutoff();
    sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = cutoff;
    sfpi::dst_reg[1].mode<sfpi::DataLayout::I32>() = cutoff;
    _llk_math_eltwise_sfpu_done_();
}
#endif
#endif
} // namespace

void kernel_main() {
    compute_kernel_hw_startup(0, 16);
    const uint32_t tasks = get_arg_val<uint32_t>(0);
#ifdef RAPIDTT_TREE_FUSED
    for (uint32_t task = 0; task < tasks; ++task) {
        while (true) {
            cb_wait_front(9, 1);
            const uint32_t cmd = read_tile_value(9, 0, 0);
            const uint32_t live = read_tile_value(9, 0, 1);
            cb_pop_front(9, 1);
            if (cmd == 0u) break;

            // 1: group maxima, 2: sorted leaf, 3: direct cutoff, 4: final IDs from a single leaf.
            cb_wait_front(0, 2);
            copy_init(0);
            tile_regs_acquire();
            copy_tile(0, 0, 0);
            copy_tile(0, 1, 1);
            cb_pop_front(0, 2);
            if (cmd == 1u) {
                MATH((_llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>()));
                MATH((group_maxima(live)));
#ifndef RAPIDTT_TREE_BLOCKS
            } else if (cmd == 4u) {
                topk_xl_init<capacity>();
                MATH((normalize(live)));
                topk_xl_local_sort<capacity>(0, false);
                MATH((prioritize()));
                topk_xl_local_sort<capacity>(0, false);
                MATH((fold<capacity-1>()));
                topk_xl_local_sort<512>(0, false);
                MATH((layout_mask()));
#endif
            } else {
                topk_xl_init<capacity>();
                MATH((prepare_fused(live)));
                topk_xl_local_sort<capacity>(0, false);
                if (cmd == 2u) {
                    MATH((fold<0>()));
                } else {
                    MATH((publish_cutoff()));
                }
            }
            tile_regs_commit();
            cb_reserve_back(16, 1);
            tile_regs_wait();
            pack_tile(0, 16);
            tile_regs_release();
            cb_push_back(16, 1);
        }
    }
#elif defined(RAPIDTT_TREE_SHORT_L1)
    if (!tasks) return;
    copy_init(0);
    UNPACK((tree_u2d::begin()));
    topk_xl_init<capacity>();
    MATH((init_tree_const_lregs()));

    uint32_t live_tasks = 0u;
    // ==================== PHASE 0: Direct CB 20 zero-copy Pass-0 leaf topk_xl<2048> ====================
    for (uint32_t task = 0; task < tasks; ++task) {
        cb_wait_front(9, 1);
        const uint32_t live = read_tile_value(9, 0, 0);
        const uint32_t k_idx = read_tile_value(9, 0, 1);
        cb_pop_front(9, 1);
        if (!live) continue;
        ++live_tasks;

        const uint32_t word_base = k_idx * 512u;  // 8192 B / 16 B
        tile_regs_acquire();
        MATH((u2d_math_release()));
        UNPACK((tree_u2d::unpack_cb20_tile<true, false>(word_base, 0u)));
        UNPACK((tree_u2d::unpack_cb20_tile<false, true>(word_base + 256u, 1u)));
        MATH((u2d_math_wait()));
        MATH((prepare_short_l1(live)));
        topk_xl_local_sort<capacity>(0, false);
        MATH((fold_short_l1()));
        tile_regs_commit();
        UNPACK((tree_u2d::flip_bank()));
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }

    // ==================== PHASE 2: Direct CB 20 SFPU bitmask Pass-1 scan (strictly serialized u2d/SFPU) ====================
    for (uint32_t k = 0u; k < live_tasks; ++k) {
        cb_wait_front(9, 1);
        [[maybe_unused]] const uint32_t live = read_tile_value(9, 0, 0);
        [[maybe_unused]] const uint32_t cutoff_bits = read_tile_value(9, 0, 1);
        [[maybe_unused]] const uint32_t k_idx = read_tile_value(9, 0, 2);
        cb_pop_front(9, 1);

        tile_regs_acquire();
        MATH((u2d_math_release()));
        UNPACK((tree_u2d::unpack_cb20_tile<true, false>(k_idx * 512u, 0u)));
        UNPACK((tree_u2d::unpack_cb20_tile<false, true>(k_idx * 512u + 256u, 1u)));
        MATH((u2d_math_wait()));
        MATH((scan_mask_sfpu(live, cutoff_bits)));
        tile_regs_commit();
        UNPACK((tree_u2d::flip_bank()));
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(2, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
    MATH((restore_tree_const_lregs()));
    UNPACK((tree_u2d::end()));
#else
    for (uint32_t task = 0; task < tasks; ++task) {
        cb_wait_front(9, 1);
        const uint32_t live = read_tile_value(9, 0, 0);
        [[maybe_unused]] uint32_t base = 0;
        if constexpr (leaf && keys) base = read_tile_value(9, 0, 1);
        cb_pop_front(9, 1);
        if (!live) continue;

        cb_wait_front(0, tiles);
        copy_init(0);
        tile_regs_acquire();
        for (uint32_t i = 0; i < tiles; ++i) copy_tile(0, i, i);
        cb_pop_front(0, tiles);
        if constexpr (RAPIDTT_TREE_SUMMARY) {
            MATH((_llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>()));
            MATH((group_maxima(live)));
        } else {
            topk_xl_init<capacity>();
            MATH((prepare(live, base)));
            topk_xl_local_sort<capacity>(0, false);
            if constexpr (!root) {
                MATH((fold<0>()));
            } else if constexpr (!keys) {
                MATH((publish_cutoff()));
            } else {
                MATH((fold<id_mask>()));
                topk_xl_local_sort<512>(0, false);
                MATH((layout_mask()));
            }
        }
        tile_regs_commit();
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
#endif
}
