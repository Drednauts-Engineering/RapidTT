// The router of the draft model: 96 cores (v41_draft_router_io.cpp). A core knows its panel by its place. The configuration of the unpacker stays for all tiles.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"

#ifdef TRISC_UNPACK
namespace {
inline void u2d_open(uint32_t& dst_base) {
    dst_base = ckernel::mailbox_read(ckernel::ThreadId::MathThreadId);
    TTI_SETC16(SRCA_SET_Base_ADDR32, 0x0);
    TT_SETDMAREG(
        0,
        LOWER_HALFWORD(ckernel::unpacker::canonical_unpA_z_stride(unpack_dst_format[0])
                       << UNP0_ADDR_CTRL_ZW_REG_1_Zstride_SHAMT),
        0,
        LO_16(p_gpr_unpack::TMP_LO));
    TTI_WRCFG(p_gpr_unpack::TMP_LO, p_cfg::WRCFG_32b, UNP0_ADDR_CTRL_ZW_REG_1_Zstride_ADDR32);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx0_RMW>(1);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx1_RMW>(1);
}

inline void u2d_tile(uint32_t cb, uint32_t tile_idx, uint32_t dst_idx, uint32_t dst_base) {
    const uint32_t op_id = get_operand_id(cb);
    const uint32_t addr = get_local_cb_interface(op_id).fifo_rd_ptr - 1
                        + get_local_cb_interface(op_id).fifo_page_size * tile_idx;
    const uint32_t dst_byte_addr = 16u * (4u + dst_base + (dst_idx << 6));
    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    ckernel::unpacker::wait_for_next_context(2);
    if (unp_cfg_context == 0) {
        cfg[THCON_SEC0_REG3_Base_address_ADDR32] = addr;
        cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx0_address_RMW>(dst_byte_addr);
    } else {
        cfg[THCON_SEC0_REG3_Base_cntx1_address_ADDR32] = addr;
        cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx1_address_RMW>(dst_byte_addr);
    }
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    ckernel::ckernel_template::run();
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    ckernel::unpacker::switch_config_context(unp_cfg_context);
}

inline void u2d_close() {
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK0);
    TT_SETDMAREG(
        0,
        LOWER_HALFWORD(ckernel::unpacker::canonical_unpA_z_stride(unpack_dst_format[0])
                       << UNP0_ADDR_CTRL_ZW_REG_1_Zstride_SHAMT),
        0,
        LO_16(p_gpr_unpack::TMP_LO));
    TTI_WRCFG(p_gpr_unpack::TMP_LO, p_cfg::WRCFG_32b, UNP0_ADDR_CTRL_ZW_REG_1_Zstride_ADDR32);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx0_RMW>(0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx0_address_RMW>(4 * 16);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx1_RMW>(0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx1_address_RMW>(4 * 16);
    TTI_SETC16(SRCA_SET_Base_ADDR32, 0x4);
}
}  // namespace
#endif

#ifdef TRISC_MATH
namespace {
constexpr uint32_t load_f32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
constexpr uint32_t store_f32 = sfpi::SFPSTORE_MOD0_FMT_FP32;
constexpr uint32_t sums = 192, spill = 224;

inline void swap_upper() {
    TTI_SFPSETCC(0, 6, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);
    TTI_SFPSWAP(0, 4, 5, sfpi::SFPSWAP_MOD1_SWAP);
    TTI_SFPENCC(0, 0, 0, 0);
}

template <uint32_t band, uint32_t wbase, bool preloaded, bool preload_next>
inline void dot64(uint32_t face, uint32_t input, uint32_t next_input = 0) {
    constexpr uint32_t w = wbase + band;
    constexpr uint32_t rotate = sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1;
    if constexpr (!preloaded) {
        TT_SFPLOAD(4, load_f32, ADDR_MOD_7, input + band);
        TT_SFPLOAD(5, load_f32, ADDR_MOD_7, input + band + 2);
        TTI_SFPSHFT(28, p_sfpu::LTILEID, 6, 0b101);
    }
    swap_upper();
    TTI_SFPSHFT2(0, 5, 5, rotate);
    TTI_SFPLOAD(0, load_f32, ADDR_MOD_7, w);
    TTI_SFPSHFT2(0, 5, 5, rotate);
    TTI_SFPLOAD(1, load_f32, ADDR_MOD_7, w + 16);
    TTI_SFPSHFT2(0, 5, 5, rotate);
    TTI_SFPLOAD(2, load_f32, ADDR_MOD_7, w + 32);
    TTI_SFPSHFT2(0, 5, 5, rotate);
    TTI_SFPLOAD(3, load_f32, ADDR_MOD_7, w + 48);
    swap_upper();

    TTI_SFPMUL(4, 3, p_sfpu::LCONST_0, 3, 0);
    TTI_SFPMUL(4, 0, p_sfpu::LCONST_0, 0, 0);
    TTI_SFPMUL(4, 1, p_sfpu::LCONST_0, 1, 0);
    TTI_SFPMUL(4, 2, p_sfpu::LCONST_0, 2, 0);
    TTI_SFPSTORE(3, store_f32, ADDR_MOD_7, spill);
    TTI_SFPLOAD(4, load_f32, ADDR_MOD_7, w + 2);
    TTI_SFPLOAD(3, load_f32, ADDR_MOD_7, w + 18);
    TTI_SFPLOAD(6, load_f32, ADDR_MOD_7, w + 34);
    TTI_SFPLOAD(7, load_f32, ADDR_MOD_7, w + 50);
    TTI_SFPMUL(5, 4, p_sfpu::LCONST_0, 4, 0);
    TTI_SFPMUL(5, 6, p_sfpu::LCONST_0, 6, 0);
    TTI_SFPMUL(5, 7, p_sfpu::LCONST_0, 7, 0);
    TTI_SFPMUL(5, 3, p_sfpu::LCONST_0, 5, 0);
    TTI_SFPLOAD(3, load_f32, ADDR_MOD_7, spill);

    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPSTORE(7, store_f32, ADDR_MOD_7, spill);
    TT_SFPLOAD(7, load_f32, ADDR_MOD_7, sums + face);
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 0, 7, 0);
    TTI_SFPLOAD(0, load_f32, ADDR_MOD_7, spill);
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 4, 7, 0);
    if constexpr (preload_next) {
        TT_SFPLOAD(4, load_f32, ADDR_MOD_7, next_input);
    } else {
        TTI_SFPNOP;
    }
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 1, 7, 0);
    TTI_SFPNOP;
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 5, 7, 0);
    if constexpr (preload_next) {
        TT_SFPLOAD(5, load_f32, ADDR_MOD_7, next_input + 2);
    } else {
        TTI_SFPNOP;
    }
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 2, 7, 0);
    TTI_SFPNOP;
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 6, 7, 0);
    if constexpr (preload_next) {
        TTI_SFPSHFT(28, p_sfpu::LTILEID, 6, 0b101);
    } else {
        TTI_SFPNOP;
    }
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 3, 7, 0);
    TTI_SFPNOP;
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 0, 7, 0);
    TTI_SFPNOP;
    TT_SFPSTORE(7, store_f32, ADDR_MOD_7, sums + face);
}

inline void accumulate_pair(uint32_t rows, bool first) {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t face = 0; face < 16u * rows; face += 16u) {
        if (first) TT_SFPSTORE(p_sfpu::LCONST_0, store_f32, ADDR_MOD_7, sums + face);
        const uint32_t in0 = face;
        const uint32_t in1 = face + 32u;
        dot64<0, 64, false, true>(face, in0, in0 + 4);
        dot64<4, 64, true, true>(face, in0, in0 + 8);
        dot64<8, 64, true, true>(face, in0, in0 + 12);
        dot64<12, 64, true, true>(face, in0, in1);
        dot64<0, 128, true, true>(face, in1, in1 + 4);
        dot64<4, 128, true, true>(face, in1, in1 + 8);
        dot64<8, 128, true, true>(face, in1, in1 + 12);
        dot64<12, 128, true, false>(face, in1);
    }
    _llk_math_eltwise_sfpu_done_();
}

inline void fold(uint32_t rows) {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t face = 0; face < 16 * rows; face += 16) {
        const uint32_t i = (sums + face) / 2;
        const sfpi::vFloat even = sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>();
        sfpi::vFloat odd = even;
#pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) odd = sfpi::subvec_shflror1(odd);
        sfpi::vFloat total = 0.0f;
#pragma GCC unroll 4
        for (int pair = 0; pair < 4; ++pair) {
            if (pair) total = sfpi::subvec_shflror1(total);
            total += even;
            total += odd;
        }
        sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = total;
    }
    _llk_math_eltwise_sfpu_done_();
}

inline void clear_zero_flags(uint32_t dst_idx) {
    const uint32_t local_tile = dst_idx & 3u;
#pragma GCC unroll 4
    for (uint32_t i = 0; i < 4; ++i) {
        TT_ZEROACC(p_zeroacc::CLR_16, 1, 1, ADDR_MOD_3, get_dest_index_in_faces(local_tile, i));
    }
}
}  // namespace
#endif

void kernel_main() {
    constexpr uint32_t blocks = 20, burst = 4;
    const uint32_t lx = get_absolute_logical_x();
    const uint32_t ly = get_absolute_logical_y();
    const uint32_t panel = (lx == 4u) ? ((ly - 2u) % 3u) : ((ly - 1u) % 3u);
    [[maybe_unused]] const uint32_t rows = panel < 2u ? 2u : 1u;
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    mul_binary_tile_init();
    cb_reserve_back(16, 1);
    tile_regs_acquire();

    MATH((ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, ckernel::get_dest_buffer_base())));
#ifdef TRISC_UNPACK
    uint32_t u2d_dst_base = 0;
    u2d_open(u2d_dst_base);
#endif

    for (uint32_t c = 0; c < blocks / burst; ++c) {
        const uint32_t k0 = c * burst;
        cb_wait_front(0, 2 * c + 2);
        cb_wait_front(1, k0 + burst);
        for (uint32_t p = 0; p < 2; ++p) {
            const uint32_t kp = k0 + 2 * p;
            if (kp > 0) {
                UNPACK((ckernel::t6_semaphore_wait_on_zero<p_stall::STALL_UNPACK | p_stall::STALL_SYNC>(
                    semaphore::MATH_DONE)));
                UNPACK((ckernel::t6_semaphore_get<p_stall::NONE>(semaphore::MATH_DONE)));
            }
            UNPACK((u2d_tile(0, 2 * c + p, 0, u2d_dst_base)));
            UNPACK((u2d_tile(1, kp, 1, u2d_dst_base)));
            UNPACK((u2d_tile(1, kp + 1, 2, u2d_dst_base)));
            UNPACK((ckernel::t6_semaphore_post<p_stall::UNPACK0>(semaphore::UNPACK_TO_DEST)));

            MATH((ckernel::t6_semaphore_wait_on_zero<p_stall::STALL_MATH | p_stall::STALL_SFPU | p_stall::STALL_SYNC>(
                semaphore::UNPACK_TO_DEST)));
            MATH((ckernel::t6_semaphore_get<p_stall::NONE>(semaphore::UNPACK_TO_DEST)));
            MATH((clear_zero_flags(0)));
            MATH((clear_zero_flags(1)));
            MATH((clear_zero_flags(2)));
            MATH((accumulate_pair(rows, kp == 0)));
            if (kp + 2 < blocks) {
                MATH((ckernel::t6_semaphore_post<p_stall::MATH | p_stall::WAIT_SFPU>(semaphore::MATH_DONE)));
            }
        }
    }

    UNPACK((u2d_close()));
    MATH((fold(rows)));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(3, 16);
    tile_regs_release();
    cb_push_back(16, 1);
}
