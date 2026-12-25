#ifdef RAPIDTT_DSA_Q_FAST
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "v41_compressor.hpp"
#ifdef RAPIDTT_KVFMT
#include "v41_kv_formats.hpp"
#endif

// The queries of the index: rotation and MXFP4.
// 1. The unpacker writes to DST, and only the hardware's semaphores say when.
// 2. The angles of a row are loaded once for all of its heads.
// 3. mx_fp4_bands_fast rounds to BF16 once for each vector, and gives the values {0, 0.5, 1, 1.5, 2, 3, 4, 6} without products.
#ifdef TRISC_UNPACK
namespace q_u2d {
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

inline __attribute__((always_inline)) void unpack_tile0() {
    const uint32_t op_id = get_operand_id(0);
    const uint32_t addr = get_local_cb_interface(op_id).fifo_rd_ptr - 1;
    const uint32_t dst_byte_addr = 16 * (4 + unp_dest_base);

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
    t6_semaphore_wait_on_zero<p_stall::STALL_UNPACK | p_stall::STALL_SYNC>(semaphore::MATH_DONE);
    t6_semaphore_get<p_stall::NONE>(semaphore::MATH_DONE);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    ckernel::ckernel_template::run();
    t6_semaphore_wait_on_max<p_stall::STALL_SYNC>(semaphore::UNPACK_TO_DEST);
    t6_semaphore_post<p_stall::UNPACK0>(semaphore::UNPACK_TO_DEST);
    t6_semaphore_get<p_stall::NONE>(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}
}  // namespace q_u2d
#endif

#ifdef TRISC_MATH
namespace dsa_entry {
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

#ifdef RAPIDTT_KVFMT
sfpi_inline vFloat e2m1_direct(vFloat a) {
    vFloat q = 0.f;
    v_if (a > 0.25f)  { q = 0.5f; } v_endif;
    v_if (a >= 0.75f) { q = 1.0f; } v_endif;
    v_if (a > 1.25f)  { q = 1.5f; } v_endif;
    v_if (a >= 1.75f) { q = 2.0f; } v_endif;
    v_if (a > 2.5f)   { q = 3.0f; } v_endif;
    v_if (a >= 3.5f)  { q = 4.0f; } v_endif;
    v_if (a > 5.0f)   { q = 6.0f; } v_endif;
    return q;
}

inline void mx_fp4_bands_fast() {
    using namespace kv_formats;
    constexpr uint32_t bands = 2u * heads;
#pragma GCC unroll 1
    for (uint32_t i = 0; i < 2u * bands; i += 2u) {
        const vFloat x0 = bf16(ld(i));
        const vFloat x1 = bf16(ld(i + 1u));
        st(32, x0);
        st(33, x1);
        vFloat amax = pair_amax(row_amax(x0, x1));
        amax = sfpi::max(amax, 6.f * 0x1p-126f);
        const vInt k = e8m0<false>(amax);
        const vFloat sc = sfpi::as<vFloat>(k << 23);
        const vFloat inv = sfpi::as<vFloat>((vInt(254) - k) << 23);
        st(34, sc);
        st(35, inv);

        const vFloat bx0 = ld(32);
        const vFloat q0 = e2m1_direct(sfpi::abs(bx0 * ld(35)));
        st(i, sfpi::copysgn(q0 * ld(34), bx0));

        const vFloat bx1 = ld(33);
        const vFloat q1 = e2m1_direct(sfpi::abs(bx1 * ld(35)));
        st(i + 1u, sfpi::copysgn(q1 * ld(34), bx1));
    }
}
#endif

inline void rotate_heads() {
    _llk_math_eltwise_sfpu_start_(0);
    const vFloat c = load(phase_at / 32u), s = load(phase_at / 32u + 1u);
#pragma GCC unroll 4
    for (uint32_t h = 0; h < heads; ++h) {
        const uint32_t at = 4u * h + 2u;
        const vFloat x = load(at), y = load(at + 1u);
        store(at, x * c - y * s);
        store(at + 1u, x * s + y * c);
    }
#ifdef RAPIDTT_KVFMT
    mx_fp4_bands_fast();
#endif
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace dsa_entry
#endif

void kernel_main() {
    const uint32_t tasks = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 16);
#ifdef RAPIDTT_INDEX_FIRST
    cb_wait_front(9, 1);
    const uint32_t live = read_tile_value(9, 0, 0);
    cb_pop_front(9, 1);
    if (!live) return;
#endif
    if (!tasks) return;
    copy_init(0);
    mul_binary_tile_init();
    UNPACK((q_u2d::begin()));
    for (uint32_t i = 0; i < tasks; ++i) {
        cb_wait_front(0, 1);
        tile_regs_acquire();
        MATH((dsa_entry::u2d_math_release()));
        UNPACK((q_u2d::unpack_tile0()));
        UNPACK((ckernel::unpacker::wait_for_idle()));
        cb_pop_front(0, 1);
        MATH((dsa_entry::u2d_math_wait()));
        MATH((dsa_entry::rotate_heads()));
        tile_regs_commit();
        UNPACK((q_u2d::flip_bank()));
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
    UNPACK((q_u2d::end()));
}
#else
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "v41_compressor.hpp"
#ifdef RAPIDTT_KVFMT
#include "v41_kv_formats.hpp"
#endif

#ifdef TRISC_MATH
namespace dsa_entry {
inline void rotate_heads() {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 4
    for (uint32_t h = 0; h < heads; ++h) rope(4*h+2, 4*h+2);
#ifdef RAPIDTT_KVFMT
    // kv_formats: model.py of the release quantizes the rotated index query, fp4_act_quant(q, 32).
    kv_formats::mx_bands<false>(0, 2*heads, 32);
#endif
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace dsa_entry
#endif

void kernel_main() {
    const uint32_t tasks = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 16);
#ifdef RAPIDTT_INDEX_FIRST
    cb_wait_front(9, 1);
    const uint32_t live = read_tile_value(9, 0, 0);
    cb_pop_front(9, 1);
    if (!live) return;
#endif
    copy_init(0);
    mul_binary_tile_init();
    for (uint32_t i = 0; i < tasks; ++i) {
        cb_wait_front(0, 1);
        tile_regs_acquire();
        copy_tile(0, 0, 0);
        cb_pop_front(0, 1);
        MATH((dsa_entry::rotate_heads()));
        tile_regs_commit();
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
}
#endif
