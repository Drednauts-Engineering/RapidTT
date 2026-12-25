#pragma once
// matmul_tiles() for up to 16 inputs of a row at a time: the same products in the same order. With the weights in L1 the unpackers decide how long a product of the attention takes, and for
// matmul_tiles() the RISC-V tells them of every tile where it and its weights are. The tiles of both stand one behind the other in L1. So here one instruction adds to an address, and one word
// from the RISC-V is enough for all of them (as in nn_product.hpp, whose rows are whole tiles). Four to six clocks of a tile less: O_b of eight rows takes 9.3 us instead of 10.1.
#include "api/compute/matmul.h"

namespace run {
constexpr uint32_t MOST = 16;
#ifdef TRISC_UNPACK
// An input and its weights. part: the tile of the input has fewer than 16 rows, and two faces. The rest of SrcB is 0 then
template <bool part, uint32_t x_base, uint32_t m_base>
inline void record() {
    if constexpr (part) {
        TTI_UNPACR_NOP(SrcB, 0, 0, 0 /*Set Dvalid*/, 0, p_unpacr_nop::WAIT_LIKE_UNPACR, 0, 0, p_unpacr_nop::UNP_ZEROSRC);
        TTI_UNPACR(SrcB, 0b00010001, 0, 0, 0, 1 /*Set OvrdThreadId*/, 0 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_UNPACR(SrcB, 0b00010001, 0, 0, 0, 1 /*Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0101);      // back to the first face
    } else {
        TTI_UNPACR(SrcB, 0, 0, 0, 0, 1 /*Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    }
    TTI_CFGSHIFTMASK(1, 3, 32-1, 0, 1, x_base);
    TTI_UNPACR(SrcA, 0, 0, 0, 0, 1 /*Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    TTI_CFGSHIFTMASK(1, 3, 32-1, 0, 0, m_base);
    TTI_NOP;                                                    // it takes two clocks
}
template <uint32_t scratch>
inline void step(uint32_t size) {
    TT_SETDMAREG(0, LOWER_HALFWORD(size), 0, LO_16(p_gpr_unpack::TMP0));
    TT_SETDMAREG(0, UPPER_HALFWORD(size), 0, HI_16(p_gpr_unpack::TMP0));
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
    TTI_WRCFG(p_gpr_unpack::TMP0, 0, scratch);
    TTI_NOP;                                                    // it takes two clocks
}
#endif

// Behind matmul_init(x, m, turned), which says how the tiles are read. rows: of a tile of x
template <uint32_t rows>
inline void begin([[maybe_unused]] uint32_t x, [[maybe_unused]] uint32_t m) {
#ifdef TRISC_UNPACK
    constexpr bool part = rows < 16;
    constexpr uint32_t n = part ? 8 : 5;
    step<SCRATCH_SEC0_val_ADDR32>(get_local_cb_interface(m).fifo_page_size);
    step<SCRATCH_SEC1_val_ADDR32>(get_local_cb_interface(x).fifo_page_size);
    load_replay_buf(0, 2*n, [] {                                // for each context
        record<part, THCON_SEC1_REG3_Base_address_ADDR32, THCON_SEC0_REG3_Base_address_ADDR32>();
        record<part, THCON_SEC1_REG3_Base_cntx1_address_ADDR32, THCON_SEC0_REG3_Base_cntx1_address_ADDR32>();
    });
    ckernel_unpack_template(false, false, TT_OP_REPLAY(0, n, 0, 0), 0, 0, 0, TT_OP_REPLAY(n, n, 0, 0), 0, 0).program();
#endif
}

// x[at..at+inputs) and m[first..first+inputs) for as many products of the FPU. inputs: MOST at most
inline void tiles([[maybe_unused]] uint32_t x, [[maybe_unused]] uint32_t m, [[maybe_unused]] uint32_t at, [[maybe_unused]] uint32_t first, [[maybe_unused]] uint32_t inputs) {
#ifdef TRISC_UNPACK
    const auto& row = get_local_cb_interface(x);
    const auto& matrix = get_local_cb_interface(m);
    wait_for_next_context(2);
    _llk_unpack_configure_addresses_(matrix.fifo_rd_ptr-1+first*matrix.fifo_page_size, row.fifo_rd_ptr-1+at*row.fifo_page_size, get_cfg_pointer());
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    TT_MOP(0, inputs-1, unp_cfg_context ? 0xffff : 0);
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
#endif
}
}  // namespace run
