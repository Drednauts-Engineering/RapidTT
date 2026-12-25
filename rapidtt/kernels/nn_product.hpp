#pragma once
// A row of tiles times a matrix of up to four columns, added up in DST, with a fidelity for each product and not one for the whole kernel.
//
// matmul_block() has the RISC-V tell the unpackers for every input where it and its weights are, and five instructions move the address of the
// weights on for each tile. That is longer than the FPU needs for a product. Here both stand one behind the other in L1, one instruction adds to an
// address (as in nn_chunk_compute.cpp), and a run of up to 16 inputs needs one word from the RISC-V. The FPU gets all columns of an input with one macro
// (row_mop of TT-Metal).
//
// LoFi sees five bits of the matrix, the first one counted, and seven of the row. HiFi2 sees all bits of a matrix in BFP8, and seven of the row, too.
#include "api/compute/matmul.h"
#include "nn_throttle.hpp"

namespace product {
#ifdef TRISC_UNPACK
template <uint32_t columns>
constexpr uint32_t length = 2+3*columns;                // instructions for an input

template <uint32_t columns, uint32_t x_base, uint32_t m_base>
inline void record() {
    TTI_UNPACR(SrcB, 0, 0, 0, 0, 1 /*Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    TTI_CFGSHIFTMASK(1, 3, 32-1, 0, 1, x_base);
#pragma GCC unroll 4
    for (uint32_t c = 1; c < columns; ++c) {
        TTI_UNPACR(SrcA, 0, 0, 0, 0, 1 /*Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_CFGSHIFTMASK(1, 3, 32-1, 0, 0, m_base);
        TTI_NOP;                                        // it takes two clocks
    }
    TTI_UNPACR(SrcA, 0, 0, 0, 0, 1 /*Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    TTI_CFGSHIFTMASK(1, 3, 32-1, 0, 2, m_base);
    TTI_NOP;
}

// What the instructions behind this one add to an address. Those before it may still run: a write of the RISC-V would change it for them, too.
template <uint32_t scratch>
inline void step(uint32_t size) {
    TT_SETDMAREG(0, LOWER_HALFWORD(size), 0, LO_16(p_gpr_unpack::TMP0));
    TT_SETDMAREG(0, UPPER_HALFWORD(size), 0, HI_16(p_gpr_unpack::TMP0));
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
    TTI_WRCFG(p_gpr_unpack::TMP0, 0, scratch);
    TTI_NOP;                                            // it takes two clocks
}
#endif

// x: the buffer of the row, m: that of the matrix, which goes to SrcA. turned: every tile of it stands transposed. stride: tiles from one input of m
// to the next, apart: from one column to the next.
template <MathFidelity F, uint32_t columns>
inline void begin(uint32_t x, uint32_t m, bool turned = false, uint32_t stride = columns, uint32_t apart = 1) {
    UNPACK((llk_unpack_AB_matmul_init(x, m, turned, columns, 1, 1)));
    MATH((llk_math_matmul_init<F, MM_THROTTLE, true>(x, m, turned, columns, 1)));
#ifdef TRISC_UNPACK
    const uint32_t size = get_local_cb_interface(m).fifo_page_size;
    step<SCRATCH_SEC0_val_ADDR32>(apart*size);
    step<SCRATCH_SEC1_val_ADDR32>(get_local_cb_interface(x).fifo_page_size);
    step<SCRATCH_SEC2_val_ADDR32>((stride-(columns-1)*apart)*size);
    constexpr uint32_t n = length<columns>;
    load_replay_buf(0, 2*n, [] {                        // for each context
        record<columns, THCON_SEC1_REG3_Base_address_ADDR32, THCON_SEC0_REG3_Base_address_ADDR32>();
        record<columns, THCON_SEC1_REG3_Base_cntx1_address_ADDR32, THCON_SEC0_REG3_Base_cntx1_address_ADDR32>();
    });
    ckernel_unpack_template(false, false, TT_OP_REPLAY(0, n, 0, 0), 0, 0, 0, TT_OP_REPLAY(n, n, 0, 0), 0, 0).program();
#endif
}

// DST tiles to..to+columns-1 += x[at..at+inputs) @ m. first: the tile of m for the first input. inputs: 16 at most
template <MathFidelity F, uint32_t columns>
inline void add(uint32_t x, uint32_t m, uint32_t at, uint32_t first, uint32_t inputs, uint32_t to = 0) {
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
#ifdef TRISC_MATH
    llk_math_matmul<F, MM_THROTTLE, true>(to, columns, 1, inputs);
    // If a card takes more current than it may at its lowest clock, too, its firmware asks the kernels with an odd number in L1 to do a third of the
    // products, as matmul_block() of TT-Metal does then.
    constexpr uint32_t phases = F == MathFidelity::LoFi ? 1 : to_underlying(F);
    obey_throttle(16*phases*columns*inputs);
#endif
}
}  // namespace product
