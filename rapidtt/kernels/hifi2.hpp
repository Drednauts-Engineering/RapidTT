#pragma once

// Blackhole's matmul(in0=X, in1=W) has X in SrcB and W in SrcA. HiFi2 of the LLK runs the phases 0 and 1: B_hi*A_hi, then B_hi*A_lo. Weights in BFP2 and BFP4
// have no A_lo. So the fidelity goes on by TWO after a phase here, with the same MOP of two rounds and the same resets for each tile: the phases 0 and 2 have
// the low part of X instead.
// row_mop: the products were set up with the MOP of the LLK that takes a row of tiles. Between two phases it goes back to the DST of the same tile.
#if defined(TRISC_MATH) && (RAPIDTT_BFP_PHASE == 2 || (defined(EP_FAST) && (EP_FAST & 65536) && EXPERT_SWIZZLED))
template <bool row_mop = false>
inline void bfp_second_phase() {
    static_assert(MM_THROTTLE == 0 && DST_ACCUM_MODE);
    ckernel::addr_mod_t {
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 0, .clr = !row_mop, .cr = 1},
        .fidelity = {.incr = 2, .clr = 0},
    }.set(ckernel::ADDR_MOD_5);
}
#endif
