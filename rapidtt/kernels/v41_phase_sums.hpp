#pragma once
// The products of matmul_tiles() with a sum of its own for every phase of the fidelity, behind each other in DST, and in the end their sum.
//
// The FPU adds to what it has added before, and waits until that is there: about six clocks. A tile of eight rows or fewer has only two places in DST, for the two halves of the columns, and all
// phases and both halves of the inputs go there. So a product of four phases took 50 clocks and one of two 25, of which 16 and 8 are its instructions (job products-knock). With sums apart, and
// the phases ahead of the other half of the inputs, it is eight or four instructions until one comes back to a place: then the unpackers decide, with 17 to 19 clocks.
//
// The order of what is added to a sum does not depend on the number of rows, so a row has the same words in any step. Taller tiles have enough places, and keep the instructions of LLK.
#include "api/compute/matmul.h"

namespace sums {
// Tiles of DST for one product. A short tile leaves the lower half of its own free, and there stands the sum of the next phase.
template <uint32_t rows, uint32_t phases>
constexpr uint32_t tiles = rows < 16 ? (phases+1)/2 : phases;

#ifdef TRISC_MATH
// Behind matmul_init(x, m, turned). turned: the tiles of the matrix stand transposed. more: what a phase adds to the number of the one before it (hifi2.hpp)
template <uint32_t rows, uint32_t phases, uint32_t more, bool turned = true>
inline void begin() {
    using namespace ckernel;
    static_assert(tiles<rows, phases> <= 4);
    static_assert(MM_THROTTLE == 0 && DST_ACCUM_MODE && phases <= 4);
    if constexpr (rows < 16) {
        constexpr uint32_t columns = turned ? 32 : 16, inputs = turned ? 16 : 32;       // from one face of SrcA to that with the others
        addr_mod_t{.srca = {.incr = columns}, .srcb = {.incr = 0}, .dest = {.incr = 16}}.set(ADDR_MOD_0);                                        // the other columns
        addr_mod_t{.srca = {.incr = 0, .clr = 0, .cr = 1}, .srcb = {.incr = 0}, .dest = {.incr = 16}, .fidelity = {.incr = more, .clr = 0}}
            .set(ADDR_MOD_1);                                                                                                                   // the next phase
        addr_mod_t{.srca = {.incr = inputs, .clr = 0, .cr = 1}, .srcb = {.incr = 16}, .dest = {.incr = 0, .clr = 1}, .fidelity = {.incr = 0, .clr = 1}}
            .set(ADDR_MOD_2);                                                                                                                   // the other inputs
        addr_mod_t{.srca = {.incr = 0, .clr = 1, .cr = 1}, .srcb = {.incr = 0, .clr = 1, .cr = 1}, .dest = {.incr = 0, .clr = 1, .cr = 1},
                   .fidelity = {.incr = 0, .clr = 1}}.set(ADDR_MOD_4);                                                                          // the next tile
        load_replay_buf(math::replay_buf_offset, 4*phases, [] {
#pragma GCC unroll 2
            for (uint32_t half = 0; half < 2; ++half) {
#pragma GCC unroll 4
                for (uint32_t p = 0; p < phases; ++p) {
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
                    if (p+1 < phases) TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
                    else if (!half) TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);
                    else TTI_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_4, 0);
                }
            }
        });
    } else {
        // The last instruction of a phase, in the macro of LLK, goes on to the next tile of DST and not back to the same one.
        static_assert(phases == static_cast<uint32_t>(MATH_FIDELITY));
        addr_mod_t{.srca = {.incr = 0, .clr = 1, .cr = 1}, .srcb = {.incr = 0, .clr = 1, .cr = 1}, .dest = {.incr = 64, .clr = 0, .cr = 1},
                   .fidelity = {.incr = more, .clr = 0}}.set(ADDR_MOD_5);
    }
}

// To the sums from this tile of DST on, the next `tiles` that the unpackers bring
template <uint32_t rows, uint32_t phases>
inline void add(uint32_t to, uint32_t tiles) {
    if constexpr (rows < 16) {
        ckernel::math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(to);
        for (uint32_t k = 0; k < tiles; ++k) TTI_REPLAY(ckernel::math::replay_buf_offset, 4*phases, 0, 0);
    } else {
        for (uint32_t k = 0; k < tiles; ++k) llk_math_matmul<MATH_FIDELITY, MM_THROTTLE>(to);
    }
}

// Their sum, in FP32, to the first of the tiles
template <uint32_t rows, uint32_t phases>
inline void end(uint32_t tile) {
    constexpr uint32_t apart = rows < 16 ? 16 : 32;
    _llk_math_eltwise_sfpu_start_(tile);
#pragma GCC unroll 8
    for (uint32_t r = 0; r < rows; r += 4) {
#pragma GCC unroll 4
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t v = (r/16)*16 + (r%16)/2 + (i/2)*8 + i%2;                                // four rows and every other of 16 columns
            sfpi::vFloat sum = sfpi::dst_reg[v].mode<sfpi::DataLayout::F32>();
#pragma GCC unroll 4
            for (uint32_t p = 1; p < phases; ++p) sum = sum + sfpi::dst_reg[v+apart*p].mode<sfpi::DataLayout::F32>();
            sfpi::dst_reg[v].mode<sfpi::DataLayout::F32>() = sum;
        }
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif
}  // namespace sums
