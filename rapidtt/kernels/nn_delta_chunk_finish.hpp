#pragma once
// The end of the outputs of a block of linear attention: their norm and their gate.
#include "nn_delta_chunk_math.hpp"

namespace delta {
static_assert(NN_NORM_FIRST ? value <= 4 : value <= 2);

#ifdef TRISC_MATH
constexpr float eps = __builtin_bit_cast(float, static_cast<uint32_t>(NN_EPS));

// DST tiles 0..value-1: the outputs, value..: the gate, 2*value: the scale of the norm, that of tile t in the rows 4t..4t+3, if the gate
// does not have it. The RMS norm of the rows, and the gate, which comes first or last
inline void finish(uint32_t block) {
    by_rows(block*(tokens/4), tokens/4, [](uint32_t moved) {
        vFloat sum = 0.f;
#pragma GCC unroll 4
        for (uint32_t t = 0; t < value; ++t)
#pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) {
                vFloat x = load(t, at(0, k));
#if !NN_NORM_FIRST
                x *= load(value+t, at(0, k));
                store(t, at(0, k), x);
#endif
                sum = x*x+sum;
            }
        sum = inverse_root(across(sum)*(1.f/(32*value))+eps);
#pragma GCC unroll 4
        for (uint32_t t = 0; t < value; ++t)
#pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k)
#if NN_NORM_FIRST
                store(t, at(0, k), load(t, at(0, k))*sum*load(value+t, at(0, k)));
#else
                store(t, at(0, k), load(t, at(0, k))*sum*load(2*value, at(t, k)-moved));
#endif
    });
}
#endif

// The outputs are in the first DST tiles. gates: a buffer, the gates in it from tile `gate` on. Then they are what `out` takes.
inline void finish_block(uint32_t gates, uint32_t gate, uint32_t block) {
    cb_reserve_back(cb_result, value);
    copy_tiles(gates, gate, value, value);
#if !NN_NORM_FIRST
    copy_tiles(cb_norm, 0, 2*value, 1);
#endif
    MATH((finish(block)));
    pack_tiles(cb_result, 0, value);
    cb_push_back(cb_result, value);
}
}  // namespace delta
