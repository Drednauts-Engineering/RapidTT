#pragma once
#include "api/compute/matmul.h"
#define RAPIDTT_BFP_PHASE 2
#include "hifi2.hpp"
#include "nn_throttle.hpp"

// Weights in BFP, which the FPU multiplies with as they are. The compute kernel of the experts asks this of every format of weights: some
// take more than one product, or have to be made ready first.
//
// The FPU multiplies 5 bits of a weight with 7 bits of an input at a time. BFP8 has more than 5, so it takes all four combinations of
// the upper and lower parts. BFP4 has none in the lower part: two combinations are exact.
#ifdef TRISC_MATH
// Clocks of the FPU for a phase with a tile of the inputs, which can have fewer rows than 32
inline uint32_t tile_clocks(uint32_t in) { return get_operand_tile_r_dim(get_operand_id(in))/2; }
#endif

template <bool lower, uint32_t transpose = 0>
struct Weights {
    static constexpr uint32_t per = 1;                  // tiles of DST for one of the output
    static constexpr uint32_t used(uint32_t cb) { return cb; }                          // the buffer that the FPU takes the weights from
    static constexpr uint32_t turned = transpose;               // 1 if the tiles are stored transposed
    static constexpr bool upper = false;                // whether the products leave out the lower part of the inputs

    // Before the products with the tiles [first, first+tiles) of a unit, outside of DST. They have to be waited for here if they are changed.
    static ALWI void prepare(uint32_t cb, uint32_t first, uint32_t tiles) {}
    static ALWI void start(uint32_t in, uint32_t cb, uint32_t outs) {
        if constexpr (lower) {
            matmul_block_init(in, cb, turned, outs);
        } else {
            UNPACK((llk_unpack_AB_matmul_init(in, cb, turned, outs)));
            MATH((llk_math_matmul_init<ckernel::MathFidelity::HiFi2, MM_THROTTLE>(in, cb, turned, outs)));
            MATH((bfp_second_phase()));
        }
    }
    // DST[to, to+outs) += in[first, first+steps) x cb[tile, tile+outs), then the next row of weights, `stride` tiles further...
    static ALWI void times(uint32_t in, uint32_t first, uint32_t cb, uint32_t tile, uint32_t outs, uint32_t steps, uint32_t stride, uint32_t to = 0) {
        if constexpr (lower) {
            matmul_block_k(in, cb, first, tile, to, turned, outs, 1, 1, steps, stride);
        } else {
            UNPACK(({ for (uint32_t k = 0; k < steps; ++k) llk_unpack_AB_matmul(in, cb, first+k, tile+k*stride, outs, 1, 1); }));
            MATH((llk_math_matmul<ckernel::MathFidelity::HiFi2, MM_THROTTLE>(to, outs, 1, steps)));
            MATH((obey_throttle(2*tile_clocks(in)*outs*steps)));
        }
    }
    // After the last product, inside of DST: now DST[0, outs) are the outputs.
    static ALWI void finish(uint32_t outs) {}
};
using Bfp = Weights<true>;
using Bfp4 = Weights<false>;

#if NN_UP_TILE == 320 && defined(TRISC_UNPACK)
// TT-NN has no BFP2_b. The same BFP4_b buffer hands over both matrices. Only while multiplying with up does SrcA see 320-byte tiles.
inline void up2(uint32_t cb) {
    const auto id = get_operand_id(cb);
    get_local_cb_interface(id).fifo_page_size = 320/16;
    _llk_unpack_reconfig_data_format_srca_impl_<DST_ACCUM_MODE, p_dim_stride_target::IGNORE, false>(
        15u, 15u, 320/16, get_operand_face_r_dim(id), get_operand_num_faces(id));
    llk_unpack_reconfig_tile_shape_srca(cb);
}
#endif

// The same without the lower part of the inputs, in half of the time. Of an input in BF16 that is the last of 8 bits. So a product is off by
// .3 % at random, which is little next to the rounding of the weights, and on the average it is as much too small: `made_up` in
// nn_experts_math.hpp. turned: 1 if the tiles are stored transposed
template <bool lower, uint32_t turned = 0>
struct WeightsTimesUpper : Weights<lower> {
    static constexpr bool upper = true;
    static constexpr auto fidelity = lower ? ckernel::MathFidelity::HiFi2 : ckernel::MathFidelity::LoFi;
    static ALWI void start(uint32_t in, uint32_t cb, uint32_t outs) {
        UNPACK((llk_unpack_AB_matmul_init(in, cb, turned, outs)));
        MATH((llk_math_matmul_init<fidelity, MM_THROTTLE>(in, cb, turned, outs)));
    }
    static ALWI void times(uint32_t in, uint32_t first, uint32_t cb, uint32_t tile, uint32_t outs, uint32_t steps, uint32_t stride, uint32_t to = 0) {
        UNPACK(({ for (uint32_t k = 0; k < steps; ++k) llk_unpack_AB_matmul(in, cb, first+k, tile+k*stride, outs, 1, 1); }));
        MATH((llk_math_matmul<fidelity, MM_THROTTLE>(to, outs, 1, steps)));
        MATH((obey_throttle((1+lower)*tile_clocks(in)*outs*steps)));
    }
};

// These by the numbers that nn/moe.py gives the formats. A chunk has much more to compute than a step for the weights that it reads.
template <uint32_t kind> struct OfKind;
template <> struct OfKind<0> { using Format = WeightsTimesUpper<true>; };
template <> struct OfKind<2> { using Format = WeightsTimesUpper<false>; };
template <uint32_t kind> using TimesUpper = typename OfKind<kind>::Format;
