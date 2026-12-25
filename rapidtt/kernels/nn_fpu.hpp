#pragma once
// The products of nn_dense_compute.cpp and nn_chunk_compute.cpp: a row of tiles of x with the weights of up to 8 columns.
//
// The FPU multiplies 5 bits of a weight with 7 bits of x at a time: the upper ones of both in phase 0, the lower ones of the weight in phase 1, those of
// x in phase 2, and those of both in phase 3. BFP4 has no lower ones, so 0 and 2 are all of them: with NN_SKIP the second phase of HiFi2 is phase 2, and
// the product is that of HiFi4, to the bit.
#include "api/compute/matmul.h"
#include "nn_throttle.hpp"

namespace fpu {
// tall: tiles of 32 rows. Only with these one run of the FPU can go through all columns.
template <bool tall>
ALWI void init(uint32_t x, uint32_t w, uint32_t columns, uint32_t steps) {
    matmul_block_init<tall>(x, w, 0, columns, 1, steps);
#if NN_SKIP
    MATH((addr_mod_t {.srca = {.incr = 0, .clr = 1, .cr = 1}, .srcb = {.incr = 0, .clr = 1, .cr = 1}, .dest = {.incr = 0, .clr = !tall, .cr = 1},
                      .fidelity = {.incr = 2, .clr = 0}}.set(ADDR_MOD_5)));
#endif
}

// `steps` inputs of a row of x, to the tiles of DST from `to` on. If a card takes more power than it may at its lowest clock, too, its firmware asks the
// kernels with an odd number in L1 to do a third of the products. matmul_block() of TT-Metal begins anew then, with all phases. Like that, this leaves
// the small tiles alone.
template <bool tall>
ALWI void products(uint32_t to, uint32_t columns, uint32_t steps) {
    MATH((llk_math_matmul<MATH_FIDELITY, MM_THROTTLE, tall>(to, columns, 1, steps)));
    MATH(({ if (tall) obey_throttle(16*(MATH_FIDELITY == MathFidelity::LoFi ? 1 : to_underlying(MATH_FIDELITY))*steps*columns); }));
}

#ifdef TRISC_UNPACK
// TT-NN has no BFP2_b. Buffers with such tiles say that they have BFP4_b, in pages of 320 bytes, and this says what SrcA gets from them. Any other reconfiguration of SrcA ends it.
inline void two_bits(uint32_t cb) {
    const auto id = get_operand_id(cb);
    _llk_unpack_reconfig_data_format_srca_impl_<DST_ACCUM_MODE, p_dim_stride_target::IGNORE, false>(15u, 15u, 320/16, get_operand_face_r_dim(id), get_operand_num_faces(id));
    llk_unpack_reconfig_tile_shape_srca(cb);
}
#endif
}  // namespace fpu
