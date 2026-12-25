#pragma once
// Tiles from buffers to DST and back, for the compute kernels of the chunks of nn/. Every function says its formats: it does not count on the one before.
#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

namespace tiles {
inline void copy(uint32_t cb, uint32_t from, uint32_t to, uint32_t n) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    for (uint32_t t = 0; t < n; ++t) copy_tile(cb, from+t, to+t);
}

// The DST tiles first..first+n-1 go to these places of a buffer, and the next section can begin.
inline void pack(uint32_t cb, uint32_t to, uint32_t n, uint32_t first = 0) {
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb);
    for (uint32_t t = 0; t < n; ++t) pack_tile<true>(first+t, cb, to+t);
    tile_regs_release();
}

// The DST tiles 0..across-1 get the row x.. of `inner` tiles times the matrix [inner, across] from `matrix` on, on top of what is there. The matrix goes
// to SrcA. The products have the fidelity of the kernel. stride: from a row of the matrix to the next, if there are more columns of it
inline void product(uint32_t xs, uint32_t x, uint32_t matrices, uint32_t matrix, uint32_t across, uint32_t inner, uint32_t stride = 0) {
    reconfig_data_format(matrices, xs);
    matmul_block_init<true>(xs, matrices, false, across, 1, inner);
    matmul_block_k<true>(xs, matrices, x, matrix, 0, false, across, 1, inner, inner, stride ? stride : across);
}

// The next products are a times b, tile by tile, on top of what is in DST. across: b has a row or a column for all of them. r: which row
template<MathFidelity fidelity, BroadcastType across = BroadcastType::NONE>
inline void times(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, across, fidelity>(a, b, true)));
    UNPACK((llk_unpack_AB_init<across>(a, b)));
}
template<MathFidelity fidelity, BroadcastType across = BroadcastType::NONE>
inline void multiply(uint32_t a, uint32_t b, uint32_t i, uint32_t j, uint32_t to, uint32_t r = 0) {
    MATH((llk_math_eltwise_binary<EltwiseBinaryType::ELWMUL, across, DST_ACCUM_MODE, fidelity, EltwiseBinaryReuseDestType::NONE>(a, b, to, true)));
    UNPACK((llk_unpack_AB<across>(a, b, i, j, r)));
}
}  // namespace tiles
