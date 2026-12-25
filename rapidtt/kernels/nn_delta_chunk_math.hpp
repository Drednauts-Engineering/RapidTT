#pragma once
// What the compute kernels of a chunk of linear attention share.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/transpose.h"
#include "nn_vectors.hpp"
#include "nn_delta_chunk.hpp"

namespace delta {
#ifdef TRISC_MATH
using namespace vectors;

// The tile of decays has for every small row C_j in the even columns of its left half and b_j in the odd ones. In the right half are in the
// rows 0..3 and 4..7 the C_i of the columns 0..15 and 16..31, in 8..11 the C of the last row, in 16..23 the b_i as the C_i, and in the rows from 24 on
// the C of the last small row of each token.
sfpi_inline vFloat c_of_row(uint32_t tile, uint32_t g) { return load(tile, at(0, g, 0)); }
sfpi_inline vFloat b_of_row(uint32_t tile, uint32_t g) { return load(tile, at(0, g, 1)); }
sfpi_inline vFloat c_of_column(uint32_t tile, uint32_t k) { return load(tile, at(1, k/2, k%2)); }
sfpi_inline vFloat b_of_column(uint32_t tile, uint32_t k) { return load(tile, at(1, 4+k/2, k%2)); }
sfpi_inline vFloat c_of_token(uint32_t tile, uint32_t g) { return updates == 1 ? c_of_row(tile, g) : load(tile, at(1, 6+g, 0)); }
sfpi_inline vFloat last_c(uint32_t tile) { return load(tile, at(1, 2, 0)); }

// DST tiles 0..key-1: k, turned, key: the decays. They become W^T.
inline void share() {
#pragma GCC unroll 4
    for (uint32_t k = 0; k < 4; ++k) {
        begin_vectors();
        const vFloat w = fading(c_of_column(key, k)-last_c(key));
        const vInt half = half_b;
        for (uint32_t t = 0; t < key; ++t) {
            begin_vectors(t);
#pragma GCC unroll 8
            for (uint32_t g = 0; g < 8; ++g) store(0, at(g, k), nearest(load(0, at(g, k))*w, half));
        }
    }
    end_vectors();
}
#endif

// To tell the unpacker, the FPU and the packer what comes takes as long as the work itself. So what goes on as before does not say it: `more` tiles behind
// others of the same format, a product `again`, of the same formats and size, with nothing but the packer in between.
inline void more_tiles(uint32_t cb, uint32_t from, uint32_t to, uint32_t n) {
    for (uint32_t t = 0; t < n; ++t) copy_tile(cb, from+t, to+t);
}
inline void copy_tiles(uint32_t cb, uint32_t from, uint32_t to, uint32_t n) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    more_tiles(cb, from, to, n);
}

// To the DST tiles 0..across-1: a row of `inner` tiles of xs, from x on, times the matrix from `matrix` on. The matrix goes to SrcA.
template<bool again = false>
inline void product(uint32_t xs, uint32_t x, uint32_t matrices, uint32_t matrix, uint32_t across, uint32_t inner = 1) {
    if constexpr (!again) {
        reconfig_data_format(matrices, xs);
        matmul_block_init(xs, matrices, false, across, 1, inner);
    }
    for (uint32_t i = 0; i < inner; ++i) matmul_block(xs, matrices, x+i, matrix+i*across, 0, false, across, 1, inner);
}

// The DST tiles 0..n-1 go to a buffer, and the next section can begin.
inline void pack_tiles(uint32_t cb, uint32_t to, uint32_t n) {
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb);
    for (uint32_t t = 0; t < n; ++t) pack_tile<true>(t, cb, to+t);
    tile_regs_release();
}

// `key` tiles, from `first` on, are k. They become W^T.
inline void turn(uint32_t from, uint32_t first, uint32_t cb, uint32_t to) {
    tile_regs_acquire();
    reconfig_data_format_srca(from);
    transpose_init(from);
    for (uint32_t t = 0; t < key; ++t) transpose_tile(from, first+t, t);
    copy_tiles(cb_decays, 0, key, 1);
    MATH((share()));
    pack_tiles(cb, to, key);
}
}  // namespace delta
