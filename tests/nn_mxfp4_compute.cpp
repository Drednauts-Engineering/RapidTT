#include <type_traits>
#include "api/compute/compute_kernel_hw_startup.h"
#include "nn_mxfp4.hpp"

// Products of X with a matrix, for tests/test_nn_mxfp4.py: NN_UNITS blocks W, one below the other, each of NN_STEPS rows of NN_COLUMNS tiles. Their
// products are added up in L1. NN_WAY: 1 with Mxfp4, 2 with Mxfp4Whole. With 0 the tiles are transposed ones of any format, and the functions are those
// of TT-Metal.
namespace {
constexpr uint32_t X = 0, W = 1, B = 2, OUT = 16, steps = NN_STEPS, columns = NN_COLUMNS;

ALWI void wait(uint32_t cb, uint32_t n) { cb_wait_front(cb, n); }

struct Usual {
    static constexpr uint32_t per = 1;
    static ALWI void prepare(uint32_t cb, uint32_t first, uint32_t tiles) { wait(cb, first+tiles); }
    static ALWI void start(uint32_t in, uint32_t cb, uint32_t outs) { matmul_block_init(in, cb, 1, outs); }
    static ALWI void times(uint32_t in, uint32_t first, uint32_t cb, uint32_t tile, uint32_t outs, uint32_t steps, uint32_t stride) {
        matmul_block_k(in, cb, first, tile, 0, 1, outs, 1, 1, steps, stride);
    }
    static ALWI void finish(uint32_t outs) {}
};
using Exact = std::conditional_t<NN_WAY == 1, Mxfp4<NN_ROWS, NN_ROWS, B, OUT, wait>, Mxfp4Whole<B, OUT, wait>>;
using Format = std::conditional_t<NN_WAY != 0, Exact, Usual>;
}  // namespace

void kernel_main() {
    constexpr uint32_t outs = columns < 8/Format::per ? columns : 8/Format::per;
    compute_kernel_hw_startup<SrcOrder::Reverse>(X, W, OUT);
    cb_wait_front(X, NN_UNITS*steps);
    cb_reserve_back(OUT, columns);
    for (uint32_t u = 0; u < NN_UNITS; ++u) {
        pack_reconfig_l1_acc(0);
        Format::prepare(W, 0, steps*columns);
        Format::start(X, W, outs);
        pack_reconfig_l1_acc(u > 0);
        for (uint32_t c = 0; c < columns; c += outs) {
            tile_regs_acquire();
            Format::times(X, u*steps, W, c, outs, steps, columns);
            Format::finish(outs);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < outs; ++i) pack_tile<true>(i, OUT, c+i);
            tile_regs_release();
        }
        cb_pop_front(W, steps*columns);
    }
    cb_push_back(OUT, columns);
}
