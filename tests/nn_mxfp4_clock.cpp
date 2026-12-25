#include "api/compute/compute_kernel_hw_startup.h"
#include "nn_mark.hpp"
#include "nn_mxfp4.hpp"

// How long a core needs for the products of nn_mxfp4.hpp when all tiles are in L1, for tests/test_nn_mxfp4.py: NN_STEPS tiles of the inputs with NN_OUTS
// outputs, four times over. The processor of the FPU notes when it is done with the last ones, with the tiles that they need, and with the products.
namespace {
constexpr uint32_t X = 0, W = 1, B = 2, OUT = 16, steps = NN_STEPS, outs = NN_OUTS;
ALWI void wait(uint32_t cb, uint32_t n) { cb_wait_front(cb, n); }
using Format = Mxfp4<NN_ROWS, NN_ROWS, B, OUT, wait>;
inline void lap(uint32_t i) {
    MATH((ckernel::tensix_sync(), nn::mark(i)));
}
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(X, W, OUT);
    cb_wait_front(X, steps);
    cb_wait_front(W, steps*outs);
    cb_reserve_back(OUT, outs);
    for (uint32_t n = 0; n < 4; ++n) {
        lap(4*n);
        Format::prepare(W, 0, steps*outs);
        tile_regs_acquire();
        lap(4*n+1);
        Format::start(X, W, outs);
        Format::times(X, 0, W, 0, outs, steps, outs);
        lap(4*n+2);
        Format::finish(outs);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < outs; ++i) pack_tile<true>(i, OUT, i);
        tile_regs_release();
        lap(4*n+3);
    }
    cb_push_back(OUT, outs);
}
