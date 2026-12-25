#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "nn_conv.hpp"
#include "nn_mark.hpp"

// Every row times its kernel, and the row before it times another one.
using namespace conv;

#ifdef TRISC_MATH
namespace {
using namespace line;

// DST tiles 0..: the rows, 2..: those before them, 4 and 5: the changes, 6..: the kernels without them. The result goes to 0...
// column: that of the changes for the first group, of the 16 on the left. It is even.
inline void convolve(uint32_t column) {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 8
    for (uint32_t g = 0; g < groups; ++g)
#pragma GCC unroll 4
        for (uint32_t half = 0; half < 2*each; ++half) {
            const uint32_t e = half/2, right = half%2;
            vFloat own = load(at(4, g, right)), other = load(at(5, g, right));
            only(own, other, column/2+e);
#pragma GCC unroll 2
            for (uint32_t odd = 0; odd < 2; ++odd) {
                const uint32_t k = 2*right+odd;
                vFloat a = load(at(6+e, 0, k))+own, b = load(at(6+e, 1, k))+other;
                a = a*load(at(e, g, k));
                b = b*load(at(2+e, g, k))+a;
                store(at(e, g, k), b);
            }
        }
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace
#endif

namespace {
inline void copy_from(uint32_t cb, uint32_t n, uint32_t dst) {
    cb_wait_front(cb, n);
    copy_init(cb);
    for (uint32_t t = 0; t < n; ++t) copy_tile(cb, t, dst+t);
}
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(cb_x, cb_out);                // all buffers are in BF16
    MATH((_llk_math_eltwise_unary_sfpu_init_once_()));
    tile_regs_acquire();
    copy_from(cb_x, each, 0);
    copy_from(cb_before, each, 2);
    copy_from(cb_change, 2, 4);
    UNPACK((get_local_cb_interface(cb_base).fifo_rd_ptr = get_common_arg_val<uint32_t>(0) >> cb_addr_shift));
    copy_tile(cb_base, 0, 6);
    nn::mark(1);
    MATH((line::spread<each>(6)));
    MATH((convolve((NN_WIDE*get_absolute_logical_y()+get_absolute_logical_x())*each*2%16)));
    tile_regs_commit();
    cb_reserve_back(cb_out, each);
    tile_regs_wait();
    for (uint32_t e = 0; e < each; ++e) pack_tile(e, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, each);
    nn::mark(2);
}
