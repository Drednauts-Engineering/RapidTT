#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "nn_entry.hpp"
#include "nn_sfpu.hpp"

using namespace entry;

#ifdef TRISC_MATH
namespace {
using namespace sfpu_rows;

sfpi_inline vFloat rsqrt(vFloat x) { return ckernel::sfpu::_calculate_sqrt_body_<false, true>(x); }

// DST tiles 0..3: the streams, 4: 1/rms of each, which the last read has left (nn_gated.hpp, a quad), 5: the scale, that of stream s in the
// rows 4s..4s+3. The result is in the tiles of the output, from `to` on.
template<uint32_t to>
inline void norm() {
    begin();
#pragma GCC unroll 1
    for (uint32_t g = 0; g < height/4; ++g) {
        vFloat sum = 0.f;                               // of the means of the squares
#pragma GCC unroll 4
        for (uint32_t s = 0; s < streams; ++s) {
            const vFloat x = load(4, at(s/2, g, s%2)), rms = rsqrt(x*x);
            sum += rms*rms;
        }
        store(4, at(0, g, 0), rsqrt(sum*(1.f/streams)));
#pragma GCC unroll 1
        for (uint32_t s = 0; s < streams; ++s)
#pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k)
                store(to+tile_of(s), at(k/2, row_of(s, 4*g)/4, k%2),
                      load(s, at(k/2, g, k%2))*load(4, at(0, g, 0))*load(5, at(k/2, s, k%2)));
    }
    end();
}
}  // namespace
#endif

void kernel_main() {
    constexpr uint32_t to = height == 8 ? 6 : 0;
    compute_kernel_hw_startup(cb_state, cb_normed);
    cb_wait_front(cb_state, streams+1), cb_wait_front(cb_scale, 1);
    for (uint32_t i = 0; i < tiles; ++i) cb_reserve_back(cb_normed+i, 1);
    tile_regs_acquire();
    copy_from(cb_state);
    for (uint32_t i = 0; i <= streams; ++i) copy_tile(cb_state, i, i);
    copy_from(cb_scale);
    copy_tile(cb_scale, 0, 5);
    rsqrt_tile_init();
    MATH((norm<to>()));
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < tiles; ++i) pack_tile<true>(to+i, cb_normed+i, 0);
    tile_regs_release();
    for (uint32_t i = 0; i < tiles; ++i) cb_push_back(cb_normed+i, 1);
}
