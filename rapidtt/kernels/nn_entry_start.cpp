#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "nn_entry.hpp"
#include "nn_sfpu.hpp"

// The streams that the draft layer begins with: what the matrix has made of each, and to all of them what the token gives (nn/entry.py). All
// of it is there when the program starts, in the memory of the lines. So nobody hands it over.
using namespace entry;

#ifdef TRISC_MATH
namespace {
using namespace sfpu_rows;

// DST tiles 0..: the products, `tokens`: the line of the tokens. The streams are made in the tiles from `to` on.
template<uint32_t tokens, uint32_t to>
inline void add() {
    begin();
#pragma GCC unroll 1
    for (uint32_t s = 0; s < streams; ++s)
#pragma GCC unroll 1
        for (uint32_t g = 0; g < height/4; ++g)
#pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k)
                store(to+s, at(k/2, g, k%2), load(tile_of(s), at(k/2, row_of(s, 4*g)/4, k%2))+load(tokens, at(k/2, g, k%2)));
    end();
}
}  // namespace
#endif

void kernel_main() {
    constexpr uint32_t to = height == 8 ? 2 : 0;
    compute_kernel_hw_startup(cb_sums, cb_start);
    tile_regs_acquire();
    for (uint32_t i = 0; i < tiles; ++i) {
        copy_from(cb_sums+i);
        copy_tile(cb_sums+i, 0, i);
    }
    copy_from(cb_tokens);
    copy_tile(cb_tokens, 0, tiles);
    MATH((add<tiles, to>()));
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t s = 0; s < streams; ++s) pack_tile<true>(to+s, cb_start, s);
    tile_regs_release();
}
