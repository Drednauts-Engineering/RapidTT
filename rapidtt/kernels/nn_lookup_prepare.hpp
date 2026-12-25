#pragma once
#include "nn_lookup_math.hpp"

// Queries as the projections of a chunk have them: 32 rows of the chunk for one head, in n tiles beside each other.
namespace {
constexpr uint32_t groups = 8;                              // of four rows in a tile
}

#ifdef TRISC_MATH
namespace {
// DST tiles 0 and 1: the numbers that turn, each with the one at its place in the other tile. 2: cos, 3: sin
inline void turn() {
    vectors::by_rows(0, groups, [](uint32_t) {
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t place = at(0, k);
            const vFloat a = load(0, place), b = load(1, place), cos = load(2, place), sin = load(3, place);
            store(0, place, a*cos-b*sin);
            store(1, place, b*cos+a*sin);
        }
    });
}
}  // namespace
#endif

namespace {
// They are divided by the root of their mean square, scaled and turned. again: the next ones have the same rows. They come out one behind
// the other, or if there is `apart`, tile t goes to the place t*apart+place.
template <uint32_t n, uint32_t apart = 0>
inline void prepare(uint32_t raw, uint32_t scale, uint32_t turns, uint32_t inverse, uint32_t out, float eps, bool again = false,
                    uint32_t place = 0) {
    cb_wait_front(raw, n), cb_wait_front(scale, 1), cb_wait_front(turns, 2);
    pack_reconfig_data_format(inverse);
    copy_from(raw);
    tile_regs_acquire();
    for (uint32_t t = 0; t < n; ++t) copy_tile(raw, t, t);
    MATH((lengths<groups, n>(eps)));
    pack_to(inverse, 0, 1);
    pack_reconfig_data_format(inverse, out);
    cb_wait_front(inverse, 1);
    for (uint32_t first = 0, some = 2; first < n; first += some, some = n-2) {              // Two tiles turn.
        tile_regs_acquire();
        copy_from(raw);
        for (uint32_t i = 0; i < some; ++i) copy_tile(raw, first+i, i);
        copy_from(inverse);
        copy_tile(inverse, 0, 6);
        copy_from(scale);
        copy_tile(scale, 0, 7);
        if (!first) MATH((norm<groups, 2>(0)));
        else MATH((norm<groups, n-2>(2)));
        if (!first) {
            copy_from(turns);
            copy_tile(turns, 0, 2), copy_tile(turns, 1, 3);
            MATH((turn()));
        }
        if (!apart) {
            pack_to(out, 0, some);
            continue;
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < some; ++i) pack_tile<true>(i, out, (first+i)*apart+place);
        tile_regs_release();
    }
    cb_pop_front(raw, n), cb_pop_front(inverse, 1);
    if (!again) cb_pop_front(turns, 2);
}
}  // namespace
