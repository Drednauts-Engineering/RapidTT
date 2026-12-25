#include "nn_tiles.hpp"
#include "api/compute/eltwise_binary.h"
#include "nn_vectors.hpp"
#include "nn_ngrams_math.hpp"
#include "nn_ngrams_chunk.hpp"

// The gates of the rows, and gate times value with the size that the convolution wants.
using namespace ngrams_chunk;

#ifdef TRISC_MATH
namespace {
using sfpi::vFloat;
using vectors::at, vectors::load, vectors::store;

// The sums begin with this: the SFPU does not see that the packer has left DST empty.
inline void clear() {
    for (uint32_t t = 4; t < 8; ++t) {
        vectors::begin_vectors(t);
#pragma GCC unroll 32
        for (uint32_t i = 0; i < 32; ++i) store(0, i, 0.f);
    }
    vectors::end_vectors();
}

// DST tile 0: stream s in the columns of a place, 1: its key, 2 and 3: the scales of the norms of the key and of the stream, in the rows 4s..4s+3.
// Added to the vectors s of the tiles 4, 5 and 6: h h, key key, and h key with both scales. A lane has the sum of its columns of all places.
template<uint32_t s>
inline void add_products() {
    vectors::begin_vectors();
#pragma GCC unroll 8
    for (uint32_t g = 0; g < 8; ++g) {
        vFloat hh = load(4, at(g, s)), kk = load(5, at(g, s)), hk = load(6, at(g, s));
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) {
            const vFloat h = load(0, at(g, k)), key = load(1, at(g, k));
            hh = h*h+hh;
            kk = key*key+kk;
            const vFloat x = h*load(3, at(s, k));
            hk = key*load(2, at(s, k))*x+hk;
        }
        store(4, at(g, s), hh), store(5, at(g, s), kk), store(6, at(g, s), hk);
    }
    vectors::end_vectors();
}

// DST tile 0: the value. Its squares are added to the first vectors of tile 7.
inline void add_squares() {
    vectors::by_rows(0, 8, [](uint32_t) {
        vFloat x = load(7, at(0, 0));
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) {
            const vFloat v = load(0, at(0, k));
            x = v*v+x;
        }
        store(7, at(0, 0), x);
    });
}

// The tiles 4 to 7 become tile 0 as nn_ngrams_math.hpp has it.
inline void gather() {
    vectors::by_rows(0, 8, [](uint32_t) {
#pragma GCC unroll 4
        for (uint32_t i = 0; i < 3; ++i) {
            vFloat all = sfpu_rows::across(load(4+i, at(0, 0)));
            sfpu_rows::put<1>(all, sfpu_rows::across(load(4+i, at(0, 1))));
            sfpu_rows::put<2>(all, sfpu_rows::across(load(4+i, at(0, 2))));
            sfpu_rows::put<3>(all, sfpu_rows::across(load(4+i, at(0, 3))));
            store(0, at(0, i), all);
        }
        store(0, at(0, 3), sfpu_rows::across(load(7, at(0, 0))));
    });
}
}  // namespace
#endif

namespace {
uint32_t places, tiles_of_row;

// The part of the sums of a row that this core has
inline void sum() {
    cb_wait_front(cb_h, tiles_of_row), cb_wait_front(cb_key, tiles_of_row), cb_wait_front(cb_value, places), cb_wait_front(cb_scales, 3*places);
    cb_reserve_back(cb_part, 1);
    tile_regs_acquire();
    MATH((clear()));
    for (uint32_t c = 0; c < places; ++c) {
        tiles::copy(cb_value, c, 0, 1);
        MATH((add_squares()));
        tiles::copy(cb_scales, 3*c, 2, 2);
        for (uint32_t s = 0; s < streams; ++s) {
            tiles::copy(cb_h, streams*c+s, 0, 1);
            tiles::copy(cb_key, streams*c+s, 1, 1);
            if (s == 0) MATH((add_products<0>()));
            else if (s == 1) MATH((add_products<1>()));
            else if (s == 2) MATH((add_products<2>()));
            else MATH((add_products<3>()));
        }
    }
    MATH((gather()));
    tiles::pack(cb_part, 0, 1);
    cb_push_back(cb_part, 1);
}

// The first core of a line: the gates of a row
inline void add_up() {
    const auto number = [](uint32_t i) { return __builtin_bit_cast(float, get_common_arg_val<uint32_t>(i)); };
    cb_wait_front(cb_shares, wide);
    cb_reserve_back(cb_result, 1);
    tile_regs_acquire();
    if constexpr (wide%2) tiles::copy(cb_shares, 0, 0, 1);
    reconfig_data_format(cb_shares, cb_shares);
    add_init(cb_shares, cb_shares, true);
    for (uint32_t i = wide%2; i < wide; i += 2) add_tiles(cb_shares, cb_shares, i, i+1, 0);
    ngrams::sums_to_factors(number(0), number(1), number(2));
    tiles::pack(cb_result, 0, 1);
    cb_push_back(cb_result, 1), cb_pop_front(cb_shares, wide);
}

// Gate times value, normed
inline void norm() {
    cb_wait_front(cb_factors, 1);
    cb_reserve_back(cb_normed, tiles_of_row);
    for (uint32_t c = 0; c < places; ++c) {
        tile_regs_acquire();
        tiles::copy(cb_value, c, 0, 1);
        tiles::copy(cb_factors, 0, 1, 1);
        tiles::copy(cb_scales, 3*c+2, 2, 1);
        MATH((sfpu_rows::begin(), ngrams::norm<0>(), ngrams::norm<1>(), ngrams::norm<2>(), ngrams::norm<3>(), sfpu_rows::end()));
        tiles::pack(cb_normed, streams*c, streams, 3);
    }
    cb_push_back(cb_normed, tiles_of_row);
}
}  // namespace

void kernel_main() {
    const uint32_t column = get_arg_val<uint32_t>(1);
    places = first_place(column+1)-first_place(column), tiles_of_row = streams*places;
    compute_kernel_hw_startup(cb_h, cb_h, cb_normed);
    rsqrt_tile_init();
    cb_wait_front(cb_rows, 1);
    const uint32_t rows = read_tile_value(cb_rows, 0, 0);
    for (uint32_t t = 0; t < rows; ++t) {
        sum();
        if (column == 0) add_up();
        norm();
        cb_pop_front(cb_h, tiles_of_row), cb_pop_front(cb_key, tiles_of_row), cb_pop_front(cb_value, places), cb_pop_front(cb_factors, 1);
    }
}
