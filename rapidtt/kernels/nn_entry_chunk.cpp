#include "nn_mark.hpp"
#include "nn_tiles.hpp"
#include "nn_vectors.hpp"
#include "nn_entry_chunk.hpp"

using namespace entry;

#ifdef TRISC_MATH
namespace {
using namespace vectors;
constexpr float eps = __builtin_bit_cast(float, static_cast<uint32_t>(NN_EPS));

// DST tiles 0..3: the squares of the streams, added up over the tiles of a row. Tile 0 gets 1/rms of the row in all of its columns.
inline void invert() {
    by_rows(0, 8, [](uint32_t) {
        vFloat sum = 0.f;
#pragma GCC unroll 4
        for (uint32_t s = 0; s < 4; ++s)
#pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) sum += load(s, at(0, k));
        sum = inverse_root(across(sum)*(1.f/(32*parts*streams))+eps);
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) store(0, at(0, k), sum);
    });
}

// DST tiles 4..7, times tile 0
inline void finish() {
    by_rows(0, 8, [](uint32_t) {
        const vFloat factor = load(0, at(0, 0));
#pragma GCC unroll 4
        for (uint32_t s = 4; s < 8; ++s)
#pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) store(s, at(0, k), load(s, at(0, k))*factor);
    });
}
}  // namespace
#endif

namespace {
constexpr MathFidelity elements = MathFidelity::HiFi3;                  // the fourth phase would add 2^-12 of a product

inline void write() {
    cb_wait_front(cb_take, pages);
    cb_reserve_back(cb_new, parts*streams);
    for (uint32_t b = 0; b < blocks; ++b) {
        cb_wait_front(cb_h, block*streams), cb_wait_front(cb_y, block);
        for (uint32_t i = 0; i < block*streams; i += 8) {
            tile_regs_acquire();
            tiles::copy(cb_h, i, 0, 8);
            tiles::times<elements, BroadcastType::COL>(cb_y, cb_take);
            for (uint32_t j = 0; j < 8; ++j) tiles::multiply<elements, BroadcastType::COL>(cb_y, cb_take, (i+j)/streams, j%streams, j);
            tiles::pack(cb_new, b*block*streams+i, 8);
        }
        cb_pop_front(cb_h, block*streams), cb_pop_front(cb_y, block);
    }
    cb_push_back(cb_new, parts*streams);
    cb_pop_front(cb_take, pages);
}

inline void sum() {
    cb_wait_front(cb_new, parts*streams);
    tile_regs_acquire();
    tiles::times<elements>(cb_new, cb_new);
    for (uint32_t i = 0; i < parts*streams; ++i) tiles::multiply<elements>(cb_new, cb_new, i, i, i%streams);
    MATH((invert()));
    cb_reserve_back(cb_factor, 1);
    tiles::pack(cb_factor, 0, 1);
    cb_push_back(cb_factor, 1);
}

inline void norm() {
    cb_wait_front(cb_factor, 1);
    for (uint32_t c = 0; c < parts; ++c) {
        if (c%block == 0) cb_reserve_back(cb_normed, block*streams);
        tile_regs_acquire();
        tiles::copy(cb_factor, 0, 0, 1);
        // To the tiles 4..7: nn_gated_compute.cpp
        tiles::times<elements, BroadcastType::ROW>(cb_new, cb_scale);
        for (uint32_t s = 0; s < streams; ++s)
            tiles::multiply<elements, BroadcastType::ROW>(cb_new, cb_scale, c*streams+s, c/8, 4+s, c%8*streams+s);
        MATH((finish()));
        tiles::pack(cb_normed, c%block*streams, streams, 4);
        if (c%block == block-1) cb_push_back(cb_normed, block*streams);
    }
    cb_pop_front(cb_new, parts*streams), cb_pop_front(cb_factor, 1);
}
}  // namespace

void kernel_main() {
    const uint32_t rows = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_new, cb_new, cb_new);
    rsqrt_tile_init();
    cb_wait_front(cb_scale, scales);
    for (uint32_t t = 0; t < rows; ++t) {
        nn::mark(0);
        write();
        nn::mark(1);
        sum();
        nn::mark(2);
        norm();
        nn::mark(3);
    }
}
