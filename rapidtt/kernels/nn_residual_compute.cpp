#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "nn_residual.hpp"
#include "nn_mark.hpp"

// Common arguments: 1/width, the eps before a part and behind it, the scales, the table of the rows.
using namespace residual;

#ifdef TRISC_MATH
namespace {
using namespace line;
inline float argument(uint32_t i) { return __builtin_bit_cast(float, get_common_arg_val<uint32_t>(i)); }

// Where the rows of group g are in a block, a row of 16 columns: of the vector with the even ones, or with the odd ones, two lanes.
constexpr uint32_t place(uint32_t tile, uint32_t g, uint32_t odd) { return at(tile, g/4, odd); }
constexpr bool plain = NN_START || NN_PLAIN;                // there is no scale behind the part: it is 1

// Of the numbers that go to another core the FPU takes only ten bits behind the point, there: add_tiles(), transpose_tile(). This rounds them.
sfpi_inline vFloat rounded(vFloat x) { return sfpi::as<vFloat>(sfpi::as<vInt>(x)+(1 << 12)); }

// DST tiles 0..: x, 2..: y. Tile 6: for every block of 16 rows the sums of y^2, x^2, x u and u^2, a row of 16 columns for each. Tile 7 is room.
// fours: so many times four rows there are.
inline void gather(uint32_t fours) {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 8
    for (uint32_t g = 0; g < groups; ++g) {
        if (g == fours) break;
        vFloat yy = 0.f, xx = 0.f, xu = 0.f, uu = 0.f;
#pragma GCC unroll 2
        for (uint32_t e = 0; e < each; ++e)
#pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) {
                vFloat y = load(at(2+e, g, k));
                yy = y*y+yy;
                if constexpr (!plain) y *= load(at(4+e, 0, k));
#if !NN_START
                const vFloat x = load(at(e, g, k));
                xx = x*x+xx;
                xu = x*y+xu;
#endif
                uu = y*y+uu;
            }
        sum_rows(yy, xx);
        sum_rows(xu, uu);
        {
            // Now each of them has the four sums of one row, below each other.
            vFloat a = 0.f, b = 0.f, c = 0.f, d = 0.f;
            sfpi::subvec_transp(yy, xx, xu, uu, a, b, c, d);
        }
        store(at(7, 0, 0), xx);
        store(at(7, 0, 1), uu);
        const int first = 4*(g%4);
#pragma GCC unroll 2
        for (uint32_t odd = 0; odd < 2; ++odd) {
            const vFloat even_row = odd ? load(at(7, 0, 0)) : yy, next = odd ? load(at(7, 0, 1)) : xu;
            vFloat all = g%4 ? load(place(6, g, odd)) : vFloat(0.f);
            v_if ((sfpi::vConstTileId & 14) == first) { all = even_row; }
            v_endif;
            v_if ((sfpi::vConstTileId & 14) == first+2) { all = next; }
            v_endif;
            store(place(6, g, odd), all);
        }
    }
#pragma GCC unroll 4
    for (uint32_t i = 0; i < 2*blocks; ++i) store(at(6, 0, 0)+i, rounded(load(at(6, 0, 0)+i)));
    _llk_math_eltwise_sfpu_done_();
}

// x += y scale c, and the tiles of y become x scale c'. Without a norm behind the part both of the first are 1. Tile 6: c in the left half, c' in
// the right one. Of 8 rows c is tile 6 and c' tile 7. All numbers of a row are the same. The rows from n on are not there: they become 0, whatever
// came for them.
inline void pass(uint32_t n) {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 8
    for (uint32_t g = 0; g < groups; ++g) {
        if (4*g >= n) break;
        const vFloat behind = load(at(6, g, 0)), before = load(big ? at(6, g, 2) : at(7, g, 0));
#pragma GCC unroll 2
        for (uint32_t e = 0; e < each; ++e)
#pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) {
                vFloat x = load(at(2+e, g, k));
                if constexpr (!plain) x *= load(at(4+e, 0, k));
#if NN_START
                x = x*behind;
#else
                x = x*behind+load(at(e, g, k));
#endif
                store(at(e, g, k), x);
                x = x*load(at(4+e, 1, k));
                store(at(2+e, g, k), x*before);
            }
    }
#pragma GCC unroll 1
    for (uint32_t g = n/4; g < groups; ++g) {
        const int there = int(n)-int(4*g);                  // so many of these four rows
        v_if (sfpi::vConstTileId >= 16*there) {             // twice the number of the lane, of which a row has 8
#pragma GCC unroll 1
            for (uint32_t t = NN_START || there > 0 ? 0 : 2; t < 4; ++t) {      // else x is 0 already
                if (t%2 >= each) continue;
                base(at(t, g, 0));
#pragma GCC unroll 4
                for (uint32_t k = 0; k < 4; ++k) store(at(0, 0, k), 0.f);
            }
        }
        v_endif;
    }
    _llk_math_eltwise_sfpu_done_();
}

// The root. DST tile 0: 16 blocks of [4 sums, 16 rows], each the sum of many. Tile 1: their sum, a block for each of `some` groups of 16 rows.
template <uint32_t some>
inline void collect() {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 4
    for (uint32_t i = 0; i < 2*some; ++i) {
        vFloat sum = load(i);
#pragma GCC unroll 15
        for (uint32_t j = 2*some; j < 32; j += 2*some) sum += load(i+j);
        store(32+i, sum);
    }
    _llk_math_eltwise_sfpu_done_();
}

// Tile 1: these sums. Tile 3: the factors, a face with 16 equal rows for the first of every block and then for the second ones. Tile 4: the first
// factors, if they are given.
template <uint32_t some>
inline void finish(float part, float before, float behind) {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 4
    for (uint32_t i = 0; i < 2*some; ++i) {
        vFloat yy = load(32+i);
        vFloat xx = yy, xu = yy, uu = yy, a = 0.f, b = 0.f, c = 0.f, d = 0.f;
        sfpi::subvec_transp(yy, xx, xu, uu, a, b, c, d);
#if NN_TIMES
        const vFloat f = rounded(load(128+i));
#elif NN_PLAIN
        const vFloat f = 1.f;
#else
        const vFloat f = rounded(rsqrt(yy*part+behind));
#endif
        const vFloat s = (uu*f+xu)*f+(xu*f+xx), n = rounded(rsqrt(s*part+before));
#pragma GCC unroll 4
        for (uint32_t row = 0; row < 4; ++row) {
            store(96+8*(i/2)+2*row+i%2, f);
            store(96+8*(blocks+i/2)+2*row+i%2, n);
        }
    }
    _llk_math_eltwise_sfpu_done_();
}

template <uint32_t some>
inline void factors() {
    collect<some>();
    finish<some>(argument(0), argument(1), argument(2));
}
}  // namespace
#endif

namespace {
inline void copy_from(uint32_t cb, uint32_t n, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    for (uint32_t t = 0; t < n; ++t) copy_tile(cb, t, dst+t);
}

}  // namespace

void kernel_main() {
    invalidate_l1_cache();
    const Some some(get_common_arg_val<uint32_t>(4));
    if (NN_WIDE*get_absolute_logical_y()+get_absolute_logical_x() == NN_ROOT) {
        compute_kernel_hw_startup(cb_parts, cb_factors);
        rsqrt_tile_init();
        cb_wait_front(cb_parts, some.tiles);
        tile_regs_acquire();
        copy_init(cb_parts);
        copy_tile(cb_parts, 0, 0);
        add_init(cb_parts, cb_parts, true);
        for (uint32_t t = 1; t < some.tiles; t += 2) add_tiles(cb_parts, cb_parts, t, t+1, 0);
#if NN_TIMES
        cb_wait_front(cb_times, 1);
        reconfig_data_format_srca(cb_times);
        copy_init(cb_times);
        copy_tile(cb_times, 0, 4);
#endif
        if (some.blocks == 1) MATH((factors<1>()));
        else MATH((factors<blocks>()));
        tile_regs_commit();
        cb_reserve_back(cb_factors, 1);
        tile_regs_wait();
        pack_tile(3, cb_factors);
        tile_regs_release();
        cb_push_back(cb_factors, 1);
        nn::mark(1);
        return;
    }
    static_assert(each <= 2);
    compute_kernel_hw_startup(cb_y, cb_sums);
    MATH((_llk_math_eltwise_unary_sfpu_init_once_()));
#if !NN_START
    cb_wait_front(cb_x, each);
#endif
    cb_wait_front(cb_y, each);
    nn::mark(2);
    tile_regs_acquire();
#if !NN_START
    copy_from(cb_x, each, 0);
#endif
    copy_from(cb_y, each, 2);
    UNPACK((get_local_cb_interface(cb_scale).fifo_rd_ptr = get_common_arg_val<uint32_t>(3) >> cb_addr_shift));
    copy_from(cb_scale, 1, 4);
    MATH((line::spread<each>(4)));
    MATH((gather(some.fours)));
    tile_regs_commit();
    cb_reserve_back(cb_sums, 1);
    tile_regs_wait();
    pack_tile(6, cb_sums);
    PACK((_llk_pack_dest_section_done_<DstSync::SyncFull, DST_ACCUM_MODE, false>()));      // what else is in DST stays there
    cb_push_back(cb_sums, 1);
    nn::mark(3);

    cb_wait_front(cb_factor, factor_tiles);
    nn::mark(4);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_factor);
    transpose_init(cb_factor);
    for (uint32_t t = 0; t < factor_tiles; ++t) transpose_tile(cb_factor, t, 6+t);
    MATH((pass(some.n)));
    tile_regs_commit();
    cb_reserve_back(cb_kept, each);
    cb_reserve_back(cb_out, each);
    tile_regs_wait();
    pack_reconfig_data_format(cb_kept);
    for (uint32_t e = 0; e < each; ++e) pack_tile<true>(e, cb_kept, e);
    pack_reconfig_data_format(cb_out);
    for (uint32_t e = 0; e < each; ++e) pack_tile<true>(2+e, cb_out, e);
#if NN_TAP
    pack_reconfig_data_format(cb_tap);                  // the line for the next product can be in BFP8
    cb_reserve_back(cb_tap, each);
    for (uint32_t e = 0; e < each; ++e) pack_tile<true>(e, cb_tap, e);
#endif
    tile_regs_release();
    cb_push_back(cb_kept, each);
    cb_push_back(cb_out, each);
#if NN_TAP
    cb_push_back(cb_tap, each);
#endif
    nn::mark(5);
}
