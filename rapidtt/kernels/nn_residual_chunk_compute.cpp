#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "nn_mark.hpp"
#include "nn_residual_chunk.hpp"

// A core has some columns of its rows of tiles. It goes over them twice: for the sums, and with the factors that come from those of all columns.
// The formulas are in nn/residual.py: u = y scale. Common arguments: 1/width, the eps before a part and behind it.
using namespace chunk;

#ifdef TRISC_MATH
namespace {
using line::at, line::load, line::store, line::vFloat;
constexpr bool plain = NN_START || NN_PLAIN;                // there is no scale behind the part: it is 1
inline float argument(uint32_t i) { return __builtin_bit_cast(float, get_common_arg_val<uint32_t>(i)); }

// DST tiles 0 and 1: x, 2 and 3: y, 4: their scales, 6: sums or factors. The scales of 32 tiles are in 5, those behind the part, and in 7.

// The numbers of the q-th pair of tiles are four rows of tile `from`. Each goes to all of four rows in tile 4, for the SFPU takes four rows at a time:
// those of the first tile to the rows of group g, and those of the second one to the next group.
inline void spread(uint32_t from, uint32_t q, uint32_t g) {
    vFloat a = load(32*from+2*q), e = load(32*from+2*q+1);
    vFloat b = a, c = a, d = a, f = e, h = e, j = e;
    sfpi::subvec_transp(a, b, c, d, e, f, h, j);            // all rows of a are the first of the four now, those of b the second...
    store(at(4, g, 0), a), store(at(4, g, 1), e), store(at(4, g, 2), b), store(at(4, g, 3), f);
    store(at(4, g+1, 0), c), store(at(4, g+1, 1), h), store(at(4, g+1, 2), d), store(at(4, g+1, 3), j);
}

// The q-th pair of a row. Tile 6: for every row the sums of y^2, x^2, x u and u^2 so far, each in eight lanes. The SFPU takes two clocks for a product
// or a sum, so two vectors take turns. And all addresses are constants, for the RISC-V has no time for them.
template <bool first>
inline void gather(uint32_t q) {
    _llk_math_eltwise_sfpu_start_(0);
    if constexpr (!plain) spread(5, q, 0);
#pragma GCC unroll 8
    for (uint32_t g = 0; g < line::groups; ++g) {
        vFloat yy = 0.f, xx = 0.f, xu = 0.f, uu = 0.f;
        if constexpr (!first) yy = load(at(6, g, 0)), xx = load(at(6, g, 1)), xu = load(at(6, g, 2)), uu = load(at(6, g, 3));
#pragma GCC unroll 2
        for (uint32_t e = 0; e < 2; ++e)
#pragma GCC unroll 2
            for (uint32_t k = 0; k < 4; k += 2) {
                vFloat y = load(at(2+e, g, k)), v = load(at(2+e, g, k+1));
                yy = y*y+yy;
                if constexpr (!plain) y *= load(at(4, e, k));
                yy = v*v+yy;
                if constexpr (!plain) v *= load(at(4, e, k+1));
                uu = y*y+uu;
#if !NN_START
                {
                    const vFloat x = load(at(e, g, k));
                    xu = x*y+xu;
                    xx = x*x+xx;
                }
#endif
                uu = v*v+uu;
#if !NN_START
                const vFloat w = load(at(e, g, k+1));
                xu = w*v+xu;
                xx = w*w+xx;
#endif
            }
        store(at(6, g, 0), yy), store(at(6, g, 1), xx), store(at(6, g, 2), xu), store(at(6, g, 3), uu);
    }
    _llk_math_eltwise_sfpu_done_();
}

// Tiles 0..: these sums of all parts. In tile 0 two of the vectors of every four rows become the factors: behind the part, and before the next one.
inline void finish(float part, float before, float behind) {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 1
    for (uint32_t g = 0; g < line::groups; ++g) {
        vFloat yy = load(at(0, g, 0)), xx = load(at(0, g, 1)), xu = load(at(0, g, 2)), uu = load(at(0, g, 3));
#pragma GCC unroll 8
        for (uint32_t p = 1; p < parts; ++p) {
            yy += load(at(p, g, 0));
            xx += load(at(p, g, 1));
            xu += load(at(p, g, 2));
            uu += load(at(p, g, 3));
        }
        line::sum_rows(yy, xx);
        line::sum_rows(xu, uu);
        vFloat f = 1.f;
        if constexpr (!NN_PLAIN) f = line::rsqrt(yy*part+behind);
        const vFloat s = (uu*f+xu)*f+(xu*f+xx);
        store(at(0, g, 0), f);
        store(at(0, g, 1), line::rsqrt(s*part+before));
    }
    _llk_math_eltwise_sfpu_done_();
}

// x += u times the first factor, and the tiles of y become x times its other scale and the second factor. Tile 6: the factors
inline void pass(uint32_t q) {
    _llk_math_eltwise_sfpu_start_(0);
    if constexpr (!plain) spread(5, q, 0);
    spread(7, q, 2);
#pragma GCC unroll 8
    for (uint32_t g = 0; g < line::groups; ++g) {
        const vFloat behind = load(at(6, g, 0)), before = load(at(6, g, 1));
#pragma GCC unroll 2
        for (uint32_t e = 0; e < 2; ++e)
#pragma GCC unroll 2
            for (uint32_t k = 0; k < 4; k += 2) {
                vFloat x = load(at(2+e, g, k)), w = load(at(2+e, g, k+1));
                if constexpr (!plain) x *= load(at(4, e, k)), w *= load(at(4, e, k+1));
#if NN_START
                x = x*behind;
                w = w*behind;
#else
                x = x*behind+load(at(e, g, k));
                w = w*behind+load(at(e, g, k+1));
#endif
                if constexpr (NN_KEEP || NN_TAP) {          // the packer would only cut it off
                    const vFloat a = sfpi::convert<sfpi::vFloat16b>(x, sfpi::RoundMode::Nearest);
                    const vFloat b = sfpi::convert<sfpi::vFloat16b>(w, sfpi::RoundMode::Nearest);
                    store(at(e, g, k), a);
                    store(at(e, g, k+1), b);
                }
                x *= load(at(4, 2+e, k));
                w *= load(at(4, 2+e, k+1));
                store(at(2+e, g, k), x*before);
                store(at(2+e, g, k+1), w*before);
            }
    }
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace
#endif

namespace {
// To change the format takes as long as to bring two tiles. So the tiles in the same one come together, and the next time first.
struct Formats {
    enum Kind { none, bf16, given, fp32 };
    Kind unpacked = none, packed = none;
    static constexpr Kind of(uint32_t cb) {
        return cb == cb_x || cb == cb_scale || cb == cb_kept ? bf16 : cb == cb_y ? (of_y == chunk::bf16 ? bf16 : given) : cb == cb_out || cb == cb_tap ? given : fp32;
    }
    void copy_from(uint32_t cb, uint32_t from, uint32_t n, uint32_t dst) {
        if (cb != cb_x) cb_wait_front(cb, from+n);          // x is always there
        if (of(cb) != unpacked) {
            reconfig_data_format_srca(cb);
            copy_init(cb);
            unpacked = of(cb);
        }
        for (uint32_t t = 0; t < n; ++t) copy_tile(cb, from+t, dst+t);
    }
    void pack_to(uint32_t cb, uint32_t dst, uint32_t n, uint32_t to) {
        if (of(cb) != packed) {
            pack_reconfig_data_format(cb);
            packed = of(cb);
        }
        for (uint32_t t = 0; t < n; ++t) pack_tile<true>(dst+t, cb, to+t);
    }
    // The tiles t and t+1 of y. The FPU adds two terms at a time to what is there. If their number is odd, the first one is there before.
    void load_y(uint32_t t) {
        if constexpr (terms == 1) return copy_from(cb_y, t, 2, 2);
        if (terms%2)
            for (uint32_t e = 0; e < 2; ++e) copy_from(cb_y, (t+e)*terms, 1, 2+e);
        cb_wait_front(cb_y, (t+2)*terms);
        reconfig_data_format(cb_y, cb_y);
        for (uint32_t k = terms%2; k < terms; k += 2) {
            if (k < 3) add_init(cb_y, cb_y, k > 0);
            for (uint32_t e = 0; e < 2; ++e) add_tiles(cb_y, cb_y, (t+e)*terms+k, (t+e)*terms+k+1, 2+e);
        }
        unpacked = none;
    }
    // The pair from tile t on, in row r of this core
    void load_pair(uint32_t r, uint32_t t, uint32_t tiles) {
        const bool now = unpacked == given;
        if (now) load_y(r*tiles+t);
        if (!NN_START) copy_from(cb_x, r*most+t, 2, 0);
        if (!now) load_y(r*tiles+t);
    }
};

// The packer is done with DST, but what is in it stays there: the factors are for all tiles of a row, and nothing here counts on zeros.
inline void release() { PACK((_llk_pack_dest_section_done_<DstSync::SyncFull, DST_ACCUM_MODE, false>())); }
}  // namespace

void kernel_main() {
    const Mine mine(NN_WIDE*get_absolute_logical_y()+get_absolute_logical_x());
    Formats f;
    compute_kernel_hw_startup(cb_y, cb_sums);
    MATH((_llk_math_eltwise_unary_sfpu_init_once_()));
    rsqrt_tile_init();
    MATH((nn::mark(0)));
    // The scales stay in DST as long as nothing else comes there and there are no more
    const auto scales = [&](uint32_t r, uint32_t t, bool behind, bool before) {
        if (t%32 || (r && mine.tiles <= 32)) return;
        if (behind) f.copy_from(cb_scale, t/32, 1, 5);
        if (before) f.copy_from(cb_scale, scale_tiles+t/32, 1, 7);
    };
    for (uint32_t r = 0; r < mine.rows; ++r) {
        tile_regs_acquire();
        for (uint32_t t = 0; t < mine.tiles; t += 2) {
            scales(r, t, !NN_START && !NN_PLAIN, false);
            f.load_pair(r, t, mine.tiles);
            MATH(({ if (t == 0) gather<true>(0); else gather<false>(t%32/2); }));
        }
        tile_regs_commit();
        cb_reserve_back(cb_sums, 1);
        tile_regs_wait();
        f.pack_to(cb_sums, 6, 1, 0);
        release();
        cb_push_back(cb_sums, 1);
    }
    MATH((nn::mark(1)));

    for (uint32_t r = 0; r < mine.rows; ++r) {
        tile_regs_acquire();
        for (uint32_t p = 0; p < parts; ++p) f.copy_from(cb_parts, p*mine.rows+r, 1, p);
        if (r == 0) MATH((nn::mark(2)));
        MATH((finish(argument(0), argument(1), argument(2))));
        tile_regs_commit();
        cb_reserve_back(cb_factors, 1);
        tile_regs_wait();
        f.pack_to(cb_factors, 0, 1, 0);
        release();
        cb_push_back(cb_factors, 1);
    }
    MATH((nn::mark(3)));

    for (uint32_t r = 0; r < mine.rows; ++r)
        for (uint32_t t = 0; t < mine.tiles; t += 2) {
            tile_regs_acquire();
            scales(r, t, !NN_START && !NN_PLAIN, true);
            if (t == 0) f.copy_from(cb_factors, r, 1, 6);
            f.load_pair(r, t, mine.tiles);
            MATH((pass(t%32/2)));
            tile_regs_commit();
            cb_reserve_back(cb_out, 2);
            if (NN_TAP) cb_reserve_back(cb_tap, 2);
            tile_regs_wait();
            const bool now = f.packed == Formats::given;
            if (now) f.pack_to(cb_out, 2, 2, 0);
            if (NN_KEEP) f.pack_to(cb_kept, 0, 2, r*most+t);
            if (NN_TAP) f.pack_to(cb_tap, 0, 2, 0);
            if (!now) f.pack_to(cb_out, 2, 2, 0);
            release();
            cb_push_back(cb_out, 2);
            if (NN_TAP) cb_push_back(cb_tap, 2);
        }
    MATH((nn::mark(4)));
}
