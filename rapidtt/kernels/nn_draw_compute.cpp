#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "nn_draw.hpp"
#include "nn_sfpu.hpp"

// Common arguments: where the number of the card stands, and the gain and the limit of a soft cap. DST has eight tiles in FP32.
using namespace draw;

#ifdef TRISC_MATH
namespace {
using namespace sfpu_rows;
using sfpi::vInt;

constexpr uint32_t groups = (active_rows+3)/4;
constexpr uint32_t X = 0, SUMS = 1, ROW = 2, BITS = 3, FOUND = 4;       // tiles of DST
constexpr float doublings = 1.44269504f;                                // e is 2 to this

// The vector of the rows 4g..4g+3. k: the even and the odd columns on the left, then those on the right
constexpr uint32_t at(uint32_t g, uint32_t k) { return sfpu_rows::at(k/2, g, k%2); }

sfpi_inline vInt load_bits(uint32_t tile, uint32_t i) { return sfpi::dst_reg[32*tile+i].mode<sfpi::DataLayout::I32>(); }
sfpi_inline void store_bits(uint32_t tile, uint32_t i, vInt x) { sfpi::dst_reg[32*tile+i].mode<sfpi::DataLayout::I32>() = x; }

// The column of a lane in the vector of the even ones
sfpi_inline vInt column() { return vInt(sfpi::vConstTileId) & 14; }

#if NN_CAP
inline float argument(uint32_t i) { return __builtin_bit_cast(float, get_common_arg_val<uint32_t>(i)); }

// 2^x like two_to(), but as exact as FP32 is
sfpi_inline vFloat exactly_two_to(vFloat x) {
    const vFloat y = x+127.f;
    vInt bits = sfpi::exman(y, sfpi::MantissaMode::ImplicitOne);
    bits = sfpi::shft(bits, sfpi::exexp(y), sfpi::ShiftMode::Logical);
    const vFloat z = sfpi::as<vFloat>(bits);
    vFloat f = sfpi::convert<vFloat>(sfpi::exman(z), sfpi::RoundMode::Nearest)*1.1920929e-7f;
    f = ((((f*1.8671305e-3f+9.0170298e-3f)*f+5.5799913e-2f)*f+.24016444f)*f+.6931513f)*f+1.f;       // 2e-7 off at most
    return sfpi::setexp(f, sfpi::exexp(z, sfpi::ExponentMode::Biased));
}

// tanh(gain*x). It is multiplied by the limit and the heat, so it takes more digits than the weights.
sfpi_inline vFloat squash(vFloat x) { return 2.f*ckernel::sfpu::sfpu_reciprocal_iter<2>(exactly_two_to(x*(-2*doublings*argument(1)))+1.f)-1.f; }
#endif

template <uint32_t n>
sfpi_inline vInt either(vInt x) { return x | sfpi::as<vInt>(turned<n>(sfpi::as<vFloat>(x))); }

// The largest numbers so far of every lane, in the place of the sums
inline void compare(bool first) {
    begin();
#pragma GCC unroll 8
    for (uint32_t g = 0; g < groups; ++g) {
        vFloat best = load(X, at(g, 0));
#pragma GCC unroll 4
        for (uint32_t k = 1; k < 4; ++k) best = sfpi::max(best, load(X, at(g, k)));
        if (!first) best = sfpi::max(best, load(SUMS, at(g, 0)));
        store(SUMS, at(g, 0), best);
    }
    end();
}

// Every lane gets that of its row.
inline void finish() {
    begin();
#pragma GCC unroll 8
    for (uint32_t g = 0; g < groups; ++g) {
        vFloat x = load(SUMS, at(g, 0));
        x = sfpi::max(x, turned<4>(x));
        x = sfpi::max(x, turned<2>(x));
        x = sfpi::max(x, turned<1>(x));
        store(SUMS, at(g, 0), x);
    }
    end();
}

// The tile of the rows has the largest number of each and its heat in the columns 0 and 1, zeros beside them. Every lane gets them.
inline void prepare() {
    begin();
#pragma GCC unroll 8
    for (uint32_t g = 0; g < groups; ++g) {
#if NN_CAP
        store(ROW, at(g, 0), squash(across(load(ROW, at(g, 0)))));
        store(ROW, at(g, 1), across(load(ROW, at(g, 1)))*(doublings*argument(2)));
#else
        store(ROW, at(g, 0), across(load(ROW, at(g, 0))));
        store(ROW, at(g, 1), across(load(ROW, at(g, 1)))*doublings);
#endif
        store(SUMS, at(g, 0), 0.f);
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) {
            const vInt one = 1;
            store_bits(BITS, at(g, k), sfpi::shft(one, column()+static_cast<int32_t>(16*(k/2)+k%2), sfpi::ShiftMode::Logical));
#pragma GCC unroll 4
            for (uint32_t m = 0; m < masks; ++m) store_bits(FOUND+m, at(g, k), 0);
        }
    }
    end();
}

// Tile t of the logits: which of its words are likely enough, and what all of them weigh
inline void weigh(uint32_t t) {
    const uint32_t place = 32*(FOUND+t/32)+t%32/16*8+t%2;       // of its column in the masks, for the first four rows
    const int32_t lane = t%16 & 14;
    begin();
#pragma GCC unroll 8
    for (uint32_t g = 0; g < groups; ++g) {
#if NN_CAP
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) store(X, at(g, k), squash(load(X, at(g, k))));
#endif
        {
            const vFloat largest = load(ROW, at(g, 0)), heat = load(ROW, at(g, 1));
            vInt found = 0;
#pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) {
                const vFloat x = (load(X, at(g, k))-largest)*heat;
                store(X, at(g, k), x);
                v_if (x >= -NN_REACH*doublings) { found = found | load_bits(BITS, at(g, k)); }
                v_endif;
            }
            found = either<1>(either<2>(either<4>(found)));
            v_if (column() == lane) { store_bits(0, place+at(g, 0), found); }
            v_endif;
        }
        vFloat sum = load(SUMS, at(g, 0));
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) sum += two_to(sfpi::max(load(X, at(g, k)), -125.f));
        store(SUMS, at(g, 0), sum);
    }
    end();
}

inline void whole() {                                   // now every lane has the sum of its row
    begin();
#pragma GCC unroll 8
    for (uint32_t g = 0; g < groups; ++g) {
        store(SUMS, at(g, 0), across(load(SUMS, at(g, 0))));
    }
    end();
}
}  // namespace
#endif

void kernel_main() {
    const uint32_t card = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(0));
    const uint32_t n = tiles(card, NN_WIDE*get_absolute_logical_y()+get_absolute_logical_x());
    if (n == 0) return;
    compute_kernel_hw_startup(cb_x, cb_best);
    MATH((_llk_math_eltwise_unary_sfpu_init_once_()));
#if NN_CAP
    MATH((ckernel::sfpu::sfpu_reciprocal_init<false>()));
#endif
    cb_wait_front(cb_x, each);
    tile_regs_acquire();
    copy_from(cb_x);
    for (uint32_t t = 0; t < n; ++t) {
        copy_tile(cb_x, t, 0);
        MATH((compare(t == 0)));
    }
    MATH((finish()));
    pack_to(cb_best, 1);

    cb_wait_front(cb_row, 1);
    tile_regs_acquire();
    copy_from(cb_row);
    copy_tile(cb_row, 0, 2);
    MATH((prepare()));
    copy_from(cb_x);
    for (uint32_t t = 0; t < n; ++t) {
        copy_tile(cb_x, t, 0);
        MATH((weigh(t)));
    }
    MATH((whole()));
    tile_regs_commit();
    cb_reserve_back(cb_sums, 1);
    cb_reserve_back(cb_found, masks);
    tile_regs_wait();
    pack_tile(1, cb_sums);
    pack_reconfig_data_format(cb_found);
    for (uint32_t m = 0; m < masks; ++m) pack_tile<true>(4+m, cb_found, m);
    tile_regs_release();
    cb_push_back(cb_sums, 1);
    cb_push_back(cb_found, masks);
}
