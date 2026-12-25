#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/transpose.h"
#include "api/compute/triangle_solve.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "nn_delta_step.hpp"

// A step of the linear attention: nn_delta_step.hpp has the formulas. The products go through the FPU, which sees 10 bits of the mantissa of
// what is in SrcB and 9 in SrcA. Everything else is computed by the SFPU, on 32 bits. In DST a tile has 32 vectors. In that of a matrix a vector
// has the rows 4g..4g+3 (a group) of every other of 16 columns: at(). In the pieces of a row (cb_parts) it has every other of its 64 columns.
using namespace delta;

#ifdef TRISC_MATH
namespace {
using sfpi::vFloat;
using sfpi::vInt;

sfpi_inline vFloat load(uint32_t tile, uint32_t i) { return sfpi::dst_reg[32*tile+i].mode<sfpi::DataLayout::F32>(); }
sfpi_inline void store(uint32_t tile, uint32_t i, vFloat x) { sfpi::dst_reg[32*tile+i].mode<sfpi::DataLayout::F32>() = x; }

// The vector of the rows 4g..4g+3 in the left or right half of a tile, even or odd columns. Its lane l is column 2l or 2l+1 of the half.
constexpr uint32_t at(uint32_t right, uint32_t g, uint32_t odd) { return 16*(g/4)+8*right+2*(g%4)+odd; }
constexpr uint32_t aside(uint32_t g, uint32_t i) { return 16+4*g+i; }       // four vectors for a group in the lower half of a tile

constexpr float eps = __builtin_bit_cast(float, static_cast<uint32_t>(NN_EPS)), floor = __builtin_bit_cast(float, static_cast<uint32_t>(NN_FLOOR));
constexpr float root = __builtin_bit_cast(float, static_cast<uint32_t>(NN_ROOT));      // 1/sqrt(32 x key)

// What the FPU cuts off is less than the last bit that it sees. With half of that added it sees the nearest number.
constexpr int half_b = 1 << 12, half_a = 1 << 13;

// The constants stand in the code, but for half_b, which is in register 12, and those of curve().
sfpi_inline vFloat exponential(vFloat x) { return ckernel::sfpu::_sfpu_exp_fp32_accurate_<false>(x); }

sfpi_inline vFloat reciprocal(vFloat x) {
    vFloat y = sfpi::approx_recip(x);
    y = y*(1.f-x*y)+y;
    return y*(1.f-x*y)+y;
}

sfpi_inline vFloat sigmoid(vFloat x) { return reciprocal(1.f+exponential(-x)); }

// 1/sqrt(x) for x > 0
sfpi_inline vFloat inverse_root(vFloat x) {
    vFloat y = sfpi::as<vFloat>(vInt(0x5f1110a0)-sfpi::as<vInt>(sfpi::as<sfpi::vUInt>(x) >> 1));
    vFloat c = x*y;
    c = c*-y;
    y = y*(2.2825186f+c*(2.2533049f+c));
    c = x*y;
    c = 1.f-c*y;
    return y*(c*.5f)+y;
}

// Every lane gets the sum of its row.
sfpi_inline vFloat across(vFloat x) {
    vFloat y = x;
#pragma GCC unroll 4
    for (uint32_t i = 0; i < 4; ++i) y = sfpi::subvec_shflror1(y);
    x += y;
    y = sfpi::subvec_shflror1(x);
    y = sfpi::subvec_shflror1(y);
    x += y;
    return x+sfpi::subvec_shflror1(x);
}

// Every lane gets the sum of its column.
sfpi_inline vFloat down(vFloat a) {
    vFloat b = a, c = a, d = a, e = 0.f, f = 0.f, g = 0.f, h = 0.f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    return ((a+b)+c)+d;
}

// The 32 x key numbers from vector i on get length 1, and then `scale`.
inline void unit_length(uint32_t i, float scale) {
    vFloat sum = 0.f;
#pragma GCC unroll 8
    for (uint32_t c = 0; c < key; ++c) {
        const vFloat x = load(0, i+c);
        sum = x*x+sum;
    }
    sum = inverse_root(down(across(sum))+1e-6f)*scale;
#pragma GCC unroll 8
    for (uint32_t c = 0; c < key; ++c) {
        const vFloat x = load(0, i+c)*sum;
        store(0, i+c, sfpi::as<vFloat>(sfpi::as<vInt>(x)+vInt(sfpi::vConstIntPrgm0)));
    }
}

// SiLU of the vector at row x of DST; with `scale`, the row of another vector, the sigmoid times that. 2^t for t = -x/ln 2 comes from the bits of
// t+127 as a number with 23 bits behind the point: 2^i (1+f). A polynomial makes 2^f of 1+f. The reciprocal of 1+2^t gets one step of Newton
// behind the estimate. For normal numbers it is off by 0.005 % (rms).
using ckernel::p_sfpu;
constexpr uint32_t fp32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
constexpr float curve_3 = .0780294008f, curve_2 = -.00800462186f, curve_1 = .477808038f, curve_0 = .452167193f;
template<uint32_t reg>
sfpi_inline void constant(float x) {
    const uint32_t bits = __builtin_bit_cast(uint32_t, x);
    TT_SFPLOADI(reg, sfpi::SFPLOADI_MOD0_UPPER, bits >> 16);
    TT_SFPLOADI(reg, sfpi::SFPLOADI_MOD0_LOWER, bits & 0xffff);
}
inline void curve_begin() {                                     // the registers 4..7 stay; 13 and 14 have -1/ln 2 and curve_3
    constant<p_sfpu::LREG4>(curve_0);
    constant<p_sfpu::LREG5>(127.f);
    constant<p_sfpu::LREG6>(curve_2);
    constant<p_sfpu::LREG7>(curve_1);
}
// Its first half is from ckernel_sfpu_exp.h of TT-Metal, changed: (c) 2026 Tenstorrent USA, Inc. and (c) 2026 Jason Davies, Apache-2.0 (THIRD_PARTY.md).
template<bool silu>
inline void curve(uint32_t x, uint32_t scale = 0) {
    TT_SFPLOAD(p_sfpu::LREG0, fp32, ADDR_MOD_7, x);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG13, p_sfpu::LREG5, p_sfpu::LREG3, 0);
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_FLOATB, 0x437f);            // 255
    TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
    TTI_SFPEXEXP(0, p_sfpu::LREG3, p_sfpu::LREG1, 0);
    TTI_SFPEXMAN(0, p_sfpu::LREG3, p_sfpu::LREG2, 0);
    TTI_SFPSHFT(0, p_sfpu::LREG1, p_sfpu::LREG2, 0);
    TTI_SFPGT(0, p_sfpu::LCONST_0, p_sfpu::LREG3, 8);                           // all bits where t+127 > 0
    TTI_SFPAND(p_sfpu::LREG2, p_sfpu::LREG3, p_sfpu::LREG2, 1);
    TTI_SFPSETEXP(127, p_sfpu::LREG2, p_sfpu::LREG1, 1);
    TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG14, p_sfpu::LREG6, p_sfpu::LREG3, 0);
    TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LREG3, 0);
    TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG1, p_sfpu::LREG4, p_sfpu::LREG3, 0);
    TTI_SFPSETEXP(0, p_sfpu::LREG3, p_sfpu::LREG2, 2);
    TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG2, 0);
    TTI_SFPARECIP(0, p_sfpu::LREG2, p_sfpu::LREG1, sfpi::SFPARECIP_MOD1_RECIP);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG3, 1);
    TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG3, p_sfpu::LREG1, p_sfpu::LREG1, 0);
    if constexpr (!silu) TT_SFPLOAD(p_sfpu::LREG0, fp32, ADDR_MOD_7, scale);
    TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
    TT_SFPSTORE(p_sfpu::LREG0, fp32, ADDR_MOD_7, x);
}

// Where vector c of the k, v, q or z of a token begins, in the pieces of all tokens
constexpr uint32_t keys_of(uint32_t token, uint32_t u) { return token*wide+u*record+key; }
constexpr uint32_t values_of(uint32_t token, uint32_t u) { return token*wide+u*record+2*key; }
constexpr uint32_t query_of(uint32_t token) { return token*wide+(updates-1)*record; }
constexpr uint32_t gate_of(uint32_t token) { return token*wide+updates*record; }

// DST tile 0: the pieces of m tokens. SiLU, and length 1 for the keys and the queries. z becomes the gate; if the norm comes first, with the scale
// that comes after the norm. It is in the lower half of tile 4.
inline void activate(uint32_t m) {
    _llk_math_eltwise_sfpu_start_(0);
    curve_begin();
    for (uint32_t token = 0; token < m; ++token) {
        for (uint32_t u = 0; u < updates; ++u)
            for (uint32_t c = 0; c < key+value; ++c) curve<true>(2*(keys_of(token, u)+c));
        for (uint32_t c = 0; c < key; ++c) curve<true>(2*(query_of(token)+c));
        for (uint32_t c = 0; c < value; ++c) {
#if NN_SILU
            static_assert(!NN_NORM_FIRST);
            curve<true>(2*(gate_of(token)+c));
#else
            static_assert(NN_NORM_FIRST);
            curve<false>(2*(gate_of(token)+c), 64*4+2*(16+c));
#endif
        }
    }
    for (uint32_t token = 0; token < m; ++token) {
        for (uint32_t u = 0; u < updates; ++u) unit_length(keys_of(token, u), 1.f);
        unit_length(query_of(token), root);
    }
    _llk_math_eltwise_sfpu_done_();
}

// DST tile 0: a and b of the small rows in the even and odd columns of the rows 0..3, exp(A) and the bias below them. They become the
// decay -g in units of 2^-19, and beta.
inline void rates() {
    _llk_math_eltwise_sfpu_start_(0);
    vFloat x = load(0, 0)+load(0, 3);
    const vFloat u = exponential(-sfpi::abs(x));                // softplus(x) = max(x, 0)+ln(1+e^-|x|)
    vFloat y = u*-.00853924826f+.0440897867f;
    y = y*u-.107681952f;
    y = y*u+.177452594f;
    y = y*u-.244954705f;
    y = y*u+.332754821f;
    y = y*u-.499974042f;
    y = y*u+.999999821f;
    y = y*u;
    v_if (x > 0.f) { y += x; }
    v_endif;
    y *= load(0, 2);
    v_if (y > floor) { y = floor; }
    v_endif;
    store(0, 0, y*524288.f);
    store(0, 1, sigmoid(load(0, 1)));
    _llk_math_eltwise_sfpu_done_();
}

// ---- four rows at a time -----------------------------------------------------------------------------------------------------------
// The registers 0..3 have the rows 4g..4g+3, each 32 of its columns, or, turned, the four vectors of the group in a tile or in half of two.
constexpr uint32_t dst(uint32_t tile, uint32_t i) { return 64*tile+2*i; }
inline void turn() { TTI_SFPTRANSP(0, 0, 0, 0); }

// The rows from vectors of cb_parts, which begin at a tile. of(token, u) is that of a small row, query(token) that of a query. Without it zero
// stands there, and also where no token is.
template<class Of, class Query>
inline void rows_from(uint32_t tile, uint32_t g, uint32_t m, Of of, Query query) {
#pragma GCC unroll 4
    for (uint32_t l = 0; l < 4; ++l) {
        const uint32_t token = (4*g+l)/span;
        const int32_t from = is_query(l) ? query(token) : of(token, l%span);
        if (token < m && from >= 0) TT_SFPLOAD(l, fp32, ADDR_MOD_7, dst(tile, from));
        else TTI_SFPLOADI(l, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    }
}

// Column pair c of the group in tiles that begin at `tile`: what the even or the odd columns of two pieces become
inline uint32_t slot(uint32_t tile, uint32_t c, uint32_t g, uint32_t l) { return dst(tile+c/2*2+l/2, at(l%2, g, c%2)); }

// The rows minus the earlier ones times their numbers in `pairs`, the first word of row 4g of a matrix in L1. from(i): where row i is
template<class From>
inline void solve(uint32_t g, volatile tt_l1_ptr uint32_t* pairs, From from) {
    using namespace ckernel::sfpu;
#define MINUS(row, times, bits) \
    _triangle_solve_load_l_<DataFormat::Float32, false>(bits); \
    TTI_SFPMAD(p_sfpu::LREG7, times, row, row, sfpi::SFPMAD_MOD1_OFFSET_NONE)
    for (uint32_t i = 0; i < 4*g; ++i) {
        if (is_query(i)) continue;
        TT_SFPLOAD(p_sfpu::LREG4, fp32, ADDR_MOD_7, from(i));
        MINUS(0, 4, pairs[i]);
        MINUS(1, 4, pairs[16+i]);
        MINUS(2, 4, pairs[32+i]);
        MINUS(3, 4, pairs[48+i]);
    }
    pairs += 4*g;
    MINUS(1, 0, pairs[16]);
    if constexpr (rows*span == 2) return;                       // one key and its query: the whole triangle
    MINUS(2, 0, pairs[32]);
    if (!is_query(1)) { MINUS(2, 1, pairs[33]); }
    MINUS(3, 0, pairs[48]);
    if (!is_query(1)) { MINUS(3, 1, pairs[49]); }
    MINUS(3, 2, pairs[50]);
#undef MINUS
}

// The small rows stay for the later groups.
template<class From>
inline void keep(uint32_t g, From from) {
    if constexpr (rows*span <= 4) return;
#pragma GCC unroll 4
    for (uint32_t l = 0; l < 4; ++l)
        if (!is_query(l)) TT_SFPSTORE(l, fp32, ADDR_MOD_7, from(4*g+l));
}

// The rows go to a tile, turned, times the factor of each in vector `factor` of DST
template<bool round, class To>
inline void put_rows(uint32_t factor, To to) {
    turn();
    TT_SFPLOAD(p_sfpu::LREG4, fp32, ADDR_MOD_7, factor);
#pragma GCC unroll 4
    for (uint32_t l = 0; l < 4; ++l) TTI_SFPMUL(l, p_sfpu::LREG4, p_sfpu::LCONST_0, l, 0);
    if constexpr (round) {
#pragma GCC unroll 4
        for (uint32_t l = 0; l < 4; ++l) TTI_SFPIADD(0, p_sfpu::LREG12, l, sfpi::SFPIADD_MOD1_CC_NONE);
    }
#pragma GCC unroll 4
    for (uint32_t l = 0; l < 4; ++l) TT_SFPSTORE(l, fp32, ADDR_MOD_7, to(l));
}

// The numbers of the pairs are read from L1 by this processor.
struct Cached {
    Cached() {
        if constexpr (!ckernel::kL1DataCacheOnAtEntry) set_l1_data_cache<true>();
        invalidate_l1_cache();
        _llk_math_eltwise_sfpu_start_(0);
    }
    ~Cached() {
        _llk_math_eltwise_sfpu_done_();
        if constexpr (!ckernel::kL1DataCacheOnAtEntry) set_l1_data_cache<false>();
        invalidate_l1_cache();
    }
};
inline volatile tt_l1_ptr uint32_t* row_of_pairs(uint32_t pairs, uint32_t right, uint32_t g) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pairs)+256*right+64*g;
}

// DST tiles 0..3: the pieces of m tokens. Tiles 4..: x_r in the rows of a matrix
inline void line_up(uint32_t m, uint32_t groups) {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t g = 0; g < groups; ++g)
        for (uint32_t c = 0; c < key; ++c) {
            rows_from(0, g, m, [=](uint32_t t, uint32_t u) { return keys_of(t, u)+c; }, [=](uint32_t t) { return query_of(t)+c; });
            turn();
#pragma GCC unroll 4
            for (uint32_t l = 0; l < 4; ++l) TT_SFPSTORE(l, fp32, ADDR_MOD_7, slot(4, c, g, l));
        }
    _llk_math_eltwise_sfpu_done_();
}

// DST tile 0: x_r k_i for the rows of the window, 1: x_r x_i, 2: the decays. Tile 0 gets exp(C_i-C) times that. Tile 1: on the left b_i times
// that, on the right also exp(c_i-c_r); below them, for every group, the factors b exp(-c-C), b exp(-c) and -b of its rows. Above the diagonal
// anything can stand. Rows of the window that are not there can be anything, also not a number.
inline void weigh(uint32_t groups, bool window) {
    _llk_math_eltwise_sfpu_start_(0);
    if (window)
        for (uint32_t k = 0; k < 4; ++k) store(2, at(k/2, 4, k%2), exponential(-load(2, at(k/2, 4, k%2))));
    store(2, at(1, 2, 0), exponential(-load(2, at(1, 2, 0))));
    for (uint32_t g = 0; g < groups; ++g) {
        const vFloat fall = exponential(-load(2, at(0, g, 0)))*load(2, at(0, g, 1));
        store(1, aside(g, 0), fall*load(2, at(1, 2, 0)));
        store(1, aside(g, 1), fall);
        store(1, aside(g, 2), -load(2, at(0, g, 1)));
        for (uint32_t k = 0; k < 2; ++k) {
            const vFloat x = load(1, at(0, g, k))*load(2, at(1, 1, k));
            store(1, at(0, g, k), x);
            const vFloat d = exponential(load(2, at(1, 0, k))-load(2, at(0, g, 0)));
            store(1, at(1, g, k), d*load(1, at(0, g, k)));
        }
        for (uint32_t k = 0; window && k < 4; ++k) {
            const vFloat w = load(2, at(k/2, 4, k%2));
            vFloat x = load(0, at(k/2, g, k%2))*w;
            v_if (w == 0.f) { x = 0.f; }
            v_endif;
            store(0, at(k/2, g, k%2), x);
        }
    }
    _llk_math_eltwise_sfpu_done_();
}

// DST tile 0: what weigh() has made of it. Tile 3: b exp(-c) W. The factors are still in tile 1.
inline void solve_window(uint32_t groups, uint32_t pairs) {
    const Cached cached;
    for (uint32_t g = 0; g < groups; ++g) {
        const auto from = [](uint32_t i) { return dst(0, at(i%4/2, i/4, i%2)); };
#pragma GCC unroll 4
        for (uint32_t l = 0; l < 4; ++l) TT_SFPLOAD(l, fp32, ADDR_MOD_7, from(4*g+l));
        turn();
        solve(g, row_of_pairs(pairs, 0, g), from);
        keep(g, from);
        put_rows<true>(dst(1, aside(g, 1)), [=](uint32_t l) { return dst(3, at(l/2, g, l%2)); });
    }
}

// Solve one entire row at a time: the math RISC reads and builds each FP32 coefficient just once for all its columns. The query's
// place is free in Y. The gate stays behind them for results(). With a one-row program, solve directly in the registers instead.
template<bool keys>
inline void solve_tokens(uint32_t m, uint32_t groups, uint32_t pairs) {
    using namespace ckernel::sfpu;
    constexpr uint32_t width = keys ? key : value, in = keys ? 0 : 4, out = 4-in;
    const auto piece = [](uint32_t token, uint32_t u) { return keys ? keys_of(token, u) : values_of(token, u); };
    // A group is a whole token with three updates, two tokens (possibly one in the last group) with one.
    const uint32_t tokens = updates == 3 ? groups : m;
    for (uint32_t r = 1; r < tokens*span; ++r) {
        // Both expressions address the same row. Keeping the group index for three updates preserves its measured instruction sequence.
        const auto coefficients = updates == 3 ? row_of_pairs(pairs, !keys, r/4)+16*(r%4) : row_of_pairs(pairs, !keys, 0)+16*r;
        const uint32_t here = dst(in, is_query(r) ? query_of(r/span) : piece(r/span, r%span));
#pragma GCC unroll 4
        for (uint32_t c = 0; c < width; ++c) {
            if (!keys && is_query(r)) TTI_SFPLOADI(c, sfpi::SFPLOADI_MOD0_FLOATB, 0);
            else TT_SFPLOAD(c, fp32, ADDR_MOD_7, here+2*c);
        }
        // With fixed source addresses the loads themselves are single instructions.
#pragma GCC unroll 16
        for (uint32_t i = 0; i < tokens_of_pass*span; ++i) {
            if (is_query(i)) continue;
            if (i >= r) break;
            const uint32_t bits = coefficients[i], from = dst(in, piece(i/span, i%span));
            _triangle_solve_load_l_<DataFormat::Float32, false>(bits);
#pragma GCC unroll 4
            for (uint32_t c = 0; c < width; ++c) {
                TTI_SFPLOAD(p_sfpu::LREG4, fp32, ADDR_MOD_7, from+2*c);
                TTI_SFPMAD(p_sfpu::LREG7, p_sfpu::LREG4, c, c, 0);
            }
        }
#pragma GCC unroll 4
        for (uint32_t c = 0; c < width; ++c) TT_SFPSTORE(c, fp32, ADDR_MOD_7, here+2*c);
    }
    for (uint32_t g = 0; g < groups; ++g)
        for (uint32_t c = 0; c < width; ++c) {
            if constexpr (updates == 3) {          // one complete group per token: no empty rows to check for
#pragma GCC unroll 4
                for (uint32_t l = 0; l < 4; ++l)
                    TT_SFPLOAD(l, fp32, ADDR_MOD_7, dst(in, (is_query(l) ? query_of(g) : piece(g, l))+c));
            } else {
                rows_from(in, g, m, [=](uint32_t t, uint32_t u) { return piece(t, u)+c; },
                          [=](uint32_t t) { return query_of(t)+c; });
            }
            put_rows<keys>(dst(out, aside(g, keys ? 0 : 2)), [=](uint32_t l) { return slot(out, c, g, l); });
        }
}

// DST tiles 0..3: the pieces of m tokens, 4: the factors in the lower half. Tiles 4..: b exp(-c-C) X
inline void solve_keys(uint32_t m, uint32_t groups, uint32_t pairs) {
    const Cached cached;
    if constexpr (rows > 1) return solve_tokens<true>(m, groups, pairs);
    for (uint32_t g = 0; g < groups; ++g)
        for (uint32_t c = 0; c < key; ++c) {
            const auto from = [=](uint32_t i) { return dst(0, keys_of(i/span, i%span)+c); };
            rows_from(0, g, m, [=](uint32_t t, uint32_t u) { return keys_of(t, u)+c; }, [=](uint32_t t) { return query_of(t)+c; });
            solve(g, row_of_pairs(pairs, 0, g), from);
            keep(g, from);
            put_rows<true>(dst(4, aside(g, 0)), [=](uint32_t l) { return slot(4, c, g, l); });
        }
}

// DST tiles 4..: the pieces of m tokens, 0: the factors in the lower half. Tiles 0..: -b Y
inline void solve_values(uint32_t m, uint32_t groups, uint32_t pairs) {
    const Cached cached;
    if constexpr (rows > 1) return solve_tokens<false>(m, groups, pairs);
    for (uint32_t g = 0; g < groups; ++g)
        for (uint32_t c = 0; c < value; ++c) {
            const auto from = [=](uint32_t i) { return dst(4, values_of(i/span, i%span)+c); };
            rows_from(4, g, m, [=](uint32_t t, uint32_t u) { return values_of(t, u)+c; }, [](uint32_t) { return -1; });
            solve(g, row_of_pairs(pairs, 1, g), from);
            keep(g, from);
            put_rows<false>(dst(0, aside(g, 2)), [=](uint32_t l) { return slot(0, c, g, l); });
        }
}

// DST tiles 0..: A, 4..: the pieces of m tokens with the gates. The rows of the queries become the output, the others e, for the FPU. If the norm
// comes last its scale is in the lower half of tile 2, and tile 3 is free.
inline void results(uint32_t m, uint32_t groups) {
    _llk_math_eltwise_sfpu_start_(0);
    // What each number is multiplied with goes to the lower halves: the gate, and -1 for a small row.
    const auto factors = [&](uint32_t to, uint32_t g, uint32_t below, uint32_t tile, uint32_t small, auto of) {
#pragma GCC unroll 4
        for (uint32_t c = 0; c < value; ++c) {
#pragma GCC unroll 4
            for (uint32_t l = 0; l < 4; ++l) {
                const uint32_t token = (4*g+l)/span;
                if (is_query(l) && token < m) TT_SFPLOAD(l, fp32, ADDR_MOD_7, dst(tile, of(token)+c));
                else TT_SFPMOV(0, small, l, 0);
            }
            turn();
#pragma GCC unroll 4
            for (uint32_t l = 0; l < 4; ++l) TT_SFPSTORE(l, fp32, ADDR_MOD_7, slot(to, c, below+g, l));
        }
    };
    for (uint32_t g = 0; g < groups; ++g) factors(0, g, 4, 4, p_sfpu::LCONST_neg1, [](uint32_t token) { return gate_of(token); });
#if !NN_NORM_FIRST
    static_assert(value == 2);
    factors(2, 0, 0, 2, p_sfpu::LCONST_1, [](uint32_t) { return 16; });
#endif
    constexpr int query = 16*(span-1);                          // vConstTileId is twice the lane: the column in the bits 1..3, the row above them
    for (uint32_t g = 0; g < groups; ++g) {
        vFloat sum = 0.f;
#pragma GCC unroll 4
        for (uint32_t t = 0; t < value; ++t)
#pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) {
                vFloat x = load(t, at(k/2, g, k%2));
#if !NN_NORM_FIRST
                x *= load(t, at(k/2, 4+g, k%2));
                store(t, at(k/2, g, k%2), x);
#endif
                sum = x*x+sum;
            }
        vFloat f = inverse_root(across(sum)*(1.f/(32*value))+eps);
        vInt half = 0;
        v_if ((sfpi::vConstTileId & query) != query) { f = 1.f; half = half_a; }
        v_endif;
#pragma GCC unroll 4
        for (uint32_t t = 0; t < value; ++t)
#pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) {
#if NN_NORM_FIRST
                vFloat x = load(t, at(k/2, g, k%2))*load(t, at(k/2, 4+g, k%2));
#else
                vFloat x = load(t, at(k/2, g, k%2))*load(2+t, at(k/2, 0, k%2));
#endif
                x *= f;
                store(t, at(k/2, g, k%2), sfpi::as<vFloat>(sfpi::as<vInt>(x)+half));
            }
    }
    _llk_math_eltwise_sfpu_done_();
}

// ---- the window goes into S --------------------------------------------------------------------------------------------------------
// DST tiles 0..key-1: k, turned, 4: the decays. Each column i times exp(C_i-C)
inline void share() {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t k = 0; k < 4; ++k) {
        const vFloat w = exponential(-load(4, at(k/2, 4, k%2)));
        for (uint32_t t = 0; t < key; ++t)
#pragma GCC unroll 8
            for (uint32_t g = 0; g < 8; ++g) {
                vFloat x = load(t, at(k/2, g, k%2))*w;
                x = sfpi::as<vFloat>(sfpi::as<vInt>(x)+vInt(sfpi::vConstIntPrgm0));
                v_if (w == 0.f) { x = 0.f; }
                v_endif;
                store(t, at(k/2, g, k%2), x);
            }
    }
    _llk_math_eltwise_sfpu_done_();
}

// DST tiles 0..value-1: S, 4: the decays
inline void decay() {
    _llk_math_eltwise_sfpu_start_(0);
    const vFloat w = exponential(-load(4, at(1, 2, 0)));
    for (uint32_t i = 0; i < 32*value; ++i) store(0, i, load(0, i)*w);
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace
#endif

namespace {
inline void copy_from(uint32_t cb) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
}

// The matrix goes to SrcA.
inline void product_of(uint32_t x, uint32_t matrix, bool turned = false, uint32_t across = 1, uint32_t stride = 1) {
    reconfig_data_format(matrix, x);
    matmul_block_init(x, matrix, turned, across, 1, stride);
}

// The time when the unpacker begins something, and when what the packer has written is in L1
inline void begun(uint32_t what) { UNPACK((stamp(what))); }
inline void packed(uint32_t what) { PACK((stamp(what))); }

inline void put(uint32_t from, uint32_t cb, uint32_t to = 0) { pack_tile<true>(from, cb, to); }

// stays: DST is as it was when the math goes on.
template<bool stays = false, class Pack>
inline void end_math(Pack pack) {
    tile_regs_commit();
    tile_regs_wait();
    pack();
    if constexpr (stays) PACK((_llk_pack_dest_section_done_<DST_SYNC_MODE, DST_ACCUM_MODE, false>()));
    else tile_regs_release();
}

inline void sign(uint32_t cb) {
    cb_reserve_back(cb, 1);
    cb_push_back(cb, 1);
}

constexpr uint32_t tiles_of(uint32_t tokens) { return (tokens*wide+31)/32; }
constexpr uint32_t groups_of(uint32_t tokens) { return (tokens*span+3)/4; }

// All that is possible without S for m tokens of cb_raw. Returns where the pairs are in L1, and the rows of the window.
struct Pass { uint32_t tokens, pairs; bool window, beside; };

inline void keys(uint32_t m, uint32_t groups, uint32_t pairs) {
    tile_regs_acquire();
    copy_from(cb_pairs);
    copy_tile(cb_pairs, 0, 4);
    for (uint32_t t = 0; t < tiles_of(m); ++t) copy_tile(cb_parts, t, t);
    MATH((solve_keys(m, groups, pairs)));
    end_math([] { for (uint32_t t = 0; t < key; ++t) put(4+t, cb_coefs, t); });
}

inline Pass prepare(uint32_t m, uint32_t first, bool beside) {
    if constexpr (rows == 1) m = 1, first = 0;
    // Decays and betas go to the kernel that adds them up.
    cb_wait_front(cb_rates, 1);
    begun(2);
    cb_reserve_back(cb_factors, 1);
    pack_reconfig_data_format(cb_factors);
    tile_regs_acquire();
    copy_from(cb_rates);
    copy_tile(cb_rates, 0, 0);
    MATH((rates()));
    end_math([] { put(0, cb_factors); });
    cb_pop_front(cb_rates, 1);
    cb_push_back(cb_factors, 1);
    packed(2);

    // The convolution
    cb_wait_front(cb_raw, raw_pages);
    begun(3);
    const uint32_t tiles = tiles_of(m), groups = groups_of(m);
    cb_reserve_back(cb_keys, key), cb_reserve_back(cb_parts, 4);
    pack_reconfig_data_format(cb_keys);
    tile_regs_acquire();
    reconfig_data_format(cb_raw, cb_taps);
    mul_init(cb_raw, cb_taps);
    for (uint32_t t = 0; t < tiles; ++t)
        for (uint32_t i = 0; i < taps; ++i) mul_tiles(cb_raw, cb_taps, (first+i)*wide+32*t, i, t);
#if NN_NORM_FIRST                                               // behind the products: after a copy to DST what is empty there is no longer zero
    copy_from(cb_scale);
    copy_tile(cb_scale, scale_tile, 4);
#endif
    MATH((activate(m), line_up(m, groups)));
    end_math([=] {
        for (uint32_t t = 0; t < key; ++t) put(4+t, cb_keys, t);
        for (uint32_t t = 0; t < tiles; ++t) put(t, cb_parts, t);
    });
    cb_push_back(cb_keys, key), cb_push_back(cb_parts, 4);
    sign(cb_filed);
    packed(3);

    // Every row times the rows before it
    cb_wait_front(cb_keys, key), cb_wait_front(cb_parts, 4);
    begun(4);
    cb_wait_front(cb_decay, 1);
    const bool window = read_tile_value(cb_decay, 0, how_many);
    if (window) cb_wait_front(cb_kept, key);
    begun(5);
    cb_reserve_back(cb_pairs, 1), cb_reserve_back(cb_coefs, key+1);
    tile_regs_acquire();
    product_of(cb_x, cb_keys, true, 1, key);
    for (uint32_t t = 0; t < key; ++t) matmul_block(cb_x, cb_keys, t, t, 1, true, 1, 1, key);
    for (uint32_t t = 0; window && t < key; ++t) matmul_block(cb_x, cb_kept, t, t, 0, true, 1, 1, key);
    copy_from(cb_decay);
    copy_tile(cb_decay, 0, 2);
    MATH((weigh(groups, window)));
    end_math<true>([] { put(1, cb_pairs); });
    cb_push_back(cb_pairs, 1);
    cb_pop_front(cb_decay, 1);
    cb_pop_front(cb_keys, key);
    packed(5);
    cb_wait_front(cb_pairs, 1);
    begun(6);
    const uint32_t pairs = get_tile_address(cb_pairs, 0);
    tile_regs_acquire();
    if (window) MATH((solve_window(groups, pairs)));
    end_math([=] { if (window) put(3, cb_coefs, key); });

    if (!beside) keys(m, groups, pairs);
    cb_push_back(cb_coefs, key+1);   // W is here. With another lane, X needs its own signal.
    packed(6);
    return {m, pairs, window, beside};
}

// S <- exp(-C) S + the sum of exp(C_i-C) k_i e_i
inline void fold(bool empty) {
    cb_wait_front(cb_state_exact, state), cb_wait_front(cb_kept, kept_tiles), cb_wait_front(cb_decay, 1);
    begun(7);
    cb_reserve_back(cb_turned, key);
    pack_reconfig_data_format(cb_turned);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_kept);
    transpose_init(cb_kept);
    for (uint32_t t = 0; t < key; ++t) transpose_tile(cb_kept, t, t);
    copy_from(cb_decay);
    copy_tile(cb_decay, 0, 4);
    MATH((share()));
    end_math([] { for (uint32_t t = 0; t < key; ++t) put(t, cb_turned, t); });
    cb_push_back(cb_turned, key);
    cb_wait_front(cb_turned, key);
    for (uint32_t t = 0; t < key; ++t) {
        tile_regs_acquire();
        if (!empty) {
            copy_from(cb_state_exact);
            for (uint32_t v = 0; v < value; ++v) copy_tile(cb_state_exact, t*value+v, v);
            copy_tile(cb_decay, 0, 4);
            MATH((decay()));
        }
        product_of(cb_turned, cb_kept, false, value);
        matmul_block(cb_turned, cb_kept, t, key, 0, false, value, 1, 1);
        end_math([t] { for (uint32_t v = 0; v < value; ++v) put(v, cb_state_exact, t*value+v); });
    }
    cb_pop_front(cb_turned, key), cb_pop_front(cb_kept, kept_tiles), cb_pop_front(cb_decay, 1);
    sign(cb_folded), sign(cb_fresh);
    cb_wait_front(cb_fresh, 1);
    cb_pop_front(cb_fresh, 1);
    packed(7);
}

// The errors and the outputs. last: of the run
inline void finish(const Pass& pass, bool empty, bool last) {
    const uint32_t m = rows == 1 ? 1 : pass.tokens, tiles = tiles_of(m), groups = groups_of(m);
    cb_reserve_back(cb_errors, value), cb_reserve_back(cb_out, value);
    begun(8);
    tile_regs_acquire();
    copy_from(cb_pairs);
    copy_tile(cb_pairs, 0, 0);
#if !NN_NORM_FIRST
    copy_tile(cb_scale, scale_tile, 2);
#endif
    for (uint32_t t = 0; t < tiles; ++t) copy_tile(cb_parts, t, 4+t);
    MATH((solve_values(m, groups, pass.pairs)));
    if (NN_KEYS_BESIDE && pass.beside) cb_wait_front(cb_again, 1);
    cb_wait_front(cb_coefs, key+1), cb_wait_front(cb_state_exact, state);
    if (pass.window) cb_wait_front(cb_kept, kept_tiles);
    begun(9);
    product_of(cb_xw, cb_state, false, value, key+1);
    for (uint32_t t = 0; !empty && t < key; ++t) matmul_block(cb_xw, cb_state, t, t*value, 0, false, value, 1, key+1);
    if (pass.window) matmul_block(cb_xw, cb_kept, key, key, 0, false, value, 1, key+1);
    MATH((results(m, groups)));
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_errors);
    for (uint32_t t = 0; t < value; ++t) put(t, cb_errors, t);
    cb_push_back(cb_errors, value);
    packed(8);
    pack_reconfig_data_format(cb_out);
    for (uint32_t t = 0; t < value; ++t) put(t, cb_out, t);
    tile_regs_release();
    cb_push_back(cb_out, value);
    packed(9);
    cb_pop_front(cb_coefs, key+1), cb_pop_front(cb_pairs, 1), cb_pop_front(cb_parts, 4);
    if (pass.window) cb_pop_front(cb_kept, kept_tiles);
    if (last) cb_pop_front(cb_state_exact, state), cb_pop_front(cb_state, state), cb_pop_front(cb_raw, raw_pages);
}

// The packer writes S where the k-th run has it. It has not brought it, and so does not know.
inline void aim(uint32_t k) {
    PACK(({
        auto& it = get_local_cb_interface(cb_state_exact);
        it.fifo_wr_ptr = it.fifo_limit-it.fifo_size+k%ahead*state*it.fifo_page_size;
    }));
}
}  // namespace

void kernel_main() {
    UNPACK((stamps(2)));
    PACK((stamps(4)));
    begun(1);
    compute_kernel_hw_startup(cb_raw, cb_taps, cb_keys);
    rsqrt_tile_init();
    MATH((sfpi::vConstIntPrgm0 = half_b, sfpi::vConstFloatPrgm1 = -1.44269504f, sfpi::vConstFloatPrgm2 = curve_3));
    Pass pass{};
    for (uint32_t runs = 0;;) {                                 // that are done
        cb_wait_front(cb_job, 1);
        const uint32_t job = read_tile_value(cb_job, 0, 0), a = read_tile_value(cb_job, 0, 1), b = read_tile_value(cb_job, 0, 2);
        cb_pop_front(cb_job, 1);
        if (job == job_end) break;
        if (job == job_pass || (NN_KEYS_BESIDE && job == job_without_keys)) pass = prepare(a, b, NN_KEYS_BESIDE && job == job_without_keys);
        else if (NN_KEYS_BESIDE && job == job_keys) {
            cb_reserve_back(cb_coefs, key);
            cb_wait_front(cb_parts, 4), cb_wait_front(cb_pairs, 1);
            keys(a, groups_of(a), get_tile_address(cb_pairs, 0));
            cb_push_back(cb_coefs, key);
            packed(6);
        } else if (job == job_fold) aim(runs), fold(a & is_empty);
        else finish(pass, a & is_empty, a & is_last), runs += (a & is_last) != 0;
    }
}
