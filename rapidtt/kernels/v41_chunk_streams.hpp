#pragma once
// The arithmetic of v41_chunk_collapse_compute.cpp (state::{distribute,project,normalize,run}) and of v41_hyper_gates_compute.cpp (hc::{squares,affine,activate}) for a program
// that needs both at once. The order of the operations, the constants and the bands of DST are the same. The places follow v41_chunk_collapse.hpp with BANDS=80
// and NORM_BANDS=16. squares_nonfinite() sums and checks in one pass.
#ifdef TRISC_MATH
namespace rows_sfpu {
using sfpi::vFloat;

sfpi_inline vFloat load(uint32_t i) { return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>(); }
sfpi_inline void store(uint32_t i, vFloat x) { sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = x; }

// Fold each row of eight lanes, returning its sum in every lane.
sfpi_inline vFloat sum_lanes(vFloat x) {
#pragma GCC unroll 3
    for (int offset = 4; offset; offset /= 2) {
        vFloat other = x;
#pragma GCC unroll 4
        for (int i = 0; i < offset; ++i) other = sfpi::subvec_shflror1(other);
        x += other;
    }
    return x;
}

// Transposing four copies broadcasts each of the four rows into a register.
sfpi_inline void expand_rows(vFloat& a, vFloat& b, vFloat& c, vFloat& d) {
    b = a;
    c = a;
    d = a;
    vFloat e = 0.f, f = 0.f, g = 0.f, h = 0.f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
}

sfpi_inline vFloat sum_rows(vFloat a) {
    vFloat b, c, d;
    expand_rows(a, b, c, d);
    return (a + b) + (c + d);
}

template <bool accumulate>
sfpi_inline void product(uint32_t dst, vFloat x, vFloat gate) {
    if constexpr (accumulate) store(dst, x * gate + load(dst));
    else store(dst, x * gate);
}

// ---- RAPIDTT_STATE_MODE=ResidualCollapse, RAPIDTT_STATE_WIDE=1 ----------
namespace rc {
constexpr uint32_t streams = 4, bands = 80, span = 5, lanes = 2 * span;
constexpr uint32_t branch = 4, updated = 32, gates = span * 5;
constexpr uint32_t collapsed = updated + streams * span, squares = collapsed + span;
constexpr uint32_t pre = 0, post = 1, comb = 2;
constexpr uint32_t inputs = 2, outputs = 2, pack_first = 2, coeff_at = gates + 1;

template <int group>
sfpi_inline void broadcast(vFloat& a, vFloat& b, vFloat& c, vFloat& d) {
    a = load(2 * gates);
    const sfpi::vInt col = sfpi::vConstTileId & 14;
    v_if (col != 2 * group) { a = 0.f; }
    v_endif;
    a = sum_lanes(a);
    expand_rows(a, b, c, d);
}

template <uint32_t src>
__attribute__((noinline)) void distribute() {
    constexpr bool add = src != 0 && src != branch;
    constexpr uint32_t dst = src == branch ? 0 : 2 * updated;
    vFloat a, b, c, d;
    broadcast<src == branch ? post : comb + src>(a, b, c, d);
#pragma GCC unroll 10
    for (uint32_t i = 0; i < lanes; ++i) {
        const vFloat x = load(lanes * src + i);
        product<add>(dst + i, x, a);
        product<add>(dst + i + lanes, x, b);
        product<add>(dst + i + 2 * lanes, x, c);
        product<add>(dst + i + 3 * lanes, x, d);
    }
}

sfpi_inline void project() {
    vFloat a, b, c, d;
    broadcast<pre>(a, b, c, d);
    constexpr uint32_t src = 2 * updated;
#pragma GCC unroll 10
    for (uint32_t i = 0; i < lanes; ++i) {
        vFloat x = load(src + i) * a;
        x = load(src + i + lanes) * b + x;
        x = load(src + i + 2 * lanes) * c + x;
        store(2 * collapsed + i, load(src + i + 3 * lanes) * d + x);
    }
#pragma GCC unroll 10
    for (uint32_t i = 0; i < lanes; ++i) {
        const vFloat x = load(2 * collapsed + i);
        store(2 * squares + i, sum_rows(x * x));
    }
}

inline void run() {
    _llk_math_eltwise_sfpu_start_(0);
    distribute<0>();
    distribute<1>();
    distribute<2>();
    distribute<3>();
    distribute<branch>();
#pragma GCC unroll 40
    for (uint32_t i = 0; i < lanes * streams; ++i) store(2 * updated + i, load(2 * updated + i) + load(i));
    project();
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace rc

// ---- ResidualCollapse, WIDE, EP_FOLD (owner, single Shared) -------------
namespace rcf {
constexpr uint32_t streams = 4, span = 5, lanes = 2 * span;
constexpr uint32_t branch = 4, updated = 32, gates = 11 * span;
constexpr uint32_t collapsed = updated + streams * span, squares = collapsed + span;
constexpr uint32_t pre = 0, post = 1, comb = 2;
constexpr uint32_t inputs = 4, outputs = 2, pack_first = 2, coeff_at = gates + 1, meta_at = 1024 * inputs - 48;

template <int group>
sfpi_inline void broadcast(vFloat& a, vFloat& b, vFloat& c, vFloat& d) {
    a = load(2 * gates);
    const sfpi::vInt col = sfpi::vConstTileId & 14;
    v_if (col != 2 * group) { a = 0.f; }
    v_endif;
    a = sum_lanes(a);
    expand_rows(a, b, c, d);
}

template <uint32_t src>
__attribute__((noinline)) void distribute() {
    constexpr bool add = src != 0 && src != branch;
    constexpr uint32_t dst = src == branch ? 0 : 2 * updated;
    vFloat a, b, c, d;
    broadcast<src == branch ? post : comb + src>(a, b, c, d);
#pragma GCC unroll 10
    for (uint32_t i = 0; i < lanes; ++i) {
        const vFloat x = load(lanes * src + i);
        product<add>(dst + i, x, a);
        product<add>(dst + i + lanes, x, b);
        product<add>(dst + i + 2 * lanes, x, c);
        product<add>(dst + i + 3 * lanes, x, d);
    }
}

sfpi_inline void project() {
    vFloat a, b, c, d;
    broadcast<pre>(a, b, c, d);
    constexpr uint32_t src = 2 * updated;
#pragma GCC unroll 10
    for (uint32_t i = 0; i < lanes; ++i) {
        vFloat x = load(src + i) * a;
        x = load(src + i + lanes) * b + x;
        x = load(src + i + 2 * lanes) * c + x;
        store(2 * collapsed + i, load(src + i + 3 * lanes) * d + x);
    }
#pragma GCC unroll 10
    for (uint32_t i = 0; i < lanes; ++i) {
        const vFloat x = load(2 * collapsed + i);
        store(2 * squares + i, sum_rows(x * x));
    }
}

inline void fold(uint32_t count) {
    const float error = __builtin_nanf("");
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t i = 0; i < lanes; ++i) {
        vFloat sum = 0.f;
        if (count > 6) sum = error;
        else {
            for (uint32_t k = 0; k < count; ++k) sum += load((branch + k) * lanes + i);
            sum += load((branch + 6) * lanes + i);
            v_if (!sfpi::is_finite(sum)) { sum = error; }
            v_endif;
        }
        store(branch * lanes + i, sum);
    }
    _llk_math_eltwise_sfpu_done_();
}

inline void run() {
    _llk_math_eltwise_sfpu_start_(0);
    distribute<0>();
    distribute<1>();
    distribute<2>();
    distribute<3>();
    distribute<branch>();
#pragma GCC unroll 40
    for (uint32_t i = 0; i < lanes * streams; ++i) store(2 * updated + i, load(2 * updated + i) + load(i));
    project();
    _llk_math_eltwise_sfpu_done_();
}

}  // namespace rcf

// ---- RAPIDTT_STATE_MODE=Normalize (span 1) -----------------------------
namespace norm {
constexpr uint32_t width = 5120, partials = 80 * 16, norm_cols = width / 16;
constexpr uint32_t inputs = 2, outputs = 1;

inline void normalize() {
    constexpr uint32_t cols = norm_cols / 32, start = 2 * cols;
    vFloat even = 0.f, odd = 0.f;
#pragma GCC unroll 20
    for (uint32_t i = 0; i < partials / 32; i += 2) {
        even += load(start + i);
        odd += load(start + i + 1);
    }
    const vFloat sq = sum_lanes(sum_rows(even + odd));
    const vFloat inv = ckernel::sfpu::_calculate_sqrt_body_<false, true>(sq * (1.f / width) + 1.e-20f);
#pragma GCC unroll 10
    for (uint32_t i = 0; i < cols; ++i) store(i, (load(i) * inv) * load(cols + i));
}

inline void run() {
    _llk_math_eltwise_sfpu_start_(0);
    normalize();
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace norm

// ---- hyper_gates (RAPIDTT_HC_BURST, not VEC_PUSH) ----------------------------
namespace hc {
constexpr uint32_t streams = 4, width = streams * 5120, gate_words = 32;
constexpr uint32_t tile_words = 1024, tiles = width / tile_words;
constexpr uint32_t strip = 64, bias_at = strip, scale_at = 2 * strip, scratch = 3 * strip;
constexpr uint32_t partial = scratch / 32, state = tile_words / 32;
constexpr float epsilon = 1.e-6f;

template <int steps>
sfpi_inline vFloat rotate(vFloat x) {
#pragma GCC unroll 4
    for (int i = 0; i < steps; ++i) x = sfpi::subvec_shflror1(x);
    return x;
}

sfpi_inline vFloat row_sum(vFloat x) {
    x += rotate<2>(x);
    return x + rotate<1>(x);
}

sfpi_inline vFloat column_sum(vFloat a) {
    vFloat b = a, c = a, d = a;
    vFloat e = 0.f, f = 0.f, g = 0.f, h = 0.f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    return ((a + b) + c) + d;
}

inline void squares(bool first) {
    _llk_math_eltwise_sfpu_start_(0);
    vFloat a = 0.f, b = 0.f;
#pragma GCC unroll 16
    for (uint32_t i = 0; i < tile_words / 32; i += 2) {
        const vFloat x = load(state + i), y = load(state + i + 1);
        a = x * x + a;
        b = y * y + b;
    }
    vFloat sum = a + b;
    if (!first) sum += load(partial);
    store(partial, sum);
    _llk_math_eltwise_sfpu_done_();
}

inline void nonfinite(bool first, bool last) {
    _llk_math_eltwise_sfpu_start_(0);
    vFloat s = 0.f;
    if (!first) s = load(0);
#pragma GCC unroll 8
    for (uint32_t i = 0; i < tile_words / 32; ++i) {
        v_if (!sfpi::is_finite(load(state + i))) { s += 1.f; }
        v_endif;
    }
    if (last) s = sum_rows(sum_lanes(s));
    store(0, s);
    _llk_math_eltwise_sfpu_done_();
}

// The sums of the squares, even and odd lanes apart, and the count of what is not finite, with one read of every vector.
inline void squares_nonfinite(bool first, bool last) {
    _llk_math_eltwise_sfpu_start_(0);
    vFloat a = 0.f, b = 0.f;
    vFloat nf = 0.f;
    if (!first) nf = load(0);
#pragma GCC unroll 16
    for (uint32_t i = 0; i < tile_words / 32; i += 2) {
        const vFloat x = load(state + i), y = load(state + i + 1);
        v_if (!sfpi::is_finite(x)) { nf += 1.f; }
        v_endif;
        v_if (!sfpi::is_finite(y)) { nf += 1.f; }
        v_endif;
        a = x * x + a;
        b = y * y + b;
    }
    vFloat sum = a + b;
    if (!first) sum += load(partial);
    store(partial, sum);
    if (last) nf = sum_rows(sum_lanes(nf));
    store(0, nf);
    _llk_math_eltwise_sfpu_done_();
}

inline void affine() {
    _llk_math_eltwise_sfpu_start_(0);
    const vFloat cols = column_sum(load(partial));
    const vFloat sq = row_sum(cols + rotate<4>(cols));
    const vFloat inv = ckernel::sfpu::_calculate_sqrt_body_<false, true>(sq * (1.f / width) + 1.e-20f);
#pragma GCC unroll 2
    for (uint32_t i = 0; i < 2; ++i)
        store(i, (load(i) * inv) * load(scale_at / 32 + i) + load(bias_at / 32 + i));
    _llk_math_eltwise_sfpu_done_();
}

inline void activate() {
    _llk_math_eltwise_sfpu_start_(0);
    vFloat p = ckernel::sfpu::_sfpu_sigmoid_<true>(sfpi::clamp(load(0), -80.f, 80.f));
    const sfpi::vInt post = sfpi::vConstTileId & 8;
    v_if (post == 0) { p += epsilon; }
    v_else { p *= 2.f; }
    v_endif;
    store(0, p);

    const vFloat x = load(1);
    vFloat peak = sfpi::max(x, rotate<2>(x));
    peak = sfpi::max(peak, rotate<1>(peak));
    store(1, ckernel::sfpu::_sfpu_exp_accurate_<true>(x - peak));
#pragma GCC unroll 1
    for (uint32_t i = 0; i < 20; ++i) {
        vFloat m = load(1);
        m *= ckernel::sfpu::sfpu_reciprocal<false>(row_sum(m) + epsilon);
        if (i == 0) m += epsilon;
        store(1, m);
        const vFloat inv = ckernel::sfpu::sfpu_reciprocal<false>(column_sum(m) + epsilon);
        store(1, load(1) * inv);
    }
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace hc

// ---- v41_chunk_gates_fold: 40 partials of 4x16, 16+16+8 per tile ----
namespace hcfold {
inline void fold(uint32_t page) {
    _llk_math_eltwise_sfpu_start_(0);
    constexpr uint32_t stride = 2;
#pragma GCC unroll 4
    for (uint32_t j = 0; j < stride; ++j) {
        vFloat a = load(32 + j);
#pragma GCC unroll 4
        for (uint32_t i = 1; i < (page == 2 ? 8u : 16u); ++i) a += load(32 + j + i * stride);
        if (page) a += load(j);
        store(j, a);
    }
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace hcfold
}  // namespace rows_sfpu
#endif
