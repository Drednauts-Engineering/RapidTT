#pragma once
// kv_formats: the official 1017 KV formats (tt-kernel.py of the release) on the SFPU.
// Every decision is an exact comparison or integer step; tests/kv_formats.py
// (sfpu_*) mirrors it and is checked against the reference arithmetic.
// Rows use the linear-page lane order: one band (two vectors, even and odd
// columns) is four 16-element rows, so a group of 16 is one row and a group
// of 32 is a row pair {0,1} or {2,3}.
#ifdef TRISC_MATH
namespace kv_formats {
using sfpi::vFloat;
using sfpi::vInt;
using sfpi::vUInt;

sfpi_inline vFloat ld(uint32_t i) { return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>(); }
sfpi_inline void st(uint32_t i, vFloat v) { sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = v; }
sfpi_inline vInt ldi(uint32_t i) { return sfpi::dst_reg[i].mode<sfpi::DataLayout::I32>(); }
sfpi_inline void sti(uint32_t i, vInt v) { sfpi::dst_reg[i].mode<sfpi::DataLayout::I32>() = v; }

// The reference quantizers read BF16 activations.
sfpi_inline vFloat bf16(vFloat x) {
    const vUInt b = sfpi::as<vUInt>(x);
    return sfpi::as<vFloat>((b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u);
}

template<int shift>
sfpi_inline vFloat rotated(vFloat x) {
#pragma GCC unroll 4
    for (int i = 0; i < shift; ++i) x = sfpi::subvec_shflror1(x);
    return x;
}

// Max of |x| over each 16-element row (even and odd vectors), in every lane.
sfpi_inline vFloat row_amax(vFloat even, vFloat odd) {
    vFloat m = sfpi::max(sfpi::abs(even), sfpi::abs(odd));
    m = sfpi::max(m, rotated<4>(m));
    m = sfpi::max(m, rotated<2>(m));
    return sfpi::max(m, rotated<1>(m));
}

// Then over row pairs {0,1} and {2,3}: SFPTRANSP of four copies broadcasts
// each row to a whole register (see horizontal_sum in v41_compressor_compute).
sfpi_inline vFloat pair_amax(vFloat rows) {
    vFloat a = rows, b = rows, c = rows, d = rows;
    vFloat e = 0.f, f = 0.f, g = 0.f, h = 0.f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    vFloat m = sfpi::max(a, b);
    v_if (sfpi::vConstTileId >= 32) { m = sfpi::max(c, d); }
    v_endif;
    return m;
}

// Biased exponent of 2^ceil(log2(fl(amax*fl(1/max)))): fl(amax*fl(1/448)) <= 2^k
// exactly when amax <= 448*2^k, and likewise for 6 (checked over all BF16 amax).
template<bool fp8>
sfpi_inline vInt e8m0(vFloat amax) {
    const vInt b = sfpi::as<vInt>(amax);  // amax > 0: plain signed integer steps
    vInt k = (b >> 23) - (fp8 ? 8 : 2);
    v_if ((b & 0x7fffff) > (fp8 ? 0x600000 : 0x400000)) { k = k + 1; }
    v_endif;
    return k;
}

// E2M1 magnitude index (0..7) of a/s, nearest even, from exact s*midpoint products.
sfpi_inline vInt e2m1_index(vFloat a, vFloat s) {
    vInt c = 0;
    v_if (a > s*0.25f) { c = 1; } v_endif;
    v_if (a >= s*0.75f) { c = 2; } v_endif;
    v_if (a > s*1.25f) { c = 3; } v_endif;
    v_if (a >= s*1.75f) { c = 4; } v_endif;
    v_if (a > s*2.5f) { c = 5; } v_endif;
    v_if (a >= s*3.5f) { c = 6; } v_endif;
    v_if (a > s*5.f) { c = 7; } v_endif;
    return c;
}

// E2M1 value of a magnitude index: 0, .5, 1, 1.5, 2, 3, 4, 6.
sfpi_inline vFloat e2m1_value(vInt c) {
    vInt bits = (((c >> 1) + 126) << 23) | ((c & 1) << 22);
    v_if (c < 2) { bits = 0; }
    v_endif;
    v_if (c == 1) { bits = 0x3f000000; }
    v_endif;
    return sfpi::as<vFloat>(bits);
}

// Nearest-even E4M3 of |y| <= 448, sign kept. Below 2^-6 the 2^-6 bias makes
// the 2^-9 subnormal step the binade's 3-bit step (the sum is exact).
sfpi_inline vFloat e4m3(vFloat y) {
    const vFloat a = sfpi::abs(y);
    vFloat bias = 0.f;
    v_if (a < 0x1p-6f) { bias = 0x1p-6f; }
    v_endif;
    const vUInt b = sfpi::as<vUInt>(a + bias);
    const vFloat r = sfpi::as<vFloat>((b + 0x7ffffu + ((b >> 20) & 1u)) & 0xfff00000u) - bias;
    return sfpi::copysgn(r, y);
}

// fl(1/6) as exact FP32 bits: the tie argument below needs a full-precision constant.
sfpi_inline vFloat sixth() { return sfpi::as<vFloat>(vInt(0x3e2aaaab)); }

// Cast(E4M3, fl(amax/6)), satfinite, amax >= 6*2^-9 a BF16 value. The product with
// fl(1/6) is off by at most an ulp, which only matters at an exact tie (amax = 6*mid):
// it then lands just above the midpoint, so an odd rounded-up result steps down.
sfpi_inline vFloat e4m3_scale(vFloat amax) {
    const vFloat t = sfpi::clamp(amax*sixth(), 0.f, 448.f);
    vFloat bias = 0.f;
    v_if (t < 0x1p-6f) { bias = 0x1p-6f; }
    v_endif;
    const vUInt b = sfpi::as<vUInt>(t + bias);
    const vInt r = sfpi::as<vInt>((b + 0x7ffffu + ((b >> 20) & 1u)) & 0xfff00000u);
    vFloat c = sfpi::as<vFloat>(r);
    const vFloat half = sfpi::as<vFloat>((r & 0x7f800000) - (4 << 23));
    v_if ((r & 0x100000) != 0) {
        v_if (amax == 6.f*((c - half) - bias)) { c = (c - half) - half; }
        v_endif;
    }
    v_endif;
    return c - bias;
}

// In place: MXFP4 (index Q/K, fp8=false) or FP8 E4M3 (window, fp8=true) with
// power-of-two scales per 32, over `bands` bands starting at vector `first`.
// `scratch` is a free DST vector pair.
template<bool fp8>
inline void mx_bands(uint32_t first, uint32_t bands, uint32_t scratch) {
#pragma GCC unroll 1
    for (uint32_t i = first; i < first + 2*bands; i += 2) {
        vFloat amax = pair_amax(row_amax(bf16(ld(i)), bf16(ld(i+1))));
        const vFloat low = fp8 ? 1.e-4f : 6.f*0x1p-126f;
        amax = sfpi::max(amax, low);
        const vInt k = e8m0<fp8>(amax);
        st(scratch, sfpi::as<vFloat>(k << 23));
        st(scratch+1, sfpi::as<vFloat>((vInt(254) - k) << 23));
#pragma GCC unroll 1
        for (uint32_t j = 0; j < 2; ++j) {
            const vFloat x = bf16(ld(i+j));
            vFloat q;
            if constexpr (fp8) {
                q = sfpi::abs(e4m3(sfpi::clamp(x*ld(scratch+1), -448.f, 448.f)));
            } else {
                q = e2m1_value(e2m1_index(sfpi::abs(x*ld(scratch+1)), 1.f));
            }
            // Sign last: the SFPU product would turn -0 into +0 (the reference keeps -0).
            st(i+j, sfpi::copysgn(q*ld(scratch), x));
        }
    }
}

// One band of the compressed-KV record (template t: shifts and lanes are immediates).
template<uint32_t t>
sfpi_inline void nvfp4_band(uint32_t i, uint32_t out, uint32_t scratch) {
    const vFloat amax = row_amax(bf16(ld(i)), bf16(ld(i+1)));
    const vFloat low = 6.f*0x1p-9f;
    st(scratch, e4m3_scale(sfpi::max(amax, low)));
#pragma GCC unroll 2
    for (uint32_t j = 0; j < 2; ++j) {
        const vFloat x = bf16(ld(i+j));
        vInt code = e2m1_index(sfpi::abs(x), ld(scratch));
        v_if (sfpi::as<vInt>(x) < 0) { code = code + 8; }
        v_endif;
        sti(out+j, ldi(out+j) | (code << (4*t)));
    }
    vFloat lanes = ld(out + 2 + t/4);
    v_if ((sfpi::vConstTileId & 14) == (int)(2*(t%4))) { lanes = ld(scratch); }
    v_endif;
    st(out + 2 + t/4, lanes);
}

// Compressed-KV record from a 512-wide row whose band t (dims 64t..64t+63) is the
// vector pair vector(t), +1. DST vectors out/out+1 receive the codes (word w,
// nibble t = dim 64t+w), out+2/out+3 the scale image (lane x<4 of row r: group
// 4x+r even, 16+4x+r odd; other lanes zero). `scratch` is one free DST vector.
template<class Vector>
inline void nvfp4_record(Vector vector, uint32_t out, uint32_t scratch) {
    sti(out, 0);
    sti(out+1, 0);
    st(out+2, 0.f);
    st(out+3, 0.f);
    nvfp4_band<0>(vector(0), out, scratch);
    nvfp4_band<1>(vector(1), out, scratch);
    nvfp4_band<2>(vector(2), out, scratch);
    nvfp4_band<3>(vector(3), out, scratch);
    nvfp4_band<4>(vector(4), out, scratch);
    nvfp4_band<5>(vector(5), out, scratch);
    nvfp4_band<6>(vector(6), out, scratch);
    nvfp4_band<7>(vector(7), out, scratch);
}
}  // namespace kv_formats
#endif
