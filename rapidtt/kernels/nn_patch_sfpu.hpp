#pragma once
// Numbers in DST in FP32, vector by vector, for the kernels of the encoder of images.
#include <cstdint>

namespace patch {
#if defined(TRISC_MATH) || defined(TRISC_PACK)
using sfpi::vFloat;
sfpi_inline vFloat load(uint32_t i) { return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>(); }
sfpi_inline void store(uint32_t i, vFloat x) { sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = x; }

// The rows 4g..4g+3 of a tile: four vectors, k = 0..3: the even and odd columns of the left half, those of the right half
constexpr uint32_t at(uint32_t g, uint32_t k) { return 16*(g/4)+8*(k/2)+2*(g%4)+k%2; }

// So many significant bits of x, the nearest ones: what comes behind would cut the others off.
template <uint32_t bits>
sfpi_inline vFloat rounded(vFloat x) {
    constexpr float apart = (1u << (24-bits))+1;
    const vFloat far = x*apart;
    const vFloat rest = far-x;
    return far-rest;
}
// The multiplier reads seven bits of the first factor of a product.
sfpi_inline vFloat seven_bits(vFloat x) { return rounded<7>(x); }

// Every one of these tiles of DST. scaled: times what stands two tiles behind it
template <uint32_t bits, bool scaled = false>
inline void round_tiles(uint32_t tiles) {
    for (uint32_t t = 0; t < tiles; ++t) {
        _llk_math_eltwise_sfpu_start_(t);
#pragma GCC unroll 8
        for (uint32_t i = 0; i < 32; ++i) {
            vFloat x = load(0);
            if constexpr (scaled) x = x*load(64);
            store(0, rounded<bits>(x));
            sfpi::dst_reg++;
        }
        _llk_math_eltwise_sfpu_done_();
    }
}
#endif
}  // namespace patch
