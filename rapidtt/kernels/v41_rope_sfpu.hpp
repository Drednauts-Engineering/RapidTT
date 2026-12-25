#pragma once
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "v41_rope.hpp"

#ifdef TRISC_MATH
namespace dsa_row {
constexpr uint32_t data = coeffs/32;

sfpi_inline sfpi::vFloat load(uint32_t i) {
    return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>();
}

sfpi_inline void store(uint32_t i, sfpi::vFloat v) {
    sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = v;
}

// Consecutive SFPU vectors address the even and odd columns of four
// 16-word rows. The last two vectors therefore hold the real and imaginary
// components in exactly the same lane order as the phase vectors.
// tile: of DEST, with another head. The phases are those of the first tile.
template<bool inverse, uint32_t tile = 0>
sfpi_inline void rotate_tail() {
    constexpr uint32_t tail = data+head/32-2+32*tile;
    const sfpi::vFloat a = load(tail), b = load(tail+1), c = load(0);
    sfpi::vFloat s = load(1);
    if constexpr (inverse) s = -s;
    store(tail, a*c-b*s);
    store(tail+1, a*s+b*c);
}
} // namespace dsa_row
#endif
