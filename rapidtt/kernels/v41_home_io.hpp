#pragma once
// TB1920 mover side: one 1,920-byte packet per page. Its last 128 bytes are the exponent-dictionary indices,
// 16 contiguous bytes per tile. Movers copy dictionary words by index; no arithmetic on a RISC-V.
namespace tbio {
constexpr uint32_t packet = 1920, index = 1792;
inline void header(uint32_t lut, uint32_t indices, uint32_t dst) {
    auto table = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(lut);
    auto id = reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(indices);
    auto h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    #pragma GCC unroll 2
    for (uint32_t j = 0; j < 2; ++j) {
        const auto p = id+8*j;
        const uint32_t i0 = p[0], i1 = p[1], i2 = p[2], i3 = p[3];
        const uint32_t i4 = p[4], i5 = p[5], i6 = p[6], i7 = p[7];
        const uint32_t w0 = table[i0], w1 = table[i1], w2 = table[i2], w3 = table[i3];
        const uint32_t w4 = table[i4], w5 = table[i5], w6 = table[i6], w7 = table[i7];
        h[j*8] = w0; h[j*8+1] = w1; h[j*8+2] = w2; h[j*8+3] = w3;
        h[j*8+4] = w4; h[j*8+5] = w5; h[j*8+6] = w6; h[j*8+7] = w7;
    }
}
#if EXPERT_FILL_TB
// The indices of a T1792-I packet are every other word of its last 256 bytes.
inline void indices(uint32_t packet_t1792, uint32_t dst) {
    const auto* from = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(packet_t1792 + 1540);
    auto* to = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + index);
    for (uint32_t i = 0; i < 32; i += 4) {
        const uint32_t w0 = from[2*i], w1 = from[2*i+2], w2 = from[2*i+4], w3 = from[2*i+6];
        to[i] = w0; to[i+1] = w1; to[i+2] = w2; to[i+3] = w3;
    }
}
#endif
}  // namespace tbio
