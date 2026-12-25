#pragma once

namespace dsa_row {
// The first four SFPU vectors hold 32 interleaved (cos,sin) pairs followed
// by a broadcast inverse RMS. Flat data and optional gamma start after them.
constexpr uint32_t phase_offset = (RAPIDTT_ATTN_PREFIX ? 80 : 16)*4;
constexpr uint32_t coeffs = 128;
constexpr uint32_t head = 512;
constexpr uint32_t rank = 1280;

// Stage the two phase planes in the scale slot, unused until compute.
inline void interleave(uint32_t base) {
    auto* dst = reinterpret_cast<uint32_t*>(base);
    for (uint32_t i = 0; i < 32; ++i) {
        dst[2*i] = dst[64+i];
        dst[2*i+1] = dst[96+i];
    }
}
} // namespace dsa_row
