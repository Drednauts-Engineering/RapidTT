#pragma once

namespace dsa_entry {
#ifdef RAPIDTT_DSA_COMPRESS_WIDTH
constexpr uint32_t width = RAPIDTT_DSA_COMPRESS_WIDTH;
constexpr uint32_t capacity = RAPIDTT_ATTN_PREFIX;
constexpr bool paired = capacity == RAPIDTT_ATTN_CONTEXT/2;
constexpr bool latent = width == 512;
constexpr bool gated = paired && latent;
#ifdef RAPIDTT_DSA_PANELS
constexpr uint32_t batched_panels = RAPIDTT_DSA_PANELS;
#else
constexpr uint32_t batched_panels = 0;
#endif
static_assert((paired || capacity == RAPIDTT_ATTN_CONTEXT) && (latent || width == 128));
static_assert(batched_panels == 0 || batched_panels == 8 || batched_panels == 16);

// Paired input starts with two [latent, gate] pages. Otherwise gamma
// follows the single projection. Leave the final 256 words for controls.
constexpr uint32_t gamma_at = gated ? 2048 : width;
constexpr uint32_t phase_at = gamma_at+width;
constexpr uint32_t tiles = (phase_at+64+256+1023)/1024;
constexpr uint32_t meta_at = tiles*1024-256;
#else
constexpr uint32_t heads = RAPIDTT_DSA_Q_HEADS;
static_assert(heads == 1 || heads == 2 || heads == 4);
constexpr uint32_t phase_at = heads*128;
#endif

inline void interleave(volatile uint32_t* dst, const volatile uint32_t* src) {
    for (uint32_t i = 0; i < 32; ++i) {
        dst[2*i] = src[i];
        dst[2*i+1] = src[i+32];
    }
}

#ifdef TRISC_MATH
using sfpi::vFloat;

sfpi_inline vFloat load(uint32_t i) {
    return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>();
}

sfpi_inline void store(uint32_t i, vFloat x) {
    sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = x;
}

// Each four-row band of a 16-column face is two vectors, even then odd.
sfpi_inline void rope(uint32_t from, uint32_t to) {
    const vFloat x = load(from), y = load(from+1);
    const vFloat c = load(phase_at/32), s = load(phase_at/32+1);
    store(to, x*c-y*s);
    store(to+1, x*s+y*c);
}
#endif
}  // namespace dsa_entry
