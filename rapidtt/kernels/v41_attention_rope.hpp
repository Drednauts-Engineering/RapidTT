#pragma once

#ifndef RAPIDTT_ATTN_CONTEXT
#define RAPIDTT_ATTN_CONTEXT 512
#endif

namespace attn {
constexpr uint32_t context = RAPIDTT_ATTN_CONTEXT;
static_assert(context == 512 || context == 2048 || context == 1048576);

#ifdef RAPIDTT_ATTN_PARTS
// Keep the RoPE tail in a single strip. Three workers own 192,192,128.
constexpr uint32_t strip = ((8+RAPIDTT_ATTN_PARTS-1)/RAPIDTT_ATTN_PARTS)*64;
constexpr uint32_t strip_width(uint32_t part) {
    return part+1 == RAPIDTT_ATTN_PARTS ? 512-part*strip : strip;
}
#endif

#ifdef RAPIDTT_ATTN_PREFIX
constexpr uint32_t visible(uint32_t pos) {
    // A product of 32 bits would wrap behind 4,096 direct positions.
    static_assert(!RAPIDTT_ATTN_PREFIX || RAPIDTT_ATTN_PREFIX == context/2 || RAPIDTT_ATTN_PREFIX == context);
    return !RAPIDTT_ATTN_PREFIX ? 0 : RAPIDTT_ATTN_PREFIX == context ? pos+1 : (pos+1)/2;
}
#endif

// Each data mover owns a different CB and leaves a line for alignment.
inline uint32_t* buffer() {
    const auto base = reinterpret_cast<uintptr_t>(graph_buf());
    return reinterpret_cast<uint32_t*>((base+63) & ~uintptr_t(63));
}

// The final 32 complex pairs, with two separately rounded products per output.
template <uint32_t width = 512>
inline void rotate(uint32_t* x, const uint32_t* phase, bool inverse = false) {
    x += width-64;
    for (uint32_t j = 0; j < 32; ++j) {
        const uint32_t c = phase[j], s = phase[32+j] ^ (inverse ? 0x80000000u : 0u);
        const uint32_t a = x[2*j], b = x[2*j+1];
        x[2*j] = fp::sub(fp::mul(a, c), fp::mul(b, s));
        x[2*j+1] = fp::add(fp::mul(a, s), fp::mul(b, c));
    }
}

inline uint32_t chunk_sum(const uint32_t* x, uint32_t n) {
    uint32_t i = 0, s = 0;
    if (n >= 8) {
        uint32_t lane[8];
        for (uint32_t j = 0; j < 8; ++j) lane[j] = x[j];
        for (i = 8; i+8 <= n; i += 8)
            for (uint32_t j = 0; j < 8; ++j) lane[j] = fp::add(lane[j], x[i+j]);
        for (uint32_t step = 1; step < 8; step *= 2)
            for (uint32_t j = 0; j < 8; j += 2*step) lane[j] = fp::add(lane[j], lane[j+step]);
        s = lane[0];
    }
    for (; i < n; ++i) s = fp::add(s, x[i]);
    return s;
}

// NumPy's contiguous pairwise reduction splits above 128 at a multiple of 8.
// Expand the tree in 16 scratch words instead of recursing on the RISC-V stack.
inline uint32_t sum(const uint32_t* x, uint32_t n, uint32_t* tree) {
    uint32_t width = 1;
    tree[0] = n;
    while (n > 128) {
        n = 0;
        for (uint32_t i = width; i-- > 0;) {
            const uint32_t size = tree[i];
            const uint32_t left = size > 128 ? (size/2 & ~7u) : size;
            tree[2*i] = left;
            tree[2*i+1] = size-left;
            if (size-left > n) n = size-left;
        }
        width *= 2;
    }
    for (uint32_t i = 0; i < width; ++i) {
        const uint32_t size = tree[i];
        tree[i] = chunk_sum(x, size);
        x += size;
    }
    for (; width > 1; width /= 2)
        for (uint32_t i = 0; i < width/2; ++i) tree[i] = fp::add(tree[2*i], tree[2*i+1]);
    return tree[0];
}

inline uint32_t rms(const uint32_t* x, uint32_t n, uint32_t eps, uint32_t* scratch) {
    for (uint32_t i = 0; i < n; ++i) scratch[i] = fp::mul(x[i], x[i]);
    const uint32_t mean = fp::div(sum(scratch, n, scratch+n), fp::from(n));
    return fp::sqrt(fp::add(mean, eps));
}

template <uint32_t width = 512>
inline void normalize(uint32_t* x, const uint32_t* gamma, uint32_t* scratch) {
    const uint32_t scale = rms(x, width, graph_f(1.e-20f), scratch);
    for (uint32_t i = 0; i < width; ++i) x[i] = fp::mul(fp::div(x[i], scale), gamma[i]);
}
}  // namespace attn
