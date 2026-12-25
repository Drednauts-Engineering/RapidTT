#pragma once

// Threshold of the k largest normalized scores in at most sixteen sorted leaves.
// Each leaf supplies its first k scores in the column order of TopK-XL, folded
// into a half-tile for k=512. Reverse once if that leaf sorted in ascending order.
namespace dsa_rank {
inline uint32_t ordered(uint32_t bits) {
    return bits ^ ((0u-(bits>>31)) | 0x80000000u);
}

template<uint32_t k>
inline uint32_t select(uint32_t num_leaves, uint32_t first, uint32_t pages) {
    static_assert(k == 512 || k == 2048);
    auto sorted_pos = [](uint32_t r) {
        if constexpr (k == 2048) return (r%128)*16 + r/128;
        return ((r & 31u) << 4) | (((r >> 5) & 3u) << 2) | (r >> 7);
    };
    const uint32_t* arr[16];
    uint32_t rev[16], idx[16] = {}, probe[16] = {};
    arr[0] = reinterpret_cast<const uint32_t*>(first);
    for (uint32_t p = 1u; p < num_leaves; ++p)
        arr[p] = reinterpret_cast<const uint32_t*>(pages + p*k*4);
    for (uint32_t p = 0u; p < num_leaves; ++p)
        rev[p] = ordered(arr[p][0]) < ordered(arr[p][k-1]) ? (k-1) : 0u;

    auto get_k = [&](uint32_t p, uint32_t r) -> uint32_t {
        return r < k ? ordered(arr[p][sorted_pos(r) ^ rev[p]]) : 0u;
    };

    uint32_t gm0 = 0, gm1 = 0, gm2 = 0, gm3 = 0;
    uint32_t gb0 = 0, gb1 = 4, gb2 = 8, gb3 = 12;
    auto upd_group = [&](uint32_t g) {
        const uint32_t base = g << 2;
        const uint32_t p0 = probe[base], p1v = probe[base + 1u];
        const uint32_t p2 = probe[base + 2u], p3 = probe[base + 3u];
        uint32_t m01 = p0, b01 = base;
        if (p1v > m01) { m01 = p1v; b01 = base + 1u; }
        uint32_t m23 = p2, b23 = base + 2u;
        if (p3 > m23) { m23 = p3; b23 = base + 3u; }
        uint32_t m = m01, b = b01;
        if (m23 > m) { m = m23; b = b23; }
        if (g == 0u) { gm0 = m; gb0 = b; }
        else if (g == 1u) { gm1 = m; gb1 = b; }
        else if (g == 2u) { gm2 = m; gb2 = b; }
        else { gm3 = m; gb3 = b; }
    };
    auto pick_best = [&]() -> uint32_t {
        uint32_t m01 = gm0, b01 = gb0;
        if (gm1 > m01) { m01 = gm1; b01 = gb1; }
        uint32_t m23 = gm2, b23 = gb2;
        if (gm3 > m23) { m23 = gm3; b23 = gb3; }
        return (m23 > m01) ? b23 : b01;
    };

    // The largest step-th entry has at most num_leaves*(step-1) entries
    // strictly ahead of it. Discard its whole prefix only when the target
    // rank remains beyond it (ties may be consumed in any order here).
    uint32_t rem = k;
    for (uint32_t step = k/16; step >= 2u; step >>= 1) {
        const uint32_t thresh = num_leaves*(step - 1u) + 2u;
        if (rem < thresh) continue;
        for (uint32_t p = 0u; p < num_leaves; ++p)
            probe[p] = get_k(p, idx[p] + step - 1u);
        for (uint32_t g = 0u; g < 4u; ++g) upd_group(g);
        while (rem >= thresh) {
            const uint32_t best_p = pick_best();
            idx[best_p] += step;
            rem -= step;
            if (rem >= thresh) {
                probe[best_p] = get_k(best_p, idx[best_p] + step - 1u);
                upd_group(best_p >> 2);
            }
        }
    }
    for (uint32_t p = 0u; p < num_leaves; ++p)
        probe[p] = get_k(p, idx[p]);
    for (uint32_t g = 0u; g < 4u; ++g) upd_group(g);
    uint32_t ans_raw = 0xff800000u;
    while (rem > 0u) {
        const uint32_t best_p = pick_best();
        ans_raw = arr[best_p][sorted_pos(idx[best_p]) ^ rev[best_p]];
        ++idx[best_p];
        --rem;
        if (rem > 0u) {
            probe[best_p] = get_k(best_p, idx[best_p]);
            upd_group(best_p >> 2);
        }
    }
    return ans_raw;
}
} // namespace dsa_rank
