#pragma once

namespace {
inline uint32_t score_key(uint32_t bits) {
    const uint32_t mag = bits & 0x7fffffffu;
    return (bits >> 31) ? (0x7fffffffu - mag) : (0x80000000u + mag);
}

template <uint32_t parts>
inline void markov_best(const uint32_t* buf, uint32_t& m1_s, uint32_t& m1_id,
                        uint32_t& m2_s, uint32_t& m2_id, uint32_t& m3_s, uint32_t& m3_id) {
    constexpr uint32_t stride_w = 8;
    // Single-pass exact top-3 over sorted disjoint 640-col windows (s1 >= s2 >= s3; all IDs unique).
    m1_s = 0xff800000u; m1_id = 0xffffffffu; uint32_t m1_k = 0x007fffffu;
    m2_s = 0xff800000u; m2_id = 0xffffffffu; uint32_t m2_k = 0x007fffffu;
    m3_s = 0xff800000u; m3_id = 0xffffffffu; uint32_t m3_k = 0x007fffffu;
    auto push_k = [&](uint32_t s, uint32_t k, uint32_t id) {
        if (k > m1_k || (k == m1_k && id < m1_id)) {
            m3_s = m2_s; m3_id = m2_id; m3_k = m2_k;
            m2_s = m1_s; m2_id = m1_id; m2_k = m1_k;
            m1_s = s;    m1_id = id;    m1_k = k;
        } else if (k > m2_k || (k == m2_k && id < m2_id)) {
            m3_s = m2_s; m3_id = m2_id; m3_k = m2_k;
            m2_s = s;    m2_id = id;    m2_k = k;
        } else if (k > m3_k || (k == m3_k && id < m3_id)) {
            m3_s = s;    m3_id = id;    m3_k = k;
        }
    };
    for (uint32_t i = 0; i < parts; ++i) {
        const uint32_t base = stride_w * i;
        const uint32_t s1 = buf[base + 0];
        const uint32_t k1 = score_key(s1);
        if (__builtin_expect(k1 < m3_k, 1)) continue;
        push_k(s1, k1, buf[base + 1]);
        const uint32_t s2 = buf[base + 2];
        const uint32_t k2 = score_key(s2);
        if (k2 < m3_k) continue;
        push_k(s2, k2, buf[base + 3]);
        const uint32_t s3 = buf[base + 4];
        const uint32_t k3 = score_key(s3);
        if (k3 >= m3_k) push_k(s3, k3, buf[base + 5]);
    }
    if (m1_k == 0x007fffffu) m1_id = 0;
    if (m2_k == 0x007fffffu) m2_id = 0;
    if (m3_k == 0x007fffffu) m3_id = 0;
}
}  // namespace
