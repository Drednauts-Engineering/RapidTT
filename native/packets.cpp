#include <cstdint>
#include <cstring>

// The packets of an expert on their way from the disk to its home on a card. rapidtt/v41/trits.py says what they are, and gives the same bytes.

namespace {
constexpr int lanes = 32;                                   // of an SFPU vector, words of 4 bytes
constexpr uint32_t low = 0x55555555;                        // the magnitudes among fields of two bits (sign, magnitude)

struct Vectors { alignas(32) uint32_t v[16][lanes]; };

// Bytes of five trits. The first four become fields in `four` (0, 1, 2 are 00, 01, 11), the last one in `fifth`. Whether all are valid.
bool trits(const uint8_t* in, uint8_t* four, uint8_t* fifth) {
    uint8_t most = 0;
    for (int i = 0; i < 4*lanes; ++i) {
        uint8_t x = in[i], out = 0;
        most = x > most ? x : most;
        const uint8_t e = uint8_t((x >= 81)+(x >= 162));
        x = uint8_t(x-81*e);
        const uint8_t d = uint8_t((x >= 27)+(x >= 54));
        x = uint8_t(x-27*d);
        const uint8_t c = uint8_t((x >= 9)+(x >= 18));
        x = uint8_t(x-9*c);
        const uint8_t b = uint8_t((x >= 3)+(x >= 6));
        x = uint8_t(x-3*b);
        out = uint8_t((x | x >> 1) | (b | b >> 1) << 2 | (c | c >> 1) << 4 | (d | d >> 1) << 6);
        four[i] = out;
        fifth[i] = uint8_t(e | e >> 1);
    }
    return most < 243;
}

bool page(const uint8_t* in, uint8_t* out) {
    Vectors p, m, o;                                        // the packet, the mantissas, the new packet
    for (int b = 0; b < 7; ++b) {
        uint32_t w[2*lanes];
        std::memcpy(w, in+b*sizeof w, sizeof w);
        for (int i = 0; i < lanes; ++i) p.v[2*b][i] = w[2*i], p.v[2*b+1][i] = w[2*i+1];
    }
    bool good = true;
    for (int j = 0; j < 3; ++j) {
        alignas(32) uint8_t fifth[4][4*lanes];
        for (int i = 0; i < 4; ++i)
            good &= trits(reinterpret_cast<const uint8_t*>(p.v[4*j+i]), reinterpret_cast<uint8_t*>(m.v[4*j+i]), fifth[i]);
        auto* all = reinterpret_cast<uint8_t*>(m.v[12+j]);
        for (int i = 0; i < 4*lanes; ++i) all[i] = uint8_t(fifth[0][i] | fifth[1][i] << 2 | fifth[2][i] << 4 | fifth[3][i] << 6);
    }
    std::memcpy(m.v[15], p.v[12], sizeof p.v[12]);
    std::memset(o.v[2], 0, sizeof o.v[2]);
    std::memset(o.v[7], 0, sizeof o.v[7]);
    std::memset(o.v[12], 0, sizeof o.v[12]);
    constexpr int first[] = {0, 3, 5, 8, 10}, second[] = {1, 4, 6, 9, 11}, signs[] = {2, 2, 7, 7, 12};
    for (int r = 0; r < 5; ++r)
        for (int i = 0; i < lanes; ++i) {
            const uint32_t c0 = m.v[3*r][i], c1 = m.v[3*r+1][i], c2 = m.v[3*r+2][i];
            const uint32_t s2 = c2 >> 1 & low, e0 = s2 & c0, e1 = s2 & ~c0 & low, both0 = e0 | e0 << 1, both1 = e1 | e1 << 1;
            o.v[first[r]][i] = (((c0 & ~both0) | e0 << 1) & ~both1) | (c1 & both1);
            o.v[second[r]][i] = (c1 & ~both1) | e1 << 1;
            o.v[signs[r]][i] |= ((c2 & low & ~s2) | (e0 & c0 >> 1)) << r%2;
        }
    std::memcpy(o.v[13], m.v[15], sizeof m.v[15]);
    for (int b = 0; b < 7; ++b) {
        uint32_t w[2*lanes];
        for (int i = 0; i < lanes; ++i) w[2*i] = o.v[2*b][i], w[2*i+1] = o.v[2*b+1][i];
        std::memcpy(out+b*sizeof w, w, sizeof w);
    }
    std::memcpy(out+7*2*4*lanes, p.v[13], sizeof p.v[13]);  // where a tile finds its exponents
    return good;
}
} // namespace

// T1792-I packets as TB1920 packets, of 1,792 and 1,920 bytes. -2: a byte is not five trits.
extern "C" int rapid_tb1920(const uint8_t* packets, int64_t count, uint8_t* out) {
    if (count < 0 || (count && (!packets || !out))) return -1;
    bool good = true;
    for (int64_t i = 0; i < count; ++i) good &= page(packets+i*1792, out+i*1920);
    return good ? 0 : -2;
}
