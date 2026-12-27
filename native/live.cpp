#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__)
#include <immintrin.h>
#else
#include "avx2neon_min.h"   // AVX2/SSE shim for other hosts (aarch64 NEON)
#endif
#include <vector>

// Experts some of whose inner values do nothing: their column of `down` is 0 in the release. A card needs neither that column nor their row of `up`.
//
// The 4 bits of a release (mxfp4 in rapidtt/nn/weights.py) have an exponent for 32 inputs of an output, and a tile one for 16. The inputs of `down` are the
// inner values. So those that are left go into groups of 16, and where a group has some of several blocks of 32, their exponents differ for some of the
// outputs. Then it gets the exponent with the least error, and what is between two values of the format goes to one of them: .5 and 1.5 units of a smaller
// exponent. rapid_nn_order() puts together what fits together, for tools/convert/live.py. rapid_nn_units() makes the units of nn/moe.py of an expert, for a
// host that loads it. The rows of `up` move as they are.

namespace {
constexpr int64_t side = 32, line = 16, tile_bytes = 576;
// An exponent can be so far below that of its group, or up to ways-1 above it: the group has the largest one, or one or two less.
constexpr int deepest = 7, ways = 3, depths = deepest+ways;
constexpr float scale_of[ways] = {1, 1/4.f, 1/16.f};
constexpr uint16_t nobody = 0xffff;

// By the codes of a tile: 5 is -.5 and 7 is 1.5 (WORTH there), and 8 more changes the sign
constexpr float worth[16] = {0, 1, 2, 3, 4, -.5f, 6, 1.5f, 0, -1, -2, -3, -4, .5f, -6, -1.5f};
constexpr float steps[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
constexpr uint8_t code_of[2][8] = {{0, 13, 1, 7, 2, 3, 4, 6}, {0, 5, 9, 15, 10, 11, 12, 14}};     // [negative][step]

// What becomes of a value of a block whose exponent is `depth` below that of its group: [depth][code], the next values below and above it, and how far they are,
// in units of the group. depth can be -1 and -2, too: then the largest values are cut off.
struct Table {
    uint8_t low[depths][16], high[depths][16];
    float below[depths][16], above[depths][16], error[depths][16];                          // below <= 0 <= above. error: the square of the smaller one
    Table() {
        for (int d = 0; d < depths; ++d)
            for (int c = 0; c < 16; ++c) {
                const float x = std::ldexp(worth[c], -(d-ways+1)), size = std::fabs(x);
                int k = 0;
                while (k < 7 && steps[k+1] <= size) ++k;
                const int up = steps[k] == size || k == 7 ? k : k+1;
                const bool negative = x < 0;
                const uint8_t near = code_of[negative][k], far = code_of[negative][up];
                low[d][c] = negative ? far : near, high[d][c] = negative ? near : far;
                below[d][c] = worth[low[d][c]]-x, above[d][c] = worth[high[d][c]]-x;
                const float e = std::min(std::fabs(below[d][c]), std::fabs(above[d][c]));
                error[d][c] = e*e;
            }
    }
};
const Table table;

int depth_of(int group, int one) { return std::min(group-one+ways-1, depths-1); }

float power(int k) {                                    // of two, from 2^-126 on
    const uint32_t bits = uint32_t(std::max(k, -126)+127) << 23;
    float x;
    std::memcpy(&x, &bits, 4);
    return x;
}

// The codes of `down`, an array for each input: [inputs][outputs], and the exponents of the blocks [inputs/16][outputs]
struct Open {
    std::vector<uint8_t> code, exponent;
};

// down: tiles [inputs/32][outputs/32]
void open(const uint8_t* down, int64_t inputs, int64_t outputs, Open& x) {
    x.code.resize(inputs*outputs), x.exponent.resize(inputs/line*outputs);
    for (int64_t i = 0; i < inputs/side; ++i)
        for (int64_t j = 0; j < outputs/side; ++j) {
            const uint8_t* tile = down+(i*(outputs/side)+j)*tile_bytes;
            for (int64_t g = 0; g < 64; ++g) {
                const int64_t output = j*side+g/32*16+g%16, first = i*side+g/16%2*line;
                x.exponent[first/line*outputs+output] = tile[g];
                const uint8_t* from = tile+64+8*g;
                for (int64_t k = 0; k < line; ++k) x.code[(first+k)*outputs+output] = from[k/2] >> k%2*4 & 15;
            }
        }
}

// For some inputs of a group: the largest exponent of those that are not 0, for every output
void largest(const Open& x, const uint16_t* who, int64_t count, int64_t outputs, uint8_t* most) {
    std::fill(most, most+outputs, 0);
    for (int64_t k = 0; k < count; ++k) {
        if (who[k] == nobody) continue;
        const uint8_t* code = &x.code[who[k]*outputs], *exponent = &x.exponent[who[k]/line*outputs];
        for (int64_t o = 0; o < outputs; ++o) most[o] = std::max<uint8_t>(most[o], code[o] & 7 ? exponent[o] : 0);
    }
}

// off[way][output] += the errors of these inputs if the group has the exponent most-way, in units of 4^most
void errors(const Open& x, const uint16_t* who, int64_t count, int64_t outputs, const uint8_t* most, float* off) {
    for (int64_t k = 0; k < count; ++k) {
        if (who[k] == nobody) continue;
        const uint8_t* code = &x.code[who[k]*outputs], *exponent = &x.exponent[who[k]/line*outputs];
        for (int way = 0; way < ways; ++way) {
            const float scale = std::ldexp(1.f, -2*way);
            float* to = off+way*outputs;
            for (int64_t o = 0; o < outputs; ++o)
                if (code[o] & 7) to[o] += scale*table.error[depth_of(most[o]-way, exponent[o])][code[o]];
        }
    }
}

// Some inputs that share an exponent: their numbers, the largest exponent for every output, and what goes wrong if theirs is another one, [depth][output] in units of
// the square of that one. Those of two of them add up to that of both.
struct Some {
    std::vector<uint16_t> who;
    std::vector<uint8_t> most;
    std::vector<float> off;

    Some(const Open& x, std::vector<uint16_t> them, int64_t outputs) : who(std::move(them)), most(outputs), off(depths*outputs) {
        largest(x, who.data(), who.size(), outputs, most.data());
        for (const auto i : who) {
            const uint8_t* code = &x.code[i*outputs], *exponent = &x.exponent[i/line*outputs];
            for (int d = 0; d < depths; ++d)
                for (int64_t o = 0; o < outputs; ++o)
                    if (code[o] & 7) off[d*outputs+o] += table.error[std::min(d+most[o]-exponent[o], depths-1)][code[o]];
        }
    }
};

// What goes wrong if both have one exponent, that with the least error for each output. If `into`, that becomes both of them.
double both(const Some& a, const Some& b, int64_t outputs, float share, Some* into) {
    double sum = 0;
    #pragma omp simd reduction(+:sum)
    for (int64_t o = 0; o < outputs; ++o) {
        const int most = std::max(a.most[o], b.most[o]);
        float least = 1e30f;
        for (int way = 0; way < ways; ++way) {
            const int da = std::min(most-way-a.most[o]+ways-1, depths-1), db = std::min(most-way-b.most[o]+ways-1, depths-1);
            const float off = scale_of[way]*(a.off[da*outputs+o]+share*b.off[db*outputs+o]);
            least = off < least ? off : least;
        }
        sum += least*power(2*(most-127));
    }
    if (into) {
        Some c = a;
        c.who.insert(c.who.end(), b.who.begin(), b.who.end());
        for (int64_t o = 0; o < outputs; ++o) {
            c.most[o] = std::max(a.most[o], b.most[o]);
            for (int d = 0; d < depths; ++d)
                c.off[d*outputs+o] = a.off[std::min(d+c.most[o]-a.most[o], depths-1)*outputs+o]+b.off[std::min(d+c.most[o]-b.most[o], depths-1)*outputs+o];
        }
        *into = std::move(c);
    }
    return sum;
}
} // namespace

// Which inner value stands where: slots [groups*16] get their numbers, or 0xffff where nobody is. down: the tiles of an expert, [inner/32][outputs/32]. There have to
// be slots enough for all that do something. Returns the error of `down` that comes of it, as a part of the sum of its squares, or a negative number.
extern "C" double rapid_nn_order(const uint8_t* down, int64_t inner, int64_t outputs, int64_t groups, uint16_t* slots) {
    if (!down || !slots || inner < side || inner%side || outputs%side || inner >= nobody) return -1;
    Open x;
    open(down, inner, outputs, x);
    std::vector<uint8_t> live(inner);
    double all = 0;
    for (int64_t i = 0; i < inner; ++i)
        for (int64_t o = 0; o < outputs; ++o)
            if (const uint8_t c = x.code[i*outputs+o]; c & 7) live[i] = 1, all += std::ldexp(worth[c]*worth[c], 2*(x.exponent[i/line*outputs+o]-127));
    std::fill(slots, slots+groups*line, nobody);
    std::vector<Some> rest;
    int64_t made = 0, left = 0;
    for (int64_t b = 0; b < inner/side; ++b) {
        std::vector<uint16_t> who;
        for (int64_t i = b*side; i < (b+1)*side; ++i) if (live[i]) who.push_back(i);
        while (int64_t(who.size()) >= line) {           // of one block: nothing changes
            if (made == groups) return -2;
            std::copy(who.begin(), who.begin()+line, slots+line*made++);
            who.erase(who.begin(), who.begin()+line);
        }
        left += who.size();
        if (who.size()) rest.emplace_back(x, std::move(who), outputs);
    }
    int64_t spare = (groups-made)*line-left;            // slots that nobody needs
    if (spare < 0) return -2;
    double error = 0;
    while (rest.size()) {
        // The largest one begins, and gets those that fit best to it. As long as there are slots to spare one that is nearly full stays alone.
        size_t first = 0;
        for (size_t k = 1; k < rest.size(); ++k) if (rest[k].who.size() > rest[first].who.size()) first = k;
        Some group = std::move(rest[first]);
        rest.erase(rest.begin()+first);
        double now = 0;
        int64_t room = line-int64_t(group.who.size());
        if (int64_t(rest.size()) <= groups-made-1) spare -= room, room = 0;             // there is a group for each of the others
        while (room && rest.size()) {
            if (room <= 2 && spare >= room) { spare -= room; break; }
            size_t best = 0;
            double least = 0;
            for (size_t k = 0; k < rest.size(); ++k) {
                const int64_t n = std::min<int64_t>(room, rest[k].who.size());
                const double c = (both(group, rest[k], outputs, float(n)/rest[k].who.size(), nullptr)-now)/n;
                if (!k || c < least) best = k, least = c;
            }
            auto& b = rest[best];
            const int64_t n = std::min<int64_t>(room, b.who.size());
            if (n < int64_t(b.who.size())) {
                const Some part(x, {b.who.begin(), b.who.begin()+n}, outputs);
                b = Some(x, {b.who.begin()+n, b.who.end()}, outputs);
                now = both(group, part, outputs, 1, &group);
            } else {
                now = both(group, b, outputs, 1, &group);
                rest.erase(rest.begin()+best);
            }
            room -= n;
        }
        if (made == groups) return -2;
        error += now;
        std::copy(group.who.begin(), group.who.end(), slots+line*made++);
    }
    return all ? error/all : 0;
}

// An expert as the cards have it, units() in nn/moe.py without a gate: up [width][inner/32] in mxfp4 or bfp2_t and down [inner/32][width] in mxfp4, `columns` tiles of inner
// values in a unit, and slots [units*columns*32]: which inner value of the matrices stands where. out: [units*2*columns*width] tiles, even bfp2_t in 576 bytes until rows_apart().
// changed: how many values of down are not those of the release any more, and the error, as a part of the sum of the squares; or null.
extern "C" int rapid_nn_units(const uint8_t* up, const uint8_t* down, int64_t width, int64_t inner, int64_t columns, const uint16_t* slots, int64_t units,
                              uint8_t* out, double* changed, uint32_t up_bytes) {
    if (up_bytes != tile_bytes && up_bytes != 320) return -1;
    if (!up || !down || !slots || !out || width < 8 || width%8 || inner%side || columns < 1 || units < 1) return -1;
    const int64_t outputs = width*side, tiles = units*columns, unit = 2*columns*width, page = 8, banks = 8;
    if (unit%(page*banks)) return -1;
    for (int64_t k = 0; k < tiles*side; ++k) if (slots[k] != nobody && slots[k] >= inner) return -2;
    Open x;
    open(down, inner, outputs, x);
    // Where tile t of unit u goes: its pages begin in bank u
    const auto place = [&](int64_t u, int64_t t) {
        const int64_t p = t/page;
        return out+((u*unit/page+p/banks*banks+(p%banks+u)%banks)*page+t%page)*tile_bytes;
    };
    const auto move_up = [&]<int64_t size>() {
        constexpr int64_t codes = (size-64)/64;         // bytes of 16 inputs of one output
        for (int64_t j = 0; j < tiles; ++j)
            for (int64_t k = 0; k < width; ++k) {
                uint8_t* to = place(j/columns, k*columns+j%columns);
                std::memset(to, 0, tile_bytes);
                for (int64_t s = 0; s < side; ++s) {
                    const uint16_t i = slots[j*side+s];
                    if (i == nobody) continue;
                    const uint8_t* from = up+(k*(inner/side)+i/side)*size;
                    for (int64_t half = 0; half < 2; ++half) {
                        const int64_t g = s/16*32+half*16+s%16, h = i%side/16*32+half*16+i%16;
                        to[g] = from[h];
                        std::memcpy(to+64+codes*g, from+64+codes*h, codes);
                    }
                }
            }
    };
    if (up_bytes == tile_bytes) move_up.operator()<tile_bytes>();
    else move_up.operator()<320>();
    std::vector<uint8_t> most(outputs), code(line*outputs);
    std::vector<float> off(ways*outputs), bias(outputs);        // bias: the sum of the errors of an output until now. All inner values are positive
    double wrong = 0, all = 0;
    int64_t moved = 0, count = 0;
    for (int64_t g = 0; g < tiles*2; ++g) {
        const uint16_t* who = slots+g*line;
        largest(x, who, line, outputs, most.data());
        std::fill(code.begin(), code.end(), 0);
        uint32_t blocks = 0, last = nobody;
        for (int64_t k = 0; k < line; ++k) if (who[k] != nobody && who[k]/side != last) last = who[k]/side, ++blocks;
        if (blocks > 1) {                               // the exponents of one block are the right ones for all that come from it
            std::fill(off.begin(), off.end(), 0.f);
            errors(x, who, line, outputs, most.data(), off.data());
            for (int64_t o = 0; o < outputs; ++o) {
                if (!most[o]) continue;
                int way = 0;
                for (int w = 1; w < ways; ++w) if (off[w*outputs+o] < off[way*outputs+o]) way = w;
                wrong += off[way*outputs+o]*power(2*(most[o]-127));
                most[o] -= way;
            }
        }
        for (int64_t k = 0; k < line; ++k) {
            if (who[k] == nobody) continue;
            const uint8_t* c = &x.code[who[k]*outputs], *e = &x.exponent[who[k]/line*outputs];
            uint8_t* to = &code[k*outputs];
            if (changed) for (int64_t o = 0; o < outputs; ++o) count += (c[o] & 7) != 0, all += worth[c[o]]*worth[c[o]]*power(2*(e[o]-127));
            if (blocks == 1) {
                std::memcpy(to, c, outputs);
                continue;
            }
            for (int64_t o = 0; o < outputs; ++o) {
                if (!(c[o] & 7)) continue;
                const int d = depth_of(most[o], e[o]);
                const float below = table.below[d][c[o]], above = table.above[d][c[o]];
                const bool higher = -below != above ? -below > above : bias[o] < 0;
                to[o] = higher ? table.high[d][c[o]] : table.low[d][c[o]];
                bias[o] += (higher ? above : below)*power(most[o]-127);
                moved += below != 0 || above != 0;
            }
        }
        for (int64_t j = 0; j < width; ++j) {           // piece after piece of the outputs, in each the rows of all columns
            const int64_t piece = width/8, row = g/2%columns;
            uint8_t* to = place(g/2/columns, columns*width+(j/piece*columns+row)*piece+j%piece);
            if (g%2 == 0) std::memset(to, 0, tile_bytes);
            for (int64_t o = 0; o < side; ++o) {
                const int64_t h = o/16*32+g%2*16+o%16;
                uint8_t* line_ = to+64+8*h, any = 0;
                for (int64_t k = 0; k < line; ++k) {
                    const uint8_t c = code[k*outputs+j*side+o];
                    line_[k/2] |= c << k%2*4, any |= c;
                }
                to[h] = any ? most[j*side+o] : 0;
            }
        }
    }
    if (changed) changed[0] = count ? double(moved)/count : 0, changed[1] = all ? wrong/all : 0;
    return 0;
}

namespace {
// An expert whose steps read of `down` only the rows of the inner values that are not 0 (nn/moe.py: SPARSE). in: [units*2*columns*width] tiles of 576 bytes, as rapid_nn_units() and
// units() of nn/moe.py give them, tile t of unit u in a page of the bank that this begins with. out: pages of 4,608 bytes (3,584 for bfp2_t) to the eight banks in turns. In a bank
// stand for every unit, one behind the other, 12 tiles of `up` and 768 bytes of the exponents of `down`, then for every unit those of its rows that come first, `kept` of them, and then for
// every unit the others. For piece x of `up` and of the exponents and for the i-th row of unit u that is bank (x+u)%8 and (i+u)%8. first: [units][inner values of a unit] bits, the lowest
// one of a byte first: `kept` of each unit are 1, and these come first. null: all of them do. kernels/nn_experts.hpp says how the words of these stand.
template<int64_t up_bytes>
int rows_apart(const uint8_t* in, int64_t width, int64_t units, const uint8_t* first, int64_t kept, uint8_t* out) {
    constexpr int64_t page = 8, banks = 8, all = 192, half = all/2, of_up = half*up_bytes/banks, of_exponents = 768, upper = of_up+of_exponents;
    constexpr int64_t page_bytes = page/2*(up_bytes+tile_bytes);
    if (!in || !out || width < 8 || width%8 || half%width || units < 1) return -1;
    const int64_t columns = half/width, slots = columns*side, row = width*side/2, piece = width/8;
    if (!first) kept = slots;
    if (kept < 0 || kept > slots || kept%banks) return -1;
    const auto tile = [&](int64_t u, int64_t t) {
        const int64_t p = t/page;
        return in+((u*(all/page)+p/banks*banks+(p%banks+u)%banks)*page+t%page)*tile_bytes;
    };
    // So many bytes from there on in a bank, which can go on in the next page of it
    const auto put = [&](int64_t bank, int64_t at, const uint8_t* from, int64_t n) {
        while (n) {
            const int64_t in_page = at%page_bytes, now = std::min(n, page_bytes-in_page);
            std::memcpy(out+(at/page_bytes*banks+bank)*page_bytes+in_page, from, now);
            from += now, at += now, n -= now;
        }
    };
    std::vector<uint8_t> rows(slots*row), exponents(2*columns*width*side);
    for (int64_t u = 0; u < units; ++u) {
        for (int64_t t = 0; t < half; ++t) put((t/12+u)%banks, u*upper+t%12*up_bytes, tile(u, t), up_bytes);
        for (int64_t c = 0; c < columns; ++c)
            for (int64_t i = 0; i < width/8; ++i) {
                const uint8_t* some[8];                 // the tiles of 8*32 outputs
                for (int64_t j = 0; j < 8; ++j) {
                    const int64_t t = 8*i+j;
                    some[j] = tile(u, half+(t/piece*columns+c)*piece+t%piece);
                }
                for (int64_t face = 0; face < 4; ++face) {
                    const int64_t g = 2*c+face%2, part = face/2;       // group of 16 slots and half of 32 outputs
                    // A word holds two adjacent outputs each of tiles j and j+2. Interleave these words with those of j+4 and j+6.
                    for (int64_t j = 0; j < 2; ++j) {
                        const auto load = [&](int64_t k) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(some[j+k]+16*face)); };
                        const __m128i a = load(0), b = load(2), d = load(4), e = load(6);
                        const __m128i ab[2] = {_mm_unpacklo_epi16(a, b), _mm_unpackhi_epi16(a, b)}, de[2] = {_mm_unpacklo_epi16(d, e), _mm_unpackhi_epi16(d, e)};
                        const auto to = reinterpret_cast<__m128i*>(&exponents[g*width*side+i*256+(2*j+part)*64]);
                        for (int64_t n = 0; n < 2; ++n) {
                            _mm_storeu_si128(to+2*n, _mm_unpacklo_epi32(ab[n], de[n]));
                            _mm_storeu_si128(to+2*n+1, _mm_unpackhi_epi32(ab[n], de[n]));
                        }
                    }
                    // Eight adjacent outputs of the same tile, 16 slots each, to 16 words of eight outputs.
                    for (int64_t j = 0; j < 8; ++j) for (int64_t o = 0; o < 16; o += 8) {
                        const auto load = [&](int64_t n) { return _mm_loadl_epi64(reinterpret_cast<const __m128i*>(some[j]+64+8*(16*face+o+n))); };
                        const __m128i a = _mm_unpacklo_epi8(load(0), load(1)), b = _mm_unpacklo_epi8(load(2), load(3)), e = _mm_unpacklo_epi8(load(4), load(5)), f = _mm_unpacklo_epi8(load(6), load(7));
                        const __m128i ab[2] = {_mm_unpacklo_epi16(a, b), _mm_unpackhi_epi16(a, b)}, ef[2] = {_mm_unpacklo_epi16(e, f), _mm_unpackhi_epi16(e, f)};
                        const __m128i pairs[4] = {_mm_unpacklo_epi32(ab[0], ef[0]), _mm_unpackhi_epi32(ab[0], ef[0]), _mm_unpacklo_epi32(ab[1], ef[1]), _mm_unpackhi_epi32(ab[1], ef[1])};
                        const __m128i low = _mm_set1_epi8(15), both = _mm_set1_epi16(0x1001);
                        for (int64_t k = 0; k < 4; ++k) {       // each has eight bytes for the slots 4k, 4k+1, and for 4k+2, 4k+3: the even one in the lower half
                            const __m128i even = _mm_maddubs_epi16(_mm_and_si128(pairs[k], low), both), odd = _mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(pairs[k], 4), low), both);
                            alignas(16) uint32_t words[4];
                            _mm_store_si128(reinterpret_cast<__m128i*>(words), _mm_packus_epi16(even, odd));
                            const int64_t slot = 16*g+4*k, out_byte = i*128+j*16+part*8+o/2;
                            for (int64_t n = 0; n < 4; ++n) std::memcpy(&rows[(slot+n)*row+out_byte], words+(n%2*2+n/2), 4);
                        }
                    }
                }
            }
        for (int64_t x = 0; x < banks; ++x) put((x+u)%banks, u*upper+of_up, &exponents[x*of_exponents], of_exponents);
        for (int64_t s = 0, early = 0, late = kept; s < slots; ++s) {
            const int64_t i = !first || first[(u*slots+s)/8] >> s%8 & 1 ? early++ : late++;
            if (i == slots || (i < kept) != (i < early)) return -2;
            const int64_t near = kept/banks*row, far = (slots-kept)/banks*row;
            put((i+u)%banks, units*upper+(i < kept ? u*near : units*near+u*far)+(i < kept ? i : i-kept)/banks*row, &rows[s*row], row);
        }
    }
    return 0;
}
} // namespace

extern "C" int rapid_nn_rows_apart(const uint8_t* in, int64_t width, int64_t units, const uint8_t* first, int64_t kept, uint8_t* out, uint32_t up_bytes) {
    if (up_bytes == tile_bytes) return rows_apart<tile_bytes>(in, width, units, first, kept, out);
    if (up_bytes == 320) return rows_apart<320>(in, width, units, first, kept, out);
    return -1;
}
