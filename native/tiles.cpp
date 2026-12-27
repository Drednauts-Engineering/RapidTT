#include <algorithm>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__)
#include <immintrin.h>
#else
#include "avx2neon_min.h"   // AVX2/SSE shim for other hosts (aarch64 NEON)
#endif

// Tiles of rapidtt/nn/weights.py from whole matrices, for tools/convert. The NumPy code there says what they are, and gives the same bytes.

namespace {
constexpr int64_t side = 32, group = 16, most = 512;

__m256 power_of_two(int k) {                            // -126 to 127
    return _mm256_castsi256_ps(_mm256_set1_epi32((k+127) << 23));
}

float sum(__m256 low, __m256 high) {                    // in the order of numpy.sum
    const auto v = _mm256_add_ps(low, high);
    const auto h = _mm256_hadd_ps(v, v);
    return (_mm_cvtss_f32(_mm256_castps256_ps128(h))+_mm_cvtss_f32(_mm_movehdup_ps(_mm256_castps256_ps128(h)))) +
           (_mm_cvtss_f32(_mm256_extractf128_ps(h, 1))+_mm_cvtss_f32(_mm_movehdup_ps(_mm256_extractf128_ps(h, 1))));
}

// 16 values that share an exponent: that of the largest one or the next, or `below` it, which cuts the largest one off and halves the error of the others. The one
// with the least error. The magnitudes in units, and the exponent.
int round_group(const float* x, int bits, __m256i code[2], int below = 0) {
    const auto magnitude = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 a[2] = {_mm256_and_ps(_mm256_loadu_ps(x), magnitude), _mm256_and_ps(_mm256_loadu_ps(x+8), magnitude)};
    auto peak = _mm256_max_ps(a[0], a[1]);
    peak = _mm256_max_ps(peak, _mm256_permute2f128_ps(peak, peak, 1));
    peak = _mm256_max_ps(peak, _mm256_shuffle_ps(peak, peak, 0x4e));
    peak = _mm256_max_ps(peak, _mm256_shuffle_ps(peak, peak, 0xb1));
    uint32_t raw = uint32_t(_mm_cvtsi128_si32(_mm_castps_si128(_mm256_castps256_ps128(peak))));
    int exponent = int(raw >> 23)-127;
    if (exponent < -100) {                              // zero, or nearly
        code[0] = code[1] = _mm256_setzero_si256();
        return -1000;
    }
    const auto top = _mm256_set1_ps(float((1 << (bits-1))-1));
    const int fraction = bits-2;
    float least = 0;
    int chosen = exponent;
    __m256 kept[2];
    for (int e = exponent-below; e <= exponent+1; ++e) {
        const auto unit = power_of_two(e-fraction), inverse = power_of_two(fraction-e);
        __m256 m[2], d[2];
        for (int i = 0; i < 2; ++i) {
            m[i] = _mm256_min_ps(_mm256_round_ps(_mm256_mul_ps(a[i], inverse), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), top);
            d[i] = _mm256_sub_ps(_mm256_mul_ps(m[i], unit), a[i]);
            d[i] = _mm256_mul_ps(d[i], d[i]);
        }
        const float off = sum(d[0], d[1]);
        if (e == exponent-below || off < least) least = off, chosen = e, kept[0] = m[0], kept[1] = m[1];
    }
    for (int i = 0; i < 2; ++i) code[i] = _mm256_cvtps_epi32(kept[i]);
    return chosen;
}

// 16 values as line `line` of a tile: their exponent, and their codes, the first in the low bits. As round_group() otherwise.
int round_line(const float* x, int bits, uint8_t* tile, int64_t line, __m256i code[2], int below = 0) {
    const int size = 2*bits, e = round_group(x, bits, code, below);
    alignas(32) uint32_t c[group];
    bool live = false;
    for (int i = 0; i < 2; ++i) {
        const auto nonzero = _mm256_cmpgt_epi32(code[i], _mm256_setzero_si256());
        live |= !_mm256_testz_si256(nonzero, nonzero);
        const auto sign = _mm256_and_si256(_mm256_srli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+8*i)), 31), nonzero);
        _mm256_store_si256(reinterpret_cast<__m256i*>(c+8*i), _mm256_or_si256(code[i], _mm256_slli_epi32(sign, bits-1)));
    }
    tile[line] = live ? uint8_t(std::clamp(e+127, 0, 254)) : 0;
    uint8_t* to = tile+64+line*size;
    std::memset(to, 0, size);
    for (int i = 0; i < group; ++i) to[i*bits/8] |= uint8_t(c[i] << (i*bits%8));
    return e;
}

// A tile of 32 x 32 values, 64 groups in the order of its four faces, as 64 exponents and the codes.
void round_tile(const float* x, int bits, uint8_t* out) {
    __m256i code[2];
    for (int line = 0; line < 64; ++line) round_line(x+(line/32*16+line%16)*side+line/16%2*group, bits, out, line, code);
}
} // namespace

// x [down*32, across*32], the value of row r and column c at r*row + c*column. bits: 2, 4 or 8.
extern "C" int rapid_nn_pack(const float* x, int64_t down, int64_t across, int64_t row, int64_t column, int bits, uint8_t* out) {
    if (!x || !out || down < 1 || across < 1 || (bits != 2 && bits != 4 && bits != 8)) return -1;
    const int64_t bytes = 64+128*bits;
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < down; ++i)
        for (int64_t j = 0; j < across; ++j) {
            alignas(32) float tile[side*side];
            const float* from = x+(i*row+j*column)*side;
            if (column == 1)
                for (int64_t r = 0; r < side; ++r) std::memcpy(tile+r*side, from+r*row, side*sizeof(float));
            else
                for (int64_t c = 0; c < side; ++c) for (int64_t r = 0; r < side; ++r) tile[r*side+c] = from[r*row+c*column];
            round_tile(tile, bits, out+(i*across+j)*bytes);
        }
    return 0;
}

namespace {
// The nearest ones with five significant bits, halves to the even one: what a product in LoFi takes of a weight.
__m256 five_bits(__m256 x) {
    const auto raw = _mm256_castps_si256(x), odd = _mm256_and_si256(_mm256_srli_epi32(raw, 19), _mm256_set1_epi32(1));
    const auto up = _mm256_add_epi32(_mm256_add_epi32(raw, _mm256_set1_epi32((1 << 18)-1)), odd);
    return _mm256_castsi256_ps(_mm256_and_si256(up, _mm256_set1_epi32(-(1 << 19))));
}
} // namespace

// Error feedback, for tools/convert/fit.py, whose threads each call this for outputs of their own. Rounds some inputs of `across` tiles of
// outputs, the last input first, into tiles that are `stride` to a row of the matrix. w [rows, across*32]: the weights; they become the errors.
// more, likewise: what the errors of the inputs rounded before these add to them. back [rows, rows]: how much of the error of input k
// input i < k takes over. input: which inputs of the matrix they are. bits: 2, 4 or 8, or 5 for BFP8 with five significant bits. In 2 and 4 bits a group
// may have an exponent below that of its largest value, as rapid_nn_pack() never does: with weights like those of a model a tenth of the squared error less.
extern "C" int rapid_nn_fit(float* w, const float* more, const float* back, const int64_t* input, int64_t rows, int64_t across, int bits,
                            uint8_t* out, int64_t stride) {
    if (!w || !more || !back || !input || !out || rows < 1 || rows > most || across < 1 || across > stride ||
        (bits != 2 && bits != 4 && bits != 5 && bits != 8)) return -1;
    const bool five = bits == 5;
    if (five) bits = 8;
    for (int64_t j = 0; j < 2*across; ++j) {            // the outputs do not know of each other, but for the 16 that share an exponent
        alignas(32) float error[most][group], x[group];
        for (int64_t i = rows-1; i >= 0; --i) {
            const int64_t at = i*across*side+j*group;
            __m256 part[4][2];                          // so many as an addition takes cycles, more or less
            for (int h = 0; h < 2; ++h) {
                part[0][h] = _mm256_add_ps(_mm256_loadu_ps(w+at+8*h), _mm256_loadu_ps(more+at+8*h));
                part[1][h] = part[2][h] = part[3][h] = _mm256_setzero_ps();
            }
            for (int64_t k = i+1; k < rows; ++k) {
                const auto share = _mm256_broadcast_ss(back+i*rows+k);
                for (int h = 0; h < 2; ++h) part[k%4][h] = _mm256_fmadd_ps(share, _mm256_load_ps(error[k]+8*h), part[k%4][h]);
            }
            for (int h = 0; h < 2; ++h) {
                const auto want = _mm256_add_ps(_mm256_add_ps(part[0][h], part[1][h]), _mm256_add_ps(part[2][h], part[3][h]));
                _mm256_store_ps(x+8*h, five ? five_bits(want) : want);
            }
            __m256i code[2];
            const int64_t row = input[i]%side, line = row/16*32+j%2*16+row%16;
            const int e = round_line(x, bits, out+(input[i]/side*stride+j/2)*(64+128*bits), line, code, bits <= 4);
            const auto unit = e < -126 ? _mm256_setzero_ps() : power_of_two(e-bits+2);
            for (int h = 0; h < 2; ++h) {
                const auto sign = _mm256_and_ps(_mm256_load_ps(x+8*h), _mm256_set1_ps(-0.0f));
                const auto rounded = _mm256_or_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(code[h]), unit), sign);
                const auto off = _mm256_sub_ps(_mm256_loadu_ps(w+at+8*h), rounded);
                _mm256_store_ps(error[i]+8*h, off);
                _mm256_storeu_ps(w+at+8*h, off);
            }
        }
    }
    return 0;
}

// Codes of the MXFP4 of a release, [outputs, inputs/2] bytes, and its exponents, [outputs, inputs/32], as tiles in mxfp4: nothing is rounded.
extern "C" int rapid_nn_mxfp4(const uint8_t* codes, const uint8_t* exponents, int64_t outputs, int64_t inputs, uint8_t* out) {
    if (!codes || !exponents || !out || outputs < 1 || inputs < 1 || outputs%side || inputs%side) return -1;
    // A code of a release is the sign and a number for 0, .5, 1, 1.5, 2, 3, 4 or 6. WORTH there says what it is here: without a negative zero.
    const auto here = _mm_setr_epi8(0, 13, 1, 7, 2, 3, 4, 6, 0, 5, 9, 15, 10, 11, 12, 14);
    constexpr uint64_t low = 0x0f0f0f0f0f0f0f0fu;
    const int64_t across = outputs/side;
    int bad = 0;
    #pragma omp parallel for schedule(static) reduction(+:bad)
    for (int64_t i = 0; i < inputs/side; ++i)
        for (int64_t j = 0; j < across; ++j) {
            uint8_t* tile = out+(i*across+j)*576;
            for (int64_t line = 0; line < 64; ++line) {
                const int64_t output = j*side+line/32*16+line%16;
                uint64_t c;
                std::memcpy(&c, codes+(output*inputs+i*side+line/16%2*group)/2, 8);
                const auto x = _mm_shuffle_epi8(here, _mm_set_epi64x(int64_t(c >> 4 & low), int64_t(c & low)));
                c = uint64_t(_mm_extract_epi64(x, 1)) << 4 | uint64_t(_mm_cvtsi128_si64(x));
                std::memcpy(tile+64+line*8, &c, 8);
                const int e = exponents[output*inputs/side+i]+2;        // of 4 units
                bad += c && e > 254;
                tile[line] = c ? uint8_t(e) : 0;
            }
        }
    return bad ? -2 : 0;
}
