#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__)
#include <immintrin.h>
#else
#include "avx2neon_min.h"   // AVX2/SSE shim for other hosts (aarch64 NEON)
#endif

// The inner loops of tools/weights, which converts official weights to block floating point. The engine does not use them.

namespace {
constexpr int lanes = 8, group = 16, most = 128;

__m256 power_of_two(__m256i k) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k, _mm256_set1_epi32(127)), 23));
}

// Eight rows, one in each lane. x: the weights less the errors of the columns before these. bits: 2 or 4 for every row.
template<int first_step>
void quantize(__m256* x, __m256* error, const float* u, int64_t stride, const float* inverse, const int* bits, int cols) {
    const auto magnitude = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const auto sign = _mm256_castsi256_ps(_mm256_set1_epi32(int(0x80000000u)));
    alignas(32) int fraction[lanes];                    // bits after the leading one of the largest magnitude
    alignas(32) float largest[lanes];                   // that magnitude in units
    for (int l = 0; l < lanes; ++l) {
        fraction[l] = bits[l]-2;
        largest[l] = float((1 << (bits[l]-1))-1);
    }
    const auto shift = _mm256_load_si256(reinterpret_cast<const __m256i*>(fraction));
    const auto top = _mm256_load_ps(largest);
    const auto round = [&](__m256 a, __m256 unit, __m256 inverse_unit) {
        const auto q = _mm256_round_ps(_mm256_mul_ps(a, inverse_unit), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        return _mm256_mul_ps(_mm256_min_ps(q, top), unit);
    };
    for (int first = 0; first < cols; first += group) {
        auto* w = x+first;
        const float* block = u+first*stride+first;
        auto peak = _mm256_set1_ps(1e-30f);
        for (int j = 0; j < group; ++j) peak = _mm256_max_ps(peak, _mm256_and_ps(w[j], magnitude));
        const auto raw = _mm256_castps_si256(peak);
        auto exponent = _mm256_sub_epi32(_mm256_srli_epi32(raw, 23), _mm256_set1_epi32(127));
        // Just below a power of two log2f() rounds up to it. The sets of 1214 were made that way, so do the same here.
        const auto below = _mm256_cmpgt_epi32(_mm256_and_si256(raw, _mm256_set1_epi32(0x7fffff)),
                                              _mm256_set1_epi32(0x7fffff-64));
        if (!_mm256_testz_si256(below, below)) {
            alignas(32) float value[lanes];
            alignas(32) int floors[lanes];
            _mm256_store_ps(value, peak);
            for (int l = 0; l < lanes; ++l) floors[l] = int(std::floor(std::log2(value[l])));
            exponent = _mm256_load_si256(reinterpret_cast<const __m256i*>(floors));
        }
        // The neighbours share the exponent with the least squared error of plain rounding, the lowest of equal ones.
        auto least = _mm256_set1_ps(INFINITY);
        auto best = exponent;
        for (int step = first_step; step <= 1; ++step) {
            const auto e = _mm256_add_epi32(exponent, _mm256_set1_epi32(step));
            const auto k = _mm256_sub_epi32(e, shift);
            const auto unit = power_of_two(k), inverse_unit = power_of_two(_mm256_sub_epi32(_mm256_setzero_si256(), k));
            auto sum = _mm256_setzero_ps();
            for (int j = 0; j < group; ++j) {
                const auto a = _mm256_and_ps(w[j], magnitude);
                const auto d = _mm256_sub_ps(round(a, unit, inverse_unit), a);
                sum = _mm256_add_ps(sum, _mm256_mul_ps(d, d));
            }
            const auto better = _mm256_cmp_ps(sum, least, _CMP_LT_OQ);
            least = _mm256_blendv_ps(least, sum, better);
            best = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(best), _mm256_castsi256_ps(e), better));
        }
        const auto k = _mm256_sub_epi32(best, shift);
        const auto unit = power_of_two(k), inverse_unit = power_of_two(_mm256_sub_epi32(_mm256_setzero_si256(), k));
        for (int j = 0; j < group; ++j) {
            const auto a = round(_mm256_and_ps(w[j], magnitude), unit, inverse_unit);
            const auto q = _mm256_or_ps(a, _mm256_and_ps(w[j], sign));
            const auto e = _mm256_mul_ps(_mm256_sub_ps(w[j], q), _mm256_set1_ps(inverse[first+j]));
            w[j] = q;
            error[first+j] = e;
            for (int i = j+1; i < group; ++i)
                w[i] = _mm256_sub_ps(w[i], _mm256_mul_ps(e, _mm256_set1_ps(block[j*stride+i])));
        }
        for (int i = first+group; i < cols; ++i) {
            auto sum = _mm256_setzero_ps();
            for (int j = 0; j < group; ++j)
                sum = _mm256_add_ps(sum, _mm256_mul_ps(error[first+j], _mm256_set1_ps(u[(first+j)*stride+i])));
            x[i] = _mm256_sub_ps(x[i], sum);
        }
    }
}
} // namespace

// Up to 128 columns of LDLQ: w less p (or null) in, the rounded weights q and their errors out, each error divided by the
// diagonal of u. u: the block of the upper factor of the inverse Hessian on these columns. Strides are in elements.
template<int first_step>
static int ldlq(const float* w, int64_t w_stride, const float* p, int64_t p_stride, const float* u, int64_t u_stride,
                          const uint8_t* bits, int64_t rows, int cols, float* q, int64_t q_stride, float* e, int64_t e_stride) {
    if (!w || !u || !bits || !q || !e || rows < 1 || cols < group || cols > most || cols%group) return -1;
    for (int64_t r = 0; r < rows; ++r) if (bits[r] != 2 && bits[r] != 4) return -2;
    float inverse[most];
    for (int j = 0; j < cols; ++j) inverse[j] = 1.0f/u[j*u_stride+j];
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < rows; r += lanes) {
        const int live = int(std::min<int64_t>(lanes, rows-r));
        __m256 x[most], error[most];
        alignas(32) float lane[lanes];
        int row_bits[lanes];
        for (int l = 0; l < lanes; ++l) row_bits[l] = bits[r+std::min(l, live-1)];
        for (int c = 0; c < cols; ++c) {
            for (int l = 0; l < lanes; ++l) {
                const int64_t row = r+std::min(l, live-1);
                lane[l] = p ? w[row*w_stride+c]-p[row*p_stride+c] : w[row*w_stride+c];
            }
            x[c] = _mm256_load_ps(lane);
        }
        quantize<first_step>(x, error, u, u_stride, inverse, row_bits, cols);
        for (int c = 0; c < cols; ++c) {
            _mm256_store_ps(lane, x[c]);
            for (int l = 0; l < live; ++l) q[(r+l)*q_stride+c] = lane[l];
            _mm256_store_ps(lane, error[c]);
            for (int l = 0; l < live; ++l) e[(r+l)*e_stride+c] = lane[l];
        }
    }
    return 0;
}

extern "C" int rapid_ldlq(const float* w, int64_t w_stride, const float* p, int64_t p_stride, const float* u, int64_t u_stride,
                          const uint8_t* bits, int64_t rows, int cols, float* q, int64_t q_stride, float* e, int64_t e_stride) {
    return ldlq<-1>(w, w_stride, p, p_stride, u, u_stride, bits, rows, cols, q, q_stride, e, e_stride);
}

// The Up matrices of Mistral 5: only the exponents e, e+1; never e-1 as well (the default above for V4.1).
extern "C" int rapid_ldlq_up(const float* w, int64_t w_stride, const float* p, int64_t p_stride, const float* u, int64_t u_stride,
                          const uint8_t* bits, int64_t rows, int cols, float* q, int64_t q_stride, float* e, int64_t e_stride) {
    return ldlq<0>(w, w_stride, p, p_stride, u, u_stride, bits, rows, cols, q, q_stride, e, e_stride);
}

// FP32 matrices in the tile order of the cards, as FP32 or rounded to BF16: tiles of 32x32 in rows, four faces of 16x16.
extern "C" int rapid_tiles(const float* x, int64_t matrices, int64_t rows, int64_t cols, int bf16, void* out) {
    if (!x || !out || matrices < 1 || rows < 32 || rows%32 || cols < 32 || cols%32) return -1;
    const int64_t down = rows/32, across = cols/32;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int64_t m = 0; m < matrices; ++m)
        for (int64_t i = 0; i < down; ++i)
            for (int64_t j = 0; j < across; ++j)
                for (int line = 0; line < 64; ++line) {
                    const int64_t row = i*32+line/32*16+line%16, col = j*32+line/16%2*16;
                    const float* from = x+(m*rows+row)*cols+col;
                    const int64_t to = ((m*down+i)*across+j)*1024+line*16;
                    if (!bf16) {
                        std::memcpy(static_cast<float*>(out)+to, from, 16*sizeof(float));
                        continue;
                    }
                    for (int k = 0; k < 16; ++k) {
                        uint32_t v;
                        std::memcpy(&v, from+k, sizeof v);
                        static_cast<uint16_t*>(out)[to+k] = uint16_t((v+0x7fff+(v >> 16 & 1)) >> 16);
                    }
                }
    return 0;
}
