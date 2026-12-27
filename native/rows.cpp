#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__)
#include <immintrin.h>
#else
#include "avx2neon_min.h"   // AVX2/SSE shim for other hosts (aarch64 NEON)
#endif

// What the CPU reference reads from its history, then what both the reference and the packing for the cards do with rows
// of weights, and last the tiles of the matrix engine.

// Scattered reads for the 512 selected KV rows and the second-stage keys.
extern "C" int rapid_gather(const uint16_t *const *pages, int page_count, int count,
                             const int64_t *ids, int rows, int first, int width, float *out) {
    if (!pages || !ids || !out || count <= 0 || count > 1048576 || rows <= 0 ||
        rows > 1048576 || page_count != (count+255)/256 || first < 0 || first > 640 ||
        width <= 0 || width > 640-first || width%8) return -1;
    for (int i = 0; i < rows; ++i)
        if (ids[i] < 0 || ids[i] >= count) return -2;
    #pragma omp parallel for schedule(static) if (rows >= 4096)
    for (int i = 0; i < rows; ++i) {
        const int row = ids[i];
        const auto *src = pages[row/256]+(row%256)*640+first;
        for (int j = 0; j < width; j += 8) {
            const auto v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src+j));
            _mm256_storeu_ps(out+i*width+j, _mm256_cvtph_ps(v));
        }
    }
    return 0;
}

// The first stage of the index. Two KV rows share the query block. There is
// no full-length [position,head] score tensor or full FP32 copy of the keys.
extern "C" int rapid_index(const uint16_t *const *pages, int page_count, int count,
                            const float *q, const float *weights, float *output) {
    if (!pages || !q || !weights || !output || count <= 0 || count > 1048576 ||
        page_count != (count+255)/256) return -1;
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < page_count; ++p) {
        const auto *page = pages[p];
        const int n = std::min(count-256*p, 256);
        for (int r = 0; r < n; r += 2) {
            alignas(32) float key[2][128];
            for (int lane = 0; lane < 2; ++lane) {
                const auto *k = page+std::min(n-1, r+lane)*640+512;
                for (int i = 0; i < 128; i += 8) {
                    const auto v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(k+i));
                    _mm256_store_ps(key[lane]+i, _mm256_cvtph_ps(v));
                }
            }
            __m256 acc[2][4] = {};
            for (int i = 0; i < 128; ++i) {
                const auto a = _mm256_set1_ps(key[0][i]);
                const auto b = _mm256_set1_ps(key[1][i]);
                for (int j = 0; j < 4; ++j) {
                    const auto x = _mm256_loadu_ps(q+32*i+8*j);
                    acc[0][j] = _mm256_fmadd_ps(x, a, acc[0][j]);
                    acc[1][j] = _mm256_fmadd_ps(x, b, acc[1][j]);
                }
            }
            for (int lane = 0; lane < 2 && r+lane < n; ++lane) {
                __m256 total = _mm256_setzero_ps();
                for (int j = 0; j < 4; ++j) {
                    const auto pos = _mm256_max_ps(acc[lane][j], _mm256_setzero_ps());
                    total = _mm256_fmadd_ps(pos, _mm256_loadu_ps(weights+8*j), total);
                }
                alignas(32) float tmp[8];
                _mm256_store_ps(tmp, total);
                float value = 0;
                for (float item : tmp) value += item;
                output[p*256+r+lane] = value;
            }
        }
    }
    return 0;
}

namespace {
constexpr int fp32 = 0, bf16 = 30;      // Tensor.kind in rapidtt/v41/release_weights.py

size_t row_bytes(int kind, int cols) {
    return kind == bf16 ? size_t(cols)*2 : kind == fp32 ? size_t(cols)*4 : 0;
}

template<int kind>
inline __m256 load(const char* row, int i) {
    if constexpr (kind == fp32) return _mm256_loadu_ps(reinterpret_cast<const float*>(row+4*i));
    const auto v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row+2*i));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16));
}

// One row of weights times several rows of tokens. The rows of a batch do not change each other's sums.
template<int batch, int kind>
inline void dot(const char* row, int cols, const float* x, float* y, int rows) {
    __m256 sums[batch] = {};
    for (int k = 0; k < cols; k += 8) {
        const auto weight = load<kind>(row, k);
        for (int b = 0; b < batch; ++b)
            sums[b] = _mm256_add_ps(sums[b], _mm256_mul_ps(weight, _mm256_loadu_ps(x+b*size_t(cols)+k)));
    }
    for (int b = 0; b < batch; ++b) {
        alignas(32) float lanes[8];
        _mm256_store_ps(lanes, sums[b]);
        float result = 0;
        for (float v : lanes) result += v;
        y[b*size_t(rows)] = result;
    }
}

template<int kind>
void multiply(const char* row, int cols, const float* x, float* y, int rows, int batch) {
    size_t i = 0;
    const auto next = [&]<int n>() {
        dot<n, kind>(row, cols, x+i*cols, y+i*rows, rows);
        i += n;
    };
    for (; batch >= 8; batch -= 8) next.template operator()<8>();
    if (batch & 4) next.template operator()<4>();
    if (batch & 2) next.template operator()<2>();
    if (batch & 1) next.template operator()<1>();
}

template<int kind>
void widen(const char* row, int cols, float* out) {
    if constexpr (kind == fp32) {
        std::memcpy(out, row, size_t(cols)*4);
    } else {
        for (int i = 0; i < cols; ++i) {
            uint16_t v;
            std::memcpy(&v, row+2*i, sizeof v);
            out[i] = std::bit_cast<float>(uint32_t(v) << 16);
        }
    }
}
} // namespace

// Rows of weights in FP32, or with x the product [token, row].
extern "C" int rapid_rows(int kind, const char *input, size_t bytes, int rows, int cols,
                           const float *x, int batch, float *out) {
    if (!input || !out || rows < 1 || cols < 1 || cols > 32768 || batch < 1 ||
        (x ? cols % 8 : batch != 1)) return -1;
    const size_t stride = row_bytes(kind, cols);
    if (!stride) return -2;
    if (stride*rows != bytes) return -3;
    #pragma omp parallel for schedule(static) if (rows*size_t(cols)*batch >= 131072)
    for (int r = 0; r < rows; ++r) {
        const auto* row = input+r*stride;
        if (x && kind == bf16) multiply<bf16>(row, cols, x, out+r, rows, batch);
        else if (x) multiply<fp32>(row, cols, x, out+r, rows, batch);
        else if (kind == bf16) widen<bf16>(row, cols, out+size_t(r)*cols);
        else widen<fp32>(row, cols, out+size_t(r)*cols);
    }
    return 0;
}

// GDDR stream format of BF16 weights [out, in]. Store faces, let the Tensix unpacker transpose them. An odd number of
// 16 KiB pages separates output stripes. column_scale: factor for every input.
extern "C" int rapid_stream_weights(const char *input, size_t bytes, int n, int k, uint16_t *out, size_t elements,
                                     const float* column_scale) {
    const size_t stride = size_t(k)*2, pitch = (k/256 | 1)*size_t(8192);
    if (!input || !out || n <= 0 || n%32 || k <= 0 || k%256 || k > 8192 || elements != n/32*pitch) return -1;
    if (stride*n != bytes) return -3;
    #pragma omp parallel for schedule(static)
    for (int stripe = 0; stripe < n/32; ++stripe) {
        auto *base = out + stripe*pitch;
        for (int r = 0; r < 32; ++r) {
            auto *line = base + (r/16)*512 + (r%16)*16;
            const auto *row = input+(stripe*size_t(32)+r)*stride;
            for (int c = 0; c < k; c += 8) {
                auto x = load<bf16>(row, c);
                if (column_scale) x = _mm256_mul_ps(x, _mm256_loadu_ps(column_scale+c));
                // Round to nearest, ties to even.
                const auto u = _mm256_castps_si256(x);
                const auto odd = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
                const auto rounded = _mm256_add_epi32(u, _mm256_add_epi32(odd, _mm256_set1_epi32(32767)));
                const auto words = _mm256_srli_epi32(rounded, 16);
                const auto result = _mm_packus_epi32(_mm256_castsi256_si128(words), _mm256_extracti128_si256(words, 1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(line+(c/32)*1024+(c%32/16)*256+c%16), result);
            }
        }
        std::fill(base+32*k, base+pitch, 0);
    }
    return 0;
}

// TT-Metal Bfp{4,8}_b: a tile starts with one exponent per 16-value
// face row. Both the exponents and payload use rapid_stream_weights order.
template<int bits>
static void bfp_tile(const uint16_t *src, uint8_t *tile) {
    constexpr int sign = 1 << (bits-1);
    for (int row = 0; row < 64; ++row, src += 16) {
        int shared = 0;
        for (int i = 0; i < 16; ++i) shared = std::max(shared, (src[i] >> 7) & 255);
        tile[row] = shared;
        uint8_t codes[16];
        for (int i = 0; i < 16; ++i) {
            const int exp = (src[i] >> 7) & 255;
            const int m = exp ? 128 + (src[i] & 127) : 0;
            // Align the eight significant bits and round once, ties to even.
            // A shift of nine already rounds every BF16 significand to zero.
            const int shift = std::min(9, 9-bits + shared-exp);
            const int bias = (1 << (shift-1)) - 1 + ((m >> shift) & 1);
            const int q = std::min((m+bias) >> shift, sign-1);
            codes[i] = q && (src[i] & 0x8000) ? q | sign : q;
        }
        auto *out = tile + 64 + row*2*bits;
        if constexpr (bits == 8) {
            std::memcpy(out, codes, 16);
        } else {
            for (int j = 0; j < 8; ++j) out[j] = codes[2*j] | (codes[2*j+1] << 4);
        }
    }
}

extern "C" int rapid_bfp_weights(int bits, const uint16_t *src, size_t bytes,
                                  uint8_t *out, size_t out_bytes) {
    if ((bits != 4 && bits != 8) || !src || !out || !bytes || bytes%16384) return -1;
    const size_t tiles = bytes/2048;
    const size_t pitch = 64 + 128*bits;
    if (out_bytes != tiles*pitch) return -2;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < tiles; ++i) {
        if (bits == 8) bfp_tile<8>(src+i*1024, out+i*pitch);
        else bfp_tile<4>(src+i*1024, out+i*pitch);
    }
    return 0;
}

// Read both 16-float faces of each tile together, skipping padded rows.
extern "C" int rapid_tile_rows(const float *src, int height, int rows, size_t width, float *out) {
    if (!src || !out || height < 1 || height > 32 || rows < 1 || rows > height ||
        !width || width%32) return -1;
    #pragma omp parallel for schedule(static) if (rows*width >= 262144)
    for (size_t c = 0; c < width; c += 32) {
        const float *tile = src+c*height;
        for (int r = 0; r < rows; ++r) {
            const float *line = tile+(r/16)*512+(r%16)*16;
            float *dst = out+r*width+c;
            std::memcpy(dst, line, 16*sizeof(float));
            const int face_rows = std::min(16, height-(r/16)*16);
            std::memcpy(dst+16, line+face_rows*16, 16*sizeof(float));
        }
    }
    return 0;
}

// Write each input once in the face order consumed by the matrix engine.
// The last face pair has room for exactly 2*h live rows, where h<=16.
// Keep the right face at offset 16 where possible. Its overhanging rows
// travel in the vacant left-face tail; a reader restores just that suffix.
extern "C" int rapid_activation(const float *x, int rows, int groups, int k,
                                int height, uint16_t *out) {
    if (!x || !out || rows < 1 || rows > height || height > 32 ||
        (height%16 && height != rows) ||
        (groups != 1 && groups != 8) || k < 256 || k > 8192 || k%256) return -1;
    const auto one = _mm256_set1_epi32(1);
    const auto rnd = _mm256_set1_epi32(0x7fff);
    const auto convert = [=](const float *a) {
        const auto v = _mm256_castps_si256(_mm256_loadu_ps(a));
        auto bias = _mm256_add_epi32(rnd, _mm256_and_si256(one, _mm256_srli_epi32(v, 16)));
        return _mm256_srli_epi32(_mm256_add_epi32(v, bias), 16);
    };
    for (int g = 0; g < groups; ++g) {
        for (int i = 0; i < k; i += 32) {
            auto *tile = out+(g*k+i)*height;
            for (int r = 0; r < rows; ++r) {
                const float *src = x+(r*groups+g)*k+i;
                auto *line = tile+(r/16)*512+(r%16)*16;
                const int h = std::min(16, height-(r/16)*16);
                const int right = (r%16 >= 2*h-16) ? std::min(h,16-h) : 16;
                for (int f = 0; f < 2; ++f) {
                    const auto pair = _mm256_packus_epi32(convert(src+16*f), convert(src+16*f+8));
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(line+f*right*16),
                                        _mm256_permute4x64_epi64(pair, 0xd8));
                }
            }
            for (int r = rows; r < height; ++r) {
                auto *line = tile+(r/16)*512+(r%16)*16;
                std::memset(line, 0, 32);
                std::memset(line+256, 0, 32);
            }
        }
    }
    return 0;
}
