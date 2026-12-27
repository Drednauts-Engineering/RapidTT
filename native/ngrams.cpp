#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#if defined(__x86_64__)
#include <immintrin.h>
#else
#include "avx2neon_min.h"   // AVX2/SSE shim for other hosts (aarch64 NEON)
#endif
#include <sys/mman.h>
#include <sys/uio.h>
#include <unistd.h>
#include <vector>

// The n-grams of rapidtt/nets/ngrams.py: which rows of the table the last tokens of a text look up, and these rows in BF16. A row of the
// file is `width` numbers in BFP8: the exponents of its groups of 16, then a byte for every number (tools/convert/qwen4.py).

namespace {
constexpr int most = 1024;                              // bytes of a row

// 16 magnitudes of 7 bits with their signs, times 2^(exponent-127-6): exact in BF16. A group that is not zero has an exponent of 27 at
// least (native/tiles.cpp).
void decode(const uint8_t* row, int width, uint16_t* out) {
    const uint8_t* codes = row+width/16;
    const auto magnitude = _mm256_set1_epi32(127), sign = _mm256_set1_epi32(128);
    for (int g = 0; g < width/16; ++g, codes += 16, out += 16) {
        const auto unit = _mm256_castsi256_ps(_mm256_set1_epi32((std::max<int>(row[g], 7)-6) << 23));
        __m256i half[2];
        for (int i = 0; i < 2; ++i) {
            const auto c = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes+8*i)));
            const auto x = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(c, magnitude)), unit);
            half[i] = _mm256_or_si256(_mm256_srli_epi32(_mm256_castps_si256(x), 16), _mm256_slli_epi32(_mm256_and_si256(c, sign), 8));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), _mm256_permute4x64_epi64(_mm256_packus_epi32(half[0], half[1]), 0xd8));
    }
}

// From the file in memory. Its rows are anywhere, so the next ones are fetched while this one is decoded.
void copy_some(const uint8_t* table, int size, int width, const uint64_t* keys, int64_t count, uint16_t* out) {
    const auto fetch = [&](int64_t i) {
        if (i < count) for (int b = 0; b < size+63; b += 64) _mm_prefetch(table+keys[i]*size+std::min(b, size-1), _MM_HINT_T0);
    };
    for (int64_t i = 0; i < 16; ++i) fetch(i);
    for (int64_t i = 0; i < count; ++i) fetch(i+16), decode(table+keys[i]*size, width, out+i*width);
}

int64_t read_some(int fd, int size, int width, const uint64_t* keys, int64_t count, uint16_t* out) {
    uint8_t row[most];
    int64_t missing[256], misses = 0;
    for (int64_t first = 0; first < count; first += 256) {
        const int64_t end = std::min(count, first+256);
        int n = 0;
        for (int64_t i = first; i < end; ++i) {
            iovec v{row, size_t(size)};
            if (preadv2(fd, &v, 1, off_t(keys[i])*size, RWF_NOWAIT) == size) decode(row, width, out+i*width);
            else missing[n++] = i;
        }
        // The others are not in memory. The disk reads them all at the same time.
        for (int j = 0; j < n; ++j) posix_fadvise(fd, off_t(keys[missing[j]])*size, size, POSIX_FADV_WILLNEED);
        for (int j = 0; j < n; ++j) {
            const int64_t i = missing[j];
            ssize_t got;
            do got = pread(fd, row, size, off_t(keys[i])*size); while (got < 0 && errno == EINTR);
            if (got != size) return got < 0 ? -errno : -EIO;
            decode(row, width, out+i*width);
        }
        misses += n;
    }
    return misses;
}
} // namespace

// The rows [count, (order-1)*heads] for the tokens at tokens[order-1 + i*stride]; the tokens before each of them stand before it.
// hash: order, heads, pad, known, other, then the factors [order], primes and offsets [(order-1)*heads] of spec/ngram.py. The tokens from
// `known` on count as `other`. Before a `pad`, the end of a text, everything is `pad`.
extern "C" int rapid_ngram_keys(const uint64_t* hash, const int64_t* tokens, int64_t stride, int64_t count, uint64_t* keys) {
    if (!hash || !tokens || !keys || stride < 1 || count < 1 || hash[0] < 2 || hash[1] < 1) return -1;
    const int order = int(hash[0]), heads = int(hash[1]);
    const uint64_t pad = hash[2], known = hash[3], other = hash[4];
    const uint64_t *factors = hash+5, *primes = factors+order, *offsets = primes+(order-1)*heads;
    for (int64_t r = 0; r < count; ++r) {
        const int64_t* at = tokens+order-1+r*stride;
        uint64_t code = 0;
        bool ended = false;
        for (int i = 0; i < order; ++i) {
            uint64_t token = ended ? pad : uint64_t(at[-i]);
            if (token >= known) token = other;
            ended |= i && token == pad;
            code ^= token*factors[i];
            if (i) for (int h = 0; h < heads; ++h) {
                const int j = (i-1)*heads+h;
                *keys++ = offsets[j]+code%primes[j];
            }
        }
    }
    return 0;
}

// The rows `keys` of the file, [count, width] in BF16. Returns how many of them came from the disk, or a negative error. table: where the
// whole file is mapped, if it is in memory (rapid_ngram_load), or 0.
extern "C" int64_t rapid_ngram_read(int fd, const uint8_t* table, int64_t rows, int width, const uint64_t* keys, int64_t count, uint16_t* out) {
    const int size = width/16+width;
    if (!keys || !out || width < 16 || width%16 || size > most || count < 1) return -EINVAL;
    for (int64_t i = 0; i < count; ++i) if (keys[i] >= uint64_t(rows)) return -EINVAL;
    const int parts = int(std::min<int64_t>(8, count/1024+1));          // a step stays on its core, a chunk of a prompt does not
    std::vector<int64_t> found(parts);
    #pragma omp parallel for num_threads(parts) if(parts > 1)
    for (int p = 0; p < parts; ++p) {
        const int64_t first = count*p/parts, end = count*(p+1)/parts;
        if (table) copy_some(table, size, width, keys+first, end-first, out+first*width);
        else found[p] = read_some(fd, size, width, keys+first, end-first, out+first*width);
    }
    int64_t misses = 0;
    for (const int64_t n : found) {
        if (n < 0) return n;
        misses += n;
    }
    return misses;
}

// Bring a mapped file into memory, and wait until it is there. It stays as long as nobody else needs the room. Returns 0 or a negative error.
extern "C" int rapid_ngram_load(int fd, void* table, int64_t bytes, const volatile int* stop) {
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif
    constexpr int64_t step = 4 << 20;
    if (madvise(table, bytes, MADV_RANDOM)) return -errno;                      // a page that has gone comes back alone
    // A fault on this mapping reads a page at a time. Read contiguous runs into the file cache before installing their page entries.
    int error = 0;
    #pragma omp parallel num_threads(2) if(bytes > step) reduction(min:error)
    {
        std::vector<uint8_t> buffer(std::min(step, bytes));
        #pragma omp for schedule(static)
        for (int64_t at = 0; at < bytes; at += step) {
            if (*stop) error = -ECANCELED;
            if (error < 0) continue;
            const int64_t n = std::min(step, bytes-at);
            ssize_t got;
            do got = pread(fd, buffer.data(), n, at); while (got < 0 && errno == EINTR);
            if (got != n) error = got < 0 ? -errno : -EIO;
            else if (madvise(static_cast<char*>(table)+at, n, MADV_POPULATE_READ)) error = -errno;
        }
    }
    return error;
}

// Start to read the rows `keys`, those that are not in memory.
extern "C" void rapid_ngram_ahead(int fd, int width, const uint64_t* keys, int64_t count) {
    const int size = width/16+width;
    for (int64_t i = 0; i < count; ++i) posix_fadvise(fd, off_t(keys[i])*size, size, POSIX_FADV_WILLNEED);
}
