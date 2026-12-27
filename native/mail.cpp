#include <chrono>
#include <cstdint>
#if defined(__x86_64__)
#include <immintrin.h>
#else
#include "avx2neon_min.h"   // AVX2/SSE shim for other hosts (aarch64 NEON)
#endif

// Wait until the cards of this host have written `number` or a later one to each of these words of its memory (rapidtt/nn/mail.py). The thread does not
// sleep: the cards have nothing to do until it goes on. 1: they have not done it in so many seconds.
extern "C" int rapid_await(const uint32_t *const *words, int count, uint32_t number, double seconds) {
    using clock = std::chrono::steady_clock;
    const auto end = clock::now()+std::chrono::duration<double>(seconds);
    for (int i = 0; i < count; ++i)
        for (uint32_t n = 1; int32_t(__atomic_load_n(words[i], __ATOMIC_ACQUIRE)-number) < 0; ++n) {
            _mm_pause();
            if (n%1024 == 0 && clock::now() > end) return 1;
        }
    return 0;
}
