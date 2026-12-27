#if defined(__x86_64__)
#include <immintrin.h>
#else
#include "avx2neon_min.h"   // AVX2/SSE shim for other hosts (aarch64 NEON)
#endif
#include <cstdint>
#include <cstddef>

// Rotate the last 32 pairs of each contiguous 512-float head. Keep the two
// products rounded separately, as in the NumPy path (-ffp-contract=off).
static int rotate_heads(int batch, size_t stride, int rows, float *x, const float *c, const float *s) {
    if (batch<1 || rows<1 || !x || !c || !s) return -1;
    __m256 cs[8];
    for (int i=0; i<8; ++i) {
        const auto a=_mm_loadu_ps(c+4*i), b=_mm_loadu_ps(s+4*i);
        cs[i]=_mm256_set_m128(_mm_unpackhi_ps(a,b),_mm_unpacklo_ps(a,b));
    }
    for (int token=0; token<batch; ++token) for (int r=0; r<rows; ++r) {
        float *tail=x+token*stride+size_t(r)*512+448;
        for (int i=0; i<8; ++i) {
            const auto v=_mm256_loadu_ps(tail+8*i);
            const auto a=_mm256_mul_ps(_mm256_moveldup_ps(v),cs[i]);
            const auto b=_mm256_mul_ps(_mm256_movehdup_ps(v),_mm256_permute_ps(cs[i],0xb1));
            _mm256_storeu_ps(tail+8*i,_mm256_addsub_ps(a,b));
        }
    }
    return 0;
}

extern "C" int rapid_rotate(int rows, float *x, const float *c, const float *s) {
    return rotate_heads(1, 0, rows, x, c, s);
}

// Q shares a projection with Q_a and KV. Skip those columns between tokens.
extern "C" int rapid_rotate_batch(int batch, size_t stride, float *x, const float *c, const float *s) {
    if (stride < 64*512) return -1;
    return rotate_heads(batch, stride, 64, x, c, s);
}

// The two functions below are what a host once did beside the cards. Tests compare the kernels with them.

// Positions have already been filtered by rank. Walk them in routing order.
// The owner needs every row. The peer packs only nonempty sums for transport.
extern "C" int rapid_combine(int batch, int count, const uint8_t *lengths,
                              const float *src, float *out, uint8_t *wire) {
    if (batch<1 || count<0 || !lengths || !src || (!out == !wire)) return -1;
    int first=0, sent=0;
    __m256 bad = _mm256_setzero_ps();
    for (int r=0; r<batch; ++r) {
        const int n = lengths[r];
        if (n>6 || first+n>count) return -1;
        if (!n && wire) continue;
        for (int j=0; j<5120; j+=8) {
            __m256 sum = _mm256_setzero_ps();
            // Match add.reduceat on the strided peer columns. Its first
            // element seeds the destination, then the tail sum is added.
            // The local owner instead adds its rows from left to right.
            for (int i=wire ? 1 : 0; i<n; ++i)
                sum = _mm256_add_ps(sum,_mm256_loadu_ps(src+size_t(first+i)*5120+j));
            if (wire) {
                const auto head=_mm256_loadu_ps(src+size_t(first)*5120+j);
                sum = n==1 ? head : _mm256_add_ps(head,sum);
                bad = _mm256_or_ps(bad,_mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f),sum),
                                                     _mm256_set1_ps(65520.f),_CMP_NLT_UQ));
                const auto v=_mm256_cvtps_ph(sum,_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(wire+size_t(sent)*10240+2*j),v);
            } else {
                _mm256_storeu_ps(out+size_t(r)*5120+j,sum);
            }
        }
        first+=n;
        ++sent;
    }
    if (first!=count) return -1;
    return _mm256_movemask_ps(bad) ? -2 : sent;
}

// Four residual streams. Exactly one load of each source line, one write
// of each destination line, no batch-sized temporary products.
extern "C" int rapid_residual(int batch, float *h, const float *comb, const float *post,
                               const float *y) {
    if (batch<1 || !h || !comb || !post || !y) return -1;
    int invalid=0;
    #pragma omp parallel for reduction(|:invalid) schedule(static) if(batch>=8)
    for (int b=0; b<batch; ++b) {
        float *x=h+size_t(b)*20480;
        const float *c=comb+b*16;
        __m256 bad=_mm256_setzero_ps();
        for (int j=0; j<5120; j+=8) {
            const auto a=_mm256_loadu_ps(x+j);
            const auto d=_mm256_loadu_ps(x+5120+j);
            const auto e=_mm256_loadu_ps(x+10240+j);
            const auto f=_mm256_loadu_ps(x+15360+j);
            const auto v=_mm256_loadu_ps(y+size_t(b)*5120+j);
            for (int t=0;t<4;++t) {
                auto val=_mm256_mul_ps(a,_mm256_set1_ps(c[t]));
                val=_mm256_fmadd_ps(d,_mm256_set1_ps(c[4+t]),val);
                val=_mm256_fmadd_ps(e,_mm256_set1_ps(c[8+t]),val);
                val=_mm256_fmadd_ps(f,_mm256_set1_ps(c[12+t]),val);
                val=_mm256_add_ps(val,_mm256_mul_ps(v,_mm256_set1_ps(post[4*b+t])));
                bad=_mm256_or_ps(bad,_mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f),val),
                                                   _mm256_set1_ps(__builtin_inff()),_CMP_NLT_UQ));
                _mm256_storeu_ps(x+j+5120*t,val);
            }
        }
        invalid|=_mm256_movemask_ps(bad);
    }
    return invalid ? -2 : 0;
}
