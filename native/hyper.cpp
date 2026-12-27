#include <algorithm>
#include <cmath>
#include <cstdint>
#if defined(__x86_64__)
#include <immintrin.h>
#else
#include "avx2neon_min.h"   // AVX2/SSE shim for other hosts (aarch64 NEON)
#endif

// Visit IDs in ascending order. Only strictly better scores displace an
// incumbent, so ties (including NaNs, ranked last) keep the smaller ID.
extern "C" int rapid_top6(int batch, const float* ranked, int64_t* ids) {
    if (batch < 0 || !ranked || !ids) return -1;
    const auto better = [](float a, float b) {
        return a > b || (std::isnan(b) && !std::isnan(a));
    };
    for (int r = 0; r < batch; ++r) {
        const float* row = ranked + size_t(r)*384;
        int top[6];
        for (int i = 0; i < 384; ++i) {
            if (i >= 6 && !better(row[i], row[top[5]])) continue;
            int pos = std::min(i, 5);
            while (pos && better(row[i], row[top[pos-1]])) {
                top[pos] = top[pos-1];
                --pos;
            }
            top[pos] = i;
        }
        std::sort(top, top+6);
        std::copy_n(top, 6, ids + size_t(r)*6);
    }
    return 0;
}

// Four residual streams, four gates before and four after, and a 4x4 Sinkhorn matrix, all twenty iterations in
// registers. Tests compare the kernels with it.
extern "C" int rapid_hyper(int batch, const float* h, const float* logits,
                            const float* scales, const float* base, float* result) {
    if (batch<=0 || !h || !logits || !scales || !base || !result) return -1;
    #pragma omp parallel for schedule(static) if(batch >= 8)
    for (int r=0;r<batch;++r) {
        auto *dest = result+r*24;
        const auto *x = h+size_t(r)*20480;
        __m256 sum = _mm256_setzero_ps();
        for (int i=0;i<20480;i+=8) {
            auto v = _mm256_loadu_ps(x+i);
            sum = _mm256_fmadd_ps(v,v,sum);
        }
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp,sum);
        float sq=0;
        for (float v : tmp) sq+=v;
        // std::sqrt() asks the C library about numbers below zero, and by a name that only the latest ones have.
        const float norm = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(sq/20480.f+1.e-20f)));
        for (int i=0;i<24;++i)
            dest[i] = logits[24*r+i]/norm*scales[std::min(i/4,2)]+base[i];
        for (int i=0;i<8;++i) {
            float gate = 1.f/(1.f+std::exp(std::clamp(-dest[i],-80.f,80.f)));
            dest[i] = i<4 ? gate+1.e-6f : 2.f*gate;
        }
        float *p = dest+8;
        for (int j=0;j<4;++j) {
            float *a = p+j*4;
            const float m = *std::max_element(a,a+4);
            for (int k=0;k<4;++k) a[k] = std::exp(a[k]-m);
            const float den = a[0]+a[1]+a[2]+a[3]+1.e-6f;
            for (int k=0;k<4;++k) a[k] = a[k]/den+1.e-6f;
        }
        auto a = _mm_loadu_ps(p), b=_mm_loadu_ps(p+4), c=_mm_loadu_ps(p+8), d=_mm_loadu_ps(p+12);
        const auto eps = _mm_set1_ps(1.e-6f);
        for (int i=0;i<20;++i) {
            if (i) _MM_TRANSPOSE4_PS(a,b,c,d);
            for (int pass = i?0:1;pass<2;++pass) {
                const auto v = _mm_add_ps(_mm_add_ps(_mm_add_ps(_mm_add_ps(a,b),c),d),eps);
                a = _mm_div_ps(a,v);
                b = _mm_div_ps(b,v);
                c = _mm_div_ps(c,v);
                d = _mm_div_ps(d,v);
                if (!pass) _MM_TRANSPOSE4_PS(a,b,c,d);
            }
        }
        _mm_storeu_ps(p,a);
        _mm_storeu_ps(p+4,b);
        _mm_storeu_ps(p+8,c);
        _mm_storeu_ps(p+12,d);
    }
    return 0;
}
