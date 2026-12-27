// Minimal AVX2/SSE -> aarch64 shim for rapidtt's native/ on non-x86 hosts.
// All ops go through plain C arrays (gcc -O3 auto-vectorizes these to NEON;
// direct GNU-vector element access miscompiles at -O2 on gcc 16 aarch64).
#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>

typedef float __m128 __attribute__((vector_size(16)));
typedef int32_t __m128i __attribute__((vector_size(16)));
typedef float __m256 __attribute__((vector_size(32)));
typedef double __m256d __attribute__((vector_size(32)));
typedef int32_t __m256i __attribute__((vector_size(32)));

template <class T, class U> static inline T bc(const U &u) { T t; std::memcpy(&t, &u, sizeof t); return t; }

#define _CMP_EQ_OQ 0x00
#define _CMP_LT_OQ 0x01
#define _CMP_LE_OQ 0x02
#define _CMP_UNORD_Q 0x03
#define _CMP_NEQ_UQ 0x04
#define _CMP_NLT_UQ 0x05
#define _CMP_NLE_UQ 0x06
#define _CMP_ORD_Q 0x07
#define _CMP_EQ_UQ 0x08
#define _CMP_NGE_UQ 0x09
#define _CMP_NGT_UQ 0x0a
#define _CMP_FALSE_OQ 0x0b
#define _CMP_NEQ_OQ 0x0c
#define _CMP_GE_OQ 0x0d
#define _CMP_GT_OQ 0x0e
#define _CMP_TRUE_UQ 0x0f
#define _MM_FROUND_TO_NEAREST_INT 0x08
#define _MM_FROUND_NO_EXC 0x08
#define _MM_FROUND_TO_NEG_INF 0x01
#define _MM_FROUND_TO_POS_INF 0x02
#define _MM_FROUND_TO_ZERO 0x03
#define _MM_FROUND_CUR_DIRECTION 0x04
#define _MM_HINT_T0 3
#define _MM_HINT_NTA 0

// ---- constants ----
static inline __m128 _mm_set1_ps(float x) { float a[4]={x,x,x,x}; __m128 r; std::memcpy(&r,a,16); return r; }
static inline __m128 _mm_set_ss(float x) { float a[4]={x,0,0,0}; __m128 r; std::memcpy(&r,a,16); return r; }
static inline __m128i _mm_set1_epi8(int x) { __m128i r; int8_t a[16]; for (int i=0;i<16;++i) a[i]=(int8_t)x; std::memcpy(&r,a,16); return r; }
static inline __m128i _mm_set1_epi16(int x) { __m128i r; int16_t a[8]; for (int i=0;i<8;++i) a[i]=(int16_t)x; std::memcpy(&r,a,16); return r; }
static inline __m128i _mm_set1_epi32(int x) { __m128i r = {x,x,x,x}; return r; }
static inline __m128i _mm_set_epi64x(long long hi, long long lo) { __m128i r; uint64_t a[2]={(uint64_t)lo,(uint64_t)hi}; std::memcpy(&r,a,16); return r; }
static inline __m128i _mm_setr_epi8(int b0,int b1,int b2,int b3,int b4,int b5,int b6,int b7,int b8,int b9,int b10,int b11,int b12,int b13,int b14,int b15) {
    int8_t a[16]={(int8_t)b0,(int8_t)b1,(int8_t)b2,(int8_t)b3,(int8_t)b4,(int8_t)b5,(int8_t)b6,(int8_t)b7,(int8_t)b8,(int8_t)b9,(int8_t)b10,(int8_t)b11,(int8_t)b12,(int8_t)b13,(int8_t)b14,(int8_t)b15};
    __m128i r; std::memcpy(&r,a,16); return r;
}
static inline __m256 _mm256_set1_ps(float x) { float a[8]; for (int i=0;i<8;++i) a[i]=x; __m256 r; std::memcpy(&r,a,32); return r; }
static inline __m256d _mm256_set1_pd(double x) { __m256d r = {x,x,x,x}; return r; }
static inline __m256i _mm256_set1_epi32(int x) { __m256i r; for (int i=0;i<8;++i) r[i]=x; return r; }
static inline __m256i _mm256_setr_epi32(int a0,int a1,int a2,int a3,int a4,int a5,int a6,int a7) { __m256i r={a0,a1,a2,a3,a4,a5,a6,a7}; return r; }
static inline __m256 _mm256_setzero_ps(void) { return _mm256_set1_ps(0.f); }
static inline __m256d _mm256_setzero_pd(void) { return _mm256_set1_pd(0.0); }
static inline __m256i _mm256_setzero_si256(void) { return _mm256_set1_epi32(0); }
static inline __m256 _mm256_broadcast_ss(const float *p) { return _mm256_set1_ps(*p); }
static inline __m128 _mm256_castps256_ps128(__m256 v) { __m128 r; std::memcpy(&r, &v, 16); return r; }
static inline __m128i _mm256_castsi256_si128(__m256i v) { __m128i r; std::memcpy(&r, &v, 16); return r; }
static inline __m256i _mm256_castps_si256(__m256 v) { return bc<__m256i>(v); }
static inline __m256 _mm256_castsi256_ps(__m256i v) { return bc<__m256>(v); }
static inline __m128i _mm_castps_si128(__m128 v) { return bc<__m128i>(v); }

// ---- loads/stores ----
static inline __m128 _mm_loadu_ps(const float *p) { __m128 r; std::memcpy(&r, p, 16); return r; }
static inline __m128 _mm_load_ps(const float *p) { return _mm_loadu_ps(p); }
static inline __m128i _mm_loadu_si128(const void *p) { __m128i r; std::memcpy(&r, p, 16); return r; }
static inline __m128i _mm_loadl_epi64(const void *p) { __m128i r = {}; std::memcpy(&r, p, 8); return r; }
static inline __m256 _mm256_loadu_ps(const float *p) { __m256 r; std::memcpy(&r, p, 32); return r; }
static inline __m256 _mm256_load_ps(const float *p) { return _mm256_loadu_ps(p); }
static inline __m256i _mm256_loadu_si256(const void *p) { __m256i r; std::memcpy(&r, p, 32); return r; }
static inline __m256i _mm256_load_si256(const void *p) { return _mm256_loadu_si256(p); }
static inline void _mm_storeu_ps(float *p, __m128 v) { std::memcpy(p, &v, 16); }
static inline void _mm_store_ps(float *p, __m128 v) { _mm_storeu_ps(p, v); }
static inline void _mm_storeu_si128(void *p, __m128i v) { std::memcpy(p, &v, 16); }
static inline void _mm_store_si128(void *p, __m128i v) { _mm_storeu_si128(p, v); }
static inline void _mm256_storeu_ps(float *p, __m256 v) { std::memcpy(p, &v, 32); }
static inline void _mm256_store_ps(float *p, __m256 v) { _mm256_storeu_ps(p, v); }
static inline void _mm256_storeu_si256(void *p, __m256i v) { std::memcpy(p, &v, 32); }
static inline void _mm256_store_si256(void *p, __m256i v) { _mm256_storeu_si256(p, v); }
static inline void _mm256_storeu_pd(double *p, __m256d v) { std::memcpy(p, &v, 32); }

// ---- binary float ops via arrays ----
#define BINOP256(NAME, EXPR) \
static inline __m256 NAME(__m256 a, __m256 b) { \
    float fa[8], fb[8], fr[8]; std::memcpy(fa,&a,32); std::memcpy(fb,&b,32); \
    for (int i=0;i<8;++i) fr[i] = (EXPR); __m256 r; std::memcpy(&r,fr,32); return r; }
BINOP256(_mm256_add_ps, fa[i]+fb[i])
BINOP256(_mm256_sub_ps, fa[i]-fb[i])
BINOP256(_mm256_mul_ps, fa[i]*fb[i])
BINOP256(_mm256_div_ps, fa[i]/fb[i])
BINOP256(_mm256_min_ps, fa[i]<fb[i]?fa[i]:fb[i])
BINOP256(_mm256_max_ps, fa[i]>fb[i]?fa[i]:fb[i])
#undef BINOP256
static inline __m256 _mm256_fmadd_ps(__m256 a, __m256 b, __m256 c) {
    float fa[8], fb[8], fc[8], fr[8];
    std::memcpy(fa,&a,32); std::memcpy(fb,&b,32); std::memcpy(fc,&c,32);
    for (int i=0;i<8;++i) fr[i] = std::fma(fa[i],fb[i],fc[i]);
    __m256 r; std::memcpy(&r,fr,32); return r;
}
#define BINOP128(NAME, EXPR) \
static inline __m128 NAME(__m128 a, __m128 b) { \
    float fa[4], fb[4], fr[4]; std::memcpy(fa,&a,16); std::memcpy(fb,&b,16); \
    for (int i=0;i<4;++i) fr[i] = (EXPR); __m128 r; std::memcpy(&r,fr,16); return r; }
BINOP128(_mm_add_ps, fa[i]+fb[i])
BINOP128(_mm_sub_ps, fa[i]-fb[i])
BINOP128(_mm_mul_ps, fa[i]*fb[i])
BINOP128(_mm_div_ps, fa[i]/fb[i])
#undef BINOP128
static inline __m256d _mm256_add_pd(__m256d a, __m256d b) { __m256d r; for (int i=0;i<4;++i) r[i]=a[i]+b[i]; return r; }
static inline __m256d _mm256_sub_pd(__m256d a, __m256d b) { __m256d r; for (int i=0;i<4;++i) r[i]=a[i]-b[i]; return r; }
static inline __m256d _mm256_and_pd(__m256d a, __m256d b) { uint64_t fa[4],fb[4],fr[4]; std::memcpy(fa,&a,32); std::memcpy(fb,&b,32); for (int i=0;i<4;++i) fr[i]=fa[i]&fb[i]; __m256d r; std::memcpy(&r,fr,32); return r; }
static inline __m256d _mm256_cmp_pd(__m256d a, __m256d b, int imm) {
    double fa[4], fb[4]; std::memcpy(fa,&a,32); std::memcpy(fb,&b,32);
    uint64_t fr[4];
    for (int i=0;i<4;++i) { bool m=false; switch(imm){case _CMP_LT_OQ:m=fa[i]<fb[i];break;case _CMP_LE_OQ:m=fa[i]<=fb[i];break;case _CMP_GT_OQ:m=fa[i]>fb[i];break;case _CMP_GE_OQ:m=fa[i]>=fb[i];break;case _CMP_EQ_OQ:m=fa[i]==fb[i];break;case _CMP_NEQ_OQ:m=(fa[i]!=fb[i])||(fa[i]!=fa[i]);break;default:m=false;} fr[i]=m?~0ull:0; }
    __m256d r; std::memcpy(&r,fr,32); return r;
}

// ---- integer ops ----
static inline __m256i _mm256_add_epi32(__m256i a, __m256i b) { int32_t fa[8],fb[8],fr[8]; std::memcpy(fa,&a,32); std::memcpy(fb,&b,32); for (int i=0;i<8;++i) fr[i]=fa[i]+fb[i]; __m256i r; std::memcpy(&r,fr,32); return r; }
static inline __m256i _mm256_sub_epi32(__m256i a, __m256i b) { int32_t fa[8],fb[8],fr[8]; std::memcpy(fa,&a,32); std::memcpy(fb,&b,32); for (int i=0;i<8;++i) fr[i]=fa[i]-fb[i]; __m256i r; std::memcpy(&r,fr,32); return r; }
static inline __m256i _mm256_max_epi32(__m256i a, __m256i b) { int32_t fa[8],fb[8],fr[8]; std::memcpy(fa,&a,32); std::memcpy(fb,&b,32); for (int i=0;i<8;++i) fr[i]=fa[i]>fb[i]?fa[i]:fb[i]; __m256i r; std::memcpy(&r,fr,32); return r; }
static inline __m256i _mm256_cmpgt_epi32(__m256i a, __m256i b) { int32_t fa[8],fb[8]; std::memcpy(fa,&a,32); std::memcpy(fb,&b,32); int32_t fr[8]; for (int i=0;i<8;++i) fr[i]=fa[i]>fb[i]?-1:0; __m256i r; std::memcpy(&r,fr,32); return r; }
static inline __m256i _mm256_cmpeq_epi32(__m256i a, __m256i b) { int32_t fa[8],fb[8]; std::memcpy(fa,&a,32); std::memcpy(fb,&b,32); int32_t fr[8]; for (int i=0;i<8;++i) fr[i]=fa[i]==fb[i]?-1:0; __m256i r; std::memcpy(&r,fr,32); return r; }
static inline __m256i _mm256_and_si256(__m256i a, __m256i b) { return a & b; }
static inline __m256i _mm256_or_si256(__m256i a, __m256i b) { return a | b; }
static inline __m256i _mm256_andnot_si256(__m256i a, __m256i b) { return ~a & b; }
static inline __m256i _mm256_slli_epi32(__m256i a, int n) { uint32_t fa[8],fr[8]; std::memcpy(fa,&a,32); for (int i=0;i<8;++i) fr[i]=fa[i]<<(n&31); __m256i r; std::memcpy(&r,fr,32); return r; }
static inline __m256i _mm256_srli_epi32(__m256i a, int n) { uint32_t fa[8],fr[8]; std::memcpy(fa,&a,32); for (int i=0;i<8;++i) fr[i]=fa[i]>>(n&31); __m256i r; std::memcpy(&r,fr,32); return r; }
static inline __m256i _mm256_srli_epi16(__m256i a, int n) { uint16_t fa[16],fr[16]; std::memcpy(fa,&a,32); for (int i=0;i<16;++i) fr[i]=fa[i]>>(n&15); __m256i r; std::memcpy(&r,fr,32); return r; }
static inline __m128i _mm_srli_epi16(__m128i a, int n) { uint16_t fa[8],fr[8]; std::memcpy(fa,&a,16); for (int i=0;i<8;++i) fr[i]=fa[i]>>(n&15); __m128i r; std::memcpy(&r,fr,16); return r; }
static inline __m128i _mm_srli_si128(__m128i a, int n) { uint8_t fa[16],fr[16]; std::memcpy(fa,&a,16); for (int i=0;i<16;++i) fr[i]= i+n<16 ? fa[i+n] : 0; __m128i r; std::memcpy(&r,fr,16); return r; }
static inline __m128i _mm_and_si128(__m128i a, __m128i b) { return a & b; }
static inline int _mm_cvtsi128_si32(__m128i a) { return a[0]; }
static inline long long _mm_cvtsi128_si64(__m128i a) { uint32_t u[4]; std::memcpy(u,&a,16); return (long long)u[0] | ((long long)u[1] << 32); }
static inline int _mm256_extract_epi32(__m256i a, int i) { return a[i&7]; }
static inline long long _mm_extract_epi64(__m128i a, int i) { uint32_t u[4]; std::memcpy(u,&a,16); return (long long)u[2*(i&1)] | ((long long)u[2*(i&1)+1] << 32); }
static inline float _mm_cvtss_f32(__m128 a) { return a[0]; }
static inline __m128 _mm_sqrt_ss(__m128 a) { __m128 r = a; r[0]=std::sqrt(a[0]); return r; }

// ---- bitwise on floats ----
static inline __m256 _mm256_and_ps(__m256 a, __m256 b) { return bc<__m256>(bc<__m256i>(a) & bc<__m256i>(b)); }
static inline __m256 _mm256_or_ps(__m256 a, __m256 b) { return bc<__m256>(bc<__m256i>(a) | bc<__m256i>(b)); }
static inline __m256 _mm256_andnot_ps(__m256 a, __m256 b) { return bc<__m256>(~bc<__m256i>(a) & bc<__m256i>(b)); }

// ---- compare ----
static inline __m256 _mm256_cmp_ps(__m256 a, __m256 b, int imm) {
    float fa[8], fb[8]; std::memcpy(fa,&a,32); std::memcpy(fb,&b,32);
    uint32_t fr[8];
    for (int i=0;i<8;++i) {
        bool m=false;
        switch (imm) {
            case _CMP_LT_OQ: m = fa[i] < fb[i]; break;
            case _CMP_LE_OQ: m = fa[i] <= fb[i]; break;
            case _CMP_GT_OQ: m = fa[i] > fb[i]; break;
            case _CMP_GE_OQ: m = fa[i] >= fb[i]; break;
            case _CMP_EQ_OQ: m = fa[i] == fb[i]; break;
            case _CMP_NEQ_UQ: m = !(fa[i] == fb[i]); break;
            case _CMP_NLT_UQ: m = !(fa[i] < fb[i]); break;
            case _CMP_NEQ_OQ: m = (fa[i] != fb[i]) || (fa[i] != fa[i]); break;
            default: m = false;
        }
        fr[i] = m ? 0xffffffffu : 0;
    }
    __m256 r; std::memcpy(&r,fr,32); return r;
}

// ---- shuffles ----
static inline __m128 _mm_unpacklo_ps(__m128 a, __m128 b) { float fa[4],fb[4],fr[4]; std::memcpy(fa,&a,16); std::memcpy(fb,&b,16); fr[0]=fa[0];fr[1]=fb[0];fr[2]=fa[1];fr[3]=fb[1]; __m128 r; std::memcpy(&r,fr,16); return r; }
static inline __m128 _mm_unpackhi_ps(__m128 a, __m128 b) { float fa[4],fb[4],fr[4]; std::memcpy(fa,&a,16); std::memcpy(fb,&b,16); fr[0]=fa[2];fr[1]=fb[2];fr[2]=fa[3];fr[3]=fb[3]; __m128 r; std::memcpy(&r,fr,16); return r; }
static inline __m128i _mm_unpacklo_epi8(__m128i a, __m128i b) { int8_t fa[16],fb[16],fr[16]; std::memcpy(fa,&a,16); std::memcpy(fb,&b,16); for (int i=0;i<8;++i){fr[2*i]=fa[i];fr[2*i+1]=fb[i];} __m128i r; std::memcpy(&r,fr,16); return r; }
static inline __m128i _mm_unpackhi_epi8(__m128i a, __m128i b) { int8_t fa[16],fb[16],fr[16]; std::memcpy(fa,&a,16); std::memcpy(fb,&b,16); for (int i=0;i<8;++i){fr[2*i]=fa[8+i];fr[2*i+1]=fb[8+i];} __m128i r; std::memcpy(&r,fr,16); return r; }
static inline __m128i _mm_unpacklo_epi16(__m128i a, __m128i b) { int16_t fa[8],fb[8],fr[8]; std::memcpy(fa,&a,16); std::memcpy(fb,&b,16); for (int i=0;i<4;++i){fr[2*i]=fa[i];fr[2*i+1]=fb[i];} __m128i r; std::memcpy(&r,fr,16); return r; }
static inline __m128i _mm_unpackhi_epi16(__m128i a, __m128i b) { int16_t fa[8],fb[8],fr[8]; std::memcpy(fa,&a,16); std::memcpy(fb,&b,16); for (int i=0;i<4;++i){fr[2*i]=fa[4+i];fr[2*i+1]=fb[4+i];} __m128i r; std::memcpy(&r,fr,16); return r; }
static inline __m128i _mm_unpacklo_epi32(__m128i a, __m128i b) { __m128i r = {a[0],b[0],a[1],b[1]}; return r; }
static inline __m128i _mm_unpackhi_epi32(__m128i a, __m128i b) { __m128i r = {a[2],b[2],a[3],b[3]}; return r; }
static inline __m256 _mm256_set_m128(__m128 hi, __m128 lo) { __m256 r; std::memcpy(&r, &lo, 16); std::memcpy((char*)&r+16, &hi, 16); return r; }
static inline __m128 _mm256_extractf128_ps(__m256 v, int i) { __m128 r; std::memcpy(&r, (const char*)&v + 16*(i&1), 16); return r; }
static inline __m128i _mm256_extracti128_si256(__m256i v, int i) { __m128i r; std::memcpy(&r, (const char*)&v + 16*(i&1), 16); return r; }
static inline __m256 _mm256_permute_ps(__m256 v, int imm) {
    if (imm == 0xb1) { float f[8]; std::memcpy(f,&v,32); float r[8]={f[1],f[0],f[3],f[2],f[5],f[4],f[7],f[6]}; __m256 o; std::memcpy(&o,r,32); return o; }
    float f[8]; std::memcpy(f,&v,32); float r[8];
    for (int i=0;i<8;++i) { int s = (i&4) ? 4 : 0; r[i] = f[s + ((imm >> (2*(i&3))) & 3)]; }
    __m256 o; std::memcpy(&o,r,32); return o;
}
static inline __m256 _mm256_shuffle_ps(__m256 a, __m256 b, int imm) {
    float fa[8], fb[8], fr[8]; std::memcpy(fa,&a,32); std::memcpy(fb,&b,32);
    for (int i=0;i<8;++i) { int j=i&3, half=i>>2; int sel=(imm>>(2*j))&3; fr[i] = (j<2) ? fa[half*4+sel] : fb[half*4+sel]; }
    __m256 r; std::memcpy(&r,fr,32); return r;
}
static inline __m256 _mm256_permute2f128_ps(__m256 a, __m256 b, int imm) {
    float fa[8], fb[8], fr[8]; std::memcpy(fa,&a,32); std::memcpy(fb,&b,32);
    for (int lane=0; lane<2; ++lane) for (int j=0;j<4;++j) {
        int sel = (imm >> (4*lane)) & 3; fr[lane*4+j] = sel<2 ? fa[sel*4+j] : fb[(sel-2)*4+j];
    }
    __m256 r; std::memcpy(&r,fr,32); return r;
}
static inline __m256i _mm256_permute4x64_epi64(__m256i v, int imm) {
    uint64_t f[4], fr[4]; std::memcpy(f,&v,32);
    for (int i=0;i<4;++i) fr[i] = f[(imm >> (2*i)) & 3];
    __m256i r; std::memcpy(&r,fr,32); return r;
}
static inline __m256i _mm256_permutevar8x32_epi32(__m256i v, __m256i idx) {
    int32_t f[8], fi[8], fr[8]; std::memcpy(f,&v,32); std::memcpy(fi,&idx,32);
    for (int i=0;i<8;++i) fr[i] = f[fi[i] & 7];
    __m256i r; std::memcpy(&r,fr,32); return r;
}
static inline __m256 _mm256_moveldup_ps(__m256 v) { float f[8]; std::memcpy(f,&v,32); float r[8]={f[0],f[0],f[2],f[2],f[4],f[4],f[6],f[6]}; __m256 o; std::memcpy(&o,r,32); return o; }
static inline __m256 _mm256_movehdup_ps(__m256 v) { float f[8]; std::memcpy(f,&v,32); float r[8]={f[1],f[1],f[3],f[3],f[5],f[5],f[7],f[7]}; __m256 o; std::memcpy(&o,r,32); return o; }
static inline __m128 _mm_movehdup_ps(__m128 v) { float f[4]; std::memcpy(f,&v,16); float r[4]={f[1],f[1],f[3],f[3]}; __m128 o; std::memcpy(&o,r,16); return o; }
static inline __m256 _mm256_addsub_ps(__m256 a, __m256 b) {
    float fa[8], fb[8], fr[8]; std::memcpy(fa,&a,32); std::memcpy(fb,&b,32);
    for (int i=0;i<8;++i) { float s = fb[i]; if (!(i&1)) s = -s; fr[i] = fa[i] + s; }
    __m256 r; std::memcpy(&r,fr,32); return r;
}
static inline __m256 _mm256_hadd_ps(__m256 a, __m256 b) {
    float fa[8], fb[8], fr[8]; std::memcpy(fa,&a,32); std::memcpy(fb,&b,32);
    for (int lane=0; lane<2; ++lane) {
        fr[lane*4+0]=fa[lane*4+0]+fa[lane*4+1]; fr[lane*4+1]=fa[lane*4+2]+fa[lane*4+3];
        fr[lane*4+2]=fb[lane*4+0]+fb[lane*4+1]; fr[lane*4+3]=fb[lane*4+2]+fb[lane*4+3];
    }
    __m256 r; std::memcpy(&r,fr,32); return r;
}
static inline __m256 _mm256_blendv_ps(__m256 a, __m256 b, __m256 mask) {
    uint32_t fa[8], fb[8], fm[8], fr[8]; std::memcpy(fa,&a,32); std::memcpy(fb,&b,32); std::memcpy(fm,&mask,32);
    for (int i=0;i<8;++i) fr[i] = (fm[i] & 0x80000000u) ? fb[i] : fa[i];
    __m256 r; std::memcpy(&r,fr,32); return r;
}
static inline __m256i _mm256_blendv_epi8(__m256i a, __m256i b, __m256i mask) {
    int8_t fa[32], fb[32], fm[32], fr[32]; std::memcpy(fa,&a,32); std::memcpy(fb,&b,32); std::memcpy(fm,&mask,32);
    for (int i=0;i<32;++i) fr[i] = (fm[i] < 0) ? fb[i] : fa[i];
    __m256i r; std::memcpy(&r,fr,32); return r;
}
static inline int _mm256_testz_si256(__m256i a, __m256i b) { __m256i r = a & b; for (int i=0;i<8;++i) if (r[i]) return 0; return 1; }
static inline int _mm256_movemask_ps(__m256 v) { uint32_t f[8]; std::memcpy(f,&v,32); int m=0; for (int i=0;i<8;++i) if (f[i]&0x80000000u) m|=1<<i; return m; }
static inline int _mm256_movemask_epi8(__m256i v) { int8_t f[32]; std::memcpy(f,&v,32); int m=0; for (int i=0;i<32;++i) if (f[i]<0) m|=1u<<i; return m; }
static inline __m256 _mm256_i32gather_ps(const float *base, __m256i idx, int scale) {
    int32_t fi[8]; std::memcpy(fi,&idx,32); float fr[8];
    for (int i=0;i<8;++i) fr[i] = *(const float*)((const char*)base + (size_t)fi[i]*(size_t)scale);
    __m256 r; std::memcpy(&r,fr,32); return r;
}
static inline __m256 _mm256_round_ps(__m256 v, int imm) {
    float f[8], fr[8]; std::memcpy(f,&v,32);
    for (int i=0;i<8;++i) { float x=f[i]; switch (imm & 0x0f) {
        case _MM_FROUND_TO_NEG_INF: fr[i]=std::floor(x); break;
        case _MM_FROUND_TO_POS_INF: fr[i]=std::ceil(x); break;
        case _MM_FROUND_TO_ZERO: fr[i]=std::trunc(x); break;
        default: fr[i]=std::nearbyint(x); break; } }
    __m256 r; std::memcpy(&r,fr,32); return r;
}

// ---- conversions ----
static inline __m256 _mm256_cvtepi32_ps(__m256i a) { int32_t f[8]; std::memcpy(f,&a,32); float fr[8]; for (int i=0;i<8;++i) fr[i]=(float)f[i]; __m256 r; std::memcpy(&r,fr,32); return r; }
static inline __m256i _mm256_cvtps_epi32(__m256 a) { float f[8]; std::memcpy(f,&a,32); int32_t fr[8]; for (int i=0;i<8;++i) fr[i]=(int32_t)std::nearbyint(f[i]); __m256i r; std::memcpy(&r,fr,32); return r; }
static inline __m256i _mm256_cvtepu8_epi32(__m256i a) { uint8_t f[8]; std::memcpy(f,&a,8); int32_t fr[8]; for (int i=0;i<8;++i) fr[i]=f[i]; __m256i r; std::memcpy(&r,fr,32); return r; }
static inline __m256i _mm256_cvtepu16_epi32(__m256i a) { uint16_t f[8]; std::memcpy(f,&a,16); int32_t fr[8]; for (int i=0;i<8;++i) fr[i]=f[i]; __m256i r; std::memcpy(&r,fr,32); return r; }
static inline __m256i _mm256_cvtepu8_epi32(__m128i a) { uint8_t f[8]; std::memcpy(f,&a,8); int32_t fr[8]; for (int i=0;i<8;++i) fr[i]=f[i]; __m256i r; std::memcpy(&r,fr,32); return r; }
static inline __m256i _mm256_cvtepu16_epi32(__m128i a) { uint16_t f[8]; std::memcpy(f,&a,16); int32_t fr[8]; for (int i=0;i<8;++i) fr[i]=f[i]; __m256i r; std::memcpy(&r,fr,32); return r; }
static inline __m256d _mm256_cvtps_pd(__m128 a) { float f[4]; std::memcpy(f,&a,16); double fr[4]; for (int i=0;i<4;++i) fr[i]=(double)f[i]; __m256d r; std::memcpy(&r,fr,32); return r; }
static inline __m256 _mm256_cvtph_ps(__m128i a) { // 8 halves -> 8 floats
    uint16_t h[8]; std::memcpy(h,&a,16); float fr[8];
    for (int i=0;i<8;++i) { uint16_t u=h[i]; int sign=(u>>15)&1, exp=(u>>10)&0x1f, man=u&0x3ff; float f;
        if (exp==0) f = std::ldexp((float)man, -24) * (sign?-1.f:1.f);
        else if (exp==31) f = man ? NAN : (sign?-INFINITY:INFINITY);
        else f = std::ldexp((float)(man | 0x400), exp - 25) * (sign?-1.f:1.f);
        fr[i]=f; }
    __m256 r; std::memcpy(&r,fr,32); return r;
}
static inline __m128i _mm256_cvtps_ph(__m256 a, int imm) { // 8 floats -> 8 halves
    float f[8]; std::memcpy(f,&a,32); uint16_t h[8];
    for (int i=0;i<8;++i) { float x=f[i]; uint32_t u; std::memcpy(&u,&x,4);
        int sign=(u>>31)&1, exp=(int)((u>>23)&0xff)-127+15, man=u&0x7fffff; uint16_t out;
        if (exp<=0) out = (uint16_t)(sign<<15);
        else if (exp>=31) out = (uint16_t)((sign<<15)|0x7c00);
        else out = (uint16_t)((sign<<15)|(exp<<10)|(man>>13));
        h[i]=out; }
    __m128i r; std::memcpy(&r,h,16); return r;
}

// ---- packing ----
static inline __m256i _mm256_packus_epi32(__m256i a, __m256i b) { // per 128 lane: 4x i32 -> u16 saturate (a then b)
    int32_t fa[8], fb[8]; std::memcpy(fa,&a,32); std::memcpy(fb,&b,32); uint16_t fr[16];
    for (int lane=0; lane<2; ++lane) for (int j=0;j<4;++j) {
        int32_t va=fa[lane*4+j], vb=fb[lane*4+j];
        fr[lane*8+j]   = (uint16_t)(va<0?0:va>65535?65535:va);
        fr[lane*8+4+j] = (uint16_t)(vb<0?0:vb>65535?65535:vb);
    }
    __m256i r; std::memcpy(&r,fr,32); return r;
}
static inline __m128i _mm_packus_epi32(__m128i a, __m128i b) { int32_t fa[4],fb[4],fr[8]; std::memcpy(fa,&a,16); std::memcpy(fb,&b,16); for (int j=0;j<4;++j){fr[j]=fa[j]<0?0:fa[j]>65535?65535:fa[j]; fr[4+j]=fb[j]<0?0:fb[j]>65535?65535:fb[j];} __m128i r; std::memcpy(&r,fr,16); return r; }
static inline __m128i _mm_packus_epi16(__m128i a, __m128i b) { int16_t fa[8],fb[8]; uint8_t fr[16]; std::memcpy(fa,&a,16); std::memcpy(fb,&b,16); for (int j=0;j<8;++j){fr[j]=(uint8_t)(fa[j]<0?0:fa[j]>255?255:fa[j]); fr[8+j]=(uint8_t)(fb[j]<0?0:fb[j]>255?255:fb[j]);} __m128i r; std::memcpy(&r,fr,16); return r; }
static inline __m128i _mm_maddubs_epi16(__m128i a, __m128i b) { uint8_t fa[16]; int8_t fb[16]; std::memcpy(fa,&a,16); std::memcpy(fb,&b,16); int16_t fr[8]; for (int j=0;j<8;++j){int32_t p=(int32_t)fa[2*j]*fb[2*j]+(int32_t)fa[2*j+1]*fb[2*j+1]; fr[j]=(int16_t)(p>32767?32767:p<-32768?-32768:p);} __m128i r; std::memcpy(&r,fr,16); return r; }
static inline __m128i _mm_shuffle_epi8(__m128i a, __m128i mask) { int8_t fa[16], fm[16], fr[16]; std::memcpy(fa,&a,16); std::memcpy(fm,&mask,16); for (int i=0;i<16;++i) fr[i] = (fm[i] & 0x80) ? 0 : fa[fm[i] & 15]; __m128i r; std::memcpy(&r,fr,16); return r; }

// ---- misc ----
static inline void _mm_pause(void) {}
static inline void _mm_prefetch(const void*, int) {}

#define _MM_TRANSPOSE4_PS(row0,row1,row2,row3) do { \
    __m128 t0=_mm_unpacklo_ps(row0,row1), t1=_mm_unpackhi_ps(row0,row1), \
            t2=_mm_unpacklo_ps(row2,row3), t3=_mm_unpackhi_ps(row2,row3); \
    row0=bc<__m128>(_mm_unpacklo_epi32(bc<__m128i>(t0),bc<__m128i>(t2))); \
    row1=bc<__m128>(_mm_unpackhi_epi32(bc<__m128i>(t0),bc<__m128i>(t2))); \
    row2=bc<__m128>(_mm_unpacklo_epi32(bc<__m128i>(t1),bc<__m128i>(t3))); \
    row3=bc<__m128>(_mm_unpackhi_epi32(bc<__m128i>(t1),bc<__m128i>(t3))); \
} while(0)
