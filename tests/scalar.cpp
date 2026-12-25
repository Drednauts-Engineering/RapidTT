// Host check of the same integer operations used by the data movers.
#include "../rapidtt/kernels/scalar.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <immintrin.h>
#include <random>

static uint32_t bits(float x) { return std::bit_cast<uint32_t>(x); }
static float value(uint32_t x) { return std::bit_cast<float>(x); }
// The CPU's own conversions: GCC 11 has no _Float16 in C++.
__attribute__((target("f16c"))) static uint16_t half(float x) { return _cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT); }
__attribute__((target("f16c"))) static float widen(uint16_t h) { return _cvtsh_ss(h); }

static void check(const char *op, uint32_t got, uint32_t want, uint32_t a,
                  uint32_t b=0, uint32_t c=0) {
    if (got == want) return;
    std::fprintf(stderr, "%s(%08x,%08x,%08x) got %08x expected %08x\n",op,a,b,c,got,want);
    std::exit(1);
}

static void exact(uint32_t a, uint32_t b, uint32_t c) {
    const float x=value(a), y=value(b), z=value(c);
    check("add",fp::add(a,b),bits(x+y),a,b);
    check("sub",fp::sub(a,b),bits(x-y),a,b);
    check("mul",fp::mul(a,b),bits(x*y),a,b);
    if (y != 0) check("div",fp::div(a,b),bits(x/y),a,b);
    if (x >= 0) check("sqrt",fp::sqrt(a),bits(std::sqrt(x)),a);
    check("fma",fp::fma(a,b,c),bits(std::fma(x,y,z)),a,b,c);
    const float cancel = -(x*y);
    if (std::isfinite(cancel))
        check("cancel",fp::fma(a,b,bits(cancel)),bits(std::fma(x,y,cancel)),a,b,bits(cancel));
    check("gt",fp::gt(a,b),x>y,a,b);
    check("max",fp::max(a,b),x==0 && y==0 ? a&b : bits(std::max(x,y)),a,b);
    check("from",fp::from(a),bits(float(a)),a);
    check("half",fp::half(a),::half(x),a);
    const uint32_t hi=a>>16, lo=a&65535;
    check("bf16",fp::bf16(a),hi+(lo>32768 || (lo==32768 && (hi&1))),a);
}

static void halves() {
    for (uint32_t h=0; h<65536; ++h) {
        if ((h & 0x7c00) == 0x7c00) continue;
        const float x = ::widen(h);
        check("widen",fp::widen(h),bits(x),h);
        check("half",fp::half(bits(x)),h,bits(x));
        if ((h & 0x7fff) == 0x7bff) continue;
        const float next = ::widen(h+1);
        const float mid = (x+next)*0.5f;
        for (float v : {std::nextafter(mid,x),mid,std::nextafter(mid,next)})
            check("half halfway",fp::half(bits(v)),::half(v),bits(v));
    }
}

static void logits() {
    const float x=3*0x1p-24f-0x1p-32f;
    check("exp below midpoint",fp::exp(bits(x)),bits(1.f+0x1p-23f),bits(x));
    uint32_t exp_err=0, soft_err=0;
    for (int i=-106*1024; i<=90*1024; ++i) {
        const float x=i/1024.f;
        auto near = [x](const char *op, uint32_t got, double expected, uint32_t &worst) {
            const uint32_t want=bits(float(expected));
            const uint32_t ulps=got>want ? got-want : want-got;
            if (ulps>1) check(op,got,want,bits(x));
            worst=std::max(worst,ulps);
        };
        const double e = std::exp(double(x));
        near("exp",fp::exp(bits(x)),e,exp_err);
        near("softplus",fp::softplus(bits(x)),std::log1p(e),soft_err);
    }
    std::printf("[-106,90] max error in ULP: exp %u, softplus %u\n",exp_err,soft_err);
}

// Compare with the FP32 staging used by the host router and HC gates,
// independently of the real-function error bound in logits(). Every stage
// is right to the last bit, as exp() and log1p() of glibc are since 2.41;
// those of earlier ones are not.
static bool parity(uint32_t (*exp32)(uint32_t), uint32_t (*softplus)(uint32_t)) {
    auto sample = [=](const char* label, unsigned n, auto input) {
        unsigned exp_ok=0, soft_ok=0, gate_ok=0, score_ok=0;
        for (unsigned i=0; i<n; ++i) {
            const float x=input(i);
            const auto right_exp=[](float v) { return float(std::exp(double(v))); };
            const float e=right_exp(-x);
            const float soft=std::max(0.f,x)+float(std::log1p(double(right_exp(-std::abs(x)))));
            const auto de=exp32(bits(-x)), ds=softplus(bits(x));
            const auto gate=fp::div(bits(1.f),fp::add(bits(1.f),de));
            exp_ok+=de==bits(e);
            soft_ok+=ds==bits(soft);
            gate_ok+=gate==bits(1.f/(1.f+e));
            score_ok+=fp::sqrt(ds)==bits(std::sqrt(soft));
        }
        std::printf("%s n=%u exact bits: expf %.6f%%, softplus %.6f%%, sigmoid %.6f%%, score %.6f%%\n",
                    label,n,100.*exp_ok/n,100.*soft_ok/n,100.*gate_ok/n,100.*score_ok/n);
        return std::min({exp_ok,soft_ok,gate_ok,score_ok}) >= n-n/1000;
    };
    std::mt19937 rng(1017);
    std::uniform_real_distribution<float> input(-8,8);
    const bool central=sample("uniform [-8,8]",1000000,[&](unsigned) { return input(rng); });
    const bool clamp=sample("grid [-80,80]",160*4096+1,[](unsigned i) { return i/4096.f-80.f; });
    return central && clamp;
}

static void model(std::mt19937& rng) {
    std::uniform_real_distribution<float> input(-8,8);
    float sum[8]={};
    uint32_t sq[8]={};
    for (int j=0; j<5120; ++j) {
        float host=0;
        uint32_t device=0;
        for (int k=0; k<6; ++k) {
            float v=input(rng);
            host+=v;
            device=fp::add(device,bits(v));
        }
        check("EP ordered sum",device,bits(host),j);
        for (int k=0; k<4; ++k) {
            float g=input(rng), x=input(rng);
            host=std::fma(g,x,host);
            device=fp::fma(bits(g),bits(x),device);
        }
        check("HC",device,bits(host),j);
        sum[j%8]+=host*host;
        sq[j%8]=fp::add(sq[j%8],fp::mul(device,device));
    }
    for (int i=1; i<8; ++i) { sum[0]+=sum[i]; sq[0]=fp::add(sq[0],sq[i]); }
    const float host=std::sqrt(sum[0]/5120.f+1.e-20f);
    const uint32_t device=fp::sqrt(fp::add(fp::div(sq[0],fp::from(5120)),bits(1.e-20f)));
    check("RMS",device,bits(host),sq[0]);
}

int main() {
    halves();
    const float edge[]={0.f,-0.f,value(1),-value(1),value(0x7fffff),0x1p-126f,-0x1p-126f,
                        0x1p-25f,-0x1p-24f,0.5f,1.f,-1.f,0x1.000002p0f,65520.f,
                        value(0x7f7fffff),-value(0x7f7fffff)};
    for (float x : edge) for (float y : edge) for (float z : edge) exact(bits(x),bits(y),bits(z));
    std::mt19937 rng(1017);
    for (int i=0; i<250000; ++i) {
        uint32_t a=rng(), b=rng(), c=rng();
        if (std::isfinite(value(a)) && std::isfinite(value(b)) && std::isfinite(value(c)))
            exact(a,b,c);
    }
    logits();
    if (!parity(fp::exp,fp::softplus)) return 1;
    model(rng);
    std::puts("scalar arithmetic, signed binary16, ordered EP sum, HC and RMS passed");
    return 0;
}
