#pragma once
#include <stdint.h>

namespace fp {
namespace detail {
constexpr uint32_t sign = 0x80000000u, unit = 0x800000, inf = 0x7f800000, qnan = 0x7fc00000;
constexpr int32_t q30 = 1 << 30;

// Nonzero finite magnitude = m * 2^(e-23), with bit 23 set even for subnormals.
struct Parts { uint32_t m; int e; };
static inline Parts unpack(uint32_t a) {
    int e = (a & ~sign) >> 23;
    uint32_t m = a & (unit-1);
    if (e) return {m | unit, e-127};
    e = -126;
    while (m < unit) { m <<= 1; --e; }
    return {m, e};
}

// Keep a sticky bit for any nonzero tail. All shifts have unsigned operands.
static inline uint32_t jam(uint32_t m, unsigned d) {
    if (!d) return m;
    if (d >= 32) return m != 0;
    return (m >> d) | ((m << (32-d)) != 0);
}

// Round m * 2^(e-30) once, ties to even. Adding the hidden bit carries
// into the exponent both at the subnormal boundary and at powers of two.
[[gnu::noinline]] static uint32_t pack(uint32_t s, int e, uint32_t m) {
    if (!m) return s;
    if (m & sign) { m = jam(m, 1); ++e; }
    while (m < q30) { m <<= 1; --e; }
    if (e > 127) return s | inf;
    if (e < -126) { m = jam(m, -126-e); e = -126; }
    const uint32_t rounded = (m + 63 + ((m >> 7) & 1)) >> 7;
    return s | ((uint32_t(e+126) << 23) + rounded);
}
} // namespace detail

static inline bool gt(uint32_t a, uint32_t b) {
    using namespace detail;
    const int x = a & ~sign, y = b & ~sign;
    return x <= int(inf) && y <= int(inf) && ((a & sign) ? -x : x) > ((b & sign) ? -y : y);
}

static inline uint32_t max(uint32_t a, uint32_t b) {
    if (!((a | b) & ~detail::sign)) return a & b;
    return gt(b,a) ? b : a;
}

[[gnu::noinline, maybe_unused]] static uint32_t add(uint32_t a, uint32_t b) {
    using namespace detail;
    if ((a & ~sign) < (b & ~sign)) { uint32_t t = a; a = b; b = t; }
    if (!(b & ~sign)) return (a & ~sign) ? a : a & b;
    if ((a & ~sign) >= inf) return a == (b ^ sign) ? qnan : a;
    const Parts x = unpack(a), y = unpack(b);
    const uint32_t u = x.m << 7, v = jam(y.m << 7, x.e-y.e);
    if ((a ^ b) & sign) return u == v ? 0 : pack(a & sign, x.e, u-v);
    return pack(a & sign, x.e, u+v);
}

static inline uint32_t sub(uint32_t a, uint32_t b) { return add(a, b ^ detail::sign); }

[[gnu::noinline, maybe_unused]] static uint32_t mul(uint32_t a, uint32_t b) {
    using namespace detail;
    const uint32_t s = (a ^ b) & sign;
    a &= ~sign;
    b &= ~sign;
    if (!a || !b) return (a | b) >= inf ? qnan : s;
    if (a >= inf || b >= inf) return a > inf || b > inf ? qnan : s | inf;
    const Parts x = unpack(a), y = unpack(b);
    const uint64_t p = uint64_t(x.m) * y.m;
    return pack(s, x.e+y.e, uint32_t(p >> 16) | ((p & 0xffff) != 0));
}

[[gnu::noinline, maybe_unused]] static uint32_t fma(uint32_t a, uint32_t b, uint32_t c) {
    using namespace detail;
    uint32_t s = (a ^ b) & sign;
    a &= ~sign;
    b &= ~sign;
    if (!a || !b || a >= inf || b >= inf) return add(mul(a | s,b),c);
    if (!(c & ~sign)) return mul(a | s,b);
    if ((c & ~sign) >= inf) return c;
    const Parts x = unpack(a), y = unpack(b), z = unpack(c);
    // Both leading bits at 62. Keep all 48 product bits through cancellation.
    uint64_t u = (uint64_t(x.m) * y.m) << 16;
    uint64_t v = uint64_t(z.m) << 39;
    int e = x.e+y.e;
    if (u >> 63) { u >>= 1; ++e; }
    int d = e-z.e;
    const bool subtract = (s ^ c) & sign;
    if (d < 0 || (!d && u < v)) {
        uint64_t t = u; u = v; v = t;
        d = -d;
        e = z.e;
        s = c & sign;
    }
    if (d >= 64) v = 1;
    else if (d) v = (v >> d) | ((v << (64-d)) != 0);
    u = subtract ? u-v : u+v;
    if (!u) return 0;
    while (!(u >> 62)) { u <<= 1; --e; }
    return pack(s, e, uint32_t(u >> 32) | (uint32_t(u) != 0));
}

[[gnu::noinline, maybe_unused]] static uint32_t div(uint32_t a, uint32_t b) {
    using namespace detail;
    const uint32_t s = (a ^ b) & sign;
    a &= ~sign;
    b &= ~sign;
    if (a > inf || b > inf || (a == b && (!a || a == inf))) return qnan;
    if (!b || a == inf) return s | inf;
    if (!a || b == inf) return s;
    Parts x = unpack(a), y = unpack(b);
    int e = x.e-y.e;
    if (x.m < y.m) { x.m <<= 1; --e; }
    // A 24-bit remainder leaves room for one more byte per RV32 divide.
    uint32_t r = x.m-y.m, q = 1;
    for (int i=0; i<3; ++i) {
        r <<= 8;
        q = (q << 8) | (r / y.m);
        r %= y.m;
    }
    return pack(s, e, (q << 6) | (r != 0));
}

[[gnu::noinline, maybe_unused]] static uint32_t sqrt(uint32_t a) {
    using namespace detail;
    if (!(a & ~sign) || a == inf) return a;
    if (a > inf) return qnan;
    Parts x = unpack(a);
    if (x.e & 1) { x.m <<= 1; --x.e; }
    // Bring down two radicand bits for every root bit, including the guard.
    uint32_t n = x.m << 7, r = 0, q = 0;
    for (int i=0; i<25; ++i) {
        r = (r << 2) | (n >> 30);
        n <<= 2;
        q <<= 1;
        if (r > 2*q) { r -= 2*q+1; ++q; }
    }
    return pack(0, x.e/2, (q << 6) | (r != 0));
}

static inline uint32_t from(uint32_t n) { return detail::pack(0, 30, n); }

static inline uint32_t bf16(uint32_t a) {
    if ((a & ~detail::sign) > detail::inf) return (a >> 16) | 64;
    return (a + 0x7fff + ((a >> 16) & 1)) >> 16;
}

[[gnu::noinline, maybe_unused]] static uint32_t half(uint32_t a) {
    using namespace detail;
    const uint32_t s = (a >> 16) & 0x8000;
    a &= ~sign;
    const uint32_t e = a >> 23;
    if (e < 102) return s;
    if (e > 142) return s | (a > inf ? 0x7e00 : 0x7c00);
    const uint32_t m = (a & (unit-1)) | unit;
    const uint32_t d = 13 + (e < 113 ? 113-e : 0);
    const uint32_t rounded = (m + (1u << (d-1)) - 1 + ((m >> d) & 1)) >> d;
    return s | (((e > 113 ? e-113 : 0) << 10) + rounded);
}

static inline uint32_t widen(uint32_t h) {
    const uint32_t s = (h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023;
    if (!e) return detail::pack(s, -14, m << 20);
    return s | ((e == 31 ? 255 : e+112) << 23) | (m << 13);
}

namespace detail {
constexpr int64_t q52 = 1LL << 52;

// Signed Q52 with 26-bit limbs. All four multiplies are RV32 widening
// products, including the low limb that decides near-halfway results.
[[gnu::noinline]] static int64_t product(int64_t a, int64_t b) {
    constexpr int mask = (1 << 26)-1;
    const int32_t ah = a >> 26, al = a & mask;
    const int32_t bh = b >> 26, bl = b & mask;
    const int64_t cross = int64_t(ah)*bl + int64_t(bh)*al + ((int64_t(al)*bl) >> 26);
    return int64_t(ah)*bh + ((cross + (1 << 25)) >> 26);
}

static inline uint32_t pack52(int e, int64_t m) {
    return pack(0,e,uint32_t(m >> 22) | ((m & 0x3fffff) != 0));
}
} // namespace detail

[[gnu::noinline, maybe_unused]] static uint32_t exp(uint32_t a) {
    using namespace detail;
    const uint32_t mag = a & ~sign;
    if (mag > inf) return qnan;
    if (mag >= 0x43000000) return (a & sign) ? 0 : inf;
    if (mag < 0x32800000) return 0x3f800000; // |a| < 2^-26

    // Match the host glibc expf cubic for 32*a/ln(2) = n+r. Scaling a by
    // 1/8 keeps the high limb in int32 even at the edges of the FP32 range.
    const int64_t x = (uint64_t((mag & (unit-1)) | unit) << 32) >> (133-(mag >> 23));
    const int64_t u = product((a & sign) ? -x : x, 0x171547652b82fe);
    const int n = (u + (q52 >> 9)) >> 44;
    const int64_t r = (u - n*(q52 >> 8))*256;
    int64_t p = 0xf5fe7287d6 + product(0x1c6af84b9,r);
    p = 0x58b90bfc314b + product(p,r);
    p = q52 + product(p,r);

    // Factor 2^((n mod 32)/32) into 2^(i/32) and 2^(j/4) to save L1.
    static constexpr int64_t lo[] = {
        0x10000000000000, 0x1059b0d3158574, 0x10b5586cf9890f, 0x111301d0125b51,
        0x1172b83c7d517b, 0x11d4873168b9aa, 0x12387a6e756238, 0x129e9df51fdee1};
    static constexpr int64_t hi[] = {
        0x10000000000000, 0x1306fe0a31b715, 0x16a09e667f3bcd, 0x1ae89f995ad3ad};
    const int64_t scale = product(lo[n & 7],hi[(n >> 3) & 3]);
    return pack52(n >> 5,product(p,scale));
}

[[gnu::noinline, maybe_unused]] static uint32_t softplus(uint32_t a) {
    using namespace detail;
    // Host logaddexp rounds expf, log1pf and the final addition separately.
    const uint32_t positive = (a & sign) ? 0 : a;
    const uint32_t z = exp(a | sign);
    if (z <= 0x33800000 || z > inf) return add(positive,z); // log1p(z) == z up to 2^-24
    const Parts x = unpack(z);
    const int64_t m = int64_t(x.m) << 29;
    // t = z/(2+z) <= 1/3. Keep z factored out of log1p(z) to preserve
    // relative precision: z*(1-t)*(1 + t^2/3 + t^4/5 + ...).
    int64_t r = m >> (1-x.e);
    const int64_t den = q52+r;
    int64_t t = 0;
    for (int i=0; i<52; ++i) {
        t <<= 1;
        r <<= 1;
        if (r >= den) { r -= den; ++t; }
    }
    static constexpr int64_t coeff[] = {
        q52/29, q52/27, q52/25, q52/23, q52/21, q52/19, q52/17,
        q52/15, q52/13, q52/11, q52/9, q52/7, q52/5, q52/3};
    const int64_t t2 = product(t,t);
    int64_t p = q52/31;
    for (int64_t c : coeff) p = c + product(p,t2);
    const int64_t log_m = product(product(m,q52-t), q52+product(p,t2));
    return add(positive,pack52(x.e,log_m));
}
} // namespace fp
