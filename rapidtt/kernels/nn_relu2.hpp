#pragma once
// relu(16 tanh(x/16))^2, the activation of Mistral 5, for the SFPU. For the math processor of a compute kernel, or the one of the packer.
//
// With u = x/16 it is 256 q/(1+q), q = sinh(u)^2 = (u S)^2: S = sinh(u)/u = 1+a u^2+b u^4 is a short polynomial, and what it is off for large x is
// lost in the quotient, which never comes to 256. So nothing has to be clamped, up to x = 10^6. a, b and c, in place of 1 before q, make the largest
// error .03 %. The estimate of 1/d has 8 bits, and one step of Newton gives it 15. tanh of TT-Metal is right to the last bit of FP32 and takes eight
// times as long.
#if defined(TRISC_MATH) || defined(TRISC_PACK)
#include "sfpi.h"

namespace nn::relu2 {
using sfpi::vFloat;

// It takes the three programmable constants of the SFPU.
inline void init() {
    sfpi::vConstFloatPrgm0 = .16555948f/256;            // a
    sfpi::vConstFloatPrgm1 = .0093235855f/65536;        // b
    sfpi::vConstFloatPrgm2 = .99970848f/256;            // c
}

// Of two vectors, in about 14 cycles for each: a result is there in the second cycle, and in the first one the SFPU works for the other vector.
// factor: for both, if there is one.
template <typename... Factor>
sfpi_inline void both(vFloat& x, vFloat& y, Factor... factor) {
    const auto a = sfpi::vConstFloatPrgm0, b = sfpi::vConstFloatPrgm1, c = sfpi::vConstFloatPrgm2;
    x = sfpi::max(x, 0.f);
    y = sfpi::max(y, 0.f);
    x = x*x;
    y = y*y;
    vFloat p = x*b+a, q = y*b+a;
    p = p*x+1.f;
    q = q*y+1.f;
    p = p*p;
    q = q*q;
    x = x*p;                                            // 256 q
    y = y*q;
    p = x*c+1.f;
    q = y*c+1.f;
    vFloat r = sfpi::approx_recip(p), s = sfpi::approx_recip(q);
    p = 1.f-p*r;
    q = 1.f-q*s;
    r = r*p+r;
    s = s*q+s;
    ((x = x*factor, y = y*factor), ...);
    x = x*r;
    y = y*s;
}
}  // namespace nn::relu2
#endif
