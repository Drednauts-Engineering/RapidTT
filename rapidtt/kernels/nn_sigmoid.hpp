#pragma once
#include "nn_line.hpp"
// 2^x and the sigmoid, two vectors at a time: the SFPU takes two clocks for a product or a sum, so the vectors take turns. For compute kernels.
#ifdef NN_SFPU
namespace powers_of_two {
using sfpi::vFloat, sfpi::vInt;

// The constants of powers(). They take the place of those for roots.
inline void powers_init() {
    sfpi::vConstFloatPrgm0 = 12582912.f;                    // 3*2^22: added to x it leaves the integer next to x in the lowest bits
    sfpi::vConstFloatPrgm1 = .70313643f;
    sfpi::vConstFloatPrgm2 = .23832334f;
}

// x and y become 2^x and 2^y times the same number near 1, for |x| < 125: with n the integer next to x and f the rest the curve of a parabola in f,
// 0.17 % off at most, and n more in its exponent.
sfpi_inline void powers(vFloat& x, vFloat& y) {
    const vFloat n = x+sfpi::vConstFloatPrgm0, m = y+sfpi::vConstFloatPrgm0;
    x = x+(sfpi::vConstFloatPrgm0-n);
    y = y+(sfpi::vConstFloatPrgm0-m);
    vFloat p = x*sfpi::vConstFloatPrgm2+sfpi::vConstFloatPrgm1, q = y*sfpi::vConstFloatPrgm2+sfpi::vConstFloatPrgm1;
    p = p*x+1.f;
    q = q*y+1.f;
    x = sfpi::as<vFloat>(sfpi::as<vInt>(p)+sfpi::as<vInt>(sfpi::as<sfpi::vUInt>(n) << 23));
    y = sfpi::as<vFloat>(sfpi::as<vInt>(q)+sfpi::as<vInt>(sfpi::as<sfpi::vUInt>(m) << 23));
}

// x and y become 1/sigmoid: 1 and the power of what they are below 0, 2^most at most.
sfpi_inline void inverse_sigmoids(vFloat& x, vFloat& y, float most) {
    x = sfpi::symmetric_clamp(x*-1.4426950f, most);
    y = sfpi::symmetric_clamp(y*-1.4426950f, most);
    powers(x, y);
    x = x*1.0004f+1.f;                                      // of the powers without the factor that all of them have
    y = y*1.0004f+1.f;
}

sfpi_inline void invert(vFloat& x, vFloat& y) {
    const vFloat u = sfpi::approx_recip(x), v = sfpi::approx_recip(y);
    x = u*(2.f-x*u);
    y = v*(2.f-y*v);
}

// x and y become their sigmoids.
sfpi_inline void sigmoids(vFloat& x, vFloat& y) {
    inverse_sigmoids(x, y, 120.f);
    invert(x, y);
}
}  // namespace powers_of_two
#endif
