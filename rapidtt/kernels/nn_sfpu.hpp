#pragma once
// Tiles of 8 or 32 rows in FP32 in DST, for the SFPU: a row is a token, and what happens is the same in every row. Include behind the
// headers of the compute API.
//
// A vector has 32 lanes: four rows, and in each the 8 even or odd columns of the left or right half of a tile. The right half of a tile of 8
// rows stands where that of a tile of 32 rows does.
#ifdef TRISC_MATH
namespace sfpu_rows {
using sfpi::vFloat;

constexpr uint32_t at(uint32_t right, uint32_t four, uint32_t odd) { return 16*(four/4)+8*right+2*(four%4)+odd; }

sfpi_inline vFloat load(uint32_t tile, uint32_t i) { return sfpi::dst_reg[32*tile+i].mode<sfpi::DataLayout::F32>(); }
sfpi_inline void store(uint32_t tile, uint32_t i, vFloat x) { sfpi::dst_reg[32*tile+i].mode<sfpi::DataLayout::F32>() = x; }

// Every lane gets what stands n lanes before it in its row.
template<uint32_t n>
sfpi_inline vFloat turned(vFloat x) {
#pragma GCC unroll 4
    for (uint32_t i = 0; i < n; ++i) x = sfpi::subvec_shflror1(x);
    return x;
}

// Every lane gets the sum of its row.
sfpi_inline vFloat across(vFloat x) {
    x += turned<4>(x);
    x += turned<2>(x);
    return x+turned<1>(x);
}

// 2^x for |x| < 126, 1e-4 off at most. The bits of x+127 in units of 2^-23 are those of the power, but for the curve of the fraction.
sfpi_inline vFloat two_to(vFloat x) {
    const vFloat y = x+127.f;
    sfpi::vInt bits = sfpi::exman(y, sfpi::MantissaMode::ImplicitOne);
    bits = sfpi::shft(bits, sfpi::exexp(y), sfpi::ShiftMode::Logical);
    const vFloat z = sfpi::as<vFloat>(bits);
    vFloat f = sfpi::convert<vFloat>(sfpi::exman(z), sfpi::RoundMode::Nearest);
    f = ((f*1.326022e-22f+3.2159164e-15f)*f+8.290112e-8f)*f+1.f;           // from 1 up to 2, so it needs no carry
    return sfpi::setexp(f, sfpi::exexp(z, sfpi::ExponentMode::Biased));
}

// A number for each of four streams, in every row, stands twice in a vector: that of stream s in the lanes 2s and 2s+1.
template<uint32_t s>
sfpi_inline void put(vFloat& all, vFloat x) {
    v_if ((sfpi::vConstTileId & 12) == 4*s) { all = x; }
    v_endif;
}

// Every lane gets the number of stream s.
template<uint32_t s>
sfpi_inline vFloat of_stream(vFloat x) {
    v_if ((sfpi::vConstTileId & 12) != 4*s) { x = 0.f; }
    v_endif;
    x += turned<2>(x);
    return x+turned<4>(x);
}

// sigmoid(x) - 1/2 and sigmoid(y) - 1/2 without their signs, which are those of x and y: a polynomial of |x| up to 7.5, 4.4e-4 off at most.
// Two vectors at a time take 1.5 clocks for a coefficient. curve_init() has the first two of them, and 1/2 for what comes behind.
inline void curve_init() {
    sfpi::vConstFloatPrgm0 = -4.7025451e-06f;
    sfpi::vConstFloatPrgm1 = 1.5044912e-04f;
    sfpi::vConstFloatPrgm2 = 0.5f;
}

sfpi_inline void curve(vFloat& p, vFloat& q, vFloat x, vFloat y) {
    x = sfpi::min(sfpi::abs(x), 7.5f);
    y = sfpi::min(sfpi::abs(y), 7.5f);
    p = x*sfpi::vConstFloatPrgm0+sfpi::vConstFloatPrgm1;
    q = y*sfpi::vConstFloatPrgm0+sfpi::vConstFloatPrgm1;
    vFloat c = -0.0019454956f;                          // these fit into the 16 bits of one instruction
    p = p*x+c, q = q*y+c;
    c = 0.012634277f;
    p = p*x+c, q = q*y+c;
    c = -0.038696289f;
    p = p*x+c, q = q*y+c;
    c = 0.011802673f;
    p = p*x+c, q = q*y+c;
    c = 0.24707031f;
    p = p*x+c, q = q*y+c;
    c = -6.5267086e-05f;
    p = p*x+c, q = q*y+c;
}

inline void begin() { _llk_math_eltwise_sfpu_start_(0); }
inline void end() { _llk_math_eltwise_sfpu_done_(); }
}  // namespace sfpu_rows
#endif

namespace {
// The next copies to DST are from this buffer.
inline void copy_from(uint32_t cb) {
    reconfig_full_operand_srca(cb);
    copy_init(cb);
}

// The next products are x times the matrix w.
inline void product_of(uint32_t x, uint32_t w) {
    reconfig_full_operand(w, x);
    matmul_init(x, w);
}

// n tiles from DST on go to a buffer, and DST is free again.
inline void pack_to(uint32_t cb, uint32_t first = 0, uint32_t n = 1) {
    tile_regs_commit();
    cb_reserve_back(cb, n);
    tile_regs_wait();
    for (uint32_t i = 0; i < n; ++i) pack_tile(first+i, cb, i);
    tile_regs_release();
    cb_push_back(cb, n);
}
}  // namespace
