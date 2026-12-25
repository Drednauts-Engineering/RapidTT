#pragma once
// The weights of an attention from its logits, as fast as the SFPU goes. Include behind nn_lookup_math.hpp and nn_lookup_lists.hpp.
//
// The thread that packs does it, in the half of DST that the FPU is done with, and the FPU goes on in the other one. What a row does not see becomes 0
// behind that. A logit is x/16. There are two ways:
//
// NN_BOUNDED: queries and keys have a norm, and the largest logit that they can have is so small that no weight leaves FP32. Then
// nn_fast_powers.hpp does it: 192 clocks for a tile, and .25 % off in the mean square.
//
// Otherwise the weight is 2^y with y = x*slope+shift. 512+y is between 512 and 1024: nine bits of its mantissa are the integer part of y, and 14 bits the
// rest. Nine places further left they are the exponent and the mantissa of z = 2^e m, 1 <= m < 2, a straight line between the powers of two.
// 2^(m-1)/m = c ((m+a)^2+b) puts that right, but for 3.4e-3 at most. c is a part of the shift. All y below -512 count as that: then z is 0. Two
// vectors are a pair, the even and the odd columns: 20 clocks, 320 for a tile. All instructions for one stand in the replay buffer.
#include "nn_fast_powers.hpp"                               // the SFPU on this thread, too
#include "nn_products.hpp"

namespace weights {
// If the products have two phases, these take all bits of BFP8, and seven of the eight that a query or a weight has in BF16. So a product
// is that much smaller on average as it should be: 2^-8, as every other number loses its last bit, times E(m)/E(m^2) of the mantissas.
constexpr float cut_off = NN_PHASES == 2 ? 1+.667f/256 : 1;
constexpr float slope = .0901684400555602f*cut_off;         // log2(e)/16
constexpr float a = -1.4852542512f, b = 4.0287609195f, c = -2.0972658921f;      // c: its logarithm
constexpr float zero = 512+127+c;                           // the shift of a logit whose weight is 1
}  // namespace weights

#if defined(TRISC_MATH) || defined(TRISC_PACK)
namespace weights {
constexpr uint32_t fp32 = 3;
constexpr uint32_t x = p_sfpu::LREG0, y = p_sfpu::LREG1, m = p_sfpu::LREG2, n = p_sfpu::LREG3;
constexpr uint32_t address(uint32_t tile, uint32_t i) { return 2*(32*tile+i); }
inline void number(uint32_t reg, float value) {
    const uint32_t bits = __builtin_bit_cast(uint32_t, value);
    TT_SFPLOADI(reg, sfpi::SFPLOADI_MOD0_LOWER, bits & 0xffff);
    TT_SFPLOADI(reg, sfpi::SFPLOADI_MOD0_UPPER, bits >> 16);
}
// The bits of the rows 4g.. of a tile, if a position has one of its own: every lane gets those of its row, in x. It takes all registers.
inline void bits_of_rows(const volatile tt_l1_ptr uint32_t* bits, uint32_t tile, uint32_t row) {
#pragma GCC unroll 4
    for (uint32_t r = 0; r < 4; ++r) {
        const uint32_t word = bits[lookup::word_of(tile, row+r)];
        TT_SFPLOADI(r, sfpi::SFPLOADI_MOD0_LOWER, word & 0xffff);
        TT_SFPLOADI(r, sfpi::SFPLOADI_MOD0_UPPER, word >> 16);
    }
    TTI_SFPTRANSP(0, 0, 0, 0);
}
}  // namespace weights
#endif

#ifdef TRISC_PACK
namespace weights {
constexpr uint32_t shift = p_sfpu::LREG6, alpha = p_sfpu::LREG7;
// The highest bit says whether a lane sees its position, when the bits of its row have gone so many places. These are in a register for all lanes, or if
// they are the same in all rows, in one of the constants.
constexpr uint32_t sees = lookup::every == 4 ? p_sfpu::LREG4 : x;
constexpr uint32_t places = lookup::every == 1 ? 11 : NN_BOUNDED ? p_sfpu::LREG7 : p_sfpu::LREG5;
constexpr uint32_t of_tiles = NN_BOUNDED ? 24 : 18, of_half = lookup::every == 4 ? 5 : 8;             // instructions in the replay buffer
constexpr uint32_t next_pair = ADDR_MOD_4, next_half = ADDR_MOD_5;              // what a store does with the place in DST

inline float from_host() { return __builtin_bit_cast(float, get_common_arg_val<uint32_t>(NN_COMMONS-1)); }
inline void numbers() {
    if (NN_BOUNDED) return;
    number(shift, NN_NORM ? from_host() : zero);
    number(alpha, a);
}

template <uint32_t mod, uint32_t rows> inline void after_store() {
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = rows}}.set(mod);
}

// All that raise() and hide() want, at the start and behind what else uses the SFPU
inline void start() {
    llk_math_sfpu_init_once();
    _llk_math_eltwise_sfpu_done_();
    after_store<ADDR_MOD_7, 0>(), after_store<ADDR_MOD_6, 2>(), after_store<next_pair, 4>(), after_store<next_half, 16>();
    // Lane l has column 2l of 16, and is in row l/8 of four: vConstTileId is 2l%16+16 (l/8).
    constexpr uint32_t lane = 15, by_number = 1, minus = 6, plus = 5;           // minus: this one from the other one
    TTI_SFPMOV(0, lane, x, 0);
    if constexpr (lookup::every == 4) {                     // 24-8 row+column/4: a byte for every row, a bit for every group
        TTI_SFPSHFT((-2) & 0xfff, 0, x, by_number);
        TTI_SFPLOADI(y, sfpi::SFPLOADI_MOD0_USHORT, 3);
        TTI_SFPAND(0, y, x, 0);
        TTI_SFPMOV(0, lane, y, 0);
        TTI_SFPSHFT((-4) & 0xfff, 0, y, by_number);
        TTI_SFPSHFT(3, 0, y, by_number);
        TTI_SFPIADD(24, x, x, plus);
        TTI_SFPIADD(0, x, y, minus);
        TTI_SFPMOV(0, y, places, 0);
    } else {
        TTI_SFPLOADI(y, sfpi::SFPLOADI_MOD0_USHORT, 14);
        TTI_SFPAND(0, y, x, 0);
        TTI_SFPCONFIG(0, places, 0);
    }
#if NN_BOUNDED
    fast_powers::start<true>();
    fast_powers::constants<true>(slope);
    sfpi::vConstFloatPrgm1 = 32500.818f+256.f*from_host();
    fast_powers::record<true>();
#else
    sfpi::vConstFloatPrgm0 = slope;
    sfpi::vConstFloatPrgm1 = 512.f;
    sfpi::vConstFloatPrgm2 = b;
    numbers();
    load_replay_buf(0, of_tiles, [] {
        TTI_SFPLOAD(x, fp32, ADDR_MOD_7, 0);
        TTI_SFPLOAD(y, fp32, ADDR_MOD_7, 2);
        TTI_SFPMAD(x, p_sfpu::LREG12, shift, x, 0);
        TTI_SFPMAD(y, p_sfpu::LREG12, shift, y, 0);
        TTI_SFPSWAP(0, p_sfpu::LREG13, x, sfpi::SFPSWAP_MOD1_VEC_MAX_MIN);      // The constant has to stand here: the other way round
        TTI_SFPSWAP(0, p_sfpu::LREG13, y, sfpi::SFPSWAP_MOD1_VEC_MAX_MIN);      // nothing happens.
        TTI_SFPSHFT(9, 0, x, by_number);
        TTI_SFPSHFT(9, 0, y, by_number);
        TTI_SFPSETEXP(127, x, m, 1);
        TTI_SFPSETEXP(127, y, n, 1);
        TTI_SFPMAD(m, p_sfpu::LCONST_1, alpha, m, 0);
        TTI_SFPMAD(n, p_sfpu::LCONST_1, alpha, n, 0);
        TTI_SFPMAD(m, m, p_sfpu::LREG14, m, 0);
        TTI_SFPMAD(n, n, p_sfpu::LREG14, n, 0);
        TTI_SFPMAD(x, m, p_sfpu::LCONST_0, x, 0);
        TTI_SFPMAD(y, n, p_sfpu::LCONST_0, y, 0);
        TTI_SFPSTORE(x, fp32, ADDR_MOD_7, 0);
        TTI_SFPSTORE(y, fp32, next_pair, 2);
    });
#endif
    // Four rows in half a tile
    load_replay_buf(of_tiles, of_half, [] {
        TTI_SFPSETCC(0, sees, 0, sfpi::SFPSETCC_MOD1_LREG_GTE0);
        TTI_SFPSTORE(p_sfpu::LCONST_0, fp32, ADDR_MOD_7, 0);
        if constexpr (lookup::every == 1) {                 // The odd columns have bits of their own.
            TTI_SFPENCC(0, 0, 0, 0);
            TTI_SFPSHFT(1, 0, sees, by_number);
            TTI_SFPSETCC(0, sees, 0, sfpi::SFPSETCC_MOD1_LREG_GTE0);
        }
        TTI_SFPSTORE(p_sfpu::LCONST_0, fp32, next_half, 2);
        TTI_SFPENCC(0, 0, 0, 0);
        TTI_SFPSHFT(lookup::every == 4 ? 4 : 15, 0, sees, by_number);
    });
}

// DST tiles 0..tiles-1: the logits become weights.
inline void raise(uint32_t tiles) {
#if NN_BOUNDED
    fast_powers::raise_fine(0, 32*tiles);
#else
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t i = 0; i < 16*tiles; ++i) TTI_REPLAY(0, of_tiles, 0, 0);
    _llk_math_eltwise_sfpu_done_();
#endif
}

// Zeros for the groups that a row does not look at: the bits of a batch (nn_lookup_lists.hpp)
inline void hide(const volatile tt_l1_ptr uint32_t* bits, uint32_t tiles) {
    // For four rows of the upper half, the same of the lower one, and so in one tile behind the other, the place in DST goes on by itself.
    for (uint32_t g = 0; g < 4; ++g) {
        TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::get_dest_buffer_base()+4*g);
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
        for (uint32_t t = 0; t < tiles; ++t)
#pragma GCC unroll 2
            for (uint32_t lower = 0; lower < 2; ++lower) {
                const uint32_t row = 16*lower+4*g;
                if constexpr (lookup::every == 4) {
                    const uint32_t word = bits[lookup::word_of(t, row)];
                    TT_SFPLOADI(sees, sfpi::SFPLOADI_MOD0_LOWER, word & 0xffff);
                    TT_SFPLOADI(sees, sfpi::SFPLOADI_MOD0_UPPER, word >> 16);
                } else {
                    bits_of_rows(bits, t, row);
                }
                TTI_SFPSHFT(0, places, sees, 0);
                TTI_REPLAY(of_tiles, of_half, 0, 0);
                TTI_REPLAY(of_tiles, of_half, 0, 0);
            }
    }
    _llk_math_eltwise_sfpu_done_();
    if (lookup::every == 1) numbers();
}

// The rows do not see positions behind their own: DST tile t has those of the block itself, row i position i.
inline void cut(uint32_t t) {
    _llk_math_eltwise_sfpu_start_(t);
    const sfpi::vInt ahead = (sfpi::vConstTileId & 14)-sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(sfpi::vConstTileId) >> 4);       // column - row
#pragma GCC unroll 1
    for (uint32_t i = 0; i < 32; ++i) {
        v_if (ahead > int32_t(i/16*16+i%8/2*4)-int32_t(i/8%2*16+i%2)) { sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = 0.f; }
        v_endif;
    }
    _llk_math_eltwise_sfpu_done_();
    start();
}
}  // namespace weights
#endif

#ifdef TRISC_MATH
// Without a norm the rows have shifts of their own: the largest logits come first, by the thread that computes, with all of DST.
namespace weights {
constexpr uint32_t sees = p_sfpu::LREG4;                    // The highest bit says whether a lane sees its position.
constexpr uint32_t most = p_sfpu::LREG5;

// See bits_of_rows(). places: an address in DST for the way of the bits, that place() fills. What `most` has is kept in DST meanwhile.
inline void place(uint32_t places) { sfpi::dst_reg[places/2].mode<sfpi::DataLayout::I32>() = sfpi::vConstTileId & 14; }
inline void see(const volatile tt_l1_ptr uint32_t* bits, uint32_t g, uint32_t t, uint32_t places) {
    TT_SFPSTORE(most, fp32, ADDR_MOD_7, places+2);
    bits_of_rows(bits, t, 4*g);
    TTI_SFPMOV(0, x, sees, 0);
    TT_SFPLOAD(most, fp32, ADDR_MOD_7, places+2);
    TT_SFPLOAD(y, 4, ADDR_MOD_7, places);
    TTI_SFPSHFT(0, y, sees, 0);
}

// For the pair of vectors at an address the largest number of each lane that it sees goes to `most`.
inline void largest(uint32_t at) {
    TT_SFPLOAD(x, fp32, ADDR_MOD_7, at);
    TT_SFPLOAD(y, fp32, ADDR_MOD_7, at+2);
    TTI_SFPSETCC(0, sees, 0, sfpi::SFPSETCC_MOD1_LREG_GTE0);
    TTI_SFPLOADI(x, sfpi::SFPLOADI_MOD0_FLOATB, 0xf149);    // -1e30
    TTI_SFPENCC(0, 0, 0, 0);
    TTI_SFPSHFT(1, 0, sees, 1);
    TTI_SFPSETCC(0, sees, 0, sfpi::SFPSETCC_MOD1_LREG_GTE0);
    TTI_SFPLOADI(y, sfpi::SFPLOADI_MOD0_FLOATB, 0xf149);
    TTI_SFPENCC(0, 0, 0, 0);
    TTI_SFPSHFT(15, 0, sees, 1);
    TTI_SFPSWAP(0, most, x, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
    TTI_SFPSWAP(0, most, y, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
}
}  // namespace weights
#endif
