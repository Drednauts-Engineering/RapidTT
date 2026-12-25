#pragma once
// Unpacks a page of a compact home (TB1920) on the SFPU. rapidtt/v41/trits.py says what is in it.
// 14 input vectors [W1_0 W2_0 F_01 W1_1 W2_1 W1_2 W2_2 F_23 W1_3 W2_3 W1_4 W2_4 F_4 LIT] -> 16 mantissa vectors.
// Round r turns (W1, W2, F) into three native 2-bit vectors V = 3r, 3r+1, 3r+2 with bitwise operations only:
//   E0 = W1 fields equal to 10, E1 = W2 fields equal to 10 (never both), F on the even bits
//   out2 = F | 3E            out1 = W2 ^ ((W2 ^ W1) & 3E1)            out0 = (W1 | E0) & ~(3E1 | (E0 & ~F) << 1)
// A right shift is always followed by the even-bit mask, so logical and arithmetic shifts give the same words.
// Rounds run 4..0 after the literal: every store lands on a vector whose input has already been loaded, both in
// the 2-KiB slots of the short pack (slots = true) and without gaps (slots = false).
// 34 instructions per round, 174 per page (T1792-I: 926). Integer SFPU only; nothing is computed on a RISC-V.
#ifdef TRISC_MATH
namespace home_trits {
constexpr int sh = 5;
constexpr int ui = sfpi::SFPLOAD_MOD0_FMT_INT32, uo = sfpi::SFPSTORE_MOD0_FMT_INT32;
// Input vectors of round r: W1 = 0 3 5 8 10, W2 = W1 + 1, F = 2 2 7 7 12; the literal is vector 13.
#define TB_W1(r) (2*((5*(r)+1)/2))
#define TB_W2(r) (2*((5*(r)+1)/2+1))
#define TB_F(r) (2*(2+5*((r)/2)))
// Output vector v: tile slot v/2 at 2-KiB spacing (16 vectors apart), or contiguous.
#define TB_OUT(v) (2*(slots ? 16*((v)/2)+(v)%2 : (v)))

template<int r, bool slots>
sfpi_inline void round() {
    TTI_SFPLOAD(0, ui, ADDR_MOD_7, TB_W1(r));
    TTI_SFPLOAD(1, ui, ADDR_MOD_7, TB_W2(r));
    // Rounds 2 and 0 reuse the F vector their odd partner loaded; L2 is never a destination.
    if constexpr (r == 4 || r % 2) { TTI_SFPLOAD(2, ui, ADDR_MOD_7, TB_F(r)); }
    TTI_SFPSHFT(0xfff, 0, 3, sh);
    TTI_SFPOR(0, 0, 3, 0);
    TTI_SFPXOR(0, 0, 3, 0);
    TTI_SFPAND(0, 12, 3, 0);                 // L3 = E0
    TTI_SFPSHFT(0xfff, 1, 4, sh);
    TTI_SFPOR(0, 1, 4, 0);
    TTI_SFPXOR(0, 1, 4, 0);
    TTI_SFPAND(0, 12, 4, 0);                 // L4 = E1
    if constexpr (r % 2) { TTI_SFPSHFT(0xfff, 2, 5, sh); } else { TTI_SFPMOV(0, 2, 5, 0); }
    TTI_SFPAND(0, 12, 5, 0);                 // L5 = F
    TTI_SFPMOV(0, 3, 6, 0);
    TTI_SFPOR(0, 4, 6, 0);                   // L6 = E
    TTI_SFPSHFT(1, 6, 7, sh);
    TTI_SFPOR(0, 6, 7, 0);
    TTI_SFPOR(0, 5, 7, 0);                   // out2
    TTI_SFPSTORE(7, uo, ADDR_MOD_7, TB_OUT(3*r+2));
    TTI_SFPSHFT(1, 4, 6, sh);
    TTI_SFPOR(0, 4, 6, 0);                   // L6 = 3E1
    TTI_SFPMOV(0, 1, 7, 0);
    TTI_SFPXOR(0, 0, 7, 0);
    TTI_SFPAND(0, 6, 7, 0);
    TTI_SFPXOR(0, 1, 7, 0);                  // out1
    TTI_SFPSTORE(7, uo, ADDR_MOD_7, TB_OUT(3*r+1));
    TTI_SFPAND(0, 3, 5, 0);
    TTI_SFPXOR(0, 3, 5, 0);                  // L5 = E0 & ~F
    TTI_SFPSHFT(1, 5, 5, sh);
    TTI_SFPOR(0, 6, 5, 0);                   // L5 = Z
    TTI_SFPOR(0, 3, 0, 0);
    TTI_SFPOR(0, 5, 0, 0);
    TTI_SFPXOR(0, 5, 0, 0);                  // out0
    TTI_SFPSTORE(0, uo, ADDR_MOD_7, TB_OUT(3*r));
}

template<bool slots>
__attribute__((noinline)) void page() {
    _llk_math_eltwise_sfpu_start_(0);
    sfpi::vConstIntPrgm0 = 0x55555555u;
    TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);
    TTI_SFPLOAD(0, ui, ADDR_MOD_7, 2*13);
    TTI_SFPSTORE(0, uo, ADDR_MOD_7, TB_OUT(15));
    round<4, slots>(); round<3, slots>(); round<2, slots>(); round<1, slots>(); round<0, slots>();
    _llk_math_eltwise_sfpu_done_();
}
#undef TB_W1
#undef TB_W2
#undef TB_F
#undef TB_OUT
}  // namespace home_trits
#endif
