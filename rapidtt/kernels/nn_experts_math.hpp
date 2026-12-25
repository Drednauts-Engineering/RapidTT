#pragma once
// What the SFPU computes for the experts. Include behind the headers of the compute API and those of the kernel's sizes, which say how
// many rows a step has (`most`), and how many `columns` a unit.
//
// The math thread gives the SFPU its orders, and has none for the FPU meanwhile. With NN_PACKER_SFPU it is the packer's thread: it takes the half
// of DST that the FPU is done with, and the FPU goes on in the other half.
#if defined(TRISC_MATH) || (defined(TRISC_PACK) && defined(NN_PACKER_SFPU))
#include "ckernel_addrmod.h"
#include "nn_relu2.hpp"
#include "sfpu/ckernel_sfpu_converter.h"
namespace experts {
using sfpi::vFloat;
#ifdef TRISC_PACK
// What follows sees DST from this row on, of this half of it, or from this tile on.
inline void look_at(uint32_t row) { TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()+row); }
inline void begin_vectors(uint32_t tile = 0) {
    look_at(64*tile);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}
inline void end_vectors() { TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D); }
// In place of tile_regs_wait(), and behind the work of the SFPU
inline void await_math() {
    TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_SYNC | p_stall::STALL_CFG | p_stall::STALL_SFPU,
                ckernel::semaphore::t6_sem(ckernel::semaphore::MATH_PACK), p_stall::STALL_ON_ZERO);
}
inline void await_vectors() { TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU); }
#else
inline void look_at(uint32_t row) { TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::get_dest_buffer_base()+row); }
inline void begin_vectors(uint32_t tile = 0) { _llk_math_eltwise_sfpu_start_(tile); }
inline void end_vectors() { _llk_math_eltwise_sfpu_done_(); }
#endif

sfpi_inline vFloat load(uint32_t i) { return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>(); }
sfpi_inline void store(uint32_t i, vFloat x) { sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = x; }

// The vector of the rows 4g..4g+3 in the left or right half of a tile, even or odd columns
constexpr uint32_t at(uint32_t right, uint32_t g, uint32_t odd) { return 16*(g/4)+8*right+2*(g % 4)+odd; }

// The weights of the rows, as the instructions that bring them to the registers 0 to 3: always for four rows, unless there is only one
inline const volatile uint32_t* prepare(const volatile uint32_t* share) {
    constexpr uint32_t rows = most == 1 ? 1 : (most+3)/4*4;
    static uint32_t bring[2*rows];
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t weight = r < most ? share[r] : 0;
        bring[2*r] = TT_OP_SFPLOADI(r % 4, sfpi::SFPLOADI_MOD0_LOWER, weight & 0xffff);
        bring[2*r+1] = TT_OP_SFPLOADI(r % 4, sfpi::SFPLOADI_MOD0_UPPER, weight >> 16);
    }
    return bring;
}

// Those of the rows 4g..4g+3 in the lanes of their rows. No other vector can be alive: they are in the way.
sfpi_inline vFloat across(const volatile uint32_t* bring, uint32_t g) {
    for (uint32_t i = 8*g; i < 8*g+(most == 1 ? 2 : 8); ++i) ckernel::instrn_buffer[0] = bring[i];
    if constexpr (most > 1) TTI_SFPTRANSP(0, 0, 0, 0);
    return sfpi::l_reg[sfpi::LRegs::LReg0];
}

inline void activation_init() {
    TTI_SFPCONFIG(0, 0xf, 1);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
#if !NN_GATED
    nn::relu2::init();
#endif
}

#if NN_GATED
// The constants 11 to 14 of the SFPU, by their bits in FP16. The compiler counts on -1 in the first of them.
template <uint32_t i, uint32_t bits>
inline void set_constant() {
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATA, bits);
    TTI_SFPCONFIG(0, i, 0);
}

// DST[2c] = 2 silu(DST[2c]) x DST[2c+1] for each of the columns. (1+e^t)/2 is almost q(t), a polynomial of degree 6. With w = 1-1/q(|x|), which is off
// by 5e-4 at most, twice the SiLU is x+|x|w. Two vectors at a time, for a product takes two clocks. The replay buffer has all but the last
// instructions for them, and the FPU has to load its own again.
template <uint32_t columns>
inline void gate() {
    constexpr uint32_t length = 31, faces = most > 16 ? 4 : 2, groups = most < 16 ? (most+3)/4 : 4, f32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
    constexpr uint32_t zero = p_sfpu::LCONST_0, unity = p_sfpu::LCONST_1, up = 64;                 // up: the next tile, in rows of DST
    set_constant<11, 0xa88b>();                         // -.035491943359375
    set_constant<12, 0x300d>();                         // .1265869140625
    set_constant<13, 0xa974>();                         // -.0426025390625
    set_constant<14, 0x3505>();                         // .313720703125
    TTI_SFPLOADI(6, sfpi::SFPLOADI_MOD0_FLOATA, 0x37d4);                    // .4892578125
    TTI_SFPLOADI(7, sfpi::SFPLOADI_MOD0_FLOATB, 0x4000);                    // 2
    TTI_REPLAY(0, length, 0, 1);
    TTI_SFPLOAD(0, f32, ADDR_MOD_7, 0);
    TTI_SFPLOAD(1, f32, ADDR_MOD_7, 2);
    TTI_SFPABS(0, 0, 0, 1);
    TTI_SFPABS(0, 1, 1, 1);
    TTI_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATA, 0x1ea9);                    // .006504058837890625
    TTI_SFPMAD(2, 1, 11, 3, 0);
    TTI_SFPMAD(2, 0, 11, 2, 0);
    TTI_SFPMAD(3, 1, 12, 3, 0);
    TTI_SFPMAD(2, 0, 12, 2, 0);
    TTI_SFPMAD(3, 1, 13, 3, 0);
    TTI_SFPMAD(2, 0, 13, 2, 0);
    TTI_SFPMAD(3, 1, 14, 3, 0);
    TTI_SFPMAD(2, 0, 14, 2, 0);
    TTI_SFPMAD(3, 1, 6, 3, 0);
    TTI_SFPMAD(2, 0, 6, 2, 0);
    TTI_SFPMAD(3, 1, unity, 3, 0);
    TTI_SFPMAD(2, 0, unity, 2, 0);
    TTI_SFPARECIP(0, 3, 5, 0);
    TTI_SFPARECIP(0, 2, 4, 0);
    TTI_SFPMAD(3, 5, 7, 3, 1);                          // 2-q r
    TTI_SFPMAD(2, 4, 7, 2, 1);
    TTI_SFPMAD(3, 5, unity, 5, 1);                      // 1-r (2-q r)
    TTI_SFPMAD(2, 4, unity, 4, 1);
    TTI_SFPLOAD(2, f32, ADDR_MOD_7, 0);
    TTI_SFPLOAD(3, f32, ADDR_MOD_7, 2);
    TTI_SFPMAD(0, 4, 2, 2, 0);
    TTI_SFPMAD(1, 5, 3, 3, 0);
    TTI_SFPLOAD(0, f32, ADDR_MOD_7, up);
    TTI_SFPLOAD(1, f32, ADDR_MOD_7, up+2);
    TTI_SFPMAD(2, 0, zero, 2, 0);
    TTI_SFPMAD(3, 1, zero, 3, 0);
    for (uint32_t c = 0; c < columns; ++c) {
        begin_vectors(2*c);
#pragma GCC unroll 4
        for (uint32_t f = 0; f < faces; ++f) {
#pragma GCC unroll 4
            for (uint32_t g = 0; g < 4; ++g) {
                if (g < groups) {
                    TTI_REPLAY(0, length, 0, 0);
                    TTI_SFPSTORE(2, f32, ADDR_MOD_7, 0);
                    TTI_SFPSTORE(3, f32, ADDR_MOD_7, 2);
                }
                sfpi::dst_reg += 2;
            }
        }
        end_vectors();
    }
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0xbf80);                    // -1
    TTI_SFPCONFIG(0, 11, 0);
}
#endif

// Where the FPU leaves out the last bit of x and of h, y is too small by .85 to .90 %, for both activations and for x of any size.
constexpr float made_up = 1.0088f;

// DST[c] for so many columns: silu(gate) x up of DST[2c], DST[2c+1], or relu(16 tanh(x/16))^2. Then times the weight of the row, which prepare() has
// made ready. rows: so many from the first one on. Behind them anything may stand afterwards
template <uint32_t columns, bool upper = false>
inline void activate(const volatile uint32_t* weights, uint32_t rows = most) {
    constexpr float scale = (upper ? made_up : 1.f)*(NN_GATED ? .5f : 1.f);
#if NN_GATED
    gate<columns>();
#else
    ckernel::addr_mod_t{.dest = {.incr = 64}}.set(ckernel::ADDR_MOD_5);                 // the last store of a tile goes on to the next one
#endif
    begin_vectors();
    for (uint32_t g = 0; g < (rows+3)/4; ++g) {
#if !NN_GATED
        look_at(2*at(0, g, 0));
#endif
        vFloat weight = across(weights, g);
        if constexpr (scale != 1.f) weight *= scale;
#if NN_GATED
#pragma GCC unroll 8
        for (uint32_t c = 0; c < columns; ++c) {
#pragma GCC unroll 2
            for (uint32_t right = 0; right < 2; ++right) {
                const uint32_t i = at(right, g, 0);
                vFloat even = load(64*c+i), odd = load(64*c+i+1);
                even *= weight;
                odd *= weight;
                store(32*c+i, even);
                store(32*c+i+1, odd);
            }
        }
#else
        for (uint32_t c = 0; c < columns; ++c) {
#pragma GCC unroll 2
            for (uint32_t i = 0; i <= at(1, 0, 0); i += at(1, 0, 0)) {
                vFloat x = load(i), y = load(i+1);
                nn::relu2::both(x, y, weight);
                store(i, x);
                sfpi::dst_reg[i+1].mode<sfpi::DataLayout::F32>(i ? ckernel::ADDR_MOD_5 : ckernel::ADDR_MOD_7) = y;
            }
        }
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
#endif
    }
    end_vectors();
}

// A bit for every four rows of which one takes the expert
inline uint32_t groups_of(const volatile uint32_t* share) {
    uint32_t taken = 0;
    for (uint32_t r = 0; r < most; ++r) if (share[r]) taken |= 1 << r/4;
    return taken;
}

#ifdef NN_GRID
// DST[0, tiles) in whole steps of 2^-NN_GRID. FP32 adds such numbers exactly while the sums stay below 2^(24-NN_GRID), so they come out the
// same in any order: which units add up on a core, and when, depends on what the other rows of the step take. A larger sum is rounded as usual.
// Next to the anchor FP32 has just these steps. It is so far up that a unit can give almost -2^(23-NN_GRID); what is large and positive only
// gets coarser ones. taken: a bit for every four rows, 0 if none of them takes the expert. Then they have only zeros.
template <uint32_t tiles>
inline void to_grid(uint32_t taken) {
    constexpr float anchor = float((1u << 24)-(1u << 18))/(1ull << NN_GRID);
    begin_vectors();
    const vFloat up = anchor;
#pragma GCC unroll 8
    for (uint32_t g = 0; g < (most+3)/4; ++g) {
        if (!(taken >> g & 1)) continue;
#pragma GCC unroll 8
        for (uint32_t t = 0; t < tiles; ++t) {
            const uint32_t i = 32*t+at(0, g, 0), j = 32*t+at(1, g, 0);
            vFloat a = load(i), b = load(i+1), c = load(j), d = load(j+1);
            a += up;
            b += up;
            c += up;
            d += up;
            a -= up;
            b -= up;
            c -= up;
            d -= up;
            store(i, a);
            store(i+1, b);
            store(j, c);
            store(j+1, d);
        }
    }
    end_vectors();
}
#endif
}  // namespace experts
#endif
