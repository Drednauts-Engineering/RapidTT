#pragma once
// The tiles of a line (nn/rows.py), of NN_ROWS rows: where their numbers are, for a processor and for the SFPU.
//
// A tile of 8 rows is one face of 16 x 16 here: the rows 0..7 have the first 16 columns, the rows 8..15 the others.
namespace line {
constexpr uint32_t rows = NN_ROWS;
constexpr bool big = rows == 32;
constexpr uint32_t groups = rows/4;                         // of four rows: a vector of the SFPU has eight numbers of each
static_assert(rows == 8 || rows == 32);

// The place of a row of 16 numbers in a tile, counted in such rows
constexpr uint32_t place(uint32_t row, uint32_t right) { return big ? (row/16*2+right)*16+row%16 : 8*right+row; }

// The thread that uses the SFPU is that of the FPU. A kernel can leave it to the one that packs: NN_PACK_COMPUTES, before it includes this.
#if defined(NN_PACK_COMPUTES) ? defined(TRISC_PACK) : defined(TRISC_MATH)
#define NN_SFPU
#endif
#ifdef NN_SFPU
using sfpi::vFloat, sfpi::vInt;

sfpi_inline vFloat load(uint32_t i) { return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>(); }
sfpi_inline void store(uint32_t i, vFloat x) { sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = x; }

// The vector of the rows 4g..4g+3 of a tile. k: left or right half, even or odd columns
constexpr uint32_t at(uint32_t tile, uint32_t g, uint32_t k) {
    return 32*tile+(big ? 16*(g/4)+8*(k/2)+2*(g%4)+k%2 : 4*(k/2)+2*g+k%2);
}

// From here on load(i) and store(i) mean vector first+i, until the next operation. at(tile, g, k) is at(0, g, 0)+at(tile, 0, k), so with the
// base at(0, g, 0) a loop over groups has the same addresses every time, and they cost nothing.
inline void base(uint32_t first) {
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, 2*first+(DST_SYNC_MODE == DstSync::SyncHalf ? ckernel::get_dest_buffer_base() : 0));
}

// Every lane of x gets the sum of its row, and so with y. The SFPU takes two clocks for a sum or a shift, so two vectors take turns.
sfpi_inline void sum_rows(vFloat& x, vFloat& y) {
#pragma GCC unroll 3
    for (uint32_t by = 4; by; by /= 2) {
        vFloat a = x, b = y;
#pragma GCC unroll 4
        for (uint32_t i = 0; i < by; ++i) {
            a = sfpi::subvec_shflror1(a);
            b = sfpi::subvec_shflror1(b);
        }
        x += a;
        y += b;
    }
}
sfpi_inline vFloat sum_row(vFloat x) {
#pragma GCC unroll 3
    for (uint32_t by = 4; by; by /= 2) {
        vFloat a = x;
#pragma GCC unroll 4
        for (uint32_t i = 0; i < by; ++i) a = sfpi::subvec_shflror1(a);
        x += a;
    }
    return x;
}

// 1/sqrt(x) of finite x > 0, with these constants, which rsqrt_tile_init() leaves, too
inline void roots() {
    sfpi::vConstIntPrgm0 = 0x5f1110a0;
    sfpi::vConstFloatPrgm1 = 2.2825186f;
    sfpi::vConstFloatPrgm2 = 2.2533049f;
}
sfpi_inline vFloat rsqrt(vFloat x) {
    vFloat y = sfpi::as<vFloat>(sfpi::vConstIntPrgm0-sfpi::as<vInt>(sfpi::as<sfpi::vUInt>(x) >> 1));
    const vFloat c = x*y*y;
    y = y*((c-sfpi::vConstFloatPrgm2)*c+sfpi::vConstFloatPrgm1);
    const vFloat rest = 1.f-x*y*y;
    return y*.5f*rest+y;
}

// Every lane of a row gets the number that x has in lane `which` of it, and so with y.
sfpi_inline void only(vFloat& x, vFloat& y, uint32_t which) {
    v_if ((sfpi::vConstTileId & 14) != int(2*which)) {
        x = 0.f;
        y = 0.f;
    }
    v_endif;
    sum_rows(x, y);
}

// Two times 32 numbers for each of n tiles stand one behind the other in the first rows of tile `tile`, 16 in a row. They become the rows 0..3 of
// tiles from `tile` on, each number four times, and the rows 4..7. n: 1 or 2.
template <uint32_t n>
inline void spread(uint32_t tile) {
    _llk_math_eltwise_sfpu_start_(0);
    base(32*tile);
#pragma GCC unroll 2
    for (uint32_t g = n; g--;) {                            // four of these rows at a time. The first ones are written over last
        vFloat a = load(at(0, g, 0)), e = load(at(0, g, 1));
        vFloat b = a, c = a, d = a, f = e, h = e, j = e;
        sfpi::subvec_transp(a, b, c, d, e, f, h, j);        // all rows of a are the first of the four now, those of b the second...
        auto put = [&](uint32_t row, vFloat even, vFloat odd) {
            const uint32_t to = at((4*g+row)%(2*n)/2, (4*g+row)/(2*n), row%2*2);
            store(to, even);
            store(to+1, odd);
        };
        put(0, a, e);
        put(1, b, f);
        put(2, c, h);
        put(3, d, j);
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif
}  // namespace line
