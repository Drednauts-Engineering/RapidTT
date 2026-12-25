// See v41_sfpu_rows_io.cpp. The products are rounded before they are added, in the order of the inputs: every lane has a sum of its own over every
// eighth input, and at last they are added from left to right. v41_sfpu_products_compute.cpp does the same for fewer rows at a time.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"

constexpr uint32_t rows = VECTOR_ROWS, blocks = VECTOR_BLOCKS, cores = VECTOR_CORES, together = VECTOR_TOGETHER;
// With many strips the inputs are put into the order of the registers once, before all of them, and not again for every strip.
constexpr bool sorted = VECTOR_SORTED;

#ifdef TRISC_MATH
namespace {
// Raw addresses of the SFPU: 64 for a tile, 16 for a face, 4 for a band of four lines, 2 for a vector, which has the even or the odd columns of a band.
// Tile 0 has rows 0 to 3, 1 rows 4 to 7, 2 the matrix, 3 the sums of the strips that are computed together, and a product that waits.
constexpr uint32_t matrix = 128, sums = 192, none = ~0u;
constexpr uint32_t load = sfpi::SFPLOAD_MOD0_FMT_FP32, store = sfpi::SFPSTORE_MOD0_FMT_FP32;
constexpr uint32_t input(uint32_t row, uint32_t band) { return row/4*64+row%4*16+band; }
constexpr uint32_t of_strip(uint32_t s) { return s%2*8+s/2*2; }
constexpr uint32_t sum(uint32_t row, uint32_t s = 0) { return sums+row%4*16+row/4*4+of_strip(s); }
constexpr uint32_t spill = rows == 8 ? sum(0, 3) : sum(7);
static_assert(rows <= 8 && together <= (rows == 8 ? 3 : 4));

// Two loads give the even and the odd columns of four lines, each with the first four inputs of eight in its left half. Swap the right halves, turn the
// second one by four, and swap back: now each has eight inputs behind each other. The matrix is packed for it (sfpu_products.panels).
inline void signs() { TTI_SFPSHFT(28, p_sfpu::LTILEID, 6, 0b101); }
inline void swap_upper() {
    TTI_SFPSETCC(0, 6, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);
    TTI_SFPSWAP(0, 4, 5, sfpi::SFPSWAP_MOD1_SWAP);
    TTI_SFPENCC(0, 0, 0, 0);
}
inline void turn() { TTI_SFPSHFT2(0, 5, 5, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1); }

inline void sort(uint32_t tiles) {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t at = 0; at < 64*tiles; at += 4) {
        TT_SFPLOAD(4, load, ADDR_MOD_7, at);
        TT_SFPLOAD(5, load, ADDR_MOD_7, at+2);
        signs();
        swap_upper();
        turn();
        TTI_SFPNOP;
        turn();
        TTI_SFPNOP;
        turn();
        TTI_SFPNOP;
        turn();
        TTI_SFPNOP;
        swap_upper();
        TT_SFPSTORE(4, store, ADDR_MOD_7, at);
        TT_SFPSTORE(5, store, ADDR_MOD_7, at+2);
    }
    _llk_math_eltwise_sfpu_done_();
}

// 64 inputs of a row, a band, times those of four outputs. The next ones are loaded while the sums wait for each other.
template <uint32_t from, uint32_t next, uint32_t band, uint32_t after, bool loaded>
inline void dot64(uint32_t total) {
    constexpr uint32_t w = matrix+band, v = matrix+after;
    constexpr bool more = next != none, ahead = more && sorted;
    if constexpr (!loaded) {
        TTI_SFPLOAD(4, load, ADDR_MOD_7, from);
        TTI_SFPLOAD(5, load, ADDR_MOD_7, from+2);
        if constexpr (sorted) {
            TTI_SFPLOAD(0, load, ADDR_MOD_7, w);
            TTI_SFPLOAD(1, load, ADDR_MOD_7, w+16);
            TTI_SFPLOAD(2, load, ADDR_MOD_7, w+32);
            TTI_SFPLOAD(3, load, ADDR_MOD_7, w+48);
            TTI_SFPLOAD(6, load, ADDR_MOD_7, w+34);
        } else {
            signs();
        }
    }
    if constexpr (!sorted) {
        swap_upper();
        turn();
        TTI_SFPLOAD(0, load, ADDR_MOD_7, w);
        turn();
        TTI_SFPLOAD(1, load, ADDR_MOD_7, w+16);
        turn();
        TTI_SFPLOAD(2, load, ADDR_MOD_7, w+32);
        turn();
        TTI_SFPLOAD(3, load, ADDR_MOD_7, w+48);
        swap_upper();
    }
    TTI_SFPMUL(4, 3, p_sfpu::LCONST_0, 3, 0);
    TTI_SFPMUL(4, 0, p_sfpu::LCONST_0, 0, 0);
    TTI_SFPMUL(4, 1, p_sfpu::LCONST_0, 1, 0);
    TTI_SFPMUL(4, 2, p_sfpu::LCONST_0, 2, 0);
    TTI_SFPSTORE(3, store, ADDR_MOD_7, spill);
    TTI_SFPLOAD(4, load, ADDR_MOD_7, w+2);
    TTI_SFPLOAD(3, load, ADDR_MOD_7, w+18);
    if constexpr (!sorted) TTI_SFPLOAD(6, load, ADDR_MOD_7, w+34);
    TTI_SFPLOAD(7, load, ADDR_MOD_7, w+50);
    TTI_SFPMUL(5, 4, p_sfpu::LCONST_0, 4, 0);
    TTI_SFPMUL(5, 6, p_sfpu::LCONST_0, 6, 0);
    TTI_SFPMUL(5, 7, p_sfpu::LCONST_0, 7, 0);
    TTI_SFPMUL(5, 3, p_sfpu::LCONST_0, 5, 0);
    TTI_SFPLOAD(3, load, ADDR_MOD_7, spill);

    // From [output, step, lane] to [step, output, lane]: the steps are in the registers 0, 4, 1, 5, 2, 6, 3, 7. The last one waits, for the sums
    // need its register.
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPSTORE(7, store, ADDR_MOD_7, spill);
    TT_SFPLOAD(7, load, ADDR_MOD_7, total);
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 0, 7, 0);
    TTI_SFPLOAD(0, load, ADDR_MOD_7, spill);
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 4, 7, 0);
    if constexpr (more) { TTI_SFPLOAD(4, load, ADDR_MOD_7, next); } else { TTI_SFPNOP; }
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 1, 7, 0);
    if constexpr (ahead) { TTI_SFPLOAD(1, load, ADDR_MOD_7, v+16); } else { TTI_SFPNOP; }
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 5, 7, 0);
    if constexpr (more) { TTI_SFPLOAD(5, load, ADDR_MOD_7, next+2); } else { TTI_SFPNOP; }
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 2, 7, 0);
    if constexpr (ahead) { TTI_SFPLOAD(2, load, ADDR_MOD_7, v+32); } else { TTI_SFPNOP; }
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 6, 7, 0);
    if constexpr (ahead) { TTI_SFPLOAD(6, load, ADDR_MOD_7, v+34); } else if constexpr (more) { signs(); } else { TTI_SFPNOP; }
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 3, 7, 0);
    if constexpr (ahead) { TTI_SFPLOAD(3, load, ADDR_MOD_7, v+48); } else { TTI_SFPNOP; }
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 0, 7, 0);
    if constexpr (ahead) { TTI_SFPLOAD(0, load, ADDR_MOD_7, v); } else { TTI_SFPNOP; }
    TT_SFPSTORE(7, store, ADDR_MOD_7, total);
}

template <uint32_t row, uint32_t band = 0>
inline void multiply(uint32_t strip) {
    constexpr bool last = band == 12;
    constexpr uint32_t next = !last ? input(row, band+4) : row+1 < rows ? input(row+1, 0) : none;
    dot64<input(row, band), next, band, last ? 0 : band+4, row+band != 0>(sum(row)+strip);
    if constexpr (!last) multiply<row, band+4>(strip);
    else if constexpr (row+1 < rows) multiply<row+1>(strip);
}

inline void block(uint32_t s) {
    _llk_math_eltwise_sfpu_start_(0);
    multiply<0>(of_strip(s));
    _llk_math_eltwise_sfpu_done_();
}

inline void clear() {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t at = sums; at < sums+64; at += 2) TT_SFPSTORE(p_sfpu::LCONST_0, store, ADDR_MOD_7, at);
    _llk_math_eltwise_sfpu_done_();
}

// The eight lanes of every output from left to right. The sum of all is in the fourth lane: column 6 of the face, or 7.
inline void fold(uint32_t strips) {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t s = 0; s < strips; ++s) {
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t i = sum(r, s)/2;         // of a vector
            const sfpi::vFloat even = sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>();
            sfpi::vFloat odd = even;
#pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) odd = sfpi::subvec_shflror1(odd);
            sfpi::vFloat all = 0.0f;
#pragma GCC unroll 4
            for (int pair = 0; pair < 4; ++pair) {
                if (pair) all = sfpi::subvec_shflror1(all);
                all += even;
                all += odd;
            }
            sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = all;
        }
    }
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace
#endif

void kernel_main() {
    compute_kernel_hw_startup(0, 16);
#ifdef RAPIDTT_INDEX_FIRST
    cb_wait_front(9, 1);
    const uint32_t live = read_tile_value(9, 0, 0);
    cb_pop_front(9, 1);
    if (!live) return;
#endif
    const uint32_t me = 11*get_absolute_logical_y()+get_absolute_logical_x(), strips = get_common_arg_val<uint32_t>(0);
    if (me >= strips) return;
    copy_init(0);
    mul_binary_tile_init();
    constexpr uint32_t pages = (rows+3)/4*blocks, x = sorted ? 2 : 0;
    cb_wait_front(0, pages);
    if constexpr (sorted) {
        for (uint32_t t = 0; t < pages; t += 4) {
            const uint32_t n = pages-t < 4 ? pages-t : 4;
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) copy_tile(0, t+i, i);
            MATH((sort(n)));
            tile_regs_commit();
            cb_reserve_back(2, n);
            tile_regs_wait();
            for (uint32_t i = 0; i < n; ++i) pack_tile(i, 2);
            tile_regs_release();
            cb_push_back(2, n);
        }
        cb_wait_front(2, pages);
    }
    for (uint32_t left = (strips-me+cores-1)/cores, n; left; left -= n) {
        n = left < together ? left : together;
        cb_wait_front(1, n*blocks);
        cb_reserve_back(16, 1);
        tile_regs_acquire();
        MATH((clear()));
        for (uint32_t k = 0; k < blocks; ++k) {
            copy_tile(x, k, 0);
            if constexpr (rows > 4) copy_tile(x, blocks+k, 1);
            for (uint32_t s = 0; s < n; ++s) {
                copy_tile(1, s*blocks+k, 2);
                MATH((block(s)));
            }
        }
        MATH((fold(n)));
        tile_regs_commit();
        cb_pop_front(1, n*blocks);
        tile_regs_wait();
        pack_tile(3, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
}
