#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"

#ifdef TRISC_MATH
namespace {
constexpr uint32_t load_f32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
constexpr uint32_t store_f32 = sfpi::SFPSTORE_MOD0_FMT_FP32;
// Raw SFPU addresses: 64 per tile, 16 per face, 2 per vector of 4 x 8.
// DST[0] inputs, [1] weights, [2] one product spill, [3] carried sums.
constexpr uint32_t spill = 128, sums = 192;

inline void swap_upper() {
    TTI_SFPSETCC(0, 6, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);
    TTI_SFPSWAP(0, 4, 5, sfpi::SFPSWAP_MOD1_SWAP);
    TTI_SFPENCC(0, 0, 0, 0);
}

template<uint32_t band>
inline void dot64(uint32_t face, uint32_t input) {
    constexpr uint32_t w = 64+band;
    constexpr uint32_t rotate = sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1;
    // Split four raw 16-word rows into their low and high eight K values.
    // The two loads give [even_lo,even_hi] and [odd_lo,odd_hi]. Swap the
    // upper halves, rotate the second by four, then swap back. LTILEID is
    // twice the lane number; shift bit 3 into the sign for columns 4..7.
    TT_SFPLOAD(4, load_f32, ADDR_MOD_7, input+band);
    TT_SFPLOAD(5, load_f32, ADDR_MOD_7, input+band+2);
    TTI_SFPSHFT(28, p_sfpu::LTILEID, 6, 0b101);
    swap_upper();
    TTI_SFPSHFT2(0, 5, 5, rotate);
    TTI_SFPLOAD(0, load_f32, ADDR_MOD_7, w);
    TTI_SFPSHFT2(0, 5, 5, rotate);
    TTI_SFPLOAD(1, load_f32, ADDR_MOD_7, w+16);
    TTI_SFPSHFT2(0, 5, 5, rotate);
    TTI_SFPLOAD(2, load_f32, ADDR_MOD_7, w+32);
    TTI_SFPSHFT2(0, 5, 5, rotate);
    TTI_SFPLOAD(3, load_f32, ADDR_MOD_7, w+48);
    swap_upper();

    // Share each input register across four outputs. Keep the products
    // separate from the additions: SFPMAD changes cancellation results.
    TTI_SFPMUL(4, 3, p_sfpu::LCONST_0, 3, 0);
    TTI_SFPMUL(4, 0, p_sfpu::LCONST_0, 0, 0);
    TTI_SFPMUL(4, 1, p_sfpu::LCONST_0, 1, 0);
    TTI_SFPMUL(4, 2, p_sfpu::LCONST_0, 2, 0);
    TTI_SFPSTORE(3, store_f32, ADDR_MOD_7, spill);
    TTI_SFPLOAD(4, load_f32, ADDR_MOD_7, w+2);
    TTI_SFPLOAD(3, load_f32, ADDR_MOD_7, w+18);
    TTI_SFPLOAD(6, load_f32, ADDR_MOD_7, w+34);
    TTI_SFPLOAD(7, load_f32, ADDR_MOD_7, w+50);
    TTI_SFPMUL(5, 4, p_sfpu::LCONST_0, 4, 0);
    TTI_SFPMUL(5, 6, p_sfpu::LCONST_0, 6, 0);
    TTI_SFPMUL(5, 7, p_sfpu::LCONST_0, 7, 0);
    TTI_SFPMUL(5, 3, p_sfpu::LCONST_0, 5, 0);
    TTI_SFPLOAD(3, load_f32, ADDR_MOD_7, spill);

    // Transpose both sets of four products from [output,K step,lane]
    // to [K step,output,lane]. K order is now 0,4,1,5,2,6,3,7. Spill the
    // last step to free register 7 for the accumulator, then reload into 0.
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPSTORE(7, store_f32, ADDR_MOD_7, spill);
    TT_SFPLOAD(7, load_f32, ADDR_MOD_7, sums+face);
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 0, 7, 0);
    TTI_SFPNOP;
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 4, 7, 0);
    TTI_SFPNOP;
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 1, 7, 0);
    TTI_SFPNOP;
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 5, 7, 0);
    TTI_SFPLOAD(0, load_f32, ADDR_MOD_7, spill);
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 2, 7, 0);
    TTI_SFPNOP;
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 6, 7, 0);
    TTI_SFPNOP;
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 3, 7, 0);
    TTI_SFPNOP;
    TTI_SFPADD(p_sfpu::LCONST_1, 7, 0, 7, 0);
    TTI_SFPNOP;
    TT_SFPSTORE(7, store_f32, ADDR_MOD_7, sums+face);
}

inline void accumulate(uint32_t rows, bool first, uint32_t offset = 0) {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t face = 0; face < 16*rows; face += 16) {
        if (first) TT_SFPSTORE(p_sfpu::LCONST_0, store_f32, ADDR_MOD_7, sums+face);
        dot64<0>(face, face+offset);
        dot64<4>(face, face+offset);
        dot64<8>(face, face+offset);
        dot64<12>(face, face+offset);
    }
    _llk_math_eltwise_sfpu_done_();
}

inline void fold(uint32_t rows) {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t face = 0; face < 16*rows; face += 16) {
        const uint32_t i = (sums+face)/2;  // SFPI indexes vectors, not raw addresses.
        // In each output subvector ROR4 aligns [1,3,5,7] with [0,2,4,6].
        // Move the running sum one lane right between pairs. Lane 3 (face
        // column 6) then holds the left-to-right FP32 fold, not a sum tree.
        const sfpi::vFloat even = sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>();
        sfpi::vFloat odd = even;
#pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) odd = sfpi::subvec_shflror1(odd);
        sfpi::vFloat total = 0.0f;
#pragma GCC unroll 4
        for (int pair = 0; pair < 4; ++pair) {
            if (pair) total = sfpi::subvec_shflror1(total);
            total += even;
            total += odd;
        }
        sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = total;
    }
    _llk_math_eltwise_sfpu_done_();
}
} // namespace
#endif

namespace {
// A query of the learned index that nobody will look at: v41_index_gate.hpp.
inline bool live() {
#ifdef RAPIDTT_INDEX_FIRST
    cb_wait_front(9, 1);
    const uint32_t yes = read_tile_value(9, 0, 0);
    cb_pop_front(9, 1);
    return yes;
#else
    return true;
#endif
}
}  // namespace

#ifdef RAPIDTT_VECTOR_GRID
// v41_sfpu_grid_io.cpp: one strip of one row per compute core, senders own no math.
// X (four K blocks per page) and W arrive in chunks and stay resident.
inline void grid_main() {
    compute_kernel_hw_startup(0,16);
    if (get_arg_val<uint32_t>(0) || !live()) return;
    const uint32_t blocks = get_arg_val<uint32_t>(5);
    copy_init(0);
    mul_binary_tile_init();
    cb_reserve_back(16,1);
    tile_regs_acquire();
    for (uint32_t k = 0; k < blocks; ++k) {
        if (k%4 == 0) {
            cb_wait_front(0, k/4+1);
            copy_tile(0,k/4,0);
        }
        if (k%RAPIDTT_VECTOR_GRID == 0)
            cb_wait_front(1, k+RAPIDTT_VECTOR_GRID < blocks ? k+RAPIDTT_VECTOR_GRID : blocks);
        copy_tile(1,k,1);
        MATH((accumulate(1, k==0, k%4*16)));
    }
    MATH((fold(1)));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(3,16);
    tile_regs_release();
    cb_push_back(16,1);
    cb_pop_front(0, blocks/4);
    cb_pop_front(1, blocks);
}
#endif

void kernel_main() {
#ifdef RAPIDTT_VECTOR_GRID
    grid_main();
    return;
#endif
    const uint32_t first = get_arg_val<uint32_t>(0), stride = get_arg_val<uint32_t>(1);
    const uint32_t panels = get_arg_val<uint32_t>(3);
    const uint32_t strips = get_arg_val<uint32_t>(4), blocks = get_arg_val<uint32_t>(5);
    compute_kernel_hw_startup(0,16);
    if (!live()) return;
    copy_init(0);
    mul_binary_tile_init();
    for (uint32_t i = first; i < panels*strips; i += stride) {
        cb_reserve_back(16,1);
        tile_regs_acquire();
        [[maybe_unused]] const uint32_t rows = (get_arg_val<uint32_t>(2)+panels-1-i/strips)/panels;
        for (uint32_t k = 0; k < blocks; ++k) {
            cb_wait_front(0,2);
            copy_tile(0,0,0);
            copy_tile(0,1,1);
            cb_pop_front(0,2);
            MATH((accumulate(rows, k==0)));
        }
        MATH((fold(rows)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(3,16);
        tile_regs_release();
        cb_push_back(16,1);
    }
}
