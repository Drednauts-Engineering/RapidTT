#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#ifdef VEC_PUSH
#include "api/compute/reconfig_data_format.h"
#endif
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"

namespace {
constexpr uint32_t senders = VEC_HC ? 40 : 20, half_pages = VEC_HC ? 2 : 1;
#ifdef TRISC_MATH
using sfpi::vFloat;
sfpi_inline vFloat load(uint32_t i) { return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>(); }
sfpi_inline void store(uint32_t i, vFloat x) { sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = x; }

inline void prepare() {
    _llk_math_eltwise_sfpu_start_(0);
    // Each group of four rows spans two even/odd vectors per face.
    // Keep separate row status: MFPU can turn a nonfinite input finite.
#pragma GCC unroll 2
    for (uint32_t half = 0; half < 2; ++half) {
        vFloat bad = 0.f;
#pragma GCC unroll 8
        for (uint32_t f = 0; f < 8*half_pages; ++f) {
#pragma GCC unroll 2
            for (uint32_t parity = 0; parity < 2; ++parity) {
                const uint32_t i = 4*f+2*half+parity;
                const vFloat x = load(i);
                v_if (!sfpi::is_finite(x)) { bad = 1.f; }
                v_endif;
                if constexpr (!VEC_HC) {
                    // RNE high plane, residual rounded by BF16 PACK.
                    const sfpi::vUInt u = sfpi::as<sfpi::vUInt>(x);
                    const vFloat hi = sfpi::as<vFloat>((u+0x7fffu+((u>>16)&1u))&0xffff0000u);
                    store(i, hi);
                    store(i+32, x-hi);
                }
            }
        }
#pragma GCC unroll 3
        for (int offset = 4; offset; offset /= 2) {
            vFloat other = bad;
#pragma GCC unroll 4
            for (int i = 0; i < offset; ++i) other = sfpi::subvec_shflror1(other);
            bad += other;
        }
        store(64+2*half, bad);
        store(65+2*half, bad);
    }
    _llk_math_eltwise_sfpu_done_();
}

inline void fold(uint32_t page) {
    _llk_math_eltwise_sfpu_start_(0);
    // HC: 40 partials of 4x16 (16+16+8 per tile). Router: 5 of 8x16.
    constexpr uint32_t stride = VEC_HC ? 2 : 4;
#pragma GCC unroll 4
    for (uint32_t j = 0; j < stride; ++j) {
        vFloat a = load(32+j);
#pragma GCC unroll 4
        for (uint32_t i = 1; i < (VEC_HC ? (page == 2 ? 8u : 16u) : 5u); ++i)
            a += load(32+j+i*stride);
        if (page) a += load(j);
        store(j, a);
    }
    _llk_math_eltwise_sfpu_done_();
}

#ifdef HC_SQ_FWD
inline void hc_squares_row(uint32_t r) {
    // Exact bit-identical copy of hyper_gates::squares(true) for one 1024-word tile of H[r].
    _llk_math_eltwise_sfpu_start_(0);
    vFloat a = 0.f, b = 0.f;
#pragma GCC unroll 16
    for (uint32_t i = 0; i < 32; i += 2) {
        const vFloat x = load(32 + i), y = load(32 + i + 1);
        a = x * x + a;
        b = y * y + b;
    }
    store(2 * r, a + b);
    _llk_math_eltwise_sfpu_done_();
}
#endif
#endif

inline void pack_x() {
#ifdef HC_SQ_FWD
    compute_kernel_hw_startup(5, 19);
    copy_init(5);
    mul_binary_tile_init();
    for (uint32_t cb = 5; cb <= 6; ++cb) {
        cb_wait_front(cb, half_pages);
        tile_regs_acquire();
        for (uint32_t i = 0; i < half_pages; ++i) copy_tile(cb, i, i);
        cb_pop_front(cb, half_pages);
        MATH((prepare()));
        tile_regs_commit();
        cb_reserve_back(19, 2);
        cb_reserve_back(17, 1);
        tile_regs_wait();
        pack_tile(0, 19);
        pack_tile(1, 19);
        pack_tile(2, 17);
        tile_regs_release();
        cb_push_back(19, 2);
        cb_push_back(17, 1);
    }
#else
    compute_kernel_hw_startup(5, 17);
    copy_init(5);
    mul_binary_tile_init();
    for (uint32_t cb = 5; cb <= 6; ++cb) {
        cb_wait_front(cb, half_pages);
        tile_regs_acquire();
        for (uint32_t i = 0; i < half_pages; ++i) copy_tile(cb, i, i);
        cb_pop_front(cb, half_pages);
        MATH((prepare()));
        tile_regs_commit();
        cb_reserve_back(17, 3);
        tile_regs_wait();
        pack_tile(0, 17);
        pack_tile(1, 17);
        pack_tile(2, 17);
        tile_regs_release();
        cb_push_back(17, 3);
    }
#endif
}

#ifdef VEC_PUSH
inline void multiply_hc() {
    // Runs on the same core right after pack_x() — reconfigure UNPACK/MATH/PACK cleanly.
    reconfig_full_operand<SrcOrder::Reverse>(0, 1);
    pack_reconfig_data_format<true>(16);
    matmul_init(0, 1, 1);
    cb_wait_front(0, 16);
#ifdef HC_SQ_FWD
    // Stream W in 2 halves (k=0..7 on trid=2, k=8..15 on trid=3) overlapped with matmul_tiles.
    cb_wait_front(1, 8);
    cb_wait_front(4, 8);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 8; ++k) {
        matmul_tiles(0, 1, k, k, 0);
    }
    cb_wait_front(1, 16);
    cb_wait_front(4, 16);
    for (uint32_t k = 8; k < 16; ++k) {
        matmul_tiles(0, 1, k, k, 0);
    }
#else
    cb_wait_front(1, 16);
    cb_wait_front(4, 16);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 16; ++k) {
        matmul_tiles(0, 1, k, k, 0);
    }
#endif
    tile_regs_commit();
    cb_pop_front(0, 16);
#ifdef HC_SQ_FWD
    cb_wait_front(19, 4);
    cb_pop_front(19, 4);
#endif
    cb_pop_front(1, 16);
    cb_pop_front(4, 16);
    cb_reserve_back(16, 1);
    tile_regs_wait();
    pack_tile(0, 16);
    tile_regs_release();
    cb_push_back(16, 1);
}

#ifdef HC_SQ_FWD
inline void hc_sq_helper() {
    const uint32_t batch = get_arg_val<uint32_t>(5);
    compute_kernel_hw_startup(10, 18);
    copy_init(10);
    mul_binary_tile_init();
    cb_wait_front(10, 8);
    tile_regs_acquire();
    for (uint32_t r = 0; r < batch; ++r) {
        copy_tile(10, r, 1);
        MATH((hc_squares_row(r)));
    }
    cb_pop_front(10, 8);
    tile_regs_commit();
    cb_reserve_back(18, 1);
    tile_regs_wait();
    pack_tile(0, 18);
    tile_regs_release();
    cb_push_back(18, 1);
}
#endif

inline void multiply_route() {
    // Stream 8 single-page W bursts (4 tiles each) overlapped with 64 HiFi4 matmul_tiles in exact K-order.
    // Shards 0,1 live in CB0 (tiles 0..31); shards 2,3 live in CB3 (tiles 0..31).
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    matmul_init(0, 1, 1);
    cb_wait_front(0, 32);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 8; ++c) {
        if (c == 4) cb_wait_front(3, 32);
        cb_wait_front(1, 4);
        cb_wait_front(4, 4);
        const uint32_t x_cb = c < 4 ? 0 : 3;
        const uint32_t k_off = (c & 3u) * 4;
        for (uint32_t kk = 0; kk < 4; ++kk) {
            const uint32_t k = k_off + kk;
            const uint32_t x = k + 4*(k/4);
            matmul_tiles(x_cb, 1, x, kk, 0);
            matmul_tiles(x_cb, 1, x+4, kk, 0);
        }
        cb_pop_front(1, 4);
        cb_pop_front(4, 4);
    }
    tile_regs_commit();
    cb_pop_front(0, 32);
    cb_pop_front(3, 32);
    cb_reserve_back(16, 1);
    tile_regs_wait();
    pack_tile(0, 16);
    tile_regs_release();
    cb_push_back(16, 1);
}
#else
inline void multiply() {
    constexpr uint32_t tiles = VEC_HC ? 16 : 32, x_tiles = VEC_HC ? 16 : 64;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    matmul_init(0, 1, 1);
    cb_wait_front(0, x_tiles);
    cb_wait_front(1, tiles);
    cb_wait_front(4, tiles);
    tile_regs_acquire();
    for (uint32_t k = 0; k < tiles; ++k) {
        if constexpr (VEC_HC) {
            matmul_tiles(0, 1, k, k, 0);
        } else {
            const uint32_t x = k+4*(k/4);
            matmul_tiles(0, 1, x, k, 0);
            matmul_tiles(0, 1, x+4, k, 0);
        }
    }
    tile_regs_commit();
    cb_pop_front(0, x_tiles);
    cb_pop_front(1, tiles);
    cb_pop_front(4, tiles);
    cb_reserve_back(16, 1);
    tile_regs_wait();
    pack_tile(0, 16);
    tile_regs_release();
    cb_push_back(16, 1);
}
#endif

inline void reduce_k() {
    constexpr uint32_t pages = VEC_HC ? 3 : 1;
    compute_kernel_hw_startup(7, 18);
    copy_init(7);
    mul_binary_tile_init();
#ifdef HC_BESIDE
    constexpr uint32_t mine = 2;            // bands of this reducer
#else
    constexpr uint32_t mine = 1;
#endif
    for (uint32_t band = 0; band < mine; ++band) {
        cb_wait_front(7, pages);
        tile_regs_acquire();
        for (uint32_t i = 0; i < pages; ++i) {
            copy_tile(7, i, 1);
            MATH((fold(i)));
        }
        tile_regs_commit();
        cb_pop_front(7, pages);
        cb_reserve_back(18, 1);
        tile_regs_wait();
        pack_tile(0, 18);
        tile_regs_release();
        cb_push_back(18, 1);
    }
}
}

void kernel_main() {
    const uint32_t t = get_arg_val<uint32_t>(0);
#ifdef VEC_PUSH
    if constexpr (VEC_HC) {
        if (t < 40) {
            pack_x();
            multiply_hc();
#ifdef HC_SQ_FWD
        } else if (t < 60) {
            hc_sq_helper();
#endif
        } else if (t >= 80 && t < 84) {
            reduce_k();
        }
    } else {
        if (t < senders) pack_x();
        else if (t < 80) multiply_route();
        else if (t < 104u) reduce_k();
    }
#else
    if (t < senders) pack_x();
    else if (t < 80) multiply();
    else if (t < (VEC_HC ? 84u : 104u)) reduce_k();
#endif
}
