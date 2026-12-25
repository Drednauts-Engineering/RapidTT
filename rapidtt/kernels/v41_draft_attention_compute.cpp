// The attention of the draft model in one launch (v41_draft_attention_io.cpp). With DRAFT_ATTN_COMMON_ARGS=1 a core knows its part by its place (id = ly*10 + lx).
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "v41_attention_softmax.hpp"

#ifdef TRISC_MATH
namespace draft_attn_sfpu {
using sfpi::vFloat;

sfpi_inline vFloat load(uint32_t i) {
    return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>();
}

sfpi_inline void store(uint32_t i, vFloat v) {
    sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = v;
}

template <bool tail>
inline void scale_and_rope_q() {
    _llk_math_eltwise_sfpu_start_(0);
    const vFloat inv = load(32);
#pragma GCC unroll 4
    for (uint32_t i = 0; i < 32; ++i) store(i, load(i) * inv);
    if constexpr (tail) {
        const vFloat c0 = load(34), s0 = load(35);
        for (uint32_t base : {0u, 16u}) {
#pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) {
                const vFloat a = load(base + 2 * k), b = load(base + 2 * k + 1);
                store(base + 2 * k, a * c0 - b * s0);
                store(base + 2 * k + 1, a * s0 + b * c0);
            }
        }
        const vFloat c1 = load(36), s1 = load(37);
        for (uint32_t base : {8u, 24u}) {
#pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) {
                const vFloat a = load(base + 2 * k), b = load(base + 2 * k + 1);
                store(base + 2 * k, a * c1 - b * s1);
                store(base + 2 * k + 1, a * s1 + b * c1);
            }
        }
    }
    _llk_math_eltwise_sfpu_done_();
}

inline void inv_rope_pv() {
    _llk_math_eltwise_sfpu_start_(0);
    const vFloat c0 = load(34), s0 = -load(35);
    for (uint32_t base : {0u, 16u}) {
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) {
            const vFloat a = load(base + 2 * k), b = load(base + 2 * k + 1);
            store(base + 2 * k, a * c0 - b * s0);
            store(base + 2 * k + 1, a * s0 + b * c0);
        }
    }
    const vFloat c1 = load(36), s1 = -load(37);
    for (uint32_t base : {8u, 24u}) {
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) {
            const vFloat a = load(base + 2 * k), b = load(base + 2 * k + 1);
            store(base + 2 * k, a * c1 - b * s1);
            store(base + 2 * k + 1, a * s1 + b * c1);
        }
    }
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace draft_attn_sfpu
#endif

void kernel_main() {
    const uint32_t id = get_absolute_logical_y() * 10u + get_absolute_logical_x();
    const uint32_t d = id % 16;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);

    cb_wait_front(9, 1);
    const uint32_t n = read_tile_value(9, 0, 0);
    cb_pop_front(9, 1);
    if (!n) return;
    const uint32_t live = (n + 31) / 32;

    reconfig_data_format_srca(6);
    copy_init(6);
    mul_binary_tile_init();
    cb_wait_front(6, 1);
    cb_wait_front(7, 1);
    cb_wait_front(2, 1);
    cb_reserve_back(20, 1);
    tile_regs_acquire();
    copy_tile(6, 0, 0);
    copy_tile(2, 0, 1);
    cb_pop_front(6, 1);
    cb_pop_front(7, 1);
    cb_pop_front(2, 1);
    if (d >= 14) {
        MATH((draft_attn_sfpu::scale_and_rope_q<true>()));
    } else {
        MATH((draft_attn_sfpu::scale_and_rope_q<false>()));
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, 20);
    tile_regs_release();
    cb_push_back(20, 1);

    if (d < live) {
        reconfig_data_format<SrcOrder::Reverse>(0, 1);
        matmul_init(0, 1, 1);
        cb_reserve_back(22, 1);
        tile_regs_acquire();
        for (uint32_t k0 = 0; k0 < 16; k0 += 4) {
            cb_wait_front(0, 4);
            cb_wait_front(1, 4);
            for (uint32_t j = 0; j < 4; ++j) matmul_tiles(0, 1, j, j, 0);
            cb_pop_front(0, 4);
            cb_pop_front(1, 4);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 22);
        tile_regs_release();
        cb_push_back(22, 1);
    }

    if (d < 8) {
        reconfig_data_format_srca(2);
        copy_init(2);
        MATH((_llk_math_eltwise_unary_sfpu_init_<SfpuType::reciprocal>()));
        MATH((sfpu::sfpu_reciprocal_init<false>()));
        cb_wait_front(2, 1);
        cb_wait_front(5, 1);
        cb_reserve_back(16, 1);
        cb_reserve_back(19, 1);
        tile_regs_acquire();
        copy_tile(2, 0, 0);
        cb_pop_front(2, 1);
        cb_pop_front(5, 1);
        MATH((normalize(n, live)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
        cb_push_back(19, 1);
    }

    reconfig_data_format<SrcOrder::Reverse>(0, 1);
    matmul_init(0, 1, 0);
    cb_wait_front(0, live);
    cb_wait_front(1, live);
    tile_regs_acquire();
    for (uint32_t c = 0; c < live; ++c) matmul_tiles(0, 1, c, c, 0);
    cb_pop_front(0, live);
    cb_pop_front(1, live);

    if (d >= 14) {
        reconfig_data_format_srca(2);
        copy_init(2);
        cb_wait_front(2, 1);
        copy_tile(2, 0, 1);
        cb_pop_front(2, 1);
        MATH((draft_attn_sfpu::inv_rope_pv()));
    }
    tile_regs_commit();

    PACK((tensix_sync()));
    pack_reconfig_data_format(16, 17);
    cb_reserve_back(17, 1);
    cb_reserve_back(18, 1);
    tile_regs_wait();
    pack_tile(0, 17);
    tile_regs_release();
    cb_push_back(17, 1);
    cb_push_back(18, 1);
}
