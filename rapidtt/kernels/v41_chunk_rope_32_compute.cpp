#include "v41_chunk_compute_fence.hpp"

#include "v41_rope_sfpu.hpp"

#ifdef TRISC_MATH
namespace dsa_row {
// 1 coeff (4 vecs) + 4 consecutive heads (64 vecs) = 68 SFPU vecs packed in DST tiles 0..2.
inline void rotate_g4() {
    _llk_math_eltwise_sfpu_start_(0);
    const sfpi::vFloat inv = load(2);
    const sfpi::vFloat c = load(0);
    const sfpi::vFloat s = load(1);
#pragma GCC unroll 4
    for (uint32_t gh = 0; gh < 4u; ++gh) {
        const uint32_t base = data + gh * (head/32);
#pragma GCC unroll 14
        for (uint32_t i = 0; i < head/32 - 2u; ++i)
            store(base + i, load(base + i) * inv);
        const uint32_t tail = base + head/32 - 2u;
        const sfpi::vFloat a = load(tail) * inv;
        const sfpi::vFloat b = load(tail + 1u) * inv;
        store(tail, a * c - b * s);
        store(tail + 1u, a * s + b * c);
    }
    _llk_math_eltwise_sfpu_done_();
}
} // namespace dsa_row
#endif

void kernel_main() {
    const uint32_t tasks = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    for (uint32_t task = 0; task < tasks; ++task) {
        cb_wait_front(0, 3);
        tile_regs_acquire();
        copy_tile(0, 0, 0);
        copy_tile(0, 1, 1);
        copy_tile(0, 2, 2);
        cb_pop_front(0, 3);
        MATH((dsa_row::rotate_g4()));
        tile_regs_commit();
        cb_reserve_back(16, 3);
        tile_regs_wait();
        pack_tile(0, 16);
        pack_tile(1, 16);
        pack_tile(2, 16);
        tile_regs_release();
        cb_push_back(16, 3);
    }
}
