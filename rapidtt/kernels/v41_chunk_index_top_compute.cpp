#include "v41_chunk_compute_fence.hpp"
#define kernel_main short_tree_main
#include "v41_index_top_compute.cpp"
#undef kernel_main

void kernel_main() {
    compute_kernel_hw_startup(0, 16);
    const uint32_t tasks = get_arg_val<uint32_t>(0);
    if (!tasks) return;
    cb_wait_front(9,1);
    if(read_tile_value(9,0,0)==~0u) {
        cb_pop_front(9,1);
        return;
    }
    copy_init(0);
    UNPACK((tree_u2d::begin()));
    topk_xl_init<capacity>();
    MATH((init_tree_const_lregs()));

    uint32_t live_tasks = 0u;
    // ==================== PHASE 0: Direct CB 20 zero-copy Pass-0 leaf topk_xl<2048> ====================
    for (uint32_t task = 0; task < tasks; ++task) {
        cb_wait_front(9, 1);
        const uint32_t live = read_tile_value(9, 0, 0);
        const uint32_t k_idx = read_tile_value(9, 0, 1);
        cb_pop_front(9, 1);
        if (!live) continue;
        ++live_tasks;

        const uint32_t word_base = k_idx * 512u;  // 8192 B / 16 B
        tile_regs_acquire();
        MATH((u2d_math_release()));
        UNPACK((tree_u2d::unpack_cb20_tile<true, false>(word_base, 0u)));
        UNPACK((tree_u2d::unpack_cb20_tile<false, true>(word_base + 256u, 1u)));
        MATH((u2d_math_wait()));
        MATH((prepare_short_l1(live)));
        topk_xl_local_sort<capacity>(0, false);
        tile_regs_commit();
        UNPACK((tree_u2d::flip_bank()));
        cb_reserve_back(16, 2);
        tile_regs_wait();
        pack_tile(0, 16);
        pack_tile(1, 16);
        tile_regs_release();
        cb_push_back(16, 2);
    }

    // ==================== PHASE 2: Direct CB 20 SFPU bitmask Pass-1 scan (strictly serialized u2d/SFPU) ====================
    for (uint32_t k = 0u; k < live_tasks; ++k) {
        cb_wait_front(9, 1);
        [[maybe_unused]] const uint32_t live = read_tile_value(9, 0, 0);
        [[maybe_unused]] const uint32_t cutoff_bits = read_tile_value(9, 0, 1);
        [[maybe_unused]] const uint32_t k_idx = read_tile_value(9, 0, 2);
        cb_pop_front(9, 1);

        tile_regs_acquire();
        MATH((u2d_math_release()));
        UNPACK((tree_u2d::unpack_cb20_tile<true, false>(k_idx * 512u, 0u)));
        UNPACK((tree_u2d::unpack_cb20_tile<false, true>(k_idx * 512u + 256u, 1u)));
        MATH((u2d_math_wait()));
        MATH((scan_mask_sfpu(live, cutoff_bits)));
        tile_regs_commit();
        UNPACK((tree_u2d::flip_bank()));
        cb_reserve_back(17, 1);
        tile_regs_wait();
        pack_tile(2, 17);
        tile_regs_release();
        cb_push_back(17, 1);
    }
    MATH((restore_tree_const_lregs()));
    UNPACK((tree_u2d::end()));
}
