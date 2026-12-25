#define kernel_main records_main
#include "v41_chunk_records_decode.hpp"
#undef kernel_main
void kernel_main() {
    compute_kernel_hw_startup(0, 16);
    cb_wait_front(9, 1);
    const uint32_t tasks=read_tile_value(9, 0, 0);
    cb_pop_front(9, 1);
    MATH((load_constants()));
    for(uint32_t task=0;task<tasks;++task){
        cb_wait_front(0, 1);
        cb_wait_front(1, 1);
        for (uint32_t pass = 0; pass < 4; ++pass) {
            if (pass < 2) {
                tile_regs_acquire_math_clear();
                reconfig_data_format_srca(0);
                copy_init(0);
                copy_tile(0, 0, 0);
                reconfig_data_format_srca(1);
                copy_init(1);
                copy_tile(1, 0, 1);
                if (pass == 1) {
                    UNPACK((ckernel::unpacker::wait_for_idle()));
                    cb_pop_front(0, 1);
                    cb_pop_front(1, 1);
                }
            } else {
                tile_regs_acquire();
            }
            // copy_tile on passes 0..1 uses REPLAY -> re-record REPLAY[0..13] on passes 0..1,
            // reuse on passes 2..3.
            MATH((decode(4u * pass, pass < 2u)));
            tile_regs_commit();
            cb_reserve_back(16, 2);
            tile_regs_wait();
            pack_tile(2, 16);
            pack_tile(3, 16);
            tile_regs_release_math_clear();
            cb_push_back(16, 2);
        }
    }
    MATH((restore_constants()));
}
