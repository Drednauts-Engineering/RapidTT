// Use the E2M1 x E4M3 SFPU decoder from expansion directly in flash.
// Each side of SyncHalf retains its own code + scale tiles across
// passes 0,2 and 1,3 respectively. Keep the two halves in CB7 only
// until all 32 records can be transposed in one hardware tilize.
#define decode legacy_decode
#define kernel_main unused_expand
#include "v41_chunk_records_decode.hpp"
#undef kernel_main
#undef decode
#include "api/compute/tilize.h"

#ifdef TRISC_MATH
namespace {
__attribute__((noinline)) void decode(uint32_t first, bool need_record) {
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPENCC(3, 0, 0, 10);  // Enable CC predication (EI=1, RI=1) before first SFPSETCC/SFPIADD
#pragma GCC unroll 4
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t e = first + k;
        const uint32_t codes_row = 16u * (e >> 2u) + 4u * (e & 3u);
        const uint32_t img_row   = 64u + codes_row;
        const uint32_t out0_row  = 128u + 64u * (k >> 1u) + 32u * (k & 1u);
        const uint32_t out1_row  = out0_row + 16u;
        broadcast_4_pair_and_load_codes(img_row, codes_row, out0_row, out1_row);


#pragma GCC unroll 8
        for(uint32_t t=0;t<8;t++) {
            if(need_record && !k && !t) {
                TTI_REPLAY(0,14,1,1);
                emit_e2m1_body();
            } else TTI_REPLAY(0,14,0,0);
            TT_SFPLOAD(5,load_f32,ADDR_MOD_7,out0_row+2+4*t);
            TTI_SFPSHFT(28,6,0,0b101);
            TTI_SFPMUL(2,5,p_sfpu::LCONST_0,2,0);
            TTI_SFPMUL(3,5,p_sfpu::LCONST_0,3,0);
            TTI_SFPSHFT(28,7,1,0b101);
            TTI_SFPSETSGN(0,2,0,0);
            TTI_SFPSETSGN(0,3,1,0);
            TT_SFPSTORE(0,store_i32,ADDR_MOD_7,out0_row+4*t);
            if(t<7) TTI_SFPSHFT(0xFFC,6,6,0b101);
            TT_SFPSTORE(1,store_i32,ADDR_MOD_7,out0_row+2+4*t);
            if(t<7) TTI_SFPSHFT(0xFFC,7,7,0b101);
        }
    }
    _llk_math_eltwise_sfpu_done_();
}
}
#endif

void kernel_main() {
    compute_kernel_hw_startup(0, 16);
    cb_wait_front(9,1);
    const uint32_t jobs=read_tile_value(9,0,0);
    cb_pop_front(9,1);
    if (!jobs) return;
    MATH((load_constants()));
    for (uint32_t job=0;job<jobs;++job) {
        cb_reserve_back(7,16);
        for (uint32_t half=0;half<2;++half) {
            cb_wait_front(0,1);
            cb_wait_front(1,1);
            for (uint32_t pass=0;pass<4;++pass) {
                if (pass<2) {
                    tile_regs_acquire_math_clear();
                    reconfig_data_format_srca(0);
                    copy_init(0);
                    copy_tile(0,0,0);
                    reconfig_data_format_srca(1);
                    copy_init(1);
                    copy_tile(1,0,1);
                    if (pass==1) {
                        UNPACK((ckernel::unpacker::wait_for_idle()));
                        cb_pop_front(0,1);
                        cb_pop_front(1,1);
                    }
                } else tile_regs_acquire();
                MATH((decode(4u*pass,pass<2)));
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(2,7);
                pack_tile(3,7);
                tile_regs_release_math_clear();
            }
        }
        cb_push_back(7,16);
        cb_wait_front(7,16);
        cb_reserve_back(16,16);
        reconfig_data_format_srca(7);
        tilize_init(7,16,16);
        tilize_block(7,16,16);
        tilize_uninit(7,16);
        cb_push_back(16,16);
        cb_pop_front(7,16);
    }
    MATH((restore_constants()));
}
