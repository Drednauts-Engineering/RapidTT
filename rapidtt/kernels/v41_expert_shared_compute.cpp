#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/clamped_silu_glu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "hifi2.hpp"
#include "v41_expert_bfp2.hpp"
#include "v41_expert_shared.hpp"

void kernel_main() {
    using namespace shared_pool;
    const uint32_t w=get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0,1,16);
    cb_wait_front(0,xt);
    if constexpr (gate) if (w<72) cb_wait_front(10,1);
    expert_store::use_weights(4);
    for (uint32_t i=0;i<tasks(w);++i) {
        const auto t=task(w,i);
        const uint32_t z=gate && !t.send()?t.op:0;
        if (!z) tile_regs_acquire();
        if (t.start) {
            // Continue the prefix in FP32 DST, never add a separately
            // accumulated suffix. The Gate product in DST[0] stays live.
            cb_wait_front(2,1);
            reconfig_data_format_srca(1,2);
            copy_init(2);
            copy_tile(2,0,z);
            cb_pop_front(2,1);
            reconfig_data_format_srca(2,1);
            expert_store::use_weights(4);
        }
        for (uint32_t p=0;p<t.pages;p+=chunk) {
            cb_wait_front(1,chunk*8);cb_wait_front(4,chunk*8);
            for (uint32_t k=0;k<chunk*8;++k) {
#ifdef TRISC_MATH
                llk_math_matmul<expert_store::bfp_fidelity,MM_THROTTLE>(z);
#else
                matmul_tiles(0,1,(t.start+p)*8+k,k,z);
#endif
            }
            cb_pop_front(1,chunk*8);cb_pop_front(4,chunk*8);
        }
        if constexpr (gate) {
            if (!t.send()) {
                if (!t.op) continue;
                clamped_silu_glu_tile_init();
                clamped_silu_glu_tile(0,1,0,VectorMode::R);
                [[maybe_unused]] const auto* coeff=reinterpret_cast<const volatile uint32_t*>(get_tile_address(10,0))+5;
                MATH((scale_gate_rows(coeff)));
                cb_pop_front(10,1);
            }
        }
        const uint32_t out=t.send()?17:16;
        if constexpr (gate) if (t.send() && !i) pack_reconfig_data_format<true>(17);
        tile_regs_commit();
        cb_reserve_back(out,1);
        tile_regs_wait();
        pack_tile(0,out);
        tile_regs_release();
        cb_push_back(out,1);
    }
    cb_pop_front(0,xt);
}
