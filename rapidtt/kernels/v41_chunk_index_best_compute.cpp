#include "v41_chunk_compute_fence.hpp"
#include "v41_index_select_compute.cpp"

#ifdef TRISC_MATH
namespace {
inline void reduce_page(int live) {
    _llk_math_eltwise_sfpu_start_(0);
    const vInt lane=sfpi::vConstTileId;
    for(int s=0;s<32;++s) {
        vInt x=normalized(sfpi::dst_reg[2*s].mode<sfpi::DataLayout::I32>());
        vInt y=normalized(sfpi::dst_reg[2*s+1].mode<sfpi::DataLayout::I32>());
        if(live-64*s<64) {
            v_if(lane>=live-64*s) {x=0xff800000u;} v_endif;
            v_if(lane>=live-64*s-1) {y=0xff800000u;} v_endif;
        }
        vInt a=larger(x,y);
        a=larger(a,rotate<1>(a));
        a=larger(a,rotate<2>(a));
#if INDEX_BLOCKS
        vInt peak=a;
        // Only the L20 candidate tree pins its newest 8-key block.
        if(live-64*s<=64 && live-64*s>0) {
            v_if((lane>>3)==(live-1)/8-8*s) {peak=0x7f800000u;} v_endif;
        }
        sfpi::dst_reg[2*s].mode<sfpi::DataLayout::I32>()=peak;
#endif
        a=larger(a,rotate<4>(a));
        vInt b=a,c=a,d=a,e=a,f=a,g=a,h=a;
        sfpi::subvec_transp(a,b,c,d,e,f,g,h);
        sfpi::dst_reg[64+s].mode<sfpi::DataLayout::I32>()=larger(larger(a,b),larger(c,d));
    }
    _llk_math_eltwise_sfpu_done_();
}
}
#endif
void kernel_main() {
    compute_kernel_hw_startup(0,16);
    copy_init(0);
    for(;;) {
        cb_wait_front(9,1);
        const uint32_t live=read_tile_value(9,0,0);
        cb_pop_front(9,1);
        if(!live) break;
        cb_wait_front(0,2);
        tile_regs_acquire();
        copy_tile(0,0,0);
        copy_tile(0,1,1);
        cb_pop_front(0,2);
        MATH((_llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>()));
        MATH((reduce_page(live)));
        tile_regs_commit();
        cb_reserve_back(16,1+2*INDEX_BLOCKS);
        tile_regs_wait();
        pack_tile(2,16);
#if INDEX_BLOCKS
        pack_tile(0,16);
        pack_tile(1,16);
#endif
        tile_regs_release();
        cb_push_back(16,1+2*INDEX_BLOCKS);
    }
}
