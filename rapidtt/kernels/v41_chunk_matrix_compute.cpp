#include "api/compute/matmul.h"
#include "hifi2.hpp"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/clamped_silu_glu.h"
#include "api/compute/reconfig_data_format.h"
#ifndef MATRIX_UNTILIZE
#define MATRIX_UNTILIZE 0
#endif
#ifndef MATRIX_UNTILIZE2
#define MATRIX_UNTILIZE2 0
#endif
#ifndef MATRIX_DUAL
#define MATRIX_DUAL 0
#endif
#ifndef MATRIX_DUAL_WR
#define MATRIX_DUAL_WR 0
#endif
#ifndef MATRIX_NOC0_WR
#define MATRIX_NOC0_WR 0
#endif
#ifndef MATRIX_DUAL_QWR
#define MATRIX_DUAL_QWR 0
#endif
#ifndef MATRIX_DUAL_BFWR
#define MATRIX_DUAL_BFWR 0
#endif
#ifndef MATRIX_TAIL_RSPLIT
#define MATRIX_TAIL_RSPLIT 0
#endif
#ifndef MATRIX_XSTREAM
#define MATRIX_XSTREAM 0
#endif
#ifndef MATRIX_XCHUNKS
#define MATRIX_XCHUNKS 1
#endif
#ifndef MATRIX_KSPLIT
#define MATRIX_KSPLIT 0
#endif
#ifndef MATRIX_GSPLIT
#define MATRIX_GSPLIT 0
#endif
#ifndef MATRIX_RAW_X
#define MATRIX_RAW_X 0
#endif
#ifndef MATRIX_LANES12
#define MATRIX_LANES12 0
#endif
#ifndef MATRIX_QB_BAL
#define MATRIX_QB_BAL 0
#endif
#ifndef MATRIX_REV_LANE
#define MATRIX_REV_LANE 0
#endif
#ifndef MATRIX_CT2
#define MATRIX_CT2 0
#endif
#if MATRIX_CT2
#include "api/compute/experimental/matmul_custom.h"
#endif
#if MATRIX_UNTILIZE
#include "api/compute/pack_untilize.h"
#endif
#if MATRIX_KSPLIT
#include "api/compute/tile_move_copy.h"
#endif
#if MATRIX_RAW_X
#include "api/compute/tilize.h"
#include "api/compute/pack.h"
#endif
void kernel_main(){
    constexpr uint32_t gx=MATRIX_X,gy=MATRIX_Y,rt=MATRIX_R,nt=MATRIX_N,xt=CHUNK_K/32,kt=MATRIX_KT;
    constexpr bool gate=CHUNK_MODE==1,query=CHUNK_MODE==5,row=RAPIDTT_BFP_PHASE!=2;
    constexpr uint32_t wn=nt*(1+gate);
    static_assert((wn==1 || wn==2) && rt*wn<=4);
#ifndef MATRIX_KC
#define MATRIX_KC (CHUNK_K/32)
#endif
    // wire: weights may arrive in K chunks of kc tiles; DST accumulates every tile in the same K order.
    constexpr uint32_t kc=MATRIX_KC, chunks=xt/kc;
    static_assert(xt%kc==0 && kc%kt==0);
#if MATRIX_XSTREAM
    static_assert(chunks % MATRIX_XCHUNKS == 0);
    constexpr uint32_t x_step = chunks / MATRIX_XCHUNKS;
#endif
#if MATRIX_RAW_X
    static_assert(MATRIX_DUAL && !MATRIX_XSTREAM && !MATRIX_KSPLIT && !MATRIX_GSPLIT && query && rt==2 && kt==32 && xt%32==0);
#endif
    const uint32_t who=get_arg_val<uint32_t>(0),range=get_arg_val<uint32_t>(2)/CHUNK_GROUPS;
    const uint32_t col=who%gx, row_id=who/gx;
#if MATRIX_LANES12
    static_assert(gx==10 && gy==10 && rt==2 && !MATRIX_KSPLIT);
    if(row_id>=8u && col>=8u) return;
    const bool is_extra=(row_id>=8u);
    const uint32_t r_grp=is_extra ? col : row_id;
    constexpr uint32_t active_gy=8u;
    constexpr uint32_t total_lanes=12u;
#else
    [[maybe_unused]] constexpr bool is_extra=false;
    const uint32_t r_grp=row_id;
    constexpr uint32_t active_gy=gy;
    constexpr uint32_t total_lanes=gx;
#endif
    // Rows of the results into CB16. If both data movers write them each has a CB for the same place: the one of NoC 0 is CB18.
    [[maybe_unused]] auto out=[](uint32_t tiles,auto pack){
        cb_reserve_back(16,tiles);
#if !MATRIX_NOC0_WR
        cb_reserve_back(18,tiles);
#endif
        tile_regs_wait();
        pack();
        tile_regs_release();
        cb_push_back(16,tiles);
#if !MATRIX_NOC0_WR
        cb_push_back(18,tiles);
#endif
    };
    compute_kernel_hw_startup<SrcOrder::Reverse>(0,1,16);
    auto init_mm = [&]() {
#if MATRIX_CT2
        static_assert(wn == 2);
        matmul_block_init<row>(0, 1, 1, 2, 1, kt);
        matmul_set_in1_column_stride(1, kc);
#else
        matmul_block_init<row>(0,1,1,1,rt,kt);
#endif
#if defined(TRISC_MATH) && RAPIDTT_BFP_PHASE == 2
        static_assert(CHUNK_PITCH==4608);
        bfp_second_phase();
#endif
    };
#if !MATRIX_RAW_X
    init_mm();
#endif
    if constexpr(gate)clamped_silu_glu_tile_init();
#if MATRIX_UNTILIZE && !MATRIX_KSPLIT
    // wire: FP32 row outputs leave the packer untilized; MATRIX_UNTILIZE2 packs 2 adjacent N tiles
    // side-by-side (256-B rows) so each RISC writes 256-B packets for one row r.
    static_assert(!gate && !query && nt*rt<=4);
#if MATRIX_UNTILIZE2
    pack_untilize_dest_init<2>(16);
#else
    pack_untilize_dest_init<1>(16);
#endif
#endif
#if MATRIX_KSPLIT
    // O_b in parts of K: reserve the output before the wait for DST, and release DST before the push.
    static_assert(MATRIX_DUAL && MATRIX_UNTILIZE && MATRIX_DUAL_WR && CHUNK_GROUPS==1 && rt==2 && nt==2 && wn==2);
    for(uint32_t p=who/gx*rt;p<CHUNK_PANELS;p+=gy*rt){
        const uint32_t s0=col*nt;
        for(uint32_t c=0;c<chunks;++c){
            cb_wait_front(0,rt*kc);
            cb_wait_front(2,rt*kc);
            if(c+1==chunks){
                pack_untilize_dest_init<2>(16);
            }
            for(uint32_t s=s0;s<range;s+=gx*nt){
                const bool is_last_s = (s + gx * nt >= range);
                cb_wait_front(1,wn*kc);
                cb_wait_front(4,wn*kc);
                if(c>0) cb_wait_front(17,rt*nt);
                tile_regs_acquire();
                if(c>0){
                    reconfig_data_format_srca(1,17);
                    copy_init(17);
                    for(uint32_t i=0;i<rt*nt;++i) copy_tile(17,i,i);
                    cb_pop_front(17,rt*nt);
                    reconfig_data_format_srca(17,1);
                    init_mm();
                }
                for(uint32_t k=0;k<kc;k+=kt)for(uint32_t r=0;r<rt;++r)
                    matmul_block_k<row>(0,1,k*rt+r*kt,k,r*wn,1,2,1,kt,kt,1);
                cb_pop_front(1,wn*kc);
                cb_pop_front(4,wn*kc);
                if(is_last_s){
                    cb_pop_front(0,rt*kc);
                    cb_pop_front(2,rt*kc);
                }
                tile_regs_commit();
                if(c+1<chunks){
                    cb_reserve_back(17,rt*nt);
                    tile_regs_wait();
                    for(uint32_t i=0;i<rt*nt;++i) pack_tile(i,17);
                    tile_regs_release();
                    cb_push_back(17,rt*nt);
                }else{
                    out(rt*nt,[]{pack_untilize_dest<2>(16,2);});
                }
            }
        }
    }
#else
    constexpr uint32_t g_iters = MATRIX_GSPLIT ? 1u : CHUNK_GROUPS;
    constexpr uint32_t gcols = MATRIX_GSPLIT ? (total_lanes / 2u) : total_lanes;
#if MATRIX_GSPLIT
    const uint32_t gcol = is_extra ? 5u : (col % 5u);
#elif MATRIX_REV_LANE
    const uint32_t raw_lane = is_extra ? (10u + (row_id - 8u)) : col;
    const uint32_t gcol = 11u - raw_lane;
#else
    const uint32_t gcol = is_extra ? (10u + (row_id - 8u)) : col;
#endif
    for(uint32_t g_it=0;g_it<g_iters;++g_it){
#if MATRIX_GSPLIT
        const uint32_t group = is_extra ? (row_id - 8u) : (col / 5u);
#else
        const uint32_t group = g_it;
#endif
        for(uint32_t p=r_grp*rt;p<CHUNK_PANELS;p+=active_gy*rt){
#if MATRIX_RAW_X
        // Rows as they come (raw_x): 32 tiles of a row, half of them from each NoC in the same buffer (CB5/CB6), become tiles four at a time.
        pack_reconfig_data_format(0);
        fast_tilize_init_with_dt(5, 32, 0);
        for(uint32_t c=0;c<xt/32u;++c){
            cb_reserve_back(0, 64);
            for(uint32_t ri=0;ri<2u;++ri){
                cb_wait_front(5, 32);
                cb_wait_front(6, 32);
                fast_tilize_block(5, 32, 0, 0, ri * 32u);
                cb_pop_front(5, 32);
                cb_pop_front(6, 32);
            }
            cb_push_back(0, 64);
        }
        fast_tilize_uninit(5, 0, 32);
        reconfig_data_format(1, 0);
        pack_reconfig_data_format(16);
        init_mm();
        cb_wait_front(0, xt * rt);
#elif !MATRIX_XSTREAM
        cb_wait_front(0,xt*rt);
#if MATRIX_DUAL
        cb_wait_front(2,xt*rt);
#endif
#endif
        const uint32_t s0 = group * range + gcol * nt;
        constexpr uint32_t s_step = gcols * nt;
#if MATRIX_TAIL_RSPLIT
        const uint32_t tail_items = (range / nt) % gcols;
        const uint32_t s_end = (group + 1) * range - tail_items * nt;
#elif MATRIX_QB_BAL
        const uint32_t s_end = 192u;
#else
        const uint32_t s_end = (group + 1) * range;
#endif
        auto run_stripe_compute = [&](uint32_t s) {
            for(uint32_t c=0;c<chunks;++c){
#if MATRIX_XSTREAM
                if(s==s0 && (c % x_step) == 0){
                    cb_wait_front(0,(c+x_step)*rt*kc);
                    cb_wait_front(2,(c+x_step)*rt*kc);
                }
#endif
                cb_wait_front(1,wn*kc);
#if MATRIX_DUAL
                cb_wait_front(4,wn*kc);
#endif
                if(!c)tile_regs_acquire();
#if MATRIX_CT2
                for(uint32_t k=c*kc;k<(c+1)*kc;k+=kt)for(uint32_t r=0;r<rt;++r)
                    matmul_block_k<row>(0,1,k*rt+r*kt,k-c*kc,r*wn,1,2,1,kt,kt,1);
#else
                for(uint32_t k=c*kc;k<(c+1)*kc;k+=kt)for(uint32_t n=0;n<wn;++n)
                    matmul_block_k<row>(0,1,k*rt,n*kc+k-c*kc,n*rt,1,1,rt,kt,kt,1);
#endif
                cb_pop_front(1,wn*kc);
#if MATRIX_DUAL
                cb_pop_front(4,wn*kc);
#endif
            }
            if constexpr(gate){
                for(uint32_t i=0;i<rt;++i)
#if MATRIX_CT2
                    clamped_silu_glu_tile(2*i,2*i+1,i,VectorMode::RC);
#else
                    clamped_silu_glu_tile(i,i+rt,i,VectorMode::RC);
#endif
            }
            tile_regs_commit();
#if MATRIX_UNTILIZE
#if MATRIX_UNTILIZE2
            out(nt*rt,[]{pack_untilize_dest<2>(16,2);});
#else
            out(nt*rt,[]{pack_untilize_dest<1>(16,nt*rt);});
#endif
#elif MATRIX_DUAL_BFWR
            static_assert(rt == 2 && ((nt == 2 && !gate && MATRIX_CT2) || nt == 1));
            if constexpr (nt == 2) {
                cb_reserve_back(16,4);
                tile_regs_wait();
                pack_tile(0,16);
                pack_tile(2,16);
                pack_tile(1,16);
                pack_tile(3,16);
                tile_regs_release();
                cb_push_back(16,4);
            } else {
                cb_reserve_back(16,2);
                tile_regs_wait();
                pack_tile(0,16);
                pack_tile(1,16);
                tile_regs_release();
                cb_push_back(16,2);
            }
#else
            cb_reserve_back(16,nt*rt);
            tile_regs_wait();
            for(uint32_t n=0;n<nt;++n)for(uint32_t r=0;r<rt;++r){
                const uint32_t d = MATRIX_CT2 ? (r*wn+n) : (n*rt+r);
                pack_tile(d,16);
                if constexpr(query)if(s+n<40){
                    const uint32_t qid = (MATRIX_DUAL_QWR && !MATRIX_NOC0_WR) ? (n == 0 ? 17u : 19u) : 17u;
                    cb_reserve_back(qid,1);pack_reconfig_data_format(16,qid);
                    pack_tile(d,qid);pack_reconfig_data_format(qid,16);cb_push_back(qid,1);
                }
                cb_push_back(16,1);
            }
            tile_regs_release();
#endif
        };
        for(uint32_t s=s0;s<s_end;s+=s_step) run_stripe_compute(s);
#if MATRIX_QB_BAL
        static constexpr uint8_t qb_off[12] = {0, 0, 0, 0, 1, 4, 7, 10, 13, 17, 22, 27};
        static constexpr uint8_t qb_cnt[12] = {0, 0, 0, 1, 3, 3, 3,  3,  4,  5,  5,  5};
        const uint32_t ex_n = qb_cnt[gcol];
        const uint32_t ex_base = 192u + 2u * qb_off[gcol];
        for(uint32_t ei = 0u; ei < ex_n; ++ei) run_stripe_compute(ex_base + 2u * ei);
#endif
#if MATRIX_TAIL_RSPLIT
        if(gcol < 2u * tail_items){
            const uint32_t r_tail = gcol & 1u;
#if !MATRIX_CT2
            matmul_block_init<row>(0,1,1,1,1,kt);
#if defined(TRISC_MATH) && RAPIDTT_BFP_PHASE == 2
            bfp_second_phase();
#endif
            if constexpr(gate)clamped_silu_glu_tile_init();
#endif
            for(uint32_t c=0;c<chunks;++c){
                cb_wait_front(1,wn*kc);
                cb_wait_front(4,wn*kc);
                if(!c)tile_regs_acquire();
#if MATRIX_CT2
                for(uint32_t k=c*kc;k<(c+1)*kc;k+=kt)
                    matmul_block_k<row>(0,1,k*rt+r_tail*kt,k-c*kc,0,1,2,1,kt,kt,1);
#else
                for(uint32_t k=c*kc;k<(c+1)*kc;k+=kt)for(uint32_t n=0;n<wn;++n)
                    matmul_block_k<row>(0,1,k*rt+r_tail*kt,n*kc+k-c*kc,n,1,1,1,kt,kt,1);
#endif
                cb_pop_front(1,wn*kc);
                cb_pop_front(4,wn*kc);
            }
            if constexpr(gate)clamped_silu_glu_tile(0,1,0,VectorMode::RC);
            tile_regs_commit();
            cb_reserve_back(16,2);
            tile_regs_wait();
#if MATRIX_DUAL_BFWR
            pack_tile(0,16);
#elif MATRIX_UNTILIZE
            pack_untilize_dest<1>(16,2);
#else
            pack_tile(0,16);
            pack_tile(1,16);
#endif
            tile_regs_release();
            cb_push_back(16,2);
#if !MATRIX_CT2
            if(p + active_gy * rt < CHUNK_PANELS || g_it + 1 < g_iters){
                matmul_block_init<row>(0,1,1,1,rt,kt);
#if defined(TRISC_MATH) && RAPIDTT_BFP_PHASE == 2
                bfp_second_phase();
#endif
                if constexpr(gate)clamped_silu_glu_tile_init();
            }
#endif
        }
#endif
        cb_pop_front(0,xt*rt);
#if MATRIX_DUAL && !MATRIX_RAW_X
        cb_pop_front(2,xt*rt);
#endif
    }
    }
#endif
}
