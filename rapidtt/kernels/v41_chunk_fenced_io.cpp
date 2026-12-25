#include "v41_chunk_io_fence.hpp"
#if (FENCED_BRIDGE==5 || FENCED_BRIDGE==6) && !defined(RAPIDTT_QUARTER)
#include "v41_chunk_live.hpp"
#define kernel_main fenced_live_body
#endif
#if FENCED_BRIDGE == 0
#include "v41_attention_inputs_io.cpp"
#elif FENCED_BRIDGE == 1
#include "v41_index_query_io.cpp"
#elif FENCED_BRIDGE == 2
#include "v41_index_score_io.cpp"
#elif FENCED_BRIDGE == 3
#include "v41_compressor_io.cpp"
#elif FENCED_BRIDGE == 4
#include "v41_index_keys_io.cpp"
#elif FENCED_BRIDGE == 5
#include "v41_index_top_io.cpp"
#elif FENCED_BRIDGE == 6
#include "v41_index_blocks_io.cpp"
#elif FENCED_BRIDGE == 7
#include "v41_hyper_streams_io.cpp"
#elif FENCED_BRIDGE == 8
#include "v41_greedy_io.cpp"
#elif FENCED_BRIDGE == 9
#include "v41_draft_fold_io.cpp"
#elif FENCED_BRIDGE == 10
#include "v41_chunk_index_products_io.cpp"
#elif FENCED_BRIDGE == 11
#include "v41_hyper_gates_io.cpp"
#elif FENCED_BRIDGE == 12
#include "v41_chunk_gates_pack_io.cpp"
#elif FENCED_BRIDGE == 13
#include "v41_chunk_gates_product_io.cpp"
#elif FENCED_BRIDGE == 14
#include "v41_expert_router_io.cpp"
#else
#error "unexpected scalar reader"
#endif

#if (FENCED_BRIDGE==5 || FENCED_BRIDGE==6) && !defined(RAPIDTT_QUARTER)
#undef kernel_main
void kernel_main() {
    bool live;
    if constexpr (GRAPH_SIDE==0) {
        cb_reserve_back(8,1);cb_reserve_back(9,1);
        const uint32_t a=get_write_ptr(8);
#ifndef RAPIDTT_CHUNK_LAST
#define RAPIDTT_CHUNK_LAST 31
#endif
        uint32_t last = RAPIDTT_CHUNK_LAST;
#ifdef RAPIDTT_TREE_FUSED
        last += graph_arg(6);
#endif
        noc_async_read(graph_mem(0,1024).get_noc_addr(last),a,64);
        noc_async_read_barrier();invalidate_l1_cache();
        auto* meta=reinterpret_cast<volatile uint32_t*>(a);
#ifdef RAPIDTT_TREE_FUSED
#ifdef RAPIDTT_TREE_BLOCKS
        constexpr uint32_t mode=2;
#else
        constexpr uint32_t mode=0;
#endif
#elif FENCED_BRIDGE==5 && defined(RAPIDTT_TREE_SHORT_L1) && defined(RAPIDTT_TREE_SUBSET)
        constexpr uint32_t mode=1;
#elif FENCED_BRIDGE==5
        const uint32_t mode=graph_arg(4+(leaf && keys)+mapped
#ifdef RAPIDTT_TREE_JOIN
                                      +1
#endif
        );
#else
        const uint32_t mode=2;
#endif
        live=fenced_live(meta,RAPIDTT_ATTN_PREFIX,mode);
        meta[0]=live;*reinterpret_cast<volatile uint32_t*>(get_write_ptr(9))=live;
        cb_push_back(8,1);cb_push_back(9,1);
    } else {
        cb_wait_front(8,1);
#ifdef RAPIDTT_PAGED_KV
        invalidate_l1_cache();
#endif
        live=*reinterpret_cast<const volatile uint32_t*>(get_read_ptr(8));
        cb_pop_front(8,1);
    }
    if (live) fenced_live_body();
}
#endif
