#include "v41_chunk_compute_fence.hpp"
#if (FENCED_BRIDGE==5 || FENCED_BRIDGE==6) && !defined(RAPIDTT_QUARTER)
#include "api/compute/compute_kernel_hw_startup.h"
// One extra header per worker, not one per invisible leaf task. The pinned
// selector kernels invoke startup exactly once before their first CB read.
#define compute_kernel_hw_startup(...) do { \
    compute_kernel_hw_startup(__VA_ARGS__); \
    cb_wait_front(9,1);const uint32_t fenced_run=read_tile_value(9,0,0); \
    cb_pop_front(9,1);if(!fenced_run)return; \
} while (false)
#endif
#if FENCED_BRIDGE == 0
#include "v41_attention_inputs_compute.cpp"
#elif FENCED_BRIDGE == 1
#include "v41_index_query_compute.cpp"
#elif FENCED_BRIDGE == 2
#include "v41_index_score_compute.cpp"
#elif FENCED_BRIDGE == 3
#include "v41_compressor_compute.cpp"
#elif FENCED_BRIDGE == 4
#include "v41_index_keys_compute.cpp"
#elif FENCED_BRIDGE == 5
#include "v41_index_top_compute.cpp"
#elif FENCED_BRIDGE == 6
#include "v41_index_blocks_compute.cpp"
#elif FENCED_BRIDGE == 7
#include "v41_hyper_streams_compute.cpp"
#elif FENCED_BRIDGE == 8
#include "v41_greedy_compute.cpp"
#elif FENCED_BRIDGE == 9
#include "v41_draft_fold_compute.cpp"
#elif FENCED_BRIDGE == 10
#include "v41_chunk_index_products_compute.cpp"
#else
#error "unexpected scalar reader"
#endif
