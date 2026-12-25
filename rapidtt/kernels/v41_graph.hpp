#pragma once
#include "api/dataflow/dataflow_api.h"
#include "scalar.hpp"
#include "v41_settle.hpp"

// Dataflow programs share the first three runtime words and an interleaved
// DRAM accessor. Explicit page sizes allow each edge to keep its own layout.
#ifdef RAPIDTT_CHUNK_COMMON
#include "internal/firmware_common.h"
// Chunks: rectangles of 11 columns from the origin. If two attentions run beside each other, the 32 consumers and 23 providers are there again in the rows
// 5..9, with other pointers.
inline uint32_t graph_first() {
    const uint32_t id = 11u * get_absolute_logical_y() + get_absolute_logical_x();
#ifdef RAPIDTT_CHUNK_PAIR
    return id % 55u - 32u * CHUNK_DECODER;
#elif defined(RAPIDTT_CHUNK_OFFSET)
    return id + RAPIDTT_CHUNK_OFFSET;
#else
    return id;
#endif
}
inline uint32_t graph_stride() { return get_common_arg_val<uint32_t>(RAPIDTT_CHUNK_COMMON); }
inline uint32_t graph_tasks() { return get_common_arg_val<uint32_t>(RAPIDTT_CHUNK_COMMON+1); }
inline uint32_t graph_arg(uint32_t i) {
#ifdef RAPIDTT_CHUNK_PAIR
    if (get_absolute_logical_y() >= 5u) i += RAPIDTT_CHUNK_PAIR;
#endif
    return get_common_arg_val<uint32_t>(RAPIDTT_CHUNK_COMMON+2+i);
}
#else
inline uint32_t graph_first() { return get_arg_val<uint32_t>(0); }
inline uint32_t graph_stride() { return get_arg_val<uint32_t>(1); }
inline uint32_t graph_tasks() { return get_arg_val<uint32_t>(2); }
inline uint32_t graph_arg(uint32_t i) { return get_arg_val<uint32_t>(3+i); }
#endif
inline auto graph_addr(uint32_t base, uint32_t bytes) {
    constexpr auto args = TensorAccessorArgs<0>();
    return TensorAccessor(args, base, bytes);
}
inline auto graph_mem(uint32_t i, uint32_t bytes) { return graph_addr(graph_arg(i), bytes); }
inline uint32_t* graph_buf() { return reinterpret_cast<uint32_t*>(get_write_ptr(GRAPH_SIDE)); }
constexpr uint32_t graph_f(float x) { return __builtin_bit_cast(uint32_t, x); }
