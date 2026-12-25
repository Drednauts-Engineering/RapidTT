#ifdef RAPIDTT_DSA_Q_FAST
#include "v41_graph.hpp"
#include "v41_compressor.hpp"
#ifdef RAPIDTT_INDEX_FIRST
#include "v41_index_gate.hpp"
#endif

// The queries of the index: reads and writes.
// - A core has groups of heads behind each other, as the compute kernel has. So it mostly stays in a row, and needs new angles for one task in five.
// - They are copied while the queries are on their way.
// - Two results of CB 16 are on their way to DRAM.
namespace {
inline void interleave_and_cache(uint32_t* __restrict dst, uint32_t* __restrict cache,
                                 const uint32_t* __restrict src) {
#pragma GCC unroll 4
    for (uint32_t i = 0; i < 32u; i += 4u) {
        const uint32_t c0 = src[i + 0u], s0 = src[i + 32u];
        const uint32_t c1 = src[i + 1u], s1 = src[i + 33u];
        const uint32_t c2 = src[i + 2u], s2 = src[i + 34u];
        const uint32_t c3 = src[i + 3u], s3 = src[i + 35u];
        dst[2u * i + 0u] = cache[2u * i + 0u] = c0;
        dst[2u * i + 1u] = cache[2u * i + 1u] = s0;
        dst[2u * i + 2u] = cache[2u * i + 2u] = c1;
        dst[2u * i + 3u] = cache[2u * i + 3u] = s1;
        dst[2u * i + 4u] = cache[2u * i + 4u] = c2;
        dst[2u * i + 5u] = cache[2u * i + 5u] = s2;
        dst[2u * i + 6u] = cache[2u * i + 6u] = c3;
        dst[2u * i + 7u] = cache[2u * i + 7u] = s3;
    }
}
}  // namespace

void kernel_main() {
    using namespace dsa_entry;
#ifdef RAPIDTT_INDEX_FIRST
    if (!index_query_live<GRAPH_SIDE>(graph_mem(0, 1024), graph_tasks() * heads / 32u)) return;
#endif
    const uint32_t g_first = graph_first();
    const uint32_t g_tasks = graph_tasks();
    const uint32_t g_stride = graph_stride();
    const uint32_t q = g_tasks / g_stride;
    const uint32_t rem = g_tasks % g_stride;
    const uint32_t my_tasks = q + (g_first < rem ? 1u : 0u);
    const uint32_t task_start = g_first * q + (g_first < rem ? g_first : rem);
    const uint32_t task_end = task_start + my_tasks;

    if constexpr (!GRAPH_SIDE) {
        const auto ctrl = graph_mem(0, 1024);
        const auto src = graph_mem(1, 4096 * 4);
        uint32_t prev_row = ~0u;
        uint32_t cached_phase[64];
        for (uint32_t task = task_start; task < task_end; ++task) {
            const uint32_t first = task * heads;
            const uint32_t row = first >> 5u;
            cb_reserve_back(0, 1);
            const uint32_t base = get_write_ptr(0);
            noc_async_read(src.get_noc_addr(row, (first & 31u) * 512u), base, heads * 512u);
            uint32_t* dst_p = reinterpret_cast<uint32_t*>(base + phase_at * 4u);
            if (row != prev_row) {
                noc_async_read(ctrl.get_noc_addr(row, 80u * 4u), base + (phase_at + 64u) * 4u, 256u);
                noc_async_read_barrier();
                invalidate_l1_cache();
                const uint32_t* src_p = reinterpret_cast<const uint32_t*>(base + (phase_at + 64u) * 4u);
                interleave_and_cache(dst_p, cached_phase, src_p);
                asm volatile("" ::: "memory");
                settle(base + (phase_at + 63u) * 4u);
                prev_row = row;
            } else {
#pragma GCC unroll 4
                for (uint32_t i = 0; i < 64u; i += 4u) {
                    dst_p[i + 0u] = cached_phase[i + 0u];
                    dst_p[i + 1u] = cached_phase[i + 1u];
                    dst_p[i + 2u] = cached_phase[i + 2u];
                    dst_p[i + 3u] = cached_phase[i + 3u];
                }
                asm volatile("" ::: "memory");
                noc_async_read_barrier();
            }
            cb_push_back(0, 1);
        }
    } else {
        const auto dst = graph_mem(2, 512);
        uint32_t idx = 0u;
        for (uint32_t task = task_start; task < task_end; ++task) {
            const uint32_t first = task * heads;
            if (idx == 0u) {
                cb_wait_front(16, 1);
            } else {
                cb_wait_front(16, 2);
                noc_async_write_barrier();
                cb_pop_front(16, 1);
            }
            const uint32_t base = get_read_ptr(16);
            for (uint32_t h = 0u; h < heads; ++h)
                noc_async_write(base + h * 512u, dst.get_noc_addr(first + h), 512u);
            ++idx;
        }
        if (idx > 0u) {
            noc_async_write_barrier();
            cb_pop_front(16, 1);
        }
    }
}
#else
#include "v41_graph.hpp"
#include "v41_compressor.hpp"
#ifdef RAPIDTT_INDEX_FIRST
#include "v41_index_gate.hpp"
#endif

void kernel_main() {
    using namespace dsa_entry;
#ifdef RAPIDTT_INDEX_FIRST
    if (!index_query_live<GRAPH_SIDE>(graph_mem(0, 1024), graph_tasks()*heads/32)) return;
#endif
    for (uint32_t task = graph_first(); task < graph_tasks(); task += graph_stride()) {
        const uint32_t first = task*heads;
        if constexpr (!GRAPH_SIDE) {
            const auto ctrl = graph_mem(0, 1024);
            const auto src = graph_mem(1, 4096*4);
            const uint32_t row = first/32;
            cb_reserve_back(0, 1);
            const uint32_t base = get_write_ptr(0);
            noc_async_read(src.get_noc_addr(row, first%32*512), base, heads*512);
            noc_async_read(ctrl.get_noc_addr(row, 80*4), base+(phase_at+64)*4, 256);
            noc_async_read_barrier();
            auto* phase = reinterpret_cast<volatile uint32_t*>(base+phase_at*4);
            interleave(phase, phase+64);
            settle(base+(phase_at+63)*4);
            cb_push_back(0, 1);
        } else {
            const auto dst = graph_mem(2, 512);
            cb_wait_front(16, 1);
            const uint32_t base = get_read_ptr(16);
            for (uint32_t h = 0; h < heads; ++h)
                noc_async_write(base+h*512, dst.get_noc_addr(first+h), 512);
            noc_async_write_barrier();
            cb_pop_front(16, 1);
        }
    }
}
#endif
