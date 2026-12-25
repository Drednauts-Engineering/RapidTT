#include "v41_graph.hpp"
#ifdef ARCH_BLACKHOLE
#include "internal/tt-1xx/cache.h"
#endif

// Both endpoints have the same page pitch, including linear TP wire pages.
// Controls use a single 1 KiB task per row. A missing previous link means
// that compressor reads the carry published by the preceding panel.
void kernel_main() {
    const uint32_t pitch = graph_arg(2), block = graph_arg(3);
    const uint32_t from = graph_arg(4), to = graph_arg(5);
    const auto src = graph_mem(0, pitch), dst = graph_mem(1, pitch);
    auto* buf = graph_buf();
    for (uint32_t i = graph_first(); i < graph_tasks(); i += graph_stride()) {
        const uint32_t page = i * block / pitch, off = i * block % pitch;
        noc_async_read(src.get_noc_addr(from + page, off), (uintptr_t)buf, block);
        noc_async_read_barrier();
#ifdef RAPIDTT_SLICE_CTRL
#ifdef ARCH_BLACKHOLE
        invalidate_l1_cache();
#endif
        for (uint32_t j = 2; j <= 3; ++j) {
            const uint32_t link = buf[j];
            buf[j] = link > from && link <= from + graph_tasks() ? link - from : 0u;
        }
#endif
        noc_async_write((uintptr_t)buf, dst.get_noc_addr(to + page, off), block);
        noc_async_write_barrier();
    }
}
