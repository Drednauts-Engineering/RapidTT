// The rowmap writer on spare workers of the v41_chunk_expert_lists program. The dispatch
// (EXPERTS_DEFER_ROWMAP) published its final inverse map (6 words per row, 2 KiB pages); each worker
// expands rows [r0, r1) into the same 64-B lines v41_chunk_expert_jobs writes otherwise:
// [6*(r%32)+i or ~0] x6, [pos or 0] x6, 0 x4. Args: inverse, rowmap, batch, r0, r1 (multiples of 64).
#include "v41_line_buffer.hpp"  // v41_graph.hpp + a 64-B aligned scratch base (BH DRAM DMA needs equal offsets mod 64)

void kernel_main() {
    const uint32_t r0 = graph_arg(3), r1 = graph_arg(4);
    if (r0 >= r1 || r0%64 || r1%64 || r1 > graph_arg(2)) return;
    const auto inv = graph_mem(0, 2048);
    const auto rowmap = graph_mem(1, 64);
    auto* buf = route_buf();
    const uintptr_t base = reinterpret_cast<uintptr_t>(buf);
    const uint32_t w0 = 6*r0, w1 = 6*r1, p0 = w0/512, p1 = (w1+511)/512;
    for (uint32_t p = p0; p < p1; ++p) noc_async_read(inv.get_noc_addr(p), base+(p-p0)*2048, 2048);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const auto* inverse = reinterpret_cast<const volatile uint32_t*>(buf)+(w0-p0*512);
    auto* ring = buf+(p1-p0)*512;
    bool banked = true;
    for (uint32_t b = 0; b < 8; ++b)
        for (uint32_t k = 1; k < 8; ++k)
            banked &= rowmap.get_noc_addr(b+8*k) == rowmap.get_noc_addr(b)+64*k;
    for (uint32_t r = r0; r < r1; ++r) {
        auto* line = ring+(banked ? (r%8)*8+(r%64)/8 : r%64)*16;
        for (uint32_t i = 0; i < 6; ++i) {
            const uint32_t pos = inverse[6*(r-r0)+i];
            line[i] = pos < EXPERTS_TERMS ? 6*(r%32)+i : 0xffffffffu;
            line[i+6] = pos < EXPERTS_TERMS ? pos : 0;
        }
        for (uint32_t i = 12; i < 16; ++i) line[i] = 0;
        if (!banked)
            noc_async_write(reinterpret_cast<uintptr_t>(line), rowmap.get_noc_addr(r), 64);
        else if ((r&63) == 63)
            for (uint32_t b = 0; b < 8; ++b)
                noc_async_write(reinterpret_cast<uintptr_t>(ring+b*8*16), rowmap.get_noc_addr(r-63+b), 8*64);
        if ((r&63) == 63) noc_async_write_barrier();
    }
    noc_async_write_barrier();
}
