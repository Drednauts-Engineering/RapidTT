#include "v41_graph.hpp"

#ifndef __riscv
#ifndef noc_async_read_one_packet
#define noc_async_read_one_packet noc_async_read
#endif
#ifndef noc_async_write_one_packet
#define noc_async_write_one_packet noc_async_write
#endif
#endif

// O_b consumes both K halves, in order. At B1 a whole half is a single
// row-major page, otherwise middle pages already have the pitch of a transfer.
void kernel_main() {
    const uint32_t buf = get_write_ptr(GRAPH_SIDE);
    const uint32_t src_pitch = graph_arg(3), dst_pitch = graph_arg(4);
    const uint32_t half = graph_tasks() / 2;
    const auto s0 = graph_mem(0, src_pitch);
    const auto s1 = graph_mem(1, src_pitch);
    const auto dst = graph_mem(2, dst_pitch);
    if (src_pitch == 2048u && dst_pitch == 2048u) {
        for (uint32_t t = graph_first(); t < graph_tasks(); t += graph_stride()) {
            const uint64_t from = t < half ? s0.get_noc_addr(t) : s1.get_noc_addr(t - half);
            noc_async_read_one_packet(from, buf, 2048);
            noc_async_read_barrier();
            noc_async_write_one_packet(buf, dst.get_noc_addr(t), 2048);
            noc_async_write_barrier();
        }
    } else {
        for (uint32_t t = graph_first(); t < graph_tasks(); t += graph_stride()) {
            const uint32_t idx = t < half ? t : t - half;
            const uint32_t i = idx * 2048u, j = t * 2048u;
            const uint64_t from = (t < half ? s0 : s1).get_noc_addr(i / src_pitch, i % src_pitch);
            noc_async_read_one_packet(from, buf, 2048);
            noc_async_read_barrier();
            noc_async_write_one_packet(buf, dst.get_noc_addr(j / dst_pitch, j % dst_pitch), 2048);
            noc_async_write_barrier();
        }
    }
}
