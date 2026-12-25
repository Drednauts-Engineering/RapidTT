#include "v41_line_buffer.hpp"
#include "v41_expert_fetch_ask.hpp"

// Waits until a lot of experts is in its homes (chunk_expert_fetch.py). On one core: nothing else of the queue runs meanwhile. If the ticket is that of another
// lot nobody has asked for this one: the homes have the experts of another layer, and that is an error, too.
//
// Tensors: the tickets of v41_chunk_expert_ask.cpp, and a page for the host, which is no longer 0 if they did not all come. Arguments: the ticket, the lot, the
// queue, the places of the borrowed cores.
void kernel_main() {
    const uint32_t line = reinterpret_cast<uintptr_t>(route_buf());
    const aside::Bringers bringers(graph_arg(4), ASIDE_CORES, line, [](uint32_t k) { return graph_arg(5+k); });
    noc_async_read(graph_mem(0, 64).get_noc_addr(graph_arg(2)), line, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    auto* const words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(line);
    if (words[1] && words[2] == graph_arg(3)+1 && bringers.wait(words[0])) return;
    words[0] = 1;
    noc_async_write(line, graph_mem(1, 64).get_noc_addr(0), 64);
    noc_async_write_barrier();
}
