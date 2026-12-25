#include "v41_line_buffer.hpp"
#include "v41_expert_fetch_ask.hpp"

// Asks the borrowed cores for a lot of experts (chunk_expert_fetch.py), and is through: they bring them beside the programs that follow. On one core.
//
// Tensors: the lists, a page of records for each lot, and the tickets, a page for each turn. Arguments: the lot, how many records it has, the
// ticket, the queue, the places of the borrowed cores. The ticket says to v41_chunk_expert_wait.cpp: {the number behind the last record, whether it is one, the lot,
// counted from 1}.
void kernel_main() {
    const uint32_t lot = graph_arg(2), count = graph_arg(3), line = reinterpret_cast<uintptr_t>(route_buf()), list = line+64;
    const aside::Bringers bringers(graph_arg(5), ASIDE_CORES, line, [](uint32_t k) { return graph_arg(6+k); });
    noc_async_read(graph_mem(0, ASIDE_LIST).get_noc_addr(lot), list, (count*sizeof(aside::Record)+63) & ~63u);
    const uint32_t first = bringers.posted();
    const bool room = bringers.wait(first+count-aside::RECORDS);
    if (room) bringers.post(list, first, count);
    auto* const ticket = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(line);
    ticket[0] = first+count;
    ticket[1] = room;
    ticket[2] = lot+1;
    noc_async_write(line, graph_mem(1, 64).get_noc_addr(graph_arg(4)), 64);
    noc_async_write_barrier();
}
