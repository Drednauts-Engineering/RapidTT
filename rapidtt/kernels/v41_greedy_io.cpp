#include "v41_graph.hpp"
#include "v41_greedy.hpp"

// Original ID of column 0 of the window source. A column-split head selects within its own
// columns and reports global IDs, so the per-card window tables merge in ascending ID order.
#ifndef SAMPLE_OFFSET
#define SAMPLE_OFFSET 0
#endif

// Cards that have a part of the vocabulary: each gives a table of 128 windows.
#ifndef SAMPLE_TABLES
#define SAMPLE_TABLES 4
#endif

void kernel_main() {
    using namespace sample;
#if defined(SAMPLE_QUAD)
    // SAMPLE_QUAD: the tables of the windows of all cards (pages of 2 KiB, 128 pairs for a row, tensors 0..3 in the order of the vocabulary) are one row of 4
    // KiB to merge. The IDs go to the tensor behind them.
    constexpr uint32_t tables = SAMPLE_TABLES;
    static_assert(merge && !check && parts == 128*tables && row_bytes == 1024*tables);
    const auto dst = graph_mem(tables, graph_tasks()*4);
#elif defined(SAMPLE_PAGED)
    // SAMPLE_PAGED: a card's part of the vocabulary, a row in a page (2) or in pages of 2 KiB behind each other (1). The table of its windows goes to pages of
    // 2 KiB.
    static_assert(!merge && !check && (SAMPLE_PAGED == 1 || SAMPLE_PAGED == 2));
    const auto src = graph_mem(0, SAMPLE_PAGED == 1 ? 2048 : width*4);
    const auto dst = graph_mem(1, 2048);
#else
    const auto src = graph_mem(0, merge ? row_bytes : width*4);
    const auto dst = graph_mem(1, !merge ? row_bytes : check ? 64 : graph_tasks()*4);
#endif
    for (uint32_t task = graph_first(); task < graph_tasks(); task += graph_stride()) {
        [[maybe_unused]] const uint32_t row = merge ? task : task/parts;
        const uint32_t part = task%parts;
        if constexpr (GRAPH_SIDE == 0) {
            // Round starts down and lengths up to DRAM lines. Adjacent windows
            // can overlap, but every repeated logit has the same original ID. The last ones end with the row.
            const uint32_t start = part*(width/16)/parts*16;
            [[maybe_unused]] const uint32_t base = merge ? 0 : start < width-span ? start : width-span;
            cb_reserve_back(0, 1);
#if defined(SAMPLE_QUAD)
            for (uint32_t i = 0; i < tables; ++i) {
                const uint32_t at = row*(row_bytes/tables);
                noc_async_read(graph_mem(i, 2048).get_noc_addr(at/2048, at%2048), get_write_ptr(0)+i*(row_bytes/tables),
                               row_bytes/tables);
            }
#elif defined(SAMPLE_PAGED)
            if constexpr (SAMPLE_PAGED == 1) {
                // Rows are contiguous at width*4 bytes. A window lies in one page of 2 KiB or in two, and in three if it is longer than a page (1x2). Each has a bank of its own.
                uint32_t at = row*width*4 + base*4, to = get_write_ptr(0);
                for (uint32_t left = span*4, n; left; left -= n, at += n, to += n) {
                    n = 2048 - at%2048 < left ? 2048 - at%2048 : left;
                    noc_async_read(src.get_noc_addr(at/2048, at%2048), to, n);
                }
            } else {
                noc_async_read(src.get_noc_addr(row, base*4), get_write_ptr(0), span*4);
            }
#else
            noc_async_read(src.get_noc_addr(row, base*4), get_write_ptr(0), merge ? row_bytes : span*4);
#endif
            if constexpr (!merge && !check) {
                cb_reserve_back(9, 1);
                auto* const id = reinterpret_cast<volatile uint32_t*>(get_write_ptr(9));
                *id = base + SAMPLE_OFFSET;
                // The push writes a register, which can overtake this word on its way to the L1. Once it can be read, it is there.
                [[maybe_unused]] const uint32_t there = *id;
#ifdef __riscv
                asm volatile("and x0, x0, %0" : : "r"(there) : "memory");
#endif
                cb_push_back(9, 1);
            }
            noc_async_read_barrier();
            cb_push_back(0, 1);
        } else {
            cb_wait_front(16, 1);
            const uint32_t addr = get_read_ptr(16);
            // Compute replicates the pair or ID across a line, so disjoint
            // sub-line writes can always match the target's low address bits.
            if constexpr (!merge) {
#if defined(SAMPLE_PAGED)
                const uint32_t at = row*row_bytes + part*8;
                noc_async_write(addr + part*8%64, dst.get_noc_addr(at/2048, at%2048), 8);
#else
                noc_async_write(addr + part*8%64, dst.get_noc_addr(row, part*8), 8);
#endif
            } else if constexpr (check) {
                noc_async_write(addr, dst.get_noc_addr(row), 64);
            } else {
                noc_async_write(addr + row*4%64, dst.get_noc_addr(0, row*4), 4);
            }
            noc_async_write_barrier();
            cb_pop_front(16, 1);
        }
    }
}
