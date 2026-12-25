#include "v41_index_blocks.hpp"

void kernel_main() {
    using namespace index_blocks;
    constexpr bool sort_ids = RAPIDTT_BLOCK_SORT;
    constexpr uint32_t out_tiles = sort_ids ? 4 : 2;
#ifdef RAPIDTT_QUARTER
    static_assert(!sort_ids);
    constexpr uint32_t stride = score_pages/4, begin = RAPIDTT_QUARTER*stride*page;
#else
    constexpr uint32_t stride = score_pages, begin = 0;
#endif
    const auto ctrl = graph_mem(0, 1024);
    const auto out = graph_mem(sort_ids ? 5 : 2, page*4);
    uint32_t previous = ~0u, n = 0;
    for (uint32_t task = graph_first(); task < graph_tasks(); task += graph_stride()) {
        const uint32_t row = sort_ids ? task : task/stride;
        if constexpr (GRAPH_SIDE == 0) {
            cb_reserve_back(8, 1);
            cb_reserve_back(9, 1);
            if (row != previous) {
                n = live(ctrl, row, get_write_ptr(8));
                previous = row;
            }
            const uint32_t first = sort_ids ? 0 : begin+task%stride*page;
            const uint32_t left = first < n ? n-first : 0;
            *reinterpret_cast<volatile uint32_t*>(get_write_ptr(8)) = left;
            *reinterpret_cast<volatile uint32_t*>(get_write_ptr(9)) = left;
            settle(get_write_ptr(9));
            cb_push_back(8, 1);
            cb_push_back(9, 1);
            if (!left) continue;

            cb_reserve_back(0, 2);
            const uint32_t addr = get_write_ptr(0);
            if constexpr (sort_ids) {
                for (uint32_t i = 0; i < page/top; ++i) {
                    const auto ids = graph_mem(1+i, top*4);
                    noc_async_read(ids.get_noc_addr(row), addr+i*top*4, top*4);
                }
            } else {
                const auto scores = graph_mem(1, page*4);
                const uint32_t used = left < page ? left : page;
                noc_async_read(scores.get_noc_addr(task), addr, ((used+15)/16)*64);
            }
            noc_async_read_barrier();
            cb_push_back(0, 2);
        } else {
            cb_wait_front(8, 1);
            const uint32_t left = *reinterpret_cast<const volatile uint32_t*>(get_read_ptr(8));
            cb_pop_front(8, 1);
            if (!left) continue;
            cb_wait_front(16, out_tiles);
            const uint32_t addr = get_read_ptr(16);
            auto* tile = reinterpret_cast<uint32_t*>(addr);
            if constexpr (sort_ids) {
                // TopK-XL stacks the eight faces as 128 rows of 16 columns.
                // The SFPU gives the direction. The second half is DMA staging.
                const uint32_t reverse = tile[page];
                for (uint32_t rank = 0; rank < page; ++rank)
                    tile[page+rank] = tile[(rank%128*16 + rank/128) ^ reverse];
                noc_async_write(addr+page*4, out.get_noc_addr(row), page*4);
            } else {
                // One result at column 6 of each eight-word block. Compact in
                // place and publish a disjoint eighth of the maxima page.
                constexpr uint32_t count = page/width;
                for (uint32_t i = 0; i < count; ++i) tile[i] = tile[i*width+6];
                noc_async_write(addr, out.get_noc_addr(task/width, task%width*count*4), count*4);
            }
            noc_async_write_barrier();
            cb_pop_front(16, out_tiles);
        }
    }
}
