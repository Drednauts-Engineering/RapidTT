#include "nn_experts_pages.hpp"
#include "nn_experts_spread.hpp"

// The input of a chunk of the experts (nn/moe.py), from tiles in the GDDR to rows in BF16 in the L1 of all cores, where nn_experts_chunk_io.cpp
// reads them. The cores that the tables of the chunk leave over do that meanwhile: number f of them takes every NN_MANY-th row of tiles from f on.
// One mover reads and the other one writes.
void kernel_main() {
    constexpr uint32_t width = NN_WIDTH, bytes = 64*width, high = NN_ROWS/32, cb_tiles = 0, cb_rows = 16;
    const uint32_t first = spread::number()-NN_FIRST, many = first < high ? (high-first+NN_MANY-1)/NN_MANY : 0;       // rows of tiles
    if constexpr (noc_index == 0) {
        constexpr uint32_t page = 8, parts = width/page, ids = 8;       // 8 tiles at a time
        const uint32_t x = get_common_arg_val<uint32_t>(0), base = get_write_ptr(cb_tiles);
        for (uint32_t asked = 0, got = 0; got < many*parts;) {
            if (asked < many*parts && asked-got < ids && cb_pages_reservable_at_back(cb_tiles, (asked-got+1)*page)) {
                const uint32_t from = (first+asked/parts*NN_MANY)*width+asked % parts*page, to = base+asked % (NN_AHEAD*parts)*page*NN_TILE;
                noc_async_read_set_trid(1+asked % ids);
                for (uint32_t k = 0; k < page; ++k) noc_async_read_one_packet(nn::page(x, NN_TILE, from+k), to+k*NN_TILE, NN_TILE);
                ++asked;
            } else if (got < asked && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
                       ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1+got % ids)) {
                cb_push_back(cb_tiles, page);
                ++got;
            }
        }
        noc_async_read_set_trid(0);
    } else {
        const uint32_t rows = get_common_arg_val<uint32_t>(1);
        for (uint32_t n = 0; n < many; ++n) {
            cb_wait_front(cb_rows, width);
            const uint32_t from = get_read_ptr(cb_rows);
            for (uint32_t r = 0; r < 32; ++r)
                noc_async_write_one_packet(from+r*bytes, near::page(rows, bytes, 32*(first+n*NN_MANY)+r), bytes);
            noc_async_writes_flushed();
            cb_pop_front(cb_rows, width);
        }
        noc_async_write_barrier();
    }
}
