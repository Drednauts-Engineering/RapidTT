#include "nn_io.hpp"
#include "nn_entry_chunk.hpp"

// On NoC 0: the scale, and then the rows of this core, block after block. Page (s tall+t) parts+c has the tile of row t, stream s and place c.
using namespace entry;

void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0), rows = get_arg_val<uint32_t>(1)-first, all = rows*blocks, self = nn::me();
    const auto buffer = [](uint32_t i) { return get_common_arg_val<uint32_t>(i); };
    for (uint32_t i = 0; i < scales; ++i) noc_async_read(nn::page(buffer(3), 4096, i), get_write_ptr(cb_scale)+4096*i, 4096);
    noc_async_read_barrier();
    cb_push_back(cb_scale, scales);

    const uint32_t h = get_write_ptr(cb_h), y = get_write_ptr(cb_y), y_tile = get_tile_size(cb_y), take = get_write_ptr(cb_take);
    uint32_t asked = 0, there = 0;
    while (there < all) {
        if (asked < all && asked-there < ahead && cb_pages_reservable_at_back(cb_h, (asked-there+1)*block*streams) &&
            cb_pages_reservable_at_back(cb_y, (asked-there+1)*block) && (asked%blocks || cb_pages_reservable_at_back(cb_take, pages))) {
            const uint32_t row = first+asked/blocks, place = asked%blocks*block, slot = asked%ahead;
            noc_async_read_set_trid(1+slot);
            if (place == 0) noc_async_read(nn::page(buffer(2), 4096, row), take+asked/blocks%2*4096, 4096);
            for (uint32_t i = 0; i < block; ++i) {              // every core begins at another bank
                const uint32_t c = (i+self)%block;
                for (uint32_t s = 0; s < streams; ++s)
                    noc_async_read(nn::page(buffer(0), 2048, (s*tall+row)*parts+place+c), h+2048*(streams*(slot*block+c)+s), 2048);
                noc_async_read(nn::page(buffer(1), y_tile, row*parts+place+c), y+y_tile*(slot*block+c), y_tile);
            }
            ++asked;
        }
        if (there < asked && noc_cmd_buf_ready(noc_index, read_cmd_buf) && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1+there%ahead)) {
            if (there%blocks == 0) cb_push_back(cb_take, pages);
            cb_push_back(cb_h, block*streams), cb_push_back(cb_y, block);
            ++there;
        }
    }
    noc_async_read_set_trid(0);
}
