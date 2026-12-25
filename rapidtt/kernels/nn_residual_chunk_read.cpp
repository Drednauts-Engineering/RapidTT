#include "nn_io.hpp"
#include "nn_residual_chunk.hpp"

// On NoC 0: y from GDDR, row after row. Common arguments: all of its terms.
using namespace chunk;

void kernel_main() {
    constexpr uint32_t batch = 6, ahead = 6;                // tiles that come together, and how many times that is on its way
    const Mine mine(nn::me());
    const uint32_t to = get_write_ptr(cb_y), all = mine.rows*mine.tiles;
    uint32_t asked = 0, there = 0;                          // tiles
    const auto step = [&](uint32_t from) { return all-from < batch ? all-from : batch; };
    while (there < all) {
        for (uint32_t n; asked < all && asked < there+ahead*batch; asked += n) {
            n = step(asked);
            noc_async_read_set_trid(1+asked/batch%ahead);
            for (uint32_t i = asked; i < asked+n; ++i) {
                const uint32_t page = (mine.row+i/mine.tiles*groups)*columns+mine.first+i%mine.tiles;
                for (uint32_t k = 0; k < terms; ++k)
                    noc_async_read_one_packet(nn::page(get_common_arg_val<uint32_t>(k), of_y, page), to+(i*terms+k)*of_y, of_y);
            }
        }
        const uint32_t n = step(there);
        noc_async_read_barrier_with_trid(1+there/batch%ahead);
        cb_push_back(cb_y, n*terms);
        there += n;
    }
    noc_async_read_set_trid(0);
}
