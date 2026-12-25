#include "nn_attn_keep.hpp"
#include "nn_io.hpp"
#include "nn_past.hpp"

// On NoC 0: the projections from GDDR, and cos and sin of their rows. Common arguments: the table of the rows, the projections, in which tile columns
// the keys and the values begin, cos and sin of all rows, the factors of the keys.
using namespace keep;

void kernel_main() {
    constexpr uint32_t of_x = NN_BYTES_X;
    const uint32_t x = get_common_arg_val<uint32_t>(1);
    invalidate_l1_cache();
    const Share mine(nn::me(), nn::words(get_common_arg_val<uint32_t>(0))[0]);
    if (NN_BLOCK) {                                         // the second row of tiles, all of whose rows are the same. They stay
        for (uint32_t t = 0; t < 4; ++t) noc_async_read(nn::page(get_common_arg_val<uint32_t>(5), bf16, 4+t), get_write_ptr(cb_factors)+t*bf16, bf16);
        noc_async_read_barrier();
        cb_push_back(cb_factors, 4);
    }
    uint32_t last = ~0u;                                    // the row of tiles whose angles came last
    for (uint32_t n = mine.first; n < mine.end; ++n) {
        const Piece p(n);
        const uint32_t first = p.row*NN_COLUMNS+get_common_arg_val<uint32_t>(2+p.value)+4*p.head;
        const bool angles = turned && !p.value && p.row != last;
        cb_reserve_back(cb_x, 4);
        for (uint32_t t = 0; t < 4; ++t) noc_async_read(nn::page(x, of_x, first+t), get_write_ptr(cb_x)+t*of_x, of_x);
        if (angles) {
            cb_reserve_back(cb_turn, 4);
            for (uint32_t t = 0; t < 4; ++t)
                noc_async_read(past::page_l1(get_common_arg_val<uint32_t>(4), fp32, 4*p.row+t), get_write_ptr(cb_turn)+t*fp32, fp32);
            last = p.row;
        }
        noc_async_read_barrier();
        if (angles) cb_push_back(cb_turn, 4);
        cb_push_back(cb_x, 4);
    }
}
