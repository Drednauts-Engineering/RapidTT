#include "nn_experts_pages.hpp"
#include "nn_experts_spread.hpp"

// The end of a chunk of the experts (nn/moe.py): the rows that they give for the pairs are added up, in the order of the pairs of a row.
// Core number t has `mine` rows from t*mine on, of a part of the chunk. The first mover reads the rows, NN_AHEAD at a time, and the second one writes the
// tiles of y. An expert in NN_SLICES slices gives as many rows for a pair, NN_COUNT apart.
namespace {
constexpr uint32_t many = NN_MANY, width = NN_WIDTH, bytes = 64*width, some = many*width/8;     // rows for one of y, tiles, bytes of a row
constexpr uint32_t mine = NN_ROWS/NN_WORKERS, none = 0xffffffff, slices = NN_SLICES;
constexpr uint32_t cb_parts = 0, cb_rows = 1, cb_lines = 2, cb_counts = 3, cb_sums = 16, cb_tiles = 17;

void read(uint32_t t) {
    const uint32_t lines = get_common_arg_val<uint32_t>(0), results = get_common_arg_val<uint32_t>(1), first = get_common_arg_val<uint32_t>(3)+mine*t;
    const uint32_t line = get_write_ptr(cb_lines), base = get_write_ptr(cb_parts);
    for (uint32_t r = 0; r < mine; ++r) noc_async_read_one_packet(near::page(lines, 64, first+r), line+64*r, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const auto counts = nn::words(get_write_ptr(cb_counts));            // of the rows for a row of y on this card
    for (uint32_t r = 0; r < mine; ++r) {
        uint32_t n = 0;
        while (n < many/slices && nn::words(line+64*r)[n] != none) ++n;
        counts[r] = n*slices;
    }
    nn::settle(counts+mine-1);
    cb_push_back(cb_counts, 1);
    for (uint32_t asked = 0, got = 0; got < mine;) {
        if (asked < mine && asked-got < NN_AHEAD && cb_pages_reservable_at_back(cb_parts, (asked-got+1)*some)) {
            const auto of = nn::words(line+64*asked);
            const uint32_t to = base+asked % NN_AHEAD*many*bytes;
            noc_async_read_set_trid(1+asked % NN_AHEAD);
            for (uint32_t k = 0; k < counts[asked]; ++k)
                noc_async_read_one_packet(nn::page(results, bytes, of[k/slices]+k%slices*NN_COUNT), to+k*bytes, bytes);
            ++asked;
        } else if (got < asked && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
                   ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1+got % NN_AHEAD)) {
            cb_push_back(cb_parts, some);
            ++got;
        }
    }
    noc_async_read_set_trid(0);
}
}  // namespace

void kernel_main() {
    const uint32_t t = spread::number();
    if constexpr (noc_index == 0) {
        read(t);
    } else {
        const uint32_t y = get_common_arg_val<uint32_t>(2);
        for (uint32_t r = 0; r < mine/32; ++r) {
            cb_wait_front(cb_sums, 4*width);            // 32 rows. They stand there as the tilizer takes them, in a buffer of its own
            cb_reserve_back(cb_rows, width);
            cb_push_back(cb_rows, width);
            cb_wait_front(cb_tiles, width);
            const uint32_t from = get_read_ptr(cb_tiles);
            for (uint32_t c = 0; c < width; ++c) noc_async_write_one_packet(from+NN_TILE*c, nn::page(y, NN_TILE, (t*mine/32+r)*width+c), NN_TILE);
            noc_async_write_barrier();
            cb_pop_front(cb_sums, 4*width);
            cb_pop_front(cb_tiles, width);
        }
    }
}
