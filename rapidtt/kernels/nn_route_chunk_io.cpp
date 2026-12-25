#include "nn_io.hpp"
#include "nn_route_chunk.hpp"
#include "nn_route_chunk_choose.hpp"

// A core with some rows of the chunk. The first mover reads x, the second one gets the matrix. Then both choose, and write what was chosen.
using namespace route;

namespace {
constexpr uint32_t side = NN_SIDE;

// 8 inputs of all rows at a time: the FPU begins with the first ones while the others are on their way.
inline void read(uint32_t t) {
    constexpr uint32_t parts = inputs/page, ids = 8, bytes = NN_TILE;     // of x, in BF16 or BFP8
    const uint32_t x = get_common_arg_val<uint32_t>(0), to = get_write_ptr(cb_x);
    for (uint32_t asked = 0, got = 0; got < parts;) {
        if (asked < parts && asked-got < ids) {
            noc_async_read_set_trid(1+asked % ids);
            for (uint32_t lap = 0; lap < laps; ++lap)
                for (uint32_t k = 0; k < page; ++k)
                    noc_async_read_one_packet(nn::page(x, bytes, (t*laps+lap)*inputs+asked*page+k), to+((asked*laps+lap)*page+k)*bytes, bytes);
            ++asked;
        } else if (noc_cmd_buf_ready(noc_index, read_cmd_buf) && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1+got % ids)) {
            cb_push_back(cb_x, laps*page);
            ++got;
        }
    }
    noc_async_read_set_trid(0);
}

// The blocks of the matrix, as the source sends them. Every place of a block has a flag of its own at the source: all cores have to have
// room there, and a sum over the places would not tell that.
inline void receive() {
    const uint32_t there = get_semaphore(THERE);
    uint32_t blocks = 0;
    for (uint32_t c = 0; c < all; c += wide) for_blocks(c, [&](uint32_t, uint32_t, uint32_t) { ++blocks; });
    for (uint32_t asked = 0, got = 0; got < blocks;) {
        invalidate_l1_cache();
        if (asked < blocks && asked-got < depth && cb_pages_reservable_at_back(cb_matrix, (asked-got+1)*block)) {
            nn::raise(source, get_semaphore(ROOM+asked % depth));
            ++asked;
        }
        if (static_cast<int32_t>(*nn::words(there)-got) > 0) {
            cb_push_back(cb_matrix, block);
            ++got;
        }
    }
}
}  // namespace

void kernel_main() {
    nn::mark(0);
    invalidate_l1_cache();
    const uint32_t t = spread::number(), done = get_write_ptr(cb_done);
    if constexpr (side == 0) {
        for (uint32_t p = 0; p < processors; ++p) nn::words(done)[p] = 0;       // long before anybody has chosen
        if constexpr (NN_BIAS) {
            const uint32_t bias = get_common_arg_val<uint32_t>(2);
            for (uint32_t c = 0; c < columns; ++c) noc_async_read_one_packet(nn::page(bias, 4096, c), get_write_ptr(cb_bias)+c*4096, 4096);
            noc_async_read_barrier();
            cb_push_back(cb_bias, columns);
        }
        read(t);
    } else {
        receive();
    }
    nn::mark(1);

    cb_wait_front(cb_scores, step*columns*laps);
    nn::mark(2);
    invalidate_l1_cache();
    const uint32_t out = get_write_ptr(cb_out);
    choose_mine({get_read_ptr(cb_scores), get_read_ptr(cb_logits), get_write_ptr(cb_values), out, done}, side);
    nn::mark(3);
    if constexpr (side == 0) {
        for (uint32_t p = 0; p < processors; ++p) nn::until(nn::words(done)+p, 1);
        cb_push_back(cb_values, laps);
    }

    cb_wait_front(cb_shares, laps);
    if constexpr (NN_SHARED) cb_wait_front(cb_gate, laps);
    nn::mark(4);
    invalidate_l1_cache();
    const auto shares = nn::words(get_read_ptr(cb_shares)), gate = nn::words(NN_SHARED ? get_read_ptr(cb_gate) : 0);
    constexpr uint32_t first = side*mine/2, last = first+mine/2;            // each mover has half of the rows
    for (uint32_t r = first; r < last; ++r) {
        const uint32_t from = r/32*1024+word_of(r % 32, 0);
        const auto to = nn::words(out+r*choice_bytes);
        for (uint32_t k = 0; k < chosen; ++k) to[k] = shares[from+k];
        if constexpr (NN_SHARED) to[gate_at/4] = gate[from];
        nn::settle(to+(NN_SHARED ? gate_at/4 : chosen-1));
    }
    // The first one writes for both. What NoC 1 writes to the GDDR can get lost (docs/engine.md, 5).
    if constexpr (side == 1) cb_push_back(cb_out, 1);
    else cb_wait_front(cb_out, 1);
    for (uint32_t r = 0, n; side == 0 && r < mine; r += n) {
        const uint32_t row = mine*t+r, at = row % together;
        n = least(together-at, mine-r);
        noc_async_write_one_packet(out+r*choice_bytes, nn::page(get_common_arg_val<uint32_t>(3), 4096, row/together, at*choice_bytes), n*choice_bytes);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    nn::mark(5);
}
