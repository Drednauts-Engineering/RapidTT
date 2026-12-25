#include "nn_io.hpp"
#include "nn_streams_chunk.hpp"

// The tiles of nn_streams_chunk.cpp. One mover reads them from GDDR on NoC 0, the other writes on NoC 1. The other way around all that is read would
// come through the two columns of the NoC where the GDDR is, and all that is written would go there.
using namespace streams;

namespace {
constexpr uint32_t line_tile[2] = {NN_LINE0, NN_LINE1};
constexpr uint32_t tile = 2048, face = 512, sums = 4096;                // bytes in BF16, and of a tile in FP32
constexpr uint32_t least(uint32_t a, uint32_t b) { return a < b ? a : b; }
// Tile c of row t of stream s
inline uint64_t place(uint32_t buffer, uint32_t s, uint32_t t, uint32_t c) { return nn::page(buffer, tile, (s*NN_TALL+t)*parts+c); }

// All cores write to GDDR on NoC 1. With replies such writes were lost, or stood still, so they go without (docs/engine.md, 5). The last bytes of the
// last tile for each bank go once more, with a reply (last). When these are there, so is all that this core has sent to the bank before.
inline void send(uint32_t from, uint64_t to, uint32_t size, bool last) {
    noc_async_write_one_packet<true, true>(from, to, size);
    if (last) noc_async_write_one_packet(from+size-16, to+size-16, 16);
}
static_assert(columns == nn::banks && parts % columns == 0);            // so the last tiles of as many columns are the last ones for all banks

// The sums of the squares of these columns go to all of the team, and theirs come here. There is room for two rows, and a flag for each: nobody can be
// further ahead, for the next row needs the sums of all others.
inline void exchange(uint32_t room, uint32_t turn) {
    const uint32_t me = nn::me(), team = me/split*split, flag = get_semaphore(turn%2);
    cb_wait_front(cb_squares, 1);
    for (uint32_t i = team; i < team+split; ++i)
        noc_async_write_one_packet(get_read_ptr(cb_squares), nn::at(i, room+(turn%2*split+me%split)*sums), sums);
    noc_async_write_barrier();
    for (uint32_t i = team; i < team+split; ++i) nn::raise(i, flag);
    cb_pop_front(cb_squares, 1);
    cb_reserve_back(cb_all, split);
    nn::until(nn::words(flag), (turn/2+1)*split);
    cb_push_back(cb_all, split);
}
}

void kernel_main() {
    nn::mark(0);
    const Share mine(nn::me());
    const uint32_t streams_at = get_common_arg_val<uint32_t>(0);
#if NN_WRITER
    uint32_t lines[2] = {}, group[2] = {};              // of `together` tiles of a line, in a buffer for NN_GROUPS
    for (uint32_t r = 0; r < reads; ++r) lines[r] = get_read_ptr(cb_lines+r);
    const uint32_t room = split > 1 && reads ? get_write_ptr(cb_all) : 0;               // the same address on all cores
    for (uint32_t turn = 0; turn < mine.tall; ++turn) {
        const uint32_t t = mine.row+turn;
        const bool ends = turn+1 == mine.tall;
        for (uint32_t c = 0; kept && c < mine.wide; c += columns) {
            cb_wait_front(cb_out, count*columns);
            uint32_t from = get_read_ptr(cb_out);
            for (uint32_t i = 0; i < columns; ++i)
                for (uint32_t s = 0; s < count; ++s, from += tile)
                    send(from, place(streams_at, s, t, mine.first+c+i), tile, !reads && ends && s+1 == count && c+columns == mine.wide);
            noc_async_posted_writes_flushed();
            noc_async_writes_flushed();
            cb_pop_front(cb_out, count*columns);
        }
        if (!turn) nn::mark(1);
        if constexpr (split > 1 && reads) exchange(room, turn);
        if (!turn) nn::mark(2);
        for (uint32_t r = 0; r < reads; ++r) {
            const uint32_t size = line_tile[r], to = get_common_arg_val<uint32_t>(1+r);
            for (uint32_t c = 0; c < mine.wide;) {
                cb_wait_front(cb_lines+r, together);
                uint32_t n = 0;
                do {
                    const uint32_t from = lines[r]+group[r]*together*size;
                    for (uint32_t i = 0; i < least(together, mine.wide-c); ++i)
                        send(from+i*size, nn::page(to, size, t*parts+mine.first+c+i), size, ends && r+1 == reads && c+i+columns >= mine.wide);
                    if (++group[r] == NN_GROUPS) group[r] = 0;
                    ++n, c += together;
                } while (c < mine.wide && n < NN_GROUPS && cb_pages_available_at_front(cb_lines+r, (n+1)*together));
                noc_async_posted_writes_flushed();
                noc_async_writes_flushed();
                cb_pop_front(cb_lines+r, n*together);
            }
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    nn::mark(4);
#else
    const uint32_t update = get_common_arg_val<uint32_t>(1);
    if (reads) {
        cb_reserve_back(cb_scales, reads*most);
        for (uint32_t r = 0; r < reads; ++r)
            for (uint32_t c = 0; c < mine.wide; ++c)
                noc_async_read(nn::page(get_common_arg_val<uint32_t>(2+r), face, mine.first+c), get_write_ptr(cb_scales)+(r*most+c)*face, face);
        noc_async_read_barrier();
        cb_push_back(cb_scales, reads*most);
    }
    nn::mark(1);
    // `ahead` parts of a row are on the way at a time, each with a transaction id of its own.
    constexpr uint32_t ahead = NN_AHEAD, some = given*columns;
    const uint32_t each = mine.wide/columns, all = mine.tall*each, room = get_write_ptr(cb_in);
    for (uint32_t asked = 0, there = 0; there < all;) {
        if (asked < all && asked-there < ahead && cb_pages_reservable_at_back(cb_in, (asked-there+1)*some)) {
            const uint32_t t = mine.row+asked/each, c = mine.first+asked%each*columns;
            uint32_t to = room+asked%ahead*some*tile;
            noc_async_read_set_trid(1+asked++%ahead);
            for (uint32_t i = 0; i < columns; ++i) {
                for (uint32_t s = 0; s+1 < given; ++s, to += tile) noc_async_read(place(streams_at, s, t, c+i), to, tile);
                noc_async_read(place(update, 0, t, c+i), to, tile);
                to += tile;
            }
        }
        if (there < asked && noc_cmd_buf_ready(noc_index, read_cmd_buf) && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1+there%ahead)) {
            cb_push_back(cb_in, some);
            ++there;
        }
    }
    noc_async_read_set_trid(0);
    nn::mark(4);
#endif
}
