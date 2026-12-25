#include "nn_rows.hpp"
#include "nn_entry.hpp"

// Hands the streams and the scale to the compute kernel, and puts the normed rows where the matrix reads them: each in the place of the row
// behind it, for a step behind the trunk. The row before the first one of a run stands in a ring in GDDR, which has the last 64 rows of every
// slot by position: a page for 32 columns, and in it the four streams of a row behind each other.
using namespace entry;

namespace {
constexpr uint32_t ring = 64, row_bytes = streams*rows::whole;
inline uint64_t kept(uint32_t slot, uint32_t position) {
    return nn::page(get_common_arg_val<uint32_t>(2), ring*row_bytes, slot*NN_PARTS+nn::me(), position%ring*row_bytes);
}
inline uint32_t out(uint32_t s) { return get_common_arg_val<uint32_t>(3+tile_of(s)); }
}  // namespace

void kernel_main() {
#if !NN_ALONE
    cb_push_back(cb_state, streams+1);
    cb_reserve_back(cb_scale, 1);
    noc_async_read(nn::page(get_common_arg_val<uint32_t>(1), 2048, nn::me()), get_write_ptr(cb_scale), 2048);
    noc_async_read_barrier();
    cb_push_back(cb_scale, 1);
#endif
#if NN_BEFORE
    invalidate_l1_cache();
    const auto table = nn::words(get_common_arg_val<uint32_t>(0));
    const auto position = table+NN_POSITION, slot = table+NN_SLOT, first = table+NN_FIRST;
    const uint32_t room = get_write_ptr(cb_room);
    const auto is_there = [&](uint32_t r) { return position[r] != rows::NONE && position[r]; };
    const auto from_ring = [&](uint32_t r) { return NN_ALONE || first[r] == r; };
    for (uint32_t r = 0; r < NN_ROWS; ++r)
        if (is_there(r) && from_ring(r)) noc_async_read(kept(slot[r], position[r]-1), room+r*row_bytes, row_bytes);
    noc_async_read_barrier();
    uint32_t mine[tiles] = {};
#if !NN_ALONE
    for (uint32_t i = 0; i < tiles; ++i) {
        cb_wait_front(cb_normed+i, 1);
        mine[i] = get_read_ptr(cb_normed+i);
    }
#endif
    invalidate_l1_cache();
    for (uint32_t s = 0; s < streams; ++s) {
        const uint32_t to = out(s), from = mine[tile_of(s)];
        for (uint32_t r = 0; r < height; ++r) {
            const uint32_t there = row_of(s, r);
            if (r >= NN_ROWS || !is_there(r)) {
                rows::clear(to, 32, there);
            } else if (from_ring(r)) {
                rows::put(to, 32, there, room+r*row_bytes+s*rows::whole);
            } else {
                rows::copy(to+rows::left(there, 32), from+rows::left(there-1, 32), rows::half);
                rows::copy(to+rows::left(there, 32)+rows::face(32), from+rows::left(there-1, 32)+rows::face(32), rows::half);
            }
        }
    }
#if !NN_ALONE
    for (uint32_t r = 0; r < NN_ROWS; ++r)
        if (position[r] != rows::NONE) {
            for (uint32_t s = 0; s < streams; ++s)
                rows::take(mine[tile_of(s)], 32, row_of(s, r), room+r*row_bytes+s*rows::whole);
            nn::settle(room+(r+1)*row_bytes-4);
            noc_async_write(room+r*row_bytes, kept(slot[r], position[r]), row_bytes);
        }
    noc_async_write_barrier();
#endif
#endif
}
