#include "nn_lookup_records.hpp"
#include "nn_lookup_chunk_io.hpp"
#include "nn_lookup_facts.hpp"

// On NoC 0: the projections from GDDR, and all that goes there. On NoC 1: the scales and the turns.
using namespace lookup;

namespace {
// A later step can go on behind any of the last rows, so the ring gets the projections of 64.
inline void keep_parts(const Chunk& chunk, uint32_t block, uint32_t from) {
    const uint32_t turns = get_write_ptr(cb_room), numbers = turns+16*32;
    if (32*block+31+ring >= chunk.n) take_numbers(chunk, block, numbers);
    for (uint32_t r = 0; r < 32; ++r) {
        const uint32_t row = 32*block+r, position = chunk.start+row;
        if (row >= chunk.n || row+ring < chunk.n) continue;
        const uint64_t to = nn::page(get_common_arg_val<uint32_t>(4), ring_page, chunk.slot*ring+position%ring);
        for (uint32_t h = 0; h < 2*key_tiles; ++h) noc_async_write_one_packet(from+h/2*bf16+half(32, r, h%2, 32), to+32*h, 32);
        const Turn mine = turn_of(chunk, block, r, numbers);
        nn::words(turns+16*r)[0] = mine.time, nn::words(turns+16*r)[1] = mine.row, nn::words(turns+16*r)[2] = mine.column;
        nn::settle(turns+16*r+8);
        noc_async_write_one_packet(turns+16*r, to+32*2*key_tiles, 12);
    }
    noc_async_writes_flushed();
}

// The keys of n groups. In the tiles they stand where they stand in the page.
inline void keep_keys(uint32_t page_number, uint32_t group, uint32_t n) {
    const uint32_t from = get_read_ptr(cb_key);
    const uint64_t to = nn::page(get_common_arg_val<uint32_t>(6), key_page, (page_number*groups_in_page+group%groups_in_page)/32);
    if (n == 32) return noc_async_write(from, to, key_page);
    for (uint32_t h = 0; h < 2*key_tiles; ++h)
        for (uint32_t done = 0; done < n; done += 16) {     // More rows are not beside each other in a tile.
            const uint32_t some = least<uint32_t>(16, n-done), row = group%32+done;
            const uint32_t exponents = h/2*1088+half(32, row, h%2, 1), numbers = h/2*1088+64+half(32, row, h%2, 16);
            noc_async_write_one_packet(from+exponents, to+exponents, some);
            noc_async_write_one_packet(from+numbers, to+numbers, 16*some);
        }
}

}  // namespace

void kernel_main() {
    const uint32_t me = nn::me();
    const Chunk chunk;
    const uint32_t blocks = (chunk.n+31)/32;
    if (NN_VALUES) {
        if (NN_NORM && me < blocks*kv) {
            take_scales(cb_scale, 2);
            for (uint32_t i = me; i < blocks*kv; i += cores) take_turns(cb_turns, cb_scratch, chunk, i/kv);
        }
        if (cores-1-me < blocks) {
            take_scales(cb_key_scale, 0);
            if (NN_NORM)
                for (uint32_t b = cores-1-me; b < blocks; b += cores) take_turns(cb_key_turns, cb_scratch, chunk, b);
        }
        return;
    }
    const auto numbers = nn::words(get_common_arg_val<uint32_t>(2))+chunk.slot*256;
    for (uint32_t i = me; i < blocks*kv; i += cores) {
        const uint32_t b = i/kv, v = i%kv, first = (chunk.start+32*b)/every, n = (least<uint32_t>(32, chunk.n-32*b)+every-1)/every;
        take_projections(cb_raw, b, NN_AT_KV+v*2*tiles, 2*tiles);
        for (uint32_t plane = 0; plane < 2; ++plane) {
            cb_wait_front(cb_packed, tiles);
            store(n, get_write_ptr(cb_room), get_read_ptr(cb_packed),
                  [&](uint32_t j) { return record_at(get_common_arg_val<uint32_t>(7+plane), numbers, first+j, v); });
            cb_pop_front(cb_packed, tiles);
        }
    }
    for (uint32_t b = cores-1-me; b < blocks; b += cores) {
        const uint32_t position = chunk.start+32*b, n = keys_of(least<uint32_t>(32, chunk.n-32*b));
        const uint32_t parts = take_projections(cb_part, b, NN_AT_IK, key_tiles);
        if (every > 1) keep_parts(chunk, b, parts);
        cb_wait_front(cb_key, key_tiles);
        if (n) keep_keys(numbers[position/page], position/every, n);
        noc_async_writes_flushed();
        cb_pop_front(cb_key, key_tiles);
    }
    noc_async_write_barrier();
}
