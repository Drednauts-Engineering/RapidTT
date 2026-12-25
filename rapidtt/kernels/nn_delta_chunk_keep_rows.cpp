#include "nn_delta_chunk_io.hpp"

// What the core of a head that finishes its outputs writes to GDDR, on NoC 0: the outputs, and at the end the rows of the projections that the slot needs
// in its ring, wherever in the last tile of tokens it goes on: those of the tile, and the three before it. It puts them together while it waits for outputs.
// If this is the keeper, too, then its state.
using namespace delta;

void kernel_main() {
    const uint32_t head = get_arg_val<uint32_t>(0);
    const uint32_t out = get_common_arg_val<uint32_t>(1), conv = get_common_arg_val<uint32_t>(3);
    const auto table = nn::words(get_common_arg_val<uint32_t>(2));
    stamps(0);
    invalidate_l1_cache();
    const uint32_t n = table[0], slot = table[2], start = table[3], last = last_row(n), top = 32*last, first = last ? top-(taps-1) : 0;

    // The tiles of the last row, for each of them the last four rows of the tile before it, and the rows of the ring
    const uint32_t tiles = get_write_ptr(cb_wide), older = tiles+2048*mixed, raw = older+256*mixed, scratch = raw+(32+taps-1)*raw_bytes;
    for (uint32_t t = 0; t < mixed; ++t) {
        const uint32_t tile = source(head, t);
        noc_async_read(projection(last, tile), tiles+2048*t, 2048);
        if (last)
            for (uint32_t half = 0; half < 2; ++half) noc_async_read(projection(last-1, tile, within(28, half, 32)), older+256*t+128*half, 128);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    uint32_t r = first;
    const auto collect = [&] {                                  // row r
        const uint32_t row = raw+(r-first)*raw_bytes, each = r < top ? 256 : 2048;
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t from = r < top ? older+128*half+32*(r%32-28) : tiles+within(r%32, half, 32);
            for (uint32_t u = 0; u < updates; ++u)
                for (uint32_t t = 0; t < record; ++t) copy_half(from+each*(t < key ? t : t+u*(key+value)), row+64*(u*record+t)+32*half);
        }
        nn::settle(nn::words(row+raw_bytes)-1);
        ++r;
    };

    const Kept kept(get_common_arg_val<uint32_t>(4), slot, head, n);
    for (uint32_t row = 0; row <= last; ++row) {
        if (split == 1 && row == last) kept.state(start, 0, get_write_ptr(cb_some));
        uint32_t from = scratch;                                // where several blocks have the rows of a tile
        for (uint32_t b = 0; b < blocks_of(row, n); ++b) {
            while (r < n && !cb_pages_available_at_front(cb_result, value)) collect();
            cb_wait_front(cb_result, value);
            if (split == 1 && row == last) kept.errors(b, 0);
            if constexpr (split > 1)
                for (uint32_t k = 0; k < split; ++k) nn::raise(reader(head, k), get_semaphore(sem_free));
            if constexpr (blocks > 1) {
                for (uint32_t v = 0; v < value; ++v)
                    for (uint32_t half = 0; half < 2; ++half) {
                        const uint32_t at = 2048*v+within(b*tokens, half, 32);
                        noc_async_read(get_noc_addr(get_read_ptr(cb_result)+at), scratch+at, 32*tokens);
                    }
                noc_async_read_barrier();
                cb_pop_front(cb_result, value);
            } else {
                from = get_read_ptr(cb_result);
            }
        }
        const uint32_t size = get_tile_size(cb_result);
        // A given output column gets back to the same bank after this many rows. Ask for a reply on its last visit.
        constexpr uint32_t period = [] {
            uint32_t rows = 1;
            while (rows*heads*value%nn::banks) ++rows;
            return rows;
        }();
        const bool fence = row+period > last;
        for (uint32_t v = 0; v < value; ++v) {
            const uint64_t to = nn::page(out, size, (row*heads+head)*value+v);
            if (fence) noc_async_write(from+size*v, to, size);
            else post(from+size*v, to, size);
        }
        if (fence) noc_async_writes_flushed();
        else noc_async_posted_writes_flushed();
        if constexpr (blocks == 1) cb_pop_front(cb_result, value);
        stamp(1);
    }
    // Not before: these rows can take the places of those before the chunk, which the makers read. With the first outputs they have them.
    while (r < n) collect();
    for (r = first; r < n; ++r) {
        const uint64_t to = nn::page(conv, ring*raw_bytes, slot*heads+head, (start+r)%ring*raw_bytes);
        if (r+1 == n) noc_async_write(raw+(r-first)*raw_bytes, to, raw_bytes);
        else post(raw+(r-first)*raw_bytes, to, raw_bytes);
    }
    noc_async_posted_writes_flushed();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    stamp(9);
}
