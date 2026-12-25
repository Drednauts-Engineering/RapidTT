#include "nn_delta_chunk_io.hpp"

// The projections for a maker, on NoC 0: the tiles of q, k and v, for each of these a tile that has the rows before them, and those of the gate. Then
// v and the gate of the other heads that have the same q and k. At the end k and the decays of the last tile of tokens go to the slot.
using namespace delta;

void kernel_main() {
    const uint32_t me = get_arg_val<uint32_t>(0), conv = get_common_arg_val<uint32_t>(3);
    const auto table = nn::words(get_common_arg_val<uint32_t>(2));
    stamps(0);
    invalidate_l1_cache();
    const uint32_t n = table[0], slot = table[2], start = table[3], scratch = get_write_ptr(cb_some);
    for (uint32_t i = me; i < pieces(n); i += makers) {
        const uint32_t row = i/(heads/together), head = i%(heads/together)*together;
        stamp(1);
        cb_reserve_back(cb_in, inputs), cb_reserve_back(cb_past, mixes);
        const uint32_t to = get_write_ptr(cb_in), past = get_write_ptr(cb_past);
        const bool in_ring = !row && start;                     // what is before the chunk stands in the ring of the slot, as rows
        if (in_ring) {
            noc_async_read_set_trid(1);
            for (uint32_t f = 0; f < together; ++f)
                for (uint32_t r = 0; r < 3; ++r)
                    noc_async_read(nn::page(conv, ring*raw_bytes, slot*heads+head+f, (start+r-3)%ring*raw_bytes), scratch+(3*f+r)*raw_bytes, raw_bytes);
            noc_async_read_set_trid(0);
        }
        // The last four rows before column t have the rows 4c..4c+3 in the tile of its matrix, whose column c it is. f: which head
        const auto before = [&](uint32_t f, uint32_t t, uint32_t r, uint32_t half) {
            const uint32_t i = t < key ? t : (t-key)%(key+value), g = t < key ? 0 : 1+(t-key)/(key+value)*2+i/key+f, c = g ? i%key : t;
            return past+2048*g+within(4*c+r, half, 32);
        };
        for (uint32_t f = 0; f < together; ++f) {                  // only the first head brings q and k
            const uint32_t first = f ? 2*key : 0, at = to+2048*(f ? inputs-(together-f)*2*value : 0);
            for (uint32_t t = first; t < mixed; ++t) {
                const uint32_t tile = source(head+f, t);
                noc_async_read(projection(row, tile), at+2048*(t-first), 2048);
                if (row)
                    for (uint32_t half = 0; half < 2; ++half) noc_async_read(projection(row-1, tile, within(28, half, 32)), before(f, t, 0, half), 128);
            }
            for (uint32_t v = 0; v < value; ++v) noc_async_read(projection(row, NN_AT_Z+(head+f)*value+v), at+2048*(mixed-first+v), 2048);
        }
        if (!row) {
            if (in_ring) noc_async_read_barrier_with_trid(1);
            invalidate_l1_cache();
            uint32_t there = 0;
            for (uint32_t f = 0; f < together; ++f)
                for (uint32_t t = f ? 2*key : 0; t < mixed; ++t)
                    for (uint32_t r = 0; r < 3; ++r)
                        for (uint32_t half = 0; half < 2; ++half) {
                            there = before(f, t, 1+r, half);
                            if (start) copy_half(scratch+(3*f+r)*raw_bytes+64*of_ring(t)+32*half, there);
                            else for (uint32_t w = 0; w < 8; ++w) nn::words(there)[w] = 0;
                        }
            nn::settle(nn::words(there)+7);
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, inputs), cb_push_back(cb_past, mixes);
    }
    for (uint32_t i = me; i < pieces(n); i += makers) {
        if (i/(heads/together) != last_row(n)) continue;
        cb_wait_front(cb_keys, blocks*key), cb_wait_front(cb_sums, 1);  // the decays come when the keepers have read what the slot had
        for (uint32_t f = 0; f < together; ++f) {
            const Kept kept(get_common_arg_val<uint32_t>(4), slot, i%(heads/together)*together+f, n);
            post(get_read_ptr(cb_sums)+128*updates*f, kept.page+64, 128*updates);
            for (uint32_t b = 0; b < blocks_of(last_row(n), n); ++b) kept.rows(get_read_ptr(cb_keys)+4096*key*b, b, 0, key);
        }
        noc_async_posted_writes_flushed();
        noc_async_writes_flushed();
        cb_pop_front(cb_keys, blocks*key), cb_pop_front(cb_sums, 1);
    }
    noc_async_write_barrier();
}
