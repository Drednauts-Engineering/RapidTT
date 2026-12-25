#include "nn_io.hpp"
#include "nn_attn_long.hpp"

// Attention of a chunk, on NoC 1: the source reads the cache, and a worker reads the gates of its units and writes what these give, [1, 1, 32*NN_TALL,
// 128*heads] in BFP8. Common arguments: the table of the chunk, the table of the pages and how many of them a slot has, the cache of the keys, that of
// the values, the projections, in which tile column the gates begin, the results.
using namespace long_run;

namespace {
inline uint32_t argument(uint32_t i) { return get_common_arg_val<uint32_t>(i); }

void source(const Chunk& c, uint32_t v) {
    const past::Cache cache(argument(1), argument(2), window, kv);
    const uint32_t keys = argument(3), values = argument(4);
    for (uint32_t t = 0; t < c.seen; t += batch) {
        cb_reserve_back(cb_old, 8*batch);
        const uint32_t to = get_write_ptr(cb_old);
        for (uint32_t b = 0; b < batch && t+b < c.seen; ++b) {
            const uint32_t page = cache.tile(c.slot, v, c.from+t+b);
            for (uint32_t i = 0; i < 4; ++i) {
                noc_async_read(nn::page(keys, past::bytes, page+i), to+(i*batch+b)*past::bytes, past::bytes);
                noc_async_read(nn::page(values, past::bytes, page+i), to+(4*batch+4*b+i)*past::bytes, past::bytes);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_old, 8*batch);
    }
}

// What several workers have found for the unit that they share comes together at its owner, one of the workers from core `first` on.
void share_unit(const Units& units, uint32_t first) {
    constexpr uint32_t bytes = sums*fp32;
    if (units.guest()) {
        cb_wait_front(cb_share, 1);
        noc_async_write(get_write_ptr(cb_sum), nn::at(first+units.owner(), get_write_ptr(cb_shares)+(units.turn-1)*bytes), bytes);
        nn::tell(first+units.owner(), get_semaphore(sem_shares));
    } else if (units.ways > 1) {
        nn::until(nn::words(get_semaphore(sem_shares)), units.ways-1);
        cb_push_back(cb_shares, sums*(ways_most-1));
    }
}

void work(const Units& units, uint32_t head, uint32_t first) {
    const uint32_t x = argument(5), gates = argument(6), out = argument(7), begin = units.guest();
    for (uint32_t u = begin; u <= units.count; ++u) {       // in this order, for a unit that sees less than another one is through first
        if (u < units.count) {                              // the gates of the next one come while this one is computed
            cb_reserve_back(cb_gate, 4);
            const uint32_t to = get_write_ptr(cb_gate), from = units.row(u)*NN_COLUMNS+gates+4*(head+units.head(u));
            for (uint32_t t = 0; t < 4; ++t) noc_async_read(nn::page(x, of_x, from+t), to+t*of_x, of_x);
            noc_async_read_barrier();
            cb_push_back(cb_gate, 4);
        }
        if (u == begin) {
            share_unit(units, first);
            continue;
        }
        cb_wait_front(cb_out, 4);
        const uint32_t from = get_read_ptr(cb_out), to = 4*(units.row(u-1)*heads+head+units.head(u-1));
        for (uint32_t t = 0; t < 4; ++t) noc_async_write(from+t*bfp8, nn::page(out, bfp8, to+t), bfp8, noc_index, 3);        // channel 1 has the reads
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 4);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
}  // namespace

void kernel_main() {
    nn::mark(0);
    invalidate_l1_cache();
    const Chunk c(argument(0));
    const uint32_t v = nn::me()/part, core = nn::me()%part;
    if (v >= kv) return;
    if (!core) source(c, v);
    else if (const Units units(core-1, c); units.count) work(units, v*share, v*part+1);
    nn::mark(1);
}
