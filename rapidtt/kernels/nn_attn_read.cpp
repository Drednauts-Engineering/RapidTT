#include "nn_attn_io.hpp"
#include "nn_tell.hpp"
#include "mcast.hpp"  // apart: a strip is a piece of a column, and its lowest core sends to it

// Attention of a step, on NoC 1: cos and sin of the rows, the factors of the norms, the cache, and half of the results.
using namespace attn;

void kernel_main() {
    nn::mark(0);
    const Table table(argument(0), most);
    const uint32_t window = argument(1);
    invalidate_l1_cache();
    const uint32_t runs = table.runs();
    const Seat seat(nn::me(), runs);
    if (seat.run >= runs) return;
    const uint32_t wide = across/runs;
    const Run run = table.run(seat.run);
    const Homes homes(run.rows, wide*down);
    if (!seat.core || homes.of(seat.core)) {
        for (uint32_t t = 0; t < 4; ++t) {
            if (argument(10)) noc_async_read(past::page_l1(argument(8), 2*tile_bytes, 4*seat.run+t), get_write_ptr(cb_turn)+2*t*tile_bytes, 2*tile_bytes);
            if (block) noc_async_read(nn::page(argument(9), tile_bytes, seat.core ? t : 4+t), get_write_ptr(cb_factors)+t*tile_bytes, tile_bytes);
        }
        noc_async_read_barrier();
        if (argument(10)) cb_push_back(cb_turn, 4);
        if (block) cb_push_back(cb_factors, 4);
        nn::mark(1);
        if (!seat.core) return;
    }
    const Ends ends(homes, wide*down);
    const Plan plan(run, runs, window, ends);
    if (const Part me(plan, seat.core); me.works) {
        const uint32_t there = get_semaphore(sem_there);
        for (Old old(run, plan, me, seat.run, seat.core, window); old.busy();) {
            invalidate_l1_cache();
            old.poll([&](uint32_t first, uint32_t last, uint32_t at, uint32_t batches) {
                mcast::write(at, nn::over(first, last, at), batch_bytes, plan.strip-1);
                nn::tell_all(first, last, there, batches, plan.strip-1);
            });
        }
        nn::mark(2);
    }
    if (ends.of(seat.core)) deliver(run, homes, ends, seat.core);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    nn::mark(3);
}
