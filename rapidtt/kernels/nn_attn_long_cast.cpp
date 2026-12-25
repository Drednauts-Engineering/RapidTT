#include "nn_tell.hpp"
#include "nn_attn_long.hpp"
#include "mcast.hpp"  // apart: the first core of every part, in its upper left corner, to this part

// Attention of a chunk, on NoC 0. The source sends the batches that nn_attn_long_move.cpp has read. A worker takes them, and reads the queries of its
// units and what they turn by, for as many units together as there is room for: some begin with each batch, and nobody should wait for them then. Common
// arguments: the table of the chunk, the projections, in which tile column the queries begin, cos and sin of all rows.
using namespace long_run;

namespace {
void source(const Chunk& c, uint32_t me) {
    const uint32_t bytes = 8*batch*past::bytes, there = get_semaphore(sem_there), busy = Last(c).busy();
    for (uint32_t j = 0; j < c.batches; ++j) {
        cb_wait_front(cb_old, 8*batch);
        // A flag for every place: no worker can count it up again before all have had what comes there next. One for all would not do.
        nn::until(nn::words(get_semaphore(sem_free+j%places)), j/places*busy);
        const uint32_t from = get_read_ptr(cb_old);
        mcast::write(from, nn::over(me, me+part-1, from), bytes, part-1);
        nn::tell_all(me, me+part-1, there, j+1, part-1);
        cb_pop_front(cb_old, 8*batch);
    }
    noc_async_write_barrier();
}

void work(const Chunk& c, const Units& units, uint32_t source, uint32_t head) {
    const nn::word* there = nn::words(get_semaphore(sem_there));
    const uint32_t x = get_common_arg_val<uint32_t>(1), queries = get_common_arg_val<uint32_t>(2);
    const uint32_t to_x = get_write_ptr(cb_x), to_turn = turns ? get_write_ptr(cb_turn) : 0;
    uint32_t come = 0, gone = 0, asked = 0, read = 0;       // batches that are here or were, those that are used, units whose queries...
    uint32_t rows_asked = 0, rows_read = 0;                 // and rows of tiles whose angles: units that follow each other can share them
    while (gone < c.batches || read < units.count) {
        invalidate_l1_cache();
        if (come < *there) {
            cb_push_back(cb_old, 8*batch);
            ++come;
        }
        if (gone < come && cb_pages_reservable_at_back(cb_old, (places-(come-gone)+1)*8*batch)) {
            if (gone+places < c.batches) nn::raise(source, get_semaphore(sem_free+gone%places));
            ++gone;
        }
        if (read < asked && ncrisc_noc_reads_flushed(noc_index)) {
            if (rows_read < rows_asked) cb_push_back(cb_turn, 4*(rows_asked-rows_read));
            cb_push_back(cb_x, 4*(asked-read));
            read = asked, rows_read = rows_asked;
        }
        if (read < asked) continue;
        for (; asked < units.count && cb_pages_reservable_at_back(cb_x, 4*(asked-read+1)); ++asked) {
            const uint32_t row = units.row(asked), from = row*NN_COLUMNS+queries+4*(head+units.head(asked));
            if (turns && !units.again(asked)) {
                if (!cb_pages_reservable_at_back(cb_turn, 4*(rows_asked-rows_read+1))) break;
                const uint32_t to = to_turn+4*(rows_asked%turns_ahead)*fp32;
                for (uint32_t t = 0; t < 4; ++t) noc_async_read(past::page_l1(get_common_arg_val<uint32_t>(3), fp32, 4*row+t), to+t*fp32, fp32);
                ++rows_asked;
            }
            for (uint32_t t = 0; t < 4; ++t) noc_async_read(nn::page(x, of_x, from+t), to_x+(4*(asked%ahead)+t)*of_x, of_x);
        }
    }
    noc_async_atomic_barrier();
}
}  // namespace

void kernel_main() {
    nn::mark(0);
    invalidate_l1_cache();
    const Chunk c(get_common_arg_val<uint32_t>(0));
    const uint32_t me = nn::me(), v = me/part, core = me%part;
    if (v >= kv) return;
    if (!core) source(c, me);
    else {
        const Units units(core-1, c);
        if (units.count) work(c, units, v*part, v*share);
    }
    nn::mark(1);
}
