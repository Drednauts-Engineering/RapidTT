#include "nn_io.hpp"
#include "mcast.hpp"  // one: the root, always to the same rectangle
#include "nn_gated.hpp"

// On NoC 0. Its own arguments: the streams, and the last core of the rows that the root sends to
using namespace gated;
#if NN_PREFIX
#include "nn_sum.hpp"
// Cores beyond the line have no work in a sum, but count it too. The next sum can be wider.
inline void count_sum() {
    nn::sum::next(0);
    nn::sum::next(1);
    nn::sum::next(2);
}
#else
inline void count_sum() {}
#endif

#if NN_ROLE == 0
void kernel_main() {
    nn::mark(0);
    const uint32_t c = nn::me(), place = c%streams, first = c/streams%2*(rank/2);
    if constexpr (NN_UPDATE != 2) cb_push_back(cb_state, streams+1);
#if !NN_PREFIX
    if constexpr (updates) cb_push_back(cb_update, 1);
#endif
#if NN_READ
    const uint32_t number = next(0);
    Weights weights(number);
#if NN_PREFIX
    nn::sum::move();
    nn::mark(2);
#endif
    sign(cb_send, place, streams, number), sign(cb_part, first, first+rank/2, number);
    // Whatever this waits for, it looks after the weights.
    const auto packed = [&](uint32_t cb, uint32_t tiles) {
        while (!cb_pages_available_at_front(cb, tiles)) weights.look();
        return get_read_ptr(cb);
    };
    const auto tell = [&](uint32_t from, uint32_t cb) {         // a message for the root. Its flag may go up when all writes have come
        for (uint32_t b = 0; b < blocks; ++b)
            noc_async_write_one_packet(from+b*block, nn::at(root, get_write_ptr(cb)+(b*parts+c)*block), block);
    };
    const auto keep = [&](uint32_t cb) {                        // a quad from the root, behind the streams
        const uint32_t tile = get_tile_size(cb);
        noc_async_write_one_packet(get_write_ptr(cb), get_noc_addr(get_common_arg_val<uint32_t>(arguments)+streams*(rows == 16 ? 2 : 1)*tile), tile);
    };
    const uint32_t squares = packed(cb_squares, 1);
    nn::mark(1);
    tell(squares, cb_squares_in);
    packed(cb_send, streams);
    exchange(c, place, streams);
    while (!ncrisc_noc_nonposted_writes_flushed(noc_index)) weights.look();
    nn::raise(root, get_semaphore(sem_squares));
    nn::mark(5);
    packed(cb_part, rank);
    nn::mark(4);
    share(c, first);
#if NN_RING
    weights.blocks.give_back(pages);                    // nobody needs down any more
#endif
    while (!cast(cb_factors, 1, number)) weights.look();
    if constexpr (!injects) keep(cb_factors);
    cb_push_back(cb_factors, 1);
    nn::mark(3);
    // The rest comes in any order.
    uint32_t columns = 0;
    for (bool take = injects, takes = injects, told = !injects; columns < rank || take || takes;) {
        weights.look();
        if (columns < rank && cast(cb_mix, batch, number)) {
            cb_push_back(cb_mix, batch);
            columns += batch;
            nn::mark(7);
        }
        if (takes && told && ncrisc_noc_nonposted_writes_flushed(noc_index)) {
            nn::raise(root, get_semaphore(sem_takes));
            takes = false;
        }
        if (!told && cb_pages_available_at_front(cb_takes, 1)) {
            tell(get_read_ptr(cb_takes), cb_takes_in);
            told = true;
            nn::mark(6);
        }
        if (take && cast(cb_take, 1, number)) {
            keep(cb_take);
            take = false;
        }
    }
    while (weights.look());
#if NN_RING
    while (!cb_pages_available_at_front(cb_line, 1));   // nor up, when x is there
    weights.blocks.give_back(weights.all-pages);
#endif
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    nn::mark(8);
#endif
}
#elif NN_ROLE == 4
void kernel_main() { count_sum(); }
#elif NN_ROLE == 1
void kernel_main() {
    nn::mark(0);
    count_sum();
    const uint32_t last = get_common_arg_val<uint32_t>(arguments+1), number = next(0);
    const auto told = [](uint32_t semaphore) { return *nn::words(get_semaphore(semaphore)) == parts; };
    const auto tell = [&](uint32_t from, uint32_t cb, uint32_t n, uint32_t offset = 0) {
        const uint32_t most = together(cb)*room(cb), to = get_write_ptr(cb)+offset;
        for (uint32_t at = 0, all = n*room(cb); at < all; at += most)
            mcast::write(from+at, nn::over(0, last, to+at), all-at < most ? all-at : most, nn::count(0, last)-1);
    };
    sign(cb_factors_out, 0, 1, number), sign(cb_take_out, 0, 1, number);
    uint32_t columns = 0, sent = 0;
    for (bool squares = true, factors = true, takes = injects, take = injects; factors || sent < rank || take;) {
        invalidate_l1_cache();
        if (squares && told(sem_squares)) {
            cb_push_back(cb_squares_in, blocks*messages);
            squares = false;
            nn::mark(11);
        }
        if (factors && cb_pages_available_at_front(cb_factors_out, 1)) {
            tell(get_read_ptr(cb_factors_out), cb_factors, 1);
            factors = false;
            nn::mark(12);
        }
        if (sent < rank && (columns = count(cb_mix, columns, sent+batch, number)) == sent+batch) {
            tell(get_write_ptr(cb_mix)+sent*room(cb_mix), cb_mix, batch, sent*room(cb_mix));
            sent += batch;
            nn::mark(13);
        }
        if (takes && told(sem_takes)) {
            cb_push_back(cb_takes_in, blocks*messages);
            takes = false;
        }
        if (take && cb_pages_available_at_front(cb_take_out, 1)) {
            tell(get_read_ptr(cb_take_out), cb_take, 1);
            take = false;
            nn::mark(14);
        }
    }
    noc_async_write_barrier();
}
#elif NN_ROLE == 2
void kernel_main() {
    nn::mark(0);
    count_sum();
    const uint32_t number = next(0);
    sign(cb_column, 0, 1, number);
    while (!cast(cb_factors, 1, number));
    cb_push_back(cb_factors, 1);
    cb_wait_front(cb_column, 1);
    give(get_read_ptr(cb_column), root, cb_mix, nn::me()-first_column);
    nn::mark(15);
    noc_async_write_barrier();
}
#else
void kernel_main() {
    nn::mark(0);
    count_sum();
    const uint32_t number = next(0), j = nn::me()-first_sum;
    sign(cb_sum, 0, 1, number);
    cb_wait_front(cb_sum, 1);
    nn::mark(2);
    give(get_read_ptr(cb_sum), first_column+j/streams, cb_teams, j%streams);
    noc_async_write_barrier();
}
#endif
