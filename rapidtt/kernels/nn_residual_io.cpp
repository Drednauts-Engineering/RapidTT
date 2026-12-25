#include "nn_tell.hpp"
#include "mcast.hpp"  // one: the root to all cores
#include "nn_residual.hpp"

// For both processors that move data. On the first half of the cores the one on NoC 1 works, on the others and the root that on NoC 0: what comes over
// one NoC comes one after the other, and a packet takes seven clocks beside its data. Which one it is, the core finds out: with other kernels for other
// cores it would take the card 3 us longer to send the program. Common arguments: where in L1 the table of the rows is, and with NN_TIMES a number
// for every row.
using namespace residual;

void kernel_main() {
    nn::mark(0);
    if ((nn::me() < cores/2) != (noc_index == 1)) return;
    invalidate_l1_cache();
    const Some some(get_common_arg_val<uint32_t>(0));
    const uint32_t bytes = some.blocks*block_bytes;
    const auto arrived = nn::words(get_semaphore(NN_ARRIVED)), ready = nn::words(get_semaphore(NN_READY));
    const uint32_t parts = get_write_ptr(cb_parts), factor = get_write_ptr(cb_factor);
    if (nn::me() == NN_ROOT) {
#if NN_TIMES
        // They stand like the sums of the parts: a row of numbers for 16 rows, here four times.
        const auto times = nn::words(get_common_arg_val<uint32_t>(1)), tile = nn::words(get_write_ptr(cb_times));
        for (uint32_t r = 0; r < 16*blocks; ++r)
            for (uint32_t k = 0; k < 4; ++k) tile[64*(r/16)+16*k+r%16] = r < rows ? times[r] : 0;
        nn::settle(tile+64*blocks-1);
        cb_push_back(cb_times, 1);
#endif
        // The last tile of the parts has room that nobody fills.
        const auto rest = nn::words(parts+cores*bytes);
        for (uint32_t w = 0; w < (some.tiles*16-cores*some.blocks)*block_bytes/4; ++w) rest[w] = 0;
        nn::until(arrived, cores);
        nn::mark(1);
        cb_push_back(cb_parts, some.tiles);
        cb_wait_front(cb_factors, 1);
        nn::mark(2);
        mcast::write(get_read_ptr(cb_factors), nn::over(0, NN_LAST, factor), factor_bytes, NN_LAST);
        nn::tell_all(0, NN_LAST, (uint32_t)ready, 1, NN_LAST);
        noc_async_write_barrier();
        nn::mark(3);
        return;
    }
#if !NN_START
    cb_push_back(cb_x, each);
#endif
    cb_push_back(cb_y, each);
    nn::mark(4);

    cb_wait_front(cb_sums, 1);
    nn::mark(5);
    noc_async_write(get_read_ptr(cb_sums), nn::at(NN_ROOT, parts+nn::me()*bytes), bytes);
    nn::tell(NN_ROOT, (uint32_t)arrived);
    nn::mark(6);
    nn::until(ready, 1);
    nn::mark(7);
    cb_push_back(cb_factor, factor_tiles);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
