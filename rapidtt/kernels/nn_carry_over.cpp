#include "nn_io.hpp"
#include "nn_carry.hpp"

// Behind the last program of a chunk: a post for the cores that carry (nn_carry.hpp), that nobody works with its experts any more.
void kernel_main() {
    const uint32_t box = get_common_arg_val<uint32_t>(0), post = get_write_ptr(0);
    noc_async_read_one_packet(nn::aside(0, box+carry::posted), post, 16);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t n = nn::words(post)[0];
    nn::words(post)[0] = carry::OVER;
    nn::settle(post);
    for (uint32_t k = 0; k < carry::USED; ++k) noc_async_write_one_packet(post, nn::aside(k, box+n%carry::SLOTS*carry::post_bytes), 64);
    noc_async_write_barrier();
    for (uint32_t k = 0; k < carry::USED; ++k) noc_semaphore_inc(nn::aside(k, box+carry::posted), 1);
    noc_async_atomic_barrier();
}
