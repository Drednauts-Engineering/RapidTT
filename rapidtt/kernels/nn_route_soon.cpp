#include "nn_io.hpp"
#include "nn_route.hpp"
#include "nn_carry.hpp"

// The root of a router that reads the streams before they are complete. What the rows choose then is most of what they will take. Nobody computes with that, but the cores
// that carry experts from RAM hear of it, the first choice of every row first: they bring some of those who are missing (nn_carry.hpp). For a few rows hardly anybody
// is missing, and those come beside the mixer.
using namespace route;

void kernel_main() {
    invalidate_l1_cache();
    if (few(get_common_arg_val<uint32_t>(1))) return;
    const uint32_t arrived = get_semaphore(0), box = get_common_arg_val<uint32_t>(7), post = get_write_ptr(cb_post);
    const auto position = nn::words(get_common_arg_val<uint32_t>(1))+4+most;
    uint32_t live = 0;
    for (uint32_t r = 0; r < most; ++r) live += position[r] != none;
    noc_async_read_one_packet(nn::aside(0, box+carry::posted), post+carry::post_bytes, 16);
    noc_async_read_barrier();
    nn::until(nn::words(arrived), live+NN_SHARED);
    invalidate_l1_cache();
    const auto choices = nn::words(get_write_ptr(cb_choices));
    const auto name = reinterpret_cast<volatile uint16_t*>(post+carry::head);
    uint32_t named[(experts+31)/32] = {}, names = 0;
    for (uint32_t k = 0; k < chosen; ++k)
        for (uint32_t r = 0; r < most; ++r) {
            if (position[r] == none) continue;
            const uint32_t e = choices[r*choice+2*k+1], bit = 1u << e % 32;
            if (named[e/32] & bit) continue;
            named[e/32] |= bit;
            name[names++] = e;
        }
    const uint32_t n = nn::words(post+carry::post_bytes)[0];            // of the posts so far. They have places enough: the router of a layer waits until all are taken
    nn::words(post)[0] = get_common_arg_val<uint32_t>(8) | carry::GUESS;
    nn::words(post)[1] = names;
    nn::settle(post+4);                                 // behind the names
    for (uint32_t k = 0; k < carry::USED; ++k)
        noc_async_write_one_packet(post, nn::aside(k, box+n%carry::SLOTS*carry::post_bytes), (carry::head+2*names+15)/16*16);
    noc_async_write_barrier();
    for (uint32_t k = 0; k < carry::USED; ++k) noc_semaphore_inc(nn::aside(k, box+carry::posted), 1);
    noc_async_atomic_barrier();
}
