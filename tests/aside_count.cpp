// For tests/test_aside.py: counts on a borrowed core until it is told to stop. Common arguments: the word that says so, the count, and one behind
// the other for each NoC.
#include "nn_io.hpp"

void kernel_main() {
    const auto stop = nn::words(get_common_arg_val<uint32_t>(0)), count = nn::words(get_common_arg_val<uint32_t>(1))+noc_index;
    while (!*stop) {
        ++*count;
        invalidate_l1_cache();
    }
    stop[1+noc_index] = 1;
}
