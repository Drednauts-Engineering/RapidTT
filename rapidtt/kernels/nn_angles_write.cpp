#include "nn_angles.hpp"
#include "nn_io.hpp"
#include "nn_past.hpp"

// On NoC 1. Common arguments: the table of the rows, a tensor in L1 with four pages for every run.
using namespace angles;

void kernel_main() {
    const past::Table table(get_common_arg_val<uint32_t>(0), NN_MOST);
    invalidate_l1_cache();
    if (nn::me() >= table.runs()) return;
    cb_wait_front(cb_out, 4);
    for (uint32_t t = 0; t < 4; ++t) noc_async_write(get_read_ptr(cb_out)+t*4096, past::page_l1(get_common_arg_val<uint32_t>(1), 4096, 4*nn::me()+t), 4096);
    noc_async_write_barrier();
}
