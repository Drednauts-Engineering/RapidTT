#include "nn_io.hpp"

// Pages between tensors and CBs, for tests/test_nn_mxfp4.py. Common arguments, for every tensor: CB, address, pages, bytes of a page.
// The reader fills the CBs. The writer waits for the first of its CBs, the products. What else it takes is there by then.
void kernel_main() {
    for (uint32_t t = 0; t < NN_SHEETS; ++t) {
        const uint32_t cb = get_common_arg_val<uint32_t>(4*t), buffer = get_common_arg_val<uint32_t>(4*t+1), pages = get_common_arg_val<uint32_t>(4*t+2);
        const uint32_t bytes = get_common_arg_val<uint32_t>(4*t+3);
#if NN_WRITER
        if (t == 0) cb_wait_front(cb, pages);
        const uint32_t from = get_read_ptr(cb);
        for (uint32_t i = 0; i < pages; ++i) noc_async_write(from+i*bytes, nn::page(buffer, bytes, i), bytes);
        noc_async_write_barrier();
#else
        cb_reserve_back(cb, pages);
        const uint32_t to = get_write_ptr(cb);
        for (uint32_t i = 0; i < pages; ++i) noc_async_read(nn::page(buffer, bytes, i), to+i*bytes, bytes);
        noc_async_read_barrier();
        cb_push_back(cb, pages);
#endif
    }
}
