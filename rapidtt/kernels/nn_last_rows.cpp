#include "nn_io.hpp"

// The 32 rows of a chunk in which its last one is, from tensors in GDDR to smaller ones there: end() of nn/last.py. The pages of all small tensors are
// counted one behind the other, and a core has every NN_WORKERS-th of them.
// Common arguments: the area of the cores, the table of the chunk, and for each tensor its buffer and that of the small one, the bytes of a page, the pages
// for 32 rows, and all pages of the small one.
void kernel_main() {
    constexpr uint32_t tensors = (NN_COMMONS-2)/5;
    const auto number = [](uint32_t i) { return *nn::words(get_common_arg_val<uint32_t>(i)); };
    invalidate_l1_cache();
    const uint32_t row = number(1)-1;
    if (NN_DIVIDED && row/NN_ROWS != number(0)) return;                 // another card has it
    for (const bool save : {false, true}) {
        uint32_t i = nn::me(), at = get_write_ptr(0);
        for (uint32_t t = 0; t < tensors; ++t) {
            const auto what = [&](uint32_t k) { return get_common_arg_val<uint32_t>(2+5*t+k); };
            const uint32_t size = what(2), across = what(3), all = what(4);
            for (; i < all; i += NN_WORKERS, at += size) {
                if (save) noc_async_write(at, nn::page(what(1), size, i), size);
                else noc_async_read(nn::page(what(0), size, (i/across*(NN_ROWS/32)+row%NN_ROWS/32)*across+i%across), at, size);
            }
            i -= all;
        }
        save ? noc_async_write_barrier() : noc_async_read_barrier();
    }
}
