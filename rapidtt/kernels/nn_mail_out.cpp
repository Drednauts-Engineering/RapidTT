#include "nn_mail.hpp"

// What the host wants to know of a program: Answer.tell() of nn/mail.py. All pages of some tensors in GDDR go to its memory, one behind the other, and
// then a line with the number of the letter that this program had. Whoever sees the number has the pages.
//
// Common arguments: the area, where the answer goes, the number in L1, and of every tensor its buffer, the bytes of a page and its pages.
void kernel_main() {
    using namespace nn;
    const uint32_t room = get_write_ptr(0);
    uint64_t to = mail::at(get_common_arg_val<uint32_t>(0), get_common_arg_val<uint32_t>(1));
    for (uint32_t t = 0; t < NN_COUNT; ++t) {
        const uint32_t buffer = get_common_arg_val<uint32_t>(3+3*t), size = get_common_arg_val<uint32_t>(4+3*t), pages = get_common_arg_val<uint32_t>(5+3*t);
        for (uint32_t i = 0; i < pages;) {
            uint32_t bytes = 0;
            for (; i < pages && bytes+size <= NN_ROOM; ++i, bytes += size) noc_async_read(page(buffer, size, i), room+bytes, size);
            noc_async_read_barrier();
            mail::write(room, to, bytes);
            noc_async_writes_flushed();
            to += bytes;
        }
    }
    const auto stamp = words(room);
    for (uint32_t i = 0; i < mail::line/4; ++i) stamp[i] = words(get_common_arg_val<uint32_t>(2))[0];
    settle(stamp+mail::line/4-1);
    noc_async_write_barrier();
    mail::write(room, to, mail::line);
    noc_async_write_barrier();
}
