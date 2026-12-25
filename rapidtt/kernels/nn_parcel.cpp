#include "nn_mail.hpp"

// A parcel from the memory of the host: Parcel.land() of nn/mail.py. Its pages go to those of a tensor in GDDR or L1, as soon as it has the number of the
// letter of this program. The line with the number goes back to the host, behind the parcel: then the next one may be written there.
// Common arguments: the area, where the parcel is, the number of the letter in L1, the tensor, its pages.
void kernel_main() {
    using namespace nn;
    constexpr uint32_t size = NN_SIZE;
    constexpr auto where = TensorAccessorArgs<0>();
    const auto tensor = TensorAccessor(where, get_common_arg_val<uint32_t>(3), size);
    const uint32_t room = get_write_ptr(0), number = words(get_common_arg_val<uint32_t>(2))[0], pages = get_common_arg_val<uint32_t>(4);
    const uint64_t from = mail::at(get_common_arg_val<uint32_t>(0), get_common_arg_val<uint32_t>(1));
    const uint32_t line = room+NN_TOGETHER*size;
    const uint32_t start = nn::clock();
    bool late = false;
    for (;;) {
        mail::read(from+pages*size, line, mail::line);
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (static_cast<int32_t>(words(line)[mail::line/4-1]-number) >= 0) break;
        late = true;
    }
    // Return the wait in the first word of the receipt. Its last word is still the number.
    words(line)[0] = late ? nn::clock()-start : 0;
    settle(words(line));
    for (uint32_t i = 0; i < pages; i += NN_TOGETHER) {
        const uint32_t n = pages-i < NN_TOGETHER ? pages-i : NN_TOGETHER;
        mail::read(from+i*size, room, n*size);
        noc_async_read_barrier();
        for (uint32_t k = 0; k < n; ++k) noc_async_write_page(i+k, tensor, room+k*size);
        noc_async_writes_flushed();
    }
    mail::write(line, from+pages*size+mail::line, mail::line);
    noc_async_write_barrier();
}
