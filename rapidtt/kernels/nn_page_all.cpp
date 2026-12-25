#include "mcast.hpp"  // one: the first core to all
#include "nn_mail.hpp"

// A page goes to the L1 of all cores, to the same address: from GDDR, Cards.publish(), or a letter from the memory of the host (nn/mail.py). The last line
// of a letter, with its number, goes back to the host, behind the letter: then the next one may be written there.
// Common arguments: the buffer, or where the letter is; the address; and for a letter the area of the cores.
void kernel_main() {
    using namespace nn;
    const uint32_t room = get_write_ptr(0), from = get_common_arg_val<uint32_t>(0), to = get_common_arg_val<uint32_t>(1);
#if NN_LETTER
    const uint64_t letter = mail::at(get_common_arg_val<uint32_t>(2), from);
    mail::read(letter, room, NN_BYTES);
#else
    noc_async_read(page(from, NN_BYTES, 0), room, NN_BYTES);
#endif
    noc_async_read_barrier();
    mcast::write(room, over(0, NN_LAST, to), NN_BYTES, NN_LAST);
    noc_async_write(room, at(0, to), NN_BYTES);
#if NN_LETTER
    mail::write(room+NN_BYTES-mail::line, letter+NN_BYTES, mail::line);
#endif
    noc_async_write_barrier();
}
