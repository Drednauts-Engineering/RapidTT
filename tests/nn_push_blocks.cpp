// What the senders in the memory do with a letter for the first blocks of a product (nn_push.hpp: Letter, 3), for cards that have none: each core reads the letter that went to one of the first 16, and brings
// its own blocks.
#include "nn_io.hpp"

void kernel_main() {
    const uint32_t self = nn::me(), at = get_write_ptr(31);
    noc_async_read_one_packet(nn::at(self%16, get_common_arg_val<uint32_t>(0)), at, NN_BYTES);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const auto letter = nn::words(at);
    const uint32_t matrices = letter[1]&15, span = letter[1] >> 8 & 255;
    if (letter[0] != 3 || self >= span) return;
    uint32_t to = letter[2], turn = 0;
    for (uint32_t m = 1; m <= matrices; ++m)
        for (uint32_t row = 0, bytes = letter[4*m+2] & 0xffff; row < letter[4*m+2] >> 16; ++row, ++turn, to += bytes) {
            const bool deep = letter[4*m+3] != bytes;       // all blocks of a core behind each other, or those of a row of blocks side by side
            const uint32_t page = row*span+self, at = deep ? self/nn::banks*letter[4*m+3]+row*bytes : page/nn::banks*bytes;
            noc_async_read_one_packet(nn::bank(self%nn::banks, letter[4*m+1]+at), to, bytes);
        }
    noc_async_read_barrier();
    nn::words(letter[3])[0] = (turn+1)/2;
    nn::words(letter[3])[1] = turn/2;
    nn::settle(letter[3]+4);
}
