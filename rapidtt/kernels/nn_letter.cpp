#include "nn_letter.hpp"

// On a core that another program leaves over: it asks the memory for weights that a later one needs (nn/push.py: ask), after so many clocks. Common arguments: those of send(), and the letter.
void kernel_main() {
    for (const uint32_t start = nn::clock(); nn::clock()-start < NN_LATER;) {}
    constexpr uint32_t words = NN_COMMONS-18;
    const uint32_t letter = get_write_ptr(NN_BUFFER), after = get_common_arg_val<uint32_t>(17+words);
    if (after) {
        // The first 16 cores get one block from each of the 16 senders between them. A nonzero count on every one
        // means all senders have read and cleared the previous letter, even if some are still bringing its other blocks.
        bool ready;
        do {
            for (uint32_t i = 0; i < 16; ++i) noc_async_read_one_packet(nn::at(i, after & ~15u), letter+16*i, 16);
            noc_async_read_barrier();
            invalidate_l1_cache();
            ready = true;
            for (uint32_t i = 0; i < 16; ++i) ready &= *nn::words(letter+16*i+(after & 15)) != 0;
        } while (!ready);
    }
    for (uint32_t i = 0; i < words; ++i) nn::words(letter)[i] = get_common_arg_val<uint32_t>(17+i);
    nn::settle(letter+4*(words-1));
    nn::letter::send(letter, 4*words, 0);
}
