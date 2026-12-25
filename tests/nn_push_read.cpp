// A simulator has no DRISCs. Each core reads the letter that went to one of them (nn_push.hpp: Letter, 1) and brings its own unit, if any. This checks the first page's bank (unit
// within the expert, not within the step) and the address against nn_experts_io.cpp. tests/test_nn_ahead.py also runs the actual senders, without cards.
#include "nn_io.hpp"
#include "nn_experts_spread.hpp"

void kernel_main() {
    const uint32_t i = spread::number(), at = get_write_ptr(31);
    noc_async_read_one_packet(nn::at(i%16, get_common_arg_val<uint32_t>(0)), at, NN_BYTES);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const auto letter = nn::words(at);
    if (!letter[0]) return;
    for (uint32_t k = 0; k < letter[1]; ++k) {
        const auto pair = letter+4+4*(k/2);
        const uint32_t span = pair[3] >> (16*(k%2)), u = i-(span&255);
        if (u >= ((span>>8)&255)) continue;
        constexpr uint32_t deep = NN_DEEP & 0xffff, more = NN_DEEP >> 16;
        const uint32_t from = pair[1+k%2]+u*(deep*NN_PAGE+more);
        for (uint32_t p = 0; p < 8*deep; ++p)
            noc_async_read_one_packet(nn::bank((u+p)%8, from+p/8*NN_PAGE), letter[2]+p*NN_PAGE, NN_PAGE);
        if constexpr (more)
            for (uint32_t p = 0; p < 8; ++p)
                noc_async_read_one_packet(nn::bank((u+p)%8, from+deep*NN_PAGE), letter[2]+8*deep*NN_PAGE+p*more, more);
        noc_async_read_barrier();
        *nn::words(letter[3]) = 8;
        nn::settle(letter[3]);
    }
}
