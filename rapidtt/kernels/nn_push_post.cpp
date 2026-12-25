#include "nn_letter.hpp"
#include "mcast.hpp"  // one: the last core, with the list of cores that get weights

// While the mixer works, after its first product. The router has already chosen. What is in the table with an address is there until this layer is done;
// what has to come from RAM is ready only with this very post number in `late` (nn_carry.cpp: tell()). A later post, even from the router that looks
// ahead, may not write over these places. The other cores can see a different `late` by the time they start: tell them exactly which units to expect.
void kernel_main() {
    nn::mark(0);
    invalidate_l1_cache();
    const auto table = nn::words(get_common_arg_val<uint32_t>(0)), late = nn::words(get_common_arg_val<uint32_t>(1));
    const uint32_t flag = get_common_arg_val<uint32_t>(3), count = table[0], here = count-table[3], post = table[2];
    nn::letter::Experts letter = {nn::words(get_write_ptr(31))};
    uint32_t bits[4] = {}, sides = 0, next = 0;
    for (uint32_t i = 0; i < count && next < NN_ALL && letter.count < letter.most; ++i) {
        const auto entry = table+4+i*(4+NN_MOST);
        const uint32_t first = next, units = entry[2];
        if (!units) continue;                           // the other card of this host computes it
        next += units;
        uint32_t address = entry[0];
        if (i >= here) {
            const auto note = late+4*(i-here);
            if (note[0] != post) continue;               // not there yet; its cores will read for themselves
            address = note[1];
        }
        const uint32_t end = next < NN_ALL ? next : NN_ALL, n = end-first;
        letter.add(address, first, n);
        sides |= n > 1 ? 3 : 1u << (first%2);
        for (uint32_t b = first; b < end; b = (b/32+1)*32) {
            const uint32_t last = end < (b/32+1)*32 ? end-1 : b|31;
            bits[b/32] |= (~0u << (b%32)) & (~0u >> (31-last%32));
        }
    }
    if (sides == 3) letter.send(1, get_common_arg_val<uint32_t>(2), flag, 4);          // each sender has a core
    nn::mark(1);
    const uint32_t mask = flag+16;
    for (uint32_t i = 0; i < 4; ++i) nn::words(mask)[i] = sides == 3 ? bits[i] : 0;
    nn::settle(mask+12);
    mcast::write(mask, nn::over(0, NN_ALL-1, mask), 16, NN_ALL-1);
    noc_async_write_barrier();
    nn::mark(2);
}
