#include "nn_io.hpp"

// For tests/test_nn_places.py: one of many programs of a trace. It does something to the numbers of this core that depends on which program it is, which arguments it has got, and what the programs
// before it have done. It takes some time over that, and does it in front of and behind NN_PAD words of its own code. So who puts other kernels or arguments there meanwhile spoils the numbers.
#define TEXT_(x) #x
#define TEXT(x) TEXT_(x)

void kernel_main() {
    const auto numbers = nn::words(get_common_arg_val<uint32_t>(0))+8*NN_SIDE;
    const uint32_t start = nn::clock(), more = get_common_arg_val<uint32_t>(1), clocks = get_common_arg_val<uint32_t>(2);
    invalidate_l1_cache();
    uint32_t x = numbers[0]*31+NN_WHICH;
    while (nn::clock()-start < clocks) {}
    if (clocks == 0xffffffff) asm volatile (".rept " TEXT(NN_PAD) "\n nop\n .endr");
    x = x*17+more+get_common_arg_val<uint32_t>(NN_COMMONS-1);
    numbers[0] = x;
    numbers[1] = numbers[1]+1;
    nn::settle(reinterpret_cast<uint32_t>(numbers+1));
}
