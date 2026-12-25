// For tests/test_nn_throttle.py: the word with which the firmware of a card asks for a third of the products, in the L1 of this core
#include "nn_io.hpp"

void kernel_main() { nn::words(MEM_L1_ARC_FW_SCRATCH)[0] = get_common_arg_val<uint32_t>(0); }
