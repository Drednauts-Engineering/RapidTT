#include "nn_sum.hpp"

// Where nothing is added up behind the way of a sum, each unpacker counts it nevertheless.
void kernel_main() { UNPACK((nn::sum::next(2))); }
