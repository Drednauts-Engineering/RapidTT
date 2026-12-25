#include "api/compute/compute_kernel_hw_startup.h"
#include "nn_sum.hpp"

void kernel_main() {
    using namespace nn::sum;
    if (nn::me() < cores) {
        compute_kernel_hw_startup(cb_part, cb_line);
        copy_init(cb_part);
    }
#if NN_LETTER
    if (nn::me() == NN_LETTER) UNPACK((next(0)));   // count for the mover that writes a letter instead
#endif
    add();
}
