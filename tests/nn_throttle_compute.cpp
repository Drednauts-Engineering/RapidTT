// For tests/test_nn_throttle.py: products of tiles that are in L1, as the kernels of the models make them. NN_KIND: 0 nn_fpu.hpp, 1 nn_product.hpp, 2
// nn_products.hpp, 3 the same with all bits of the tiles on the right. NN_SUMS sums over 8 times NN_DEEP inputs, for a row of four tiles. The first word of
// the table gets the clocks that they take.
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "nn_fpu.hpp"
#include "nn_product.hpp"
#include "nn_products.hpp"

namespace {
constexpr uint32_t X = 0, W = 1, Y = 2, columns = 4;
constexpr MathFidelity fidelity = NN_PHASES == 1 ? MathFidelity::LoFi : MathFidelity::HiFi2;        // the threads that do not multiply know no MATH_FIDELITY

inline void begin() {
#if NN_KIND == 0
    fpu::init<true>(X, W, columns, NN_DEEP);
#elif NN_KIND == 1
    product::begin<fidelity, columns>(X, W);
#else
    products::begin(X, W);
    UNPACK((products::turned(false)));                      // it has set up the transposed ones
    MATH((products::turned(false)));
#endif
}

inline void sum() {
#if NN_KIND == 0
    UNPACK(({ for (uint32_t k = 0; k < NN_DEEP; ++k) llk_unpack_AB_matmul(X, W, k, k*columns, columns, 1, 1); }));
    fpu::products<true>(0, columns, NN_DEEP);
#elif NN_KIND == 1
    product::add<fidelity, columns>(X, W, 0, 0, NN_DEEP);
#else
    UNPACK(({ for (uint32_t k = 0; k < NN_DEEP; ++k) products::left_times_right(products::tile(X, k), products::tile(W, k*columns), columns); }));
    MATH((products::multiply<NN_KIND == 3>(NN_DEEP, columns)));
#endif
}
}

void kernel_main() {
    [[maybe_unused]] const auto word = [](uint32_t address) { return reinterpret_cast<volatile uint32_t*>(address); };
    compute_kernel_hw_startup<SrcOrder::Reverse>(X, W, Y);
    begin();
    MATH((tensix_sync()));
    [[maybe_unused]] const uint32_t start = *word(RISCV_DEBUG_REG_WALL_CLOCK_L);
    for (uint32_t i = 0; i < NN_SUMS; ++i) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < 8; ++k) sum();
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < columns; ++t) pack_tile<true>(t, Y, t);
        tile_regs_release();
    }
    MATH(({
        tensix_sync();
        word(get_common_arg_val<uint32_t>(0))[0] = *word(RISCV_DEBUG_REG_WALL_CLOCK_L)-start;
    }));
}
