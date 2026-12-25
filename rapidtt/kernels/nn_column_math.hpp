#pragma once
// x, a row of tiles, times a column of tiles in HiFi4, added up in DST: for the kernels of a core that computes one column of a product by itself (nn_column.hpp). Include it behind
// the headers of the compute API. The tiles of both stand one behind the other. So one word of the RISC-V is enough for a page of them (v41_unpack_run.hpp), and each phase has a sum of its own
// (v41_phase_sums.hpp): with eight rows a tile takes 21 clocks, and not 50. Use begin() after any other operation, and the SFPU has to be there for end().
#include "api/compute/matmul.h"
#include "v41_unpack_run.hpp"
#include "v41_phase_sums.hpp"

namespace column {
constexpr uint32_t phases = 4;

template <uint32_t rows>
ALWI void begin(uint32_t x, uint32_t matrix) {
    matmul_init(x, matrix, 0);
    run::begin<rows>(x, matrix);
    if constexpr (rows == 16) UNPACK((TTI_SETADCXX(p_setadc::UNP_B, 2*256-1, 0)));      // LLK brings the two faces one by one, and v41_unpack_run.hpp both
    MATH((sums::begin<rows, phases, 1, false>()));
}
// The sums in DST from 0 on += x[k, k+tiles) @ matrix[k, k+tiles). tiles: 16 at most
template <uint32_t rows>
ALWI void add(uint32_t x, uint32_t matrix, uint32_t k, uint32_t tiles) {
    run::tiles(x, matrix, k, k, tiles);
    MATH((sums::add<rows, phases>(0, tiles)));
}
// DST[0] has the product then, and nobody needs the other tiles
template <uint32_t rows>
ALWI void end() {
    MATH((sums::end<rows, phases>(0)));
}
}  // namespace column
