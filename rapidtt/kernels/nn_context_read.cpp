#include "nn_io.hpp"
#include "nn_context.hpp"

// On NoC 1: cos and sin of the rows, from the tiles in FP32 in L1 that have them for each run (nn_angles.hpp), and the factors of the keys of this
// layer, four tiles in BF16 in the DRAM. Common arguments: the table of the rows, the tensor of the angles, that of the factors.
using namespace context;

void kernel_main() {
    const past::Table table(get_common_arg_val<uint32_t>(0), NN_MOST);
    invalidate_l1_cache();
    cb_reserve_back(cb_turn, 4);
    cb_reserve_back(cb_factors, 4);
    const uint32_t turns = get_write_ptr(cb_turn), factors = get_write_ptr(cb_factors);
    past::Run run = table.run(0);
    for (uint32_t i = 0; i < table.runs(); ++i, run = table.next(run))
        for (uint32_t r = 0, n; r < run.rows; r += n) {     // rows that stay together in a face here and there
            const uint32_t row = run.first+r, rest = line::big ? 16-row%16 : 8-row;
            n = run.rows-r;
            if (n > rest) n = rest;
            if (n > 16-r%16) n = 16-r%16;
            for (uint32_t t = 0; t < 4; ++t)
                for (uint32_t right = 0; right < 2; ++right)
                    noc_async_read(past::page_l1(get_common_arg_val<uint32_t>(1), 4096, 4*i+t, 64*((r/16*2+right)*16+r%16)),
                                   turns+t*rows*128+64*line::place(row, right), 64*n);
        }
    constexpr uint32_t faces = line::big ? 4 : 2, face = rows*64/faces;
    for (uint32_t t = 0; t < 4; ++t)                        // all rows of this tile are the same
        for (uint32_t i = 0; i < faces; ++i)
            noc_async_read(nn::page(get_common_arg_val<uint32_t>(2), 2048, 4*(nn::me()/kv)+t, 512*i), factors+t*rows*64+face*i, face);
    noc_async_read_barrier();
    cb_push_back(cb_turn, 4);
    cb_push_back(cb_factors, 4);
}
