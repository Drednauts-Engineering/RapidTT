#include "nn_angles.hpp"
#include "nn_io.hpp"
#include "nn_past.hpp"

// On NoC 0. Common arguments: the table of the rows, the angles of the positions 0..63, a page for each half of a row, and those of all multiples of 32,
// a page for each.
using namespace angles;

void kernel_main() {
    const past::Table table(get_common_arg_val<uint32_t>(0), NN_MOST);
    invalidate_l1_cache();
    if (nn::me() >= table.runs()) return;
    const past::Run run = table.run(nn::me());
    const uint32_t near = get_common_arg_val<uint32_t>(1), far = get_common_arg_val<uint32_t>(2);
    const uint32_t a = run.start/32, b = run.start%32, rows = 1 << past::places(run.rows);
    cb_reserve_back(cb_near, 4);
    cb_reserve_back(cb_far, 4);
    for (uint32_t h = 0; h < halves; ++h) {
        const uint32_t at = h/2*4096+h%2*1024, to = get_write_ptr(cb_near)+at;
        const auto fetch = [&](uint32_t row, uint32_t n, uint32_t to) { noc_async_read(nn::page(near, 64*half_bytes, h, row*half_bytes), to, n*half_bytes); };
        // The four rows of a vector of the SFPU are there, also if they are all the same.
        for (uint32_t r = 0; r < 4; ++r) noc_async_read(nn::page(far, halves*half_bytes, a, h*half_bytes), get_write_ptr(cb_far)+at+r*half_bytes, half_bytes);
        if (rows == 1) for (uint32_t r = 0; r < 4; ++r) fetch(b, 1, to+r*half_bytes);
        else fetch(b, rows < 16 ? rows : 16, to);
        if (rows == 32) fetch(b+16, 16, to+2048);
    }
    noc_async_read_barrier();
    cb_push_back(cb_near, 4);
    cb_push_back(cb_far, 4);
}
