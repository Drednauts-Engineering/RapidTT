#include "nn_io.hpp"
#include "nn_residual_chunk.hpp"

// On NoC 1: the scales, the sums between the cores of a group, and what comes out to GDDR. Common arguments: z, the scales in BF16, the first page of
// those behind the part and of those before the next one, and where x goes, too. The semaphore: parts whose sums have come.
using namespace chunk;

void kernel_main() {
    const uint32_t z = get_common_arg_val<uint32_t>(0), scales = get_common_arg_val<uint32_t>(1), tap = get_common_arg_val<uint32_t>(4);
    const Mine mine(nn::me());
    const uint32_t group = nn::me()-mine.part, arrived = get_semaphore(0);

    for (uint32_t k = 0; k < 2; ++k)
        for (uint32_t at = 0, n; at < 64*mine.tiles; at += n) {
            const uint32_t from = 64*mine.first+at, left = bf16-from%bf16;
            n = 64*mine.tiles-at < left ? 64*mine.tiles-at : left;
            noc_async_read(nn::page(scales, bf16, get_common_arg_val<uint32_t>(2+k)+from/bf16, from%bf16), get_write_ptr(cb_scale)+k*scale_tiles*bf16+at, n);
        }
    noc_async_read_barrier();
    cb_push_back(cb_scale, 2*scale_tiles);

    const uint32_t places = get_write_ptr(cb_parts)+mine.part*mine.rows*fp32;
    for (uint32_t r = 0; r < mine.rows; ++r) {
        cb_wait_front(cb_sums, r+1);
        for (uint32_t k = 0; k < parts; ++k) noc_async_write(get_read_ptr(cb_sums)+r*fp32, nn::at(group+k, places+r*fp32), fp32);
    }
    noc_async_write_barrier();                              // a flag can overtake what was written before it
    for (uint32_t k = 0; k < parts; ++k) nn::raise(group+k, arrived);
    nn::until(nn::words(arrived), parts);
    cb_push_back(cb_parts, parts*mine.rows);

    for (uint32_t r = 0; r < mine.rows; ++r)
        for (uint32_t t = 0; t < mine.tiles; t += 2) {
            const uint32_t page = (mine.row+r*groups)*columns+mine.first+t;
            cb_wait_front(cb_out, 2);
            for (uint32_t i = 0; i < 2; ++i) noc_async_write(get_read_ptr(cb_out)+i*bfp8, nn::page(z, bfp8, page+i), bfp8);
            if (NN_TAP) {
                cb_wait_front(cb_tap, 2);
                for (uint32_t i = 0; i < 2; ++i) noc_async_write(get_read_ptr(cb_tap)+i*bfp8, nn::page(tap, bfp8, page+i), bfp8);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 2);
            if (NN_TAP) cb_pop_front(cb_tap, 2);
        }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
