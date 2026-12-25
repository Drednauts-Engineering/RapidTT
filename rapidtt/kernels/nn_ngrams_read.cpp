#include "nn_io.hpp"
#include "nn_ngrams.hpp"

// A line core gets its columns of the products from the cores that made them, and its weights: one page with the scales of the three norms
// and the taps of the streams, in tiles of 16 rows.
using namespace ngrams;

void kernel_main() {
    const uint32_t c = nn::me(), line = get_common_arg_val<uint32_t>(0), each = get_common_arg_val<uint32_t>(1);
    const uint32_t key = get_common_arg_val<uint32_t>(2), value = get_common_arg_val<uint32_t>(3), weights = get_common_arg_val<uint32_t>(4);
    const uint32_t bytes = get_tile_size(cb_key), small = get_tile_size(cb_scales);
    const auto get = [&](uint32_t tile, uint32_t to) { noc_async_read(nn::at(tile/each, line+tile%each*bytes), to, bytes); };
    cb_reserve_back(cb_key, streams), cb_reserve_back(cb_value, 1), cb_reserve_back(cb_scales, 3), cb_reserve_back(cb_taps, streams);
    for (uint32_t s = 0; s < streams; ++s) get(key+s*parts+c, get_write_ptr(cb_key)+s*bytes);
    get(value+c, get_write_ptr(cb_value));
    const uint64_t page = nn::page(weights, (3+streams)*small, c);
    noc_async_read(page, get_write_ptr(cb_scales), 3*small);
    noc_async_read(page+3*small, get_write_ptr(cb_taps), streams*small);
    noc_async_read_barrier();
    cb_push_back(cb_key, streams), cb_push_back(cb_value, 1), cb_push_back(cb_scales, 3), cb_push_back(cb_taps, streams);
}
