#include "nn_io.hpp"

// A line (nn/rows.py) as tiles of 32 x 32 in GDDR, for the operations of TT-NN. Every core writes its own. The tiles of a line of 8 rows
// are the upper halves of the upper two faces; the rows below become zeros. On NoC 0 (docs/engine.md, 5).
namespace {
constexpr uint32_t page = 2048, half = NN_ROWS == 8 ? 256 : 1024;       // bytes: a tile in GDDR, half a tile of the line
constexpr uint32_t apart = NN_ROWS == 8 ? 512 : 1024;                   // from half to half in GDDR
}

void kernel_main() {
    const uint32_t line = get_common_arg_val<uint32_t>(0), each = get_common_arg_val<uint32_t>(1);
    const uint32_t tiles = get_common_arg_val<uint32_t>(2), tensor = get_common_arg_val<uint32_t>(3);
    const uint32_t room = get_write_ptr(0), first = nn::me()*each;
    invalidate_l1_cache();
    for (uint32_t i = 0; i < page; i += 4) *nn::words(room+i) = 0;
    for (uint32_t t = first; t < first+each && t < tiles; ++t) {        // the last core can have less
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t from = line+(2*(t-first)+h)*half, to = room+h*apart;
            for (uint32_t i = 0; i < half; i += 4) *nn::words(to+i) = *nn::words(from+i);
            nn::settle(to+half-4);
        }
        noc_async_write(room, nn::page(tensor, page, t), page);
        noc_async_write_barrier();
    }
}
