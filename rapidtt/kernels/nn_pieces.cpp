#include "nn_io.hpp"

// 32 rows of a chunk become a line (nn/pieces.py). Every core gets its own tiles of it. On NoC 0 (docs/engine.md, 5).
void kernel_main() {
    constexpr uint32_t tile = 2048, each = NN_EACH, tiles = NN_TILES;    // bytes in BF16. tiles: of the line
    const uint32_t line = get_common_arg_val<uint32_t>(0), chunk = get_common_arg_val<uint32_t>(1), piece = get_common_arg_val<uint32_t>(2);
    const uint32_t me = nn::me();
    if (me*each >= tiles) return;
    for (uint32_t i = 0; i < each; ++i) {
        const uint32_t t = me*each+i, to = line+i*tile;
        if (t < tiles) noc_async_read(nn::page(chunk, tile, piece*tiles+t), to, tile);
        else for (uint32_t w = 0; w < tile; w += 4) *nn::words(to+w) = 0;       // room behind the end of a line has zeros
    }
    noc_async_read_barrier();
}
