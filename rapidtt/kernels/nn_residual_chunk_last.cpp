#include "nn_io.hpp"
#include "nn_residual_chunk.hpp"

// The last row of x as the first one of a line in BF16, whose other rows are zeros, from the L1 of the cores that have it. If every card has rows of its
// own, the line is zeros on the other cards. A core makes NN_EACH tiles of NN_HEIGHT rows. Common arguments: the area of the cores, the table of the
// chunk, x.
using namespace chunk;

void kernel_main() {
    constexpr uint32_t tile = 64*NN_HEIGHT, face = 32*(NN_HEIGHT < 16 ? NN_HEIGHT : 16), card_rows = 32*tall;
    const uint32_t out = get_write_ptr(cb_kept), x = get_common_arg_val<uint32_t>(2);
    for (uint32_t i = 0; i < NN_EACH*tile/4; ++i) nn::words(out)[i] = 0;
    nn::settle(out+NN_EACH*tile-4);
    invalidate_l1_cache();
    const uint32_t card = *nn::words(get_common_arg_val<uint32_t>(0)), row = *nn::words(get_common_arg_val<uint32_t>(1))-1;
    if (NN_DIVIDED && row/card_rows != card) return;
    const uint32_t r = row%card_rows/32, line = row%32, group = r%groups*parts;
    for (uint32_t e = 0; e < NN_EACH; ++e) {
        const uint32_t t = nn::me()*NN_EACH+e;
        if (t >= columns) break;
        uint32_t part = 0;
        while (begin(part+1) <= t) ++part;
        const uint32_t from = x+(r/groups*most+t-begin(part))*bf16+line/16*1024+line%16*32;
        for (uint32_t right = 0; right < 2; ++right) noc_async_read(nn::at(group+part, from+512*right), out+e*tile+right*face, 32);
    }
    noc_async_read_barrier();
}
