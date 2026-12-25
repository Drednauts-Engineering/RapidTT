#include "nn_column.hpp"
#if NN_TOLD
#include "nn_ring.hpp"
#endif

// A narrow product (nn/early.py), on both movers of the i-th of its cores: it computes tile i of the line that comes out. The first one also
// brings x and takes the tile away. NN_LATER: clocks until they ask for the matrix, for the router beside them has more to do behind its own one. With NN_TOLD the memory that fills rings with weights stands still until this one has its part (nn_ring.hpp).
void kernel_main() {
    nn::mark(0);
    const uint32_t start = nn::clock();
    const uint32_t x = get_common_arg_val<uint32_t>(0), matrix = get_common_arg_val<uint32_t>(1), i = nn::column::number(nn::me());
    if (noc_index == 1) {
        while (nn::clock()-start < NN_LATER) {}
        return nn::column::read<2, NN_INPUTS, NN_PAGE>(matrix, i, [](uint32_t) {});
    }
    cb_reserve_back(0, NN_INPUTS);
    nn::column::ask(x, get_write_ptr(0), NN_INPUTS, NN_BYTES, NN_EACH, i, NN_OUTPUTS);
    while (nn::clock()-start < NN_LATER) {}
    nn::column::read<1, NN_INPUTS, NN_PAGE>(matrix, i, [](uint32_t p) { nn::column::give_x(0, p); });
#if NN_TOLD
    nn::ring::resume(nn::me(), NN_TOLD, NN_COMMONS-3*NN_TOLD);
#endif
    cb_wait_front(16, 1);
    nn::column::forget(matrix);
#ifdef NN_PARTS_OWN                                         // the other cards make the other tiles: Parts in nn/moe.py
    const uint32_t card = *nn::words(get_common_arg_val<uint32_t>(3)), core = NN_PARTS_FIRST+i/NN_PARTS_EACH, at = card*NN_PARTS_EACH+i%NN_PARTS_EACH;
#else
    const uint32_t core = i/NN_EACH_OUT, at = i%NN_EACH_OUT;
#endif
    noc_async_write_one_packet(get_read_ptr(16), nn::at(core, get_common_arg_val<uint32_t>(2)+at*NN_BYTES), NN_BYTES);
    noc_async_write_barrier();
#if NN_TOLD
    noc_async_atomic_barrier();
#endif
    nn::mark(4);
}
