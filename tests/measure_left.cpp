// For tests/test_measure.py: it asks a neighbour for things, and does not wait for some of them. NN_LEAVES: 0 nothing, 1 reads, 2 writes, 3 atomics,
// 4 writes that have gone, but nobody has said that they are there.
#include "nn_io.hpp"

void kernel_main() {
    constexpr uint32_t size = 16384;
    const uint32_t room = get_write_ptr(0), other = nn::me()^1, flag = get_semaphore(0);
    noc_async_read(nn::at(other, room), room, 64);
    noc_async_read_barrier();
    if constexpr (NN_LEAVES == 1) {                         // 640 kB: 7 us. Whoever comes next on this core starts before all is there
        for (uint32_t i = 0; i < 40; ++i) noc_async_read(nn::at(other, room), room, size);
    }
    if constexpr (NN_LEAVES == 2 || NN_LEAVES == 4) noc_async_write(room, nn::at(other, room), size);
    if constexpr (NN_LEAVES == 4) noc_async_writes_flushed();
    if constexpr (NN_LEAVES == 3) nn::raise(other, flag);
    if constexpr (NN_LEAVES == 0) {                         // reads that have a number, and somebody asks for it
        noc_async_read_set_trid(3);
        noc_async_read(nn::at(other, room), room, 64);
        noc_async_read_barrier_with_trid(3);
        noc_async_read_set_trid(0);
        noc_async_write(room, nn::at(other, room), 64);
        nn::raise(other, flag);
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    }
}
