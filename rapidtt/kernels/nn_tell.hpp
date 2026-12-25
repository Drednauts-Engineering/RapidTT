#pragma once
// Data for all cores of a rectangle, and the flag that they are there. A flag that a multicast sets behind another multicast of data can be
// seen before them: L1 takes a packet in four streams, nothing orders one against the other, and the two leave the core from different
// queues (docs/engine.md, 5). It does happen: on cores that compute, up to once in 4,000 times. noc_async_writes_flushed() between them says
// only that the data have left. So the sender waits until the NoC has answered for all of them: not once in 200 million times, and .28 us
// (tests/test_nn_bench.py: test_order). The receivers wait with nn::until, as for any flag.
//
// The kernel that calls this names its own pattern, as for mcast::write, whose tree the flag takes.
#include "nn_io.hpp"
#include "mcast.hpp"  // one: or that of the kernel, which sends the data the same way

namespace nn {
// The flag is at the same address on all cores, also here. dests: how many of the cores are not this one.
inline void tell_all(uint32_t first, uint32_t last, uint32_t flag, uint32_t value, uint32_t dests) {
    noc_async_write_barrier();
    *words(flag) = value;
    settle(words(flag));
    mcast::flag(flag, over(first, last, flag), dests);
}
}  // namespace nn
