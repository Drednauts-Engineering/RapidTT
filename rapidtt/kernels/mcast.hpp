#pragma once
// Multicast writes that do not reserve their path. Include after the dataflow API.
//
// TT-Metal's noc_async_write_multicast and noc_semaphore_set_multicast always set NOC_CMD_PATH_RESERVE. On Blackhole
// such a broadcast can lose a flit and hang the NoC, namely when a router two or more hops away refuses the
// reservation because another broadcast holds the virtual channel there (tt-isa-documentation,
// BlackholeA0/NoC/MemoryMap.md, NOC_CTRL bit 8; tt-metal issue 66695). Without the reservation nothing can be lost
// and nobody waits for its round trip, but broadcasts of different senders whose trees meet can block each other.
//
// The tree of a broadcast on NoC 0 (NoC 1 mirrors it: left and up): along the sender's row to the first column of the
// rectangle, only if the sender's column is outside of it; from there down through all rows of the rectangle; in each
// of these rows to the right, around the edge if necessary, until all columns are covered. A packet of more than 256
// bytes holds what it already has while it waits for the rest, in no fixed order. A few rows and columns sent at the
// same time therefore hang at once. All broadcasts in flight on one NoC have to follow one of these patterns, which
// each user names where it includes this header:
//   one    one sender. Another one may start after its write barrier (all acknowledgements). With several rectangles
//          its own packets can block each other, unless it stands in the corner where each tree starts: add such a
//          case to tests/test_multicast.py, which checks every kernel.
//   apart  the trees of different senders share no link and no receiver. Rows and columns count as apart only in
//          separate phases, when no multicast of one kind starts before those of the other have landed.
//   ring   several cores of one row (or column) send to exactly this row (column). No sender receives its own copy.
namespace mcast {
#ifdef __riscv
FORCE_INLINE void write(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t dests) {
    tt_buf_rw::note_opaque();
    ncrisc_noc_fast_write_any_len<noc_mode>(noc_index, write_cmd_buf, src, dst, bytes, NOC_MULTICAST_WRITE_VC,
                                            /*mcast=*/true, /*linked=*/false, dests, /*multicast_path_reserve=*/false);
}
// One packet with a transaction ID of its own (nn_casts.hpp).
FORCE_INLINE void packet(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t dests, uint32_t id) {
    tt_buf_rw::note_opaque();
    while (!noc_cmd_buf_ready(noc_index, write_cmd_buf));
    ncrisc_noc_fast_write<noc_mode, /*use_trid=*/true>(noc_index, write_cmd_buf, src, dst, bytes, NOC_MULTICAST_WRITE_VC, /*mcast=*/true,
                                                       /*linked=*/false, dests, /*multicast_path_reserve=*/false, /*posted=*/false, id);
}
// A 4-byte flag. The word at src must stay unchanged until the next write barrier.
FORCE_INLINE void flag(uint32_t src, uint64_t dst, uint32_t dests) {
    ncrisc_noc_fast_write_any_len<noc_mode>(noc_index, write_reg_cmd_buf, src, dst, 4, NOC_MULTICAST_WRITE_VC,
                                            /*mcast=*/true, /*linked=*/false, dests, /*multicast_path_reserve=*/false);
}
#else
// CPU tests provide the TT-Metal calls.
template <class Address>
inline void write(uint32_t src, Address dst, uint32_t bytes, uint32_t dests) { noc_async_write_multicast(src, dst, bytes, dests); }
template <class Address>
inline void packet(uint32_t src, Address dst, uint32_t bytes, uint32_t dests, uint32_t) { noc_async_write_multicast(src, dst, bytes, dests); }
template <class Address>
inline void flag(uint32_t src, Address dst, uint32_t dests) { noc_semaphore_set_multicast(src, dst, dests); }
#endif
}  // namespace mcast
