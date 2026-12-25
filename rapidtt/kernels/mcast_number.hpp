#pragma once
// Multicasts of mcast.hpp, whose rules hold here too, that have a number of the NoC, 1 to 15. It counts for each number what is on its way, apart from
// that of others: one up for a multicast, and one down for each core that has answered. So a sender knows of several ones which have landed
// (nn_chunk_root.cpp).
#include "mcast.hpp"  // one: or the pattern of the kernel

namespace mcast {
#ifdef __riscv
FORCE_INLINE void write(uint32_t src, uint64_t dst, uint32_t bytes, uint32_t dests, uint32_t number) {
    tt_buf_rw::note_opaque();
    ncrisc_noc_fast_write_any_len<noc_mode, true>(noc_index, write_cmd_buf, src, dst, bytes, NOC_MULTICAST_WRITE_VC,
                                                  /*mcast=*/true, /*linked=*/false, dests, /*multicast_path_reserve=*/false, /*posted=*/false, number);
}
FORCE_INLINE void flag(uint32_t src, uint64_t dst, uint32_t dests, uint32_t number) {
    ncrisc_noc_fast_write_any_len<noc_mode, true>(noc_index, write_reg_cmd_buf, src, dst, 4, NOC_MULTICAST_WRITE_VC,
                                                  /*mcast=*/true, /*linked=*/false, dests, /*multicast_path_reserve=*/false, /*posted=*/false, number);
}
#else
template <class Address>
inline void write(uint32_t src, Address dst, uint32_t bytes, uint32_t dests, uint32_t) { write(src, dst, bytes, dests); }
template <class Address>
inline void flag(uint32_t src, Address dst, uint32_t dests, uint32_t) { flag(src, dst, dests); }
#endif
}  // namespace mcast
