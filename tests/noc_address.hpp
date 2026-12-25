// For the simulators that run both halves of a kernel. A DRAM bank of Blackhole has one endpoint per NoC. If both NoCs use the same one
// while something writes to DRAM, the card stops (docs/engine.md, section 5). So the address of a DRAM page carries the NoC that it was
// resolved for, and a transfer refuses the address of the other NoC. The mark stays when a kernel splits an address into words.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace noc_address {
constexpr uint64_t mark(unsigned noc) { return uint64_t(1) << (62 + noc); }

inline uint64_t resolve(uint64_t address, unsigned noc) { return address | mark(noc); }

// The address without its mark, for a transfer on this NoC. Addresses in L1 have none.
inline uint64_t use(uint64_t address, unsigned noc) {
    if (address & mark(1 - noc)) {
        std::fprintf(stderr, "NoC %u uses a DRAM address that was resolved for NoC %u\n", noc, 1 - noc);
        std::abort();
    }
    return address & ~mark(noc);
}
}  // namespace noc_address
