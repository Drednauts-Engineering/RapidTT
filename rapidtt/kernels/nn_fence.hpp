#pragma once
// Writes to GDDR of a core that has many of them for a few banks. While others read there, GDDR must not owe many replies to writes: then a NoC of the card can stop for
// good (docs/engine.md, 5). So they ask for none, but for the last one to each bank, on the same NoC and in the same channel: its reply says that all of this core
// before it are there, too.
#include "nn_io.hpp"

namespace nn {
inline void post(uint32_t from, uint64_t to, uint32_t bytes) { noc_async_write_one_packet<true, true>(from, to, bytes); }
inline void fence(uint32_t from, uint64_t to, uint32_t bytes) {
    noc_async_posted_writes_flushed();
    noc_async_write_one_packet(from, to, bytes);
}
// The sources can be used again.
inline void gone() { noc_async_posted_writes_flushed(), noc_async_writes_flushed(); }
}  // namespace nn
