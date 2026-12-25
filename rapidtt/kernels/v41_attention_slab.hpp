#pragma once
#include "internal/firmware_common.h"

// Persistent, queue-private, height-sharded uint32 allocation, 11 x 10 workers.
// No CB-to-CB cross-core writes or inter-worker spin waits. Every producer
// drains its NoC before the next program can touch the planes. One layer lives
// at a time except KV panels 4..19, owned by a selector and its followers.
//
// RAPIDTT_PARTS: a card with several parts of 16 heads computes Q_b and O_a for all of them at once (parallel.py). So the queries (raw, then rotated in
// q) and the input of O_a (h) of all are here: those of a part begin `part` tiles, or in h so many heads, behind those of the one before. The
// scores (p) of all parts can be here, too, where the products (pv) of one are.
#ifndef RAPIDTT_PARTS
#define RAPIDTT_PARTS 1
#endif
namespace dsa_l1 {
constexpr uint32_t cores = 110, page = 4096, parts = RAPIDTT_PARTS, part = 8*16;
constexpr uint32_t room(uint32_t tiles) { return (tiles+2*cores-1)/(2*cores); }       // pages of every core for tiles of 2 KiB
constexpr uint32_t scores = room(parts*8*20) > 2 ? room(parts*8*20) : 2;
constexpr uint32_t kv = 0, q = 24, p = q+room(parts*part), pv = p+1, h = p+scores, raw = h+(parts*32+cores-1)/cores,
                   decoded = raw+room(parts*part), pages = decoded+19;                  // parallel._slab
static_assert(8*512*2048 <= (pages-decoded)*cores*page);
static_assert(8*20*16 <= q*cores && 8*20 <= 2*cores && 2*8*8192 == 32*page);
inline uint64_t at(uint32_t base, uint32_t plane, uint32_t i, uint32_t bytes) {
    const uint32_t w = i%cores;
    const auto c = get_virtual_coord_from_worker_logical_coord(w%11, w/11);
    return get_noc_addr(c.x, c.y, base + plane*page + (i/cores)*bytes);
}
inline uint64_t keys(uint32_t base, uint32_t panel, uint32_t k) {
    return at(base, kv, panel*16+k, page);
}
inline uint64_t tile(uint32_t base, uint32_t plane, uint32_t i) {
    return at(base, plane, i, 2048);
}
// A group of eight heads in O_a's native multicast input order. All faces
// and padding runs are contained by one 4 KiB page, even at tile height 8.
inline uint64_t middle(uint32_t base, uint32_t offset) {
    return at(base, h, offset/page, page) + offset%page;
}
} // namespace dsa_l1
