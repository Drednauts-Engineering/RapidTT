#pragma once

#ifndef __riscv
#ifndef noc_async_read_one_packet
#define noc_async_read_one_packet noc_async_read
#endif
#ifndef noc_async_write_one_packet
#define noc_async_write_one_packet noc_async_write
#endif
#endif

namespace expert_fold {
constexpr bool owner = RAPIDTT_COMBINE_OWNER;
#ifdef DUAL_SHARED
constexpr bool common = true, dual = true;
#else
constexpr bool common = owner, dual = false;
#endif
constexpr uint32_t width = 5120, slots = 6, pitch = 2048, missing = 0xffffffffu;
// EP_SOLO: a hub without a leaf. It computes the shared expert itself: in the packet's place are its rows, or nothing to read.
// EP_BOTH: the only rank. It has the results of both shards: nothing comes from another one, and its place has nothing to read.
#ifdef EP_BOTH
constexpr bool both = true;
#else
constexpr bool both = false;
#endif
static_assert(!both || (owner && !dual));
constexpr uint32_t lanes = RAPIDTT_COMBINE_LANES, bytes = lanes*4, strips = width/lanes;
static_assert(lanes%64 == 0 && (pitch%bytes == 0 || bytes <= pitch) && width%lanes == 0);

// Page zero preserves the original dispatch maps, even invalid entries.
// The payload uses slot numbers, not the source's expert-major page numbers.
template<class Packet>
inline auto packet_addr(const Packet& packet, uint32_t row, uint32_t slot, uint32_t col) {
    const uint32_t offset = ((row*(slots+common)+slot)*width+col)*4;
    return packet.get_noc_addr(1+offset/pitch, offset%pitch);
}

template<class Buf>
inline void fetch_paged(const Buf& buf, uint32_t base_page, uint32_t byte_off, uint32_t dst) {
    if constexpr (pitch % bytes == 0) {
        noc_async_read_one_packet(buf.get_noc_addr(base_page + byte_off/pitch, byte_off%pitch), dst, bytes);
    } else {
        const uint32_t page = base_page + byte_off/pitch, off = byte_off%pitch;
        const uint32_t first = pitch - off < bytes ? pitch - off : bytes;
        noc_async_read_one_packet(buf.get_noc_addr(page, off), dst, first);
        if (first < bytes) noc_async_read_one_packet(buf.get_noc_addr(page + 1), dst + first, bytes - first);
    }
}

template<class Packet>
inline void fetch_packet(const Packet& packet, uint32_t row, uint32_t slot, uint32_t col, uint32_t dst) {
    fetch_paged(packet, 1 + (row*(slots+common) + slot)*(width*4/pitch), col*4, dst);
}

template<class Buf>
inline void write_paged(const Buf& buf, uint32_t base_page, uint32_t byte_off, uint32_t src) {
    if constexpr (pitch % bytes == 0) {
        noc_async_write_one_packet(src, buf.get_noc_addr(base_page + byte_off/pitch, byte_off%pitch), bytes);
    } else {
        const uint32_t page = base_page + byte_off/pitch, off = byte_off%pitch;
        const uint32_t first = pitch - off < bytes ? pitch - off : bytes;
        noc_async_write_one_packet(src, buf.get_noc_addr(page, off), first);
        if (first < bytes) noc_async_write_one_packet(src + first, buf.get_noc_addr(page + 1), bytes - first);
    }
}

// Gather live terms in route order, append remote only if fewer than six,
// and leave slot six for shared. With both shards those of the first one come
// first. The last three cache lines hold the maps and route until the reader
// replaces the route with the live term count, and that of the first shard.
constexpr uint32_t tiles = RAPIDTT_COMBINE_TILES, meta_at = tiles*1024-3*16;
static_assert(tiles <= 4 && meta_at >= (slots+1+dual)*lanes);
} // namespace expert_fold
