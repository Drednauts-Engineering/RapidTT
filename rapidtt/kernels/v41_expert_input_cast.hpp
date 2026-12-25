#pragma once
#include "internal/firmware_common.h"
#include "mcast.hpp"  // one: worker 0

// The input of Gate and Up (M=8, gx x gy >= 80 workers) in CB0 of every core. Each 128-byte
// K slice of each live row is read from DRAM once per card instead of once per core.
// Worker w < 80 owns CB0 faces [4w, 4w+4) (one 1 KiB slice: CB0 is face-major, eight
// 32-byte lane rows per face). Senders write their slice into worker 0's CB0; worker 0
// alone multicasts the whole image, exactly like v41_sfpu_products_io.cpp's input: every peer
// increments the root's count, the root waits for all of them, writes, barriers, then
// multicasts a ready flag (NoC 0, non-loopback, sender inside the rectangle).
// Mailbox: persistent L1 line per core, same address everywhere, zero between
// programs. Every flag has its own 16-byte line so a 4-byte NoC write keeps the same
// offset mod 16 at source and destination (as v41_sfpu_products_io and v41_sfpu_grid_io place theirs).
namespace xcast {
constexpr uint32_t gx = RAPIDTT_GRID_X, gy = RAPIDTT_GRID_Y, workers = gx*gy, senders = 80, faces = 4, slice = 1024;
static_assert(workers >= senders && senders*slice == 80*1024);
// Byte offsets of the 16-byte lines: handshakes and arrivals count at the root.
constexpr uint32_t X_COUNT = 0, X_GO = 16, X_ONE = 32, X_ARRIVE = 48, X_READY = 64, X_LINES = 80;

inline volatile tt_l1_ptr uint32_t* word(uint32_t mailbox, uint32_t offset) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox + offset);
}

inline uint64_t grid(uint32_t addr) {
    const auto lo = get_virtual_coord_from_worker_logical_coord(0, 0);
    const auto hi = get_virtual_coord_from_worker_logical_coord(gx-1, gy-1);
    return get_noc_multicast_addr(lo.x, lo.y, hi.x, hi.y, addr);
}

inline uint64_t root(uint32_t addr) {
    const auto c = get_virtual_coord_from_worker_logical_coord(0, 0);
    return get_noc_addr(c.x, c.y, addr);
}

// ID 0 also counts multicast replies at the root; it need not be zero after a broadcast.
constexpr uint32_t INPUT = 6;
inline void own_reads() {
#ifdef EP_SOON
    noc_async_read_barrier_with_trid(INPUT);
#else
    noc_async_read_barrier();
#endif
}

// Returns once every worker runs this program (root) / the root does (peers).
inline void begin(uint32_t mailbox, uint32_t w) {
    if (w) {
        noc_semaphore_inc(root(mailbox + X_COUNT), 1);
        noc_async_atomic_barrier();
        noc_semaphore_wait(word(mailbox, X_GO), 1);
        noc_semaphore_set(word(mailbox, X_GO), 0);
    } else {
        noc_semaphore_wait(word(mailbox, X_COUNT), workers-1);
        noc_semaphore_set(word(mailbox, X_COUNT), 0);
        noc_semaphore_set(word(mailbox, X_ONE), 1);
        mcast::flag(mailbox + X_ONE, grid(mailbox + X_GO), workers-1);
        noc_async_write_barrier();
    }
}

// Worker w < 80: live rows' K slice -> own CB0 faces; peers also copy it to the root.
// The root then publishes the whole CB0 image to every peer.
template<typename X>
inline void send(uint32_t mailbox, uint32_t w, const X& x, uint32_t mask, uint32_t cb0, uint32_t stage) {
    if (w < senders) {
        constexpr uint32_t bytes = faces*32;
        static_assert(bytes % NOC_DRAM_READ_ALIGNMENT_BYTES == 0 && 32 % NOC_L1_READ_ALIGNMENT_BYTES == 0);
#ifdef EP_SOON
        noc_async_read_set_trid(INPUT);
#endif
        uint32_t live = 0;
        for (uint32_t r = 0; r < 8; ++r) {
            if (!(mask & (1u << r))) continue;
            noc_async_read(x.get_noc_addr(r, bytes*w), stage + bytes*r, bytes);
            ++live;
        }
        own_reads();
        const uint32_t base = cb0 + slice*w;
        noc_async_read_one_packet_set_state(get_noc_addr(stage), 32);
        for (uint32_t r = 0; r < 8; ++r) {
            if (!(mask & (1u << r))) continue;
#pragma GCC unroll 4
            for (uint32_t f = 0; f < faces; ++f)
                noc_async_read_one_packet_with_state<false>(stage + bytes*r + 32*f, base + (8*f + r)*32);
        }
        noc_async_read_inc_num_issued(faces*live);
        own_reads();
#ifdef EP_SOON
        noc_async_read_set_trid(0);
#endif
        if (w) {
            noc_async_write(base, root(base), slice);
            noc_async_write_barrier();
            noc_semaphore_inc(root(mailbox + X_ARRIVE), 1);
            noc_async_atomic_barrier();
        }
    }
    if (w == 0) {
        noc_semaphore_wait(word(mailbox, X_ARRIVE), senders-1);
        noc_semaphore_set(word(mailbox, X_ARRIVE), 0);
        constexpr uint32_t image = senders*slice, chunk = 8192;
        static_assert(image % chunk == 0);
        for (uint32_t at = 0; at < image; at += chunk)
            mcast::write(cb0 + at, grid(cb0 + at), chunk, workers-1);
        // Data lands before the ready flag (v41_sfpu_products_io.cpp ordering).
        noc_async_write_barrier();
        mcast::flag(mailbox + X_ONE, grid(mailbox + X_READY), workers-1);
        noc_async_write_barrier();
        noc_semaphore_set(word(mailbox, X_ONE), 0);
        noc_semaphore_set(word(mailbox, X_READY), 1);
    }
}

// CB0 producer: the whole image landed. Restores the zero mailbox line.
inline void collect(uint32_t mailbox) {
    noc_semaphore_wait(word(mailbox, X_READY), 1);
    noc_semaphore_set(word(mailbox, X_READY), 0);
}
}  // namespace xcast
