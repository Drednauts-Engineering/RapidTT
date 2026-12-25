#pragma once
#include "internal/firmware_common.h"
#include "mcast.hpp"  // apart: each root sends to its own rectangle, from its top left corner

// Read-once-and-multicast of the activation of the static dense projections (QKV.a, QKV.b, out.a,
// out.b). Instead of every core reading (and for row-major rows re-tiling) the whole activation from
// DRAM, one root core per core rectangle ("group") assembles the CB0 image once and multicasts the
// finished image into the CB0 of every other core of the rectangle, v41_sfpu_products_io.cpp's protocol:
//
//   peers   announce (atomic increment of the root's COUNT, then the atomic barrier) ... wait ready
//   root    image in its own CB0, wait COUNT == peers, write multicast of the image (barrier: every
//           copy landed), then the ready flag multicast (barrier), zero lines
//
// An image that is already in tiles goes out in parts, in the order of K (v41_weight_stream_io.cpp): the peers push each of them into CB0 when it has landed, so
// that compute begins with the first one. ready then counts the parts.
//
// Row-major rows (QKV.a, out.a at B2..B8) additionally tile in parallel: the image is cut into
// K/64 slices (4 faces = 128 bytes of every live row); every core of the rectangle reads and tiles
// its own contiguous run of slices (peers CPU-copy them into a slice buffer, the root straight into
// its CB0) and the peers write their run into the root's CB0 between GO and ARRIVE:
//
//   peers   announce, tile, wait GO, unicast write of the run to the root's CB0, write barrier,
//           ARRIVE increment (atomic barrier), wait ready
//   root    tile, wait COUNT == peers, GO multicast (barrier), wait ARRIVE == peers, image multicast
//
// Rules of the mailbox. A card hangs if one is broken:
//  * the mailbox is the persistent L1 shard allocated when the cards are opened (before any program
//    or trace, weight_stream.allocate_expert_mailbox); v41_expert_input_cast.hpp owns bytes [0, 80), each program
//    kind below (QKV.a, QKV.b, out.a, out.b, a tensor-parallel out.b slice) owns one block of five lines
//    at BASE + kind*BLOCK, so two programs with different core sets never share a line;
//  * every flag has a 16-byte line of its own, so a 4-byte NoC write keeps its offset mod 16 at the
//    source and at the destination;
//  * one sender per rectangle: a single root multicasts to the rectangle, never several into one
//    rectangle (out.a: eight roots, one per disjoint row of eleven cores).
// A kind's lines are only ever used between one fixed root and its fixed peers: a peer can increment
// COUNT of the next program only after it received ready of this one, which the root sends after it
// has consumed (and zeroed) COUNT and ARRIVE. All lines are zero between programs (the root's
// COUNT of the next program may already hold early increments of fast peers; it is zero at its wait
// start only in the sense of the count of the program being waited for).
namespace pcast {
constexpr uint32_t BASE = 80, BLOCK = 80, KINDS = 5;
// Byte offsets inside a kind's block. COUNT and ARRIVE count at the root, GO and ready are set at the
// peers, ONE is the root's constant source word for the two semaphore multicasts.
constexpr uint32_t COUNT = 0, GO = 16, ONE = 32, ARRIVE = 48, READY = 64;
static_assert(BASE >= 80 && BASE + KINDS*BLOCK <= 512 && BLOCK == 5*16);
static_assert(COUNT % 16 == 0 && GO % 16 == 0 && ONE % 16 == 0 && ARRIVE % 16 == 0 && READY % 16 == 0);

#ifndef RAPIDTT_CAST_CHUNK
#define RAPIDTT_CAST_CHUNK 8192
#endif

// The group is a W x H rectangle of logical worker coordinates whose corner (x0, y0) is the root.
template<uint32_t W, uint32_t H>
struct Cast {
    static constexpr uint32_t cores = W*H, peers = cores-1;
    static_assert(peers >= 1 && W >= 1 && H >= 1 && W <= 16 && H <= 16);

    uint32_t box;     // address of this kind's block (same on every core)
    uint32_t x0, y0;  // logical coordinates of the root
    uint32_t index;   // 0: root; peers 1..cores-1 (row-major inside the rectangle)

    inline bool root() const { return index == 0; }

    inline volatile tt_l1_ptr uint32_t* word(uint32_t line) const {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + line);
    }
    inline uint64_t at_root(uint32_t addr) const {
        const auto c = get_virtual_coord_from_worker_logical_coord(x0, y0);
        return get_noc_addr(c.x, c.y, addr);
    }
    inline uint64_t at_group(uint32_t addr) const {
        const auto lo = get_virtual_coord_from_worker_logical_coord(x0, y0);
        const auto hi = get_virtual_coord_from_worker_logical_coord(x0+W-1, y0+H-1);
        return get_noc_multicast_addr(lo.x, lo.y, hi.x, hi.y, addr);
    }

    // ---- peers ------------------------------------------------------------------------------
    // "This core runs the program": from here on the root may write this core's CB0.
    inline void announce() const {
        noc_semaphore_inc(at_root(box + COUNT), 1);
        noc_async_atomic_barrier();
    }
    inline void wait_go() const {
        noc_semaphore_wait(word(GO), 1);
        noc_semaphore_set(word(GO), 0);
    }
    inline void arrived() const {
        noc_semaphore_inc(at_root(box + ARRIVE), 1);
        noc_async_atomic_barrier();
    }
    // So many parts have landed in this core's CB0. The peer that has seen the last one says taken().
    inline uint32_t landed() const {
        invalidate_l1_cache();
        return *word(READY);
    }
    inline void taken() const { noc_semaphore_set(word(READY), 0); }
    // The image has not landed yet (non-blocking look at the ready flag).
    inline bool pending() const {
        invalidate_l1_cache();
        return *word(READY) == 0;
    }
    // The whole image has landed in this core's CB0.
    inline void collect() const {
        noc_semaphore_wait(word(READY), 1);
        noc_semaphore_set(word(READY), 0);
    }

    // ---- root -------------------------------------------------------------------------------
    // Every peer runs the program (its CB0 may be written).
    inline void wait_peers() const {
        noc_semaphore_wait(word(COUNT), peers);
        noc_semaphore_set(word(COUNT), 0);
    }
    // The root runs the program: peers may write their runs into its CB0.
    inline void go() const {
        noc_semaphore_set(word(ONE), 1);
        mcast::flag(box + ONE, at_group(box + GO), peers);
        noc_async_write_barrier();
    }
    inline void wait_arrivals() const {
        noc_semaphore_wait(word(ARRIVE), peers);
        noc_semaphore_set(word(ARRIVE), 0);
    }
    inline void publish_part(uint32_t cb0, uint32_t off, uint32_t bytes) const {
        for (uint32_t at = 0; at < bytes; at += RAPIDTT_CAST_CHUNK) {
            const uint32_t n = bytes-at < RAPIDTT_CAST_CHUNK ? bytes-at : RAPIDTT_CAST_CHUNK;
            mcast::write(cb0+off+at, at_group(cb0+off+at), n, peers);
        }
    }
    inline void publish_done() const {
        noc_async_write_barrier();
        noc_semaphore_set(word(ONE), 1);
        mcast::flag(box + ONE, at_group(box + READY), peers);
        noc_async_write_barrier();
        noc_semaphore_set(word(ONE), 0);
    }
    // The next part, and then how many there are: a flag can overtake data that nobody has answered for (docs/engine.md, 5).
    inline void publish_next(uint32_t cb0, uint32_t off, uint32_t bytes, uint32_t parts) const {
        publish_part(cb0, off, bytes);
        noc_async_write_barrier();
        *word(ONE) = parts;
        const uint32_t written = *word(ONE);        // is in L1 before the NoC reads it
        asm volatile("and x0, x0, %0" : : "r"(written) : "memory");
        mcast::flag(box + ONE, at_group(box + READY), peers);
    }
    inline void publish_end() const {
        noc_async_write_barrier();
        noc_semaphore_set(word(ONE), 0);
    }
    // Image -> every peer's CB0 (same address), then ready. The data of every chunk has landed (write
    // barrier counts the acknowledgements of all destinations) before the flag is sent.
    inline void publish(uint32_t cb0, uint32_t bytes) const {
        publish_part(cb0, 0, bytes);
        publish_done();
    }
};

// Row-major rows -> face-major CB0 image. A slice is 4 faces (64 columns, 128 bytes of each row); the
// image holds [face][row][16 BF16] = 32 bytes per (face, row), m rows per face, so slice s occupies
// the contiguous bytes [s*m*128, (s+1)*m*128). Core `index` of P cores tiles `count(index)` slices
// starting at `first(index)` (the first S%P cores one more, and nothing for the last ones if there are more cores than slices).
template<uint32_t blocks, uint32_t m, uint32_t P>
struct Slices {
    static constexpr uint32_t S = blocks*4, base = S/P, rem = S%P, most = base + (rem ? 1 : 0);
    static constexpr uint32_t slice = m*128;      // image bytes of one slice
    static constexpr uint32_t row_run = most*128; // staged bytes of one row (upper bound)
    static_assert(m >= 2 && m <= 8);
    static inline uint32_t first(uint32_t index) { return index*base + (index < rem ? index : rem); }
    static inline uint32_t count(uint32_t index) { return base + (index < rem ? 1 : 0); }
    // Staging layout in CB2: m row runs, then the slice buffer of a peer.
    static constexpr uint32_t staged_bytes = m*row_run, buffer_bytes = most*slice;

    // Tile `count` slices of `rows` live rows into `out` (the run's first image byte), zero the
    // rows rows..m-1 of every face. `run` points at row 0's staged bytes, row r at run + r*row_run.
    static inline void tile(uint32_t run, uint32_t out, uint32_t n, uint32_t rows) {
        for (uint32_t j = 0; j < n; ++j) {
            for (uint32_t q = 0; q < 4; ++q) {
                auto* face = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out + (j*4+q)*m*32);
                for (uint32_t r = 0; r < rows; ++r) {
                    const auto* src = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(run + r*row_run + j*128 + q*32);
                    auto* dst = face + r*8;
#pragma GCC unroll 8
                    for (uint32_t v = 0; v < 8; ++v) dst[v] = src[v];
                }
                for (uint32_t r = rows; r < m; ++r) {
                    auto* dst = face + r*8;
#pragma GCC unroll 8
                    for (uint32_t v = 0; v < 8; ++v) dst[v] = 0;
                }
            }
        }
    }
};
}  // namespace pcast
