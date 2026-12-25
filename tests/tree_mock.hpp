// The TT data-movement API on the host, for the readers of trees (tests/test_v41_draft_tree.py).
//
// The real sources of the kernels are compiled against these definitions. Every NoC transfer is an immediate memcpy. DRAM tensors are
// arrays of the host, named by small handles (graph_arg values). The L1 of a worker (pages of circular buffers, scratch, zeros) lies in a
// MAP_32BIT arena, so the uint32 L1 addresses of the kernels are real pointers. A circular buffer is an unbounded FIFO: all of a reader can
// run before its consumer, and every page that is pushed is kept for the comparison. Nothing is computed here.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <sys/mman.h>
#include <vector>
#include "noc_address.hpp"

namespace mock {
inline uint8_t* arena = nullptr;
inline uint64_t arena_size = 0, arena_used = 0;
inline uint8_t* zeros = nullptr;
inline uint32_t args[96];
inline unsigned noc = 0;            // of the half that runs
inline uint8_t* handles[64];        // DRAM handle h (graph_arg value 0x1000+h) -> host bytes
inline uint64_t handle_bytes[64];
inline uint8_t* slab = nullptr;     // 110 workers x 48 x 4 KiB (dsa_l1), base address SLAB
inline uint64_t invalidates = 0, faults = 0;
constexpr uint32_t HANDLE = 0x1000, SLAB = 0x100000, SLAB_BYTES = 48*4096;

inline void fail(const char* what) {
    std::fprintf(stderr, "tree_mock: %s\n", what);
    ++faults;
    std::abort();
}

inline uint8_t* low(uint64_t bytes) {
    bytes = (bytes+63) & ~uint64_t(63);
    if (arena_used+bytes > arena_size) fail("arena exhausted");
    uint8_t* p = arena+arena_used;
    arena_used += bytes;
    return p;
}

struct Chunk { uint32_t addr, pages; };
struct Cb {
    uint32_t page = 0;
    uint32_t pending = 0, pending_n = 0;   // reserved, not yet pushed
    std::deque<Chunk> fifo;               // pushed pages in order (contiguous chunks)
    uint32_t front_off = 0;               // pages already popped from fifo.front()
    uint32_t scratch = 0;                 // get_write_ptr without a reservation (graph_buf scratch)
    std::vector<uint8_t> log;             // every pushed page, in order
    bool logging = false;
};
inline Cb cbs[32];

inline void reset(uint64_t keep = 0) {
    for (auto& c : cbs) { c = Cb(); }
    // Deterministic CB memory: a frozen and a candidate run must never differ by stale bytes.
    if (arena_used > keep) std::memset(arena+keep, 0, arena_used-keep);
    arena_used = keep;
    invalidates = 0;
}

inline uint8_t* resolve(uint32_t base) {
    if (base < HANDLE || base >= HANDLE+64 || !handles[base-HANDLE]) fail("unknown DRAM handle");
    return handles[base-HANDLE];
}
}  // namespace mock

template <class T> inline T get_arg_val(unsigned i) { return (T)mock::args[i]; }
template <int I> struct TensorAccessorArgs {};
struct TensorAccessor {
    uint8_t* base;
    uint32_t page_bytes;
    uint64_t limit;
    template <int I>
    TensorAccessor(TensorAccessorArgs<I>, uint32_t b, uint32_t p)
        : base(mock::resolve(b)), page_bytes(p), limit(mock::handle_bytes[b-mock::HANDLE]) {}
    uint64_t get_noc_addr(uint32_t page, uint32_t off = 0, unsigned noc = mock::noc) const {
        const uint64_t at = (uint64_t)page*page_bytes+off;
        if (at >= limit) mock::fail("DRAM page out of range");
        return noc_address::resolve((uint64_t)(uintptr_t)(base+at), noc);
    }
};
struct WorkerCoord { uint32_t x, y; };
inline WorkerCoord get_virtual_coord_from_worker_logical_coord(uint32_t x, uint32_t y) { return {x, y}; }
inline uint64_t get_noc_addr(uint32_t local) { return local; }
inline uint64_t get_noc_addr(uint32_t x, uint32_t y, uint32_t addr) {
    const uint32_t core = y*11+x;
    if (x >= 11 || y >= 10 || addr < mock::SLAB || addr-mock::SLAB >= mock::SLAB_BYTES) mock::fail("bad worker L1 address");
    return (uint64_t)(uintptr_t)(mock::slab+(uint64_t)core*mock::SLAB_BYTES+(addr-mock::SLAB));
}
inline void noc_async_read(uint64_t src, uint32_t dst, uint32_t bytes) {
    std::memcpy((void*)(uintptr_t)dst, (const void*)(uintptr_t)noc_address::use(src, mock::noc), bytes);
}
inline void noc_async_write(uint32_t src, uint64_t dst, uint32_t bytes) {
    std::memcpy((void*)(uintptr_t)noc_address::use(dst, mock::noc), (const void*)(uintptr_t)src, bytes);
}
inline void noc_async_read_barrier() {}
inline void noc_async_write_barrier() {}
inline void invalidate_l1_cache() { ++mock::invalidates; }

inline void cb_reserve_back(uint32_t cb, uint32_t n) {
    auto& c = mock::cbs[cb];
    if (!c.page) mock::fail("reserve on an unconfigured CB");
    if (c.pending) {
        if (c.pending_n < n) mock::fail("growing reservation");
        return;
    }
    c.pending = (uint32_t)(uintptr_t)mock::low((uint64_t)c.page*n);
    c.pending_n = n;
}
inline uint32_t get_write_ptr(uint32_t cb) {
    auto& c = mock::cbs[cb];
    if (c.pending) return c.pending;
    if (!c.scratch) c.scratch = (uint32_t)(uintptr_t)mock::low(c.page ? (uint64_t)c.page*8 : 65536);
    return c.scratch;
}
inline void cb_push_back(uint32_t cb, uint32_t n) {
    auto& c = mock::cbs[cb];
    if (!c.pending || n > c.pending_n) mock::fail("push without reservation");
    c.fifo.push_back({c.pending, n});
    if (c.logging) {
        const uint8_t* p = (const uint8_t*)(uintptr_t)c.pending;
        c.log.insert(c.log.end(), p, p+(uint64_t)c.page*n);
    }
    c.pending = c.pending_n = 0;
}
inline void cb_wait_front(uint32_t cb, uint32_t n) {
    auto& c = mock::cbs[cb];
    if (c.fifo.empty() || c.fifo.front().pages-c.front_off < n) mock::fail("wait for pages never pushed (or split)");
}
inline uint32_t get_read_ptr(uint32_t cb) {
    auto& c = mock::cbs[cb];
    if (c.fifo.empty()) mock::fail("read pointer of an empty CB");
    return c.fifo.front().addr+c.front_off*c.page;
}
inline void cb_pop_front(uint32_t cb, uint32_t n) {
    auto& c = mock::cbs[cb];
    if (c.fifo.empty() || c.fifo.front().pages-c.front_off < n) mock::fail("pop past the pushed pages");
    c.front_off += n;
    if (c.front_off == c.fifo.front().pages) {
        c.fifo.pop_front();
        c.front_off = 0;
    }
}
#define MEM_ZEROS_BASE ((uint32_t)(uintptr_t)mock::zeros)
#define MEM_ZEROS_SIZE 4096
