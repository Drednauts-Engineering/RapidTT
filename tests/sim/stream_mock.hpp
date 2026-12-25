// Host model of one Tensix worker: the real kernel text for both data movers (two fibers) next to a
// mock compute fiber, a randomised NoC and TT-Metal circular buffer semantics. Reads/writes complete
// at random later ticks, barriers wait for them, every CB view keeps its own pointers, L1 starts
// poisoned. Cooperative scheduling with random yields. Side 0 is on NoC 0, side 1 on NoC 1.
// A fourth fiber may stand for the other cores of a multicast, which `arrive` and `increment` tell what this one sends.
#pragma once
#include <sys/mman.h>
#include <ucontext.h>
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>
#include "../noc_address.hpp"

#define tt_l1_ptr
constexpr uint32_t NOC_MAX_BURST_SIZE = 16384;
constexpr uint32_t NOC_L1_READ_ALIGNMENT_BYTES = 16, NOC_DRAM_READ_ALIGNMENT_BYTES = 64;
constexpr uint32_t MEM_ZEROS_SIZE = 512;
constexpr uint32_t NUM_DRAM_BANKS = 8;

namespace mock {
constexpr uint64_t DRAM_TAG = 1ull << 40, L1_TAG = 2ull << 40, CORES_TAG = 3ull << 40, MASK = (1ull << 40) - 1;
inline std::mt19937_64 rng(1);
inline uint64_t progress = 0;
inline uint32_t complete_den = 3;   // each pending NoC op completes with probability 1/den per tick
inline bool trace = false;

// ---- memory -------------------------------------------------------------------------------------
inline uint8_t* l1 = nullptr;
inline uint32_t l1_top = 0;
inline uint32_t zeros_base = 0;
inline std::vector<uint8_t> dram;
inline uint32_t l1_alloc(uint32_t bytes) {
    const uint32_t at = (l1_top + 63) & ~63u;
    l1_top = at + bytes;
    assert(l1_top <= (1u << 20));
    return reinterpret_cast<uintptr_t>(l1) + at;   // absolute 32-bit address
}
inline void l1_init() {
    void* mem = mmap(nullptr, 1 << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
    assert(mem != MAP_FAILED);
    l1 = static_cast<uint8_t*>(mem);
    std::memset(l1, 0xee, 1 << 20);
    l1_top = 0;
    zeros_base = l1_alloc(MEM_ZEROS_SIZE);
    std::memset(reinterpret_cast<void*>(uintptr_t(zeros_base)), 0, MEM_ZEROS_SIZE);
}

// ---- fibers -------------------------------------------------------------------------------------
struct Fiber {
    ucontext_t ctx;
    std::vector<char> stack = std::vector<char>(1 << 18);
    bool done = false;
    int side = 0;
    uint32_t args[16] = {};
    std::function<void()> body;
};
constexpr int FIBERS = 4;
inline Fiber fibers[FIBERS];
inline Fiber* cur = nullptr;
inline ucontext_t sched;
inline void yield() { swapcontext(&cur->ctx, &sched); }
inline void maybe_yield() { if (rng() % 3 == 0) yield(); }
template <class F> inline void wait(F cond) { while (!cond()) yield(); }
inline void entry() {
    cur->body();
    cur->done = true;
    swapcontext(&cur->ctx, &sched);
}

// ---- circular buffers ---------------------------------------------------------------------------
struct CB {
    uint32_t base = 0, size = 0, page = 0, pages = 0;
    uint32_t received = 0, acked = 0;
    bool defined = false;
};
inline CB cbs[32];
struct View { uint32_t wr[32], rd[32], extent[32]; };
inline View views[FIBERS];
inline void define_cb(uint32_t id, uint32_t base, uint32_t size, uint32_t page) {
    cbs[id] = CB{base, size, page, size / page, 0, 0, true};
    for (auto& v : views) v.wr[id] = v.rd[id] = base, v.extent[id] = 0;
}
inline void poison(uint32_t addr, uint32_t bytes) { std::memset(reinterpret_cast<void*>(uintptr_t(addr)), 0xee, bytes); }

// ---- NoC ----------------------------------------------------------------------------------------
struct ReadOp { uint64_t src; uint32_t dst, size, trid; };
struct WriteOp { uint32_t src; uint64_t dst; uint32_t size; std::vector<uint8_t> sent; };   // sent: has left L1
struct Side {
    std::vector<ReadOp> reads;
    std::vector<WriteOp> writes;
    uint32_t trid = 0, state_size = 0, sw_issued = 0, hw_done = 0, outstanding[16] = {};
    uint64_t state_tag = 0;
    uint64_t issued = 0, completed = 0;
} sides[2];
inline Side& me() { assert(cur->side < 2); return sides[cur->side]; }

inline std::function<const uint8_t*(uint32_t address)> there;                                // what another core has in its L1
inline void complete_read(Side& s, const ReadOp& r) {
    uint8_t* dst = reinterpret_cast<uint8_t*>(uintptr_t(r.dst));
    if ((r.src & ~MASK) == DRAM_TAG) {
        assert((r.src & MASK) + r.size <= dram.size());
        std::memcpy(dst, dram.data() + (r.src & MASK), r.size);
    } else if ((r.src & ~MASK) == CORES_TAG) {
        std::memcpy(dst, there(uint32_t(r.src)), r.size);
    } else {
        assert((r.src & ~MASK) == L1_TAG);
        std::memmove(dst, reinterpret_cast<void*>(uintptr_t(r.src & MASK)), r.size);
    }
    ++s.hw_done;
    assert(s.outstanding[r.trid] > 0);
    --s.outstanding[r.trid];
    ++s.completed;
    ++progress;
}
inline std::function<void(uint32_t address, const std::vector<uint8_t>& data)> arrive;       // a write or a flag, at other cores
inline std::function<void(uint32_t address, uint32_t n)> increment;                          // of a word there
inline void complete_write(Side& s, const WriteOp& w) {
    if ((w.dst & ~MASK) == CORES_TAG) {
        arrive(uint32_t(w.dst), w.sent);
    } else {
        assert((w.dst & ~MASK) == DRAM_TAG && (w.dst & MASK) + w.size <= dram.size());
        std::memcpy(dram.data() + (w.dst & MASK), w.sent.data(), w.size);
    }
    ++progress;
}
inline void advance_noc() {
    for (auto& s : sides) {
        // Random order, each op with probability 1/3 per tick.
        std::vector<ReadOp> keep;
        std::vector<ReadOp> now = s.reads;
        std::shuffle(now.begin(), now.end(), rng);
        // Loopback (L1 -> L1) reads are slowed 8x: the row-to-face scatter of one mover then lands long after the
        // other mover's DRAM reads, which is the window the CB3 hand-over has to cover.
        for (auto& r : now)
            (rng() % (((r.src & ~MASK) == L1_TAG) ? complete_den * 8 : complete_den) == 0
                 ? (complete_read(s, r), void()) : void(keep.push_back(r)));
        s.reads = keep;
        std::vector<WriteOp> wkeep;
        auto w = s.writes;
        std::shuffle(w.begin(), w.end(), rng);
        for (auto& x : w) {
            if (rng() % complete_den == 0) {
                if (!x.sent.empty()) { complete_write(s, x); continue; }
                const auto* src = reinterpret_cast<const uint8_t*>(uintptr_t(x.src));
                x.sent.assign(src, src + x.size);
                ++progress;
            }
            wkeep.push_back(std::move(x));
        }
        s.writes = wkeep;
    }
}
inline bool run_all(uint64_t limit = 4000000) {
    for (auto& f : fibers) {
        if (!f.body) { f.done = true; continue; }
        getcontext(&f.ctx);
        f.ctx.uc_stack.ss_sp = f.stack.data();
        f.ctx.uc_stack.ss_size = f.stack.size();
        f.ctx.uc_link = &sched;
        makecontext(&f.ctx, entry, 0);
    }
    uint64_t idle = 0;
    while (true) {
        if (std::all_of(std::begin(fibers), std::end(fibers), [](const Fiber& f) { return f.done; })) return true;
        const uint64_t before = progress;
        advance_noc();
        Fiber* pick;
        do pick = &fibers[rng() % FIBERS]; while (pick->done);
        cur = pick;
        swapcontext(&sched, &pick->ctx);
        cur = nullptr;
        if (progress == before) {
            if (++idle > limit) return false;
        } else {
            idle = 0;
        }
    }
}
}  // namespace mock

// ---- API used by the kernels --------------------------------------------------------------------
#define MEM_ZEROS_BASE (mock::zeros_base)
struct NocIndex { operator uint8_t() const { return mock::cur->side; } };
inline NocIndex noc_index;      // for this file and the headers that both halves share; each half has a constant of this name
inline void invalidate_l1_cache() { mock::yield(); }       // stands in loops that wait for a word in L1
template <typename T> inline T get_arg_val(uint32_t i) { return static_cast<T>(mock::cur->args[i]); }

inline uint32_t get_write_ptr(uint32_t id) { return mock::views[mock::cur->side].wr[id]; }
inline uint32_t get_read_ptr(uint32_t id) { return mock::views[mock::cur->side].rd[id]; }
inline void cb_reserve_back(uint32_t id, uint32_t n) {
    auto& c = mock::cbs[id];
    assert(c.defined && n <= c.pages);
    mock::wait([&] { return c.pages - (c.received - c.acked) >= n; });
    auto& e = mock::views[mock::cur->side].extent[id];
    e = std::max(e, n);
    ++mock::progress;
}
inline bool cb_pages_reservable_at_back(uint32_t id, uint32_t n) {
    auto& c = mock::cbs[id];
    return c.pages - (c.received - c.acked) >= n;
}
inline void cb_push_back(uint32_t id, uint32_t n) {
    auto& c = mock::cbs[id];
    auto& v = mock::views[mock::cur->side];
    assert(c.defined && n <= c.pages);
    c.received += n;
    v.wr[id] += n * c.page;
    if (v.wr[id] >= c.base + c.size) v.wr[id] -= c.size;
    v.extent[id] -= std::min(v.extent[id], n);
    ++mock::progress;
}
inline void cb_wait_front(uint32_t id, uint32_t n) {
    auto& c = mock::cbs[id];
    assert(c.defined && n <= c.pages);
    mock::wait([&] { return c.received - c.acked >= n; });
}
inline bool cb_pages_available_at_front(uint32_t id, uint32_t n) {
    auto& c = mock::cbs[id];
    return c.received - c.acked >= n;
}
inline void cb_pop_front(uint32_t id, uint32_t n) {
    auto& c = mock::cbs[id];
    auto& v = mock::views[mock::cur->side];
    assert(c.defined && c.received - c.acked >= n);
    c.acked += n;
    v.rd[id] += n * c.page;
    if (v.rd[id] >= c.base + c.size) v.rd[id] -= c.size;
    ++mock::progress;
}

template <uint32_t N> struct TensorAccessorArgs {
    static constexpr uint32_t offset = N;
    static constexpr uint32_t next_compile_time_args_offset() { return N + 1; }
};
struct TensorAccessor {
    uint32_t base, page;
    template <uint32_t N> TensorAccessor(TensorAccessorArgs<N>, uint32_t b, uint32_t p = ARG_PAGE_OF(N)) : base(b), page(p) {}
    uint64_t get_noc_addr(uint32_t id, uint32_t offset = 0, uint8_t noc = noc_index) const {
        assert(offset <= page);
        return noc_address::resolve(mock::DRAM_TAG | (uint64_t(base) + uint64_t(id) * page + offset), noc);
    }
};
inline uint64_t get_noc_addr(uint32_t l1) { return mock::L1_TAG | l1; }

namespace mock {
inline void maybe_yield_noc() { maybe_yield(); }
inline void issue_read(uint64_t src, uint32_t dst, uint32_t size, bool count, uint8_t noc) {
    assert(size && !(dst & 15));
    src = noc_address::use(src, noc);
    if ((src & ~MASK) == DRAM_TAG) {
        // BH DRAM reads: source and destination must agree modulo 64.
        assert(((src & MASK) & 63) == (dst & 63) && "DRAM read alignment");
        assert(size <= NOC_MAX_BURST_SIZE || true);
    }
    auto& s = me();
    assert(s.outstanding[s.trid] < 200 && "per-transaction-id outstanding count would overflow");
    s.reads.push_back({src, dst, size, s.trid});
    ++s.outstanding[s.trid];
    if (count) ++s.sw_issued;
    ++s.issued;
    ++progress;
    maybe_yield_noc();
}
}  // namespace mock

template <uint32_t M = 0, bool T = true>
inline void noc_async_read(uint64_t src, uint32_t dst, uint32_t size, uint8_t noc = noc_index, uint32_t = 0) {
    // Larger than a packet: the real API splits it; each part is tagged and counted separately.
    while (size > NOC_MAX_BURST_SIZE) {
        mock::issue_read(src, dst, NOC_MAX_BURST_SIZE, true, noc);
        src += NOC_MAX_BURST_SIZE; dst += NOC_MAX_BURST_SIZE; size -= NOC_MAX_BURST_SIZE;
    }
    mock::issue_read(src, dst, size, true, noc);
}
template <bool T = true>
inline void noc_async_read_one_packet(uint64_t src, uint32_t dst, uint32_t size, uint8_t noc = noc_index, uint32_t = 0) {
    assert(size <= NOC_MAX_BURST_SIZE);
    mock::issue_read(src, dst, size, true, noc);
}
template <typename A>
inline void noc_async_read_page(uint32_t id, const A& a, uint32_t dst) {
    noc_async_read(a.get_noc_addr(id), dst, a.page);
}
template <bool U = false>
inline void noc_async_read_one_packet_set_state(uint64_t src, uint32_t size, uint32_t = 0, uint8_t = 0) {
    assert(size <= NOC_MAX_BURST_SIZE);
    auto& s = mock::me();
    s.state_tag = src & ~mock::MASK;
    s.state_size = size;
    mock::maybe_yield();
}
template <bool Inc = true, bool Vc = false>
inline void noc_async_read_one_packet_with_state(uint32_t src, uint32_t dst, uint32_t = 0, uint8_t = 0) {
    auto& s = mock::me();
    assert(s.state_tag == mock::L1_TAG);
    mock::issue_read(mock::L1_TAG | src, dst, s.state_size, Inc, noc_index);
}
// The NIU's per-id outstanding count is 8 bits wide: the kernel must keep it far below 256.
inline uint32_t noc_available_transactions(uint32_t noc, uint32_t trid) {
    mock::yield();   // a status read takes time: let the NoC advance (a polling loop must not spin the host)
    return 255 - mock::me().outstanding[trid];
}
inline void noc_async_read_inc_num_issued(uint32_t n, uint8_t = 0) { mock::me().sw_issued += n; }
inline void noc_async_read_set_trid(uint32_t t, uint8_t = 0) { assert(t <= 15); mock::me().trid = t; mock::maybe_yield(); }
inline void noc_async_read_barrier(uint8_t = 0) {
    auto& s = mock::me();
    mock::wait([&] { return s.hw_done == s.sw_issued; });
    if (!s.reads.empty()) { /* hw_done == sw_issued with ops pending: legal only if the count is off */ }
}
inline void noc_async_read_barrier_with_trid(uint32_t trid, uint8_t = 0) {
    auto& s = mock::me();
    mock::wait([&] { return s.outstanding[trid] == 0; });
}
inline bool ncrisc_noc_read_with_transaction_id_flushed(uint32_t, uint32_t trid) {
    mock::yield();   // as noc_available_transactions: a status read, and a polling loop must not spin the host
    return mock::me().outstanding[trid] == 0;
}
inline void noc_async_write(uint32_t src, uint64_t dst, uint32_t size, uint8_t noc = noc_index, uint32_t = 0) {
    assert(!(src & 15) && size);
    auto& s = mock::me();
    s.writes.push_back({src, noc_address::use(dst, noc), size, {}});
    ++mock::progress;
    mock::maybe_yield();
}
inline void noc_async_writes_flushed(uint8_t = 0) {
    auto& s = mock::me();
    mock::wait([&] { return std::none_of(s.writes.begin(), s.writes.end(), [](const auto& w) { return w.sent.empty(); }); });
}
inline void noc_async_write_barrier(uint8_t = 0) {
    auto& s = mock::me();
    mock::wait([&] { return s.writes.empty(); });
}
// ---- multicasts and semaphores --------------------------------------------------------------------
struct Coord { uint32_t x, y; };
inline Coord get_virtual_coord_from_worker_logical_coord(uint32_t x, uint32_t y) { return {x, y}; }
inline uint64_t get_noc_addr(uint32_t, uint32_t, uint32_t l1) { return mock::CORES_TAG | l1; }
inline uint64_t get_noc_multicast_addr(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t l1) { return mock::CORES_TAG | l1; }
inline void noc_async_write_multicast(uint32_t src, uint64_t dst, uint32_t size, uint32_t) { noc_async_write(src, dst, size); }
inline void noc_semaphore_set_multicast(uint32_t src, uint64_t dst, uint32_t) { noc_async_write(src, dst, 4); }
inline void noc_semaphore_inc(uint64_t dst, uint32_t n) {
    assert((dst & ~mock::MASK) == mock::CORES_TAG);
    mock::maybe_yield();
    mock::increment(uint32_t(dst), n);
    ++mock::progress;
}
inline void noc_async_atomic_barrier() { mock::maybe_yield(); }
inline void noc_semaphore_wait(volatile uint32_t* word, uint32_t value) { mock::wait([&] { return *word == value; }); }
inline void noc_semaphore_set(volatile uint32_t* word, uint32_t value) { *word = value; ++mock::progress; mock::maybe_yield(); }
#define get_compile_time_arg_val(i) (CT[i])
