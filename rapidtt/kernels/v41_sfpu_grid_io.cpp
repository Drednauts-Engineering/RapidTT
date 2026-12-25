// FP32 vector projection on a strip x row grid (sfpu_products.py _grid_vector).
// Compute core (s, b) owns one 4-output strip and one input row, exactly the
// work of one generic task. Every W tile and every input row is read from
// DRAM once by its own sender core and multicast in chunks: W down its column
// on NoC 0, X along its row on NoC 1 (they would meet on one NoC). Compute cores
// keep both resident in L1. v41_sfpu_products_compute.cpp does the unchanged arithmetic.
#include "api/dataflow/dataflow_api.h"
#include "internal/firmware_common.h"
#include "mcast.hpp"  // apart: W along columns on NoC 0, X along rows on NoC 1
#include "v41_settle.hpp"
#ifdef RAPIDTT_INDEX_FIRST
#include "v41_index_gate.hpp"
#endif

namespace {
constexpr uint32_t page = 4096, xchunk = 4, wchunk = RAPIDTT_VECTOR_GRID;
static_assert(page <= NOC_MAX_BURST_SIZE);

inline uint32_t arg(uint32_t i) { return get_arg_val<uint32_t>(i); }

// Flags only grow within a program, so a late poll may see a later chunk.
inline void wait_min(volatile tt_l1_ptr uint32_t* flag, uint32_t value) {
    do {
        invalidate_l1_cache();
    } while (*flag < value);
}

// Expose chunk c+1 pages once its sender has published flag value c+1.
inline void receive(uint32_t cb, uint32_t pages, uint32_t chunk, volatile tt_l1_ptr uint32_t* flag) {
    for (uint32_t i = 0, c = 1; i < pages; i += chunk, ++c) {
        const uint32_t n = pages-i < chunk ? pages-i : chunk;
        cb_reserve_back(cb, n);
        wait_min(flag, c);
        cb_push_back(cb, n);
    }
    // The last flag follows every earlier write of this program.
    noc_semaphore_set(flag, 0);
}

// A disjoint 16-byte DRAM write per strip. The final strip also owns any
// padding to the graph's 64-byte row pitch.
template <class Output>
inline void write_strip(const Output& dst, uint32_t s, uint32_t b, uint32_t strips) {
    const uint32_t padded = (strips+3)/4*4;
    const uint32_t words = s+1 == strips ? (padded-s)*4 : 4;
    cb_wait_front(16, 1);
    auto* y = reinterpret_cast<uint32_t*>(get_read_ptr(16));
    for (uint32_t r = 0; r < 4; ++r) y[r] = y[r*16+6];
    for (uint32_t j = 4; j < words; ++j) y[j] = 0;
    settle((uint32_t)(y+words-1));
    noc_async_write((uint32_t)y, dst.get_noc_addr(b, s*16), words*4);
    noc_async_write_barrier();
    cb_pop_front(16, 1);
}
} // namespace

void kernel_main() {
    constexpr bool write = get_compile_time_arg_val(0);
    constexpr auto args = TensorAccessorArgs<1>();
#ifdef RAPIDTT_INDEX_FIRST
    if (!index_query_live<write>(TensorAccessor(args, arg(14), 1024), arg(3))) return;
#endif
    const uint32_t role = arg(0), s = arg(1), b = arg(2);
    const uint32_t strips = arg(4), blocks = arg(5), mailbox = arg(9);
    // Queue-persistent mailbox line, zero between programs. Senders count handshakes in word 8 and stage their
    // flag in word 12. Compute cores receive W flags in 8, X flags in 12.
    auto* low = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox+32);
    auto* high = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox+48);
    const uint32_t xpages = blocks/4;
    if (role == 0) {
        if constexpr (write) {
            // This core runs this program, so its CBs may now be written.
            const auto ws = get_virtual_coord_from_worker_logical_coord(arg(10), arg(11));
            const auto xs = get_virtual_coord_from_worker_logical_coord(arg(12), arg(13));
            noc_semaphore_inc(get_noc_addr(ws.x, ws.y, mailbox+32), 1);
            noc_semaphore_inc(get_noc_addr(xs.x, xs.y, mailbox+32), 1);
            noc_async_atomic_barrier();
            receive(0, xpages, xchunk, high);
            write_strip(TensorAccessor(args, arg(8), (strips+3)/4*64), s, b, strips);
        } else {
            receive(1, blocks, wchunk, low);
        }
        return;
    }
    // Senders: one mover reads DRAM into the local CB, the other multicasts each chunk (W: DM0, X: DM1).
    const bool weights = role == 1;
    const uint32_t cb = weights ? 1 : 0, pages = weights ? blocks : xpages;
    const uint32_t chunk = weights ? wchunk : xchunk;
    if (write != weights) {
        const auto w = TensorAccessor(args, arg(7), page);
        const auto x = TensorAccessor(args, arg(6), blocks*1024);
        for (uint32_t i = 0; i < pages; i += chunk) {
            const uint32_t n = pages-i < chunk ? pages-i : chunk;
            cb_reserve_back(cb, n);
            const uint32_t at = get_write_ptr(cb);
            if (weights) {
                for (uint32_t j = 0; j < n; ++j)
                    noc_async_read_one_packet(w.get_noc_addr(s*blocks+i+j), at+j*page, page);
            } else {
                noc_async_read(x.get_noc_addr(b, i*page), at, n*page);
            }
            noc_async_read_barrier();
            cb_push_back(cb, n);
        }
    } else {
        const uint32_t x0 = arg(10), y0 = arg(11), x1 = arg(12), y1 = arg(13);
        const uint32_t dests = (x1-x0+1)*(y1-y0+1), flag = mailbox+(weights ? 32 : 48);
        const auto lo = get_virtual_coord_from_worker_logical_coord(x0, y0);
        const auto hi = get_virtual_coord_from_worker_logical_coord(x1, y1);
        auto rect = [&](uint32_t addr) {
            return noc_index == 0 ? get_noc_multicast_addr(lo.x, lo.y, hi.x, hi.y, addr)
                                  : get_noc_multicast_addr(hi.x, hi.y, lo.x, lo.y, addr);
        };
        // Every destination runs this program before any remote L1 write.
        noc_semaphore_wait(low, dests);
        noc_semaphore_set(low, 0);
        uint32_t base = 0;
        for (uint32_t i = 0, c = 1; i < pages; i += chunk, ++c) {
            const uint32_t n = pages-i < chunk ? pages-i : chunk;
            cb_wait_front(cb, i+n);
            if (i == 0) base = get_read_ptr(cb);
            const uint32_t at = base+i*page;
            mcast::write(at, rect(at), n*page, dests);
            // Data, including the previous flag, lands before this flag.
            noc_async_write_barrier();
            noc_semaphore_set(high, c);
            mcast::flag(mailbox+48, rect(flag), dests);
        }
        noc_async_write_barrier();
        noc_semaphore_set(high, 0);
        cb_pop_front(cb, pages);
    }
}
