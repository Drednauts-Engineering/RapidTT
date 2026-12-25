#include "v41_graph.hpp"
#include "v41_engram_gates.hpp"
#include "mcast.hpp"  // one: core (0, 0)

#ifndef __riscv
#ifndef noc_async_read_one_packet
#define noc_async_read_one_packet noc_async_read
#endif
#ifndef noc_async_write_one_packet
#define noc_async_write_one_packet noc_async_write
#endif
#endif

#if RAPIDTT_ENGRAM_FUSED
namespace engram_gates {
struct FastDram {
    static_assert(NUM_DRAM_BANKS == 8);
    uint64_t base[8];
    uint32_t stride8;
    template<typename Acc>
    inline void init(const Acc& acc) {
        for (uint32_t b = 0; b < 8u; ++b) base[b] = acc.get_noc_addr(b, 0u);
        stride8 = static_cast<uint32_t>(acc.get_noc_addr(8u, 0u) - base[0]);
    }
    inline uint64_t at(uint32_t page, uint32_t rem = 0u) const {
        return base[page & 7u] + (page >> 3) * stride8 + rem;
    }
};
}  // namespace engram_gates
#endif

// RAPIDTT_ENGRAM_KV2: the values come in two halves of 25 MiB (kv_a, kv_b), as two cards have made them. One read at a time was faster than more.
void kernel_main() {
    using namespace engram_gates;
    constexpr uint32_t bytes = width * 4u, chunk = tile * 4u;
#if RAPIDTT_ENGRAM_FUSED
    const uint32_t W = graph_stride(), w = graph_first(), T = graph_tasks();
    const uint32_t q_div = T / W, q_rem = T - q_div * W;
    const uint32_t lo = w * q_div + (w < q_rem ? w : q_rem);
    const uint32_t cnt = q_div + (w < q_rem ? 1u : 0u);

#if RAPIDTT_ENGRAM_KV2
    constexpr uint32_t half_b = 51200u, kv_page = 2048u;
    engram_gates::FastDram h_f, kva_f, kvb_f;
    h_f.init(graph_mem(0, streams * bytes));
    kva_f.init(graph_mem(1, kv_page));
    kvb_f.init(graph_mem(4, kv_page));
    auto kv_read_chunk = [&](uint32_t row, uint32_t off_b, uint32_t dst) {
        const uint32_t p0 = row * 25u + (off_b >> 11);
        if (off_b + chunk <= half_b) {
            noc_async_read_one_packet(kva_f.at(p0), dst, kv_page);
            noc_async_read_one_packet(kva_f.at(p0 + 1u), dst + kv_page, kv_page);
        } else if (off_b >= half_b) {
            const uint32_t pb = row * 25u + ((off_b - half_b) >> 11);
            noc_async_read_one_packet(kvb_f.at(pb), dst, kv_page);
            noc_async_read_one_packet(kvb_f.at(pb + 1u), dst + kv_page, kv_page);
        } else {
            // Exact crossing at byte 51,200 (stream 2, stripe 2): kv_a[24] + kv_b[0].
            noc_async_read_one_packet(kva_f.at(p0), dst, kv_page);
            noc_async_read_one_packet(kvb_f.at(row * 25u), dst + kv_page, kv_page);
        }
    };
    const uint32_t box = graph_arg(3);
    const uint32_t gx = graph_arg(5), gy = graph_arg(6);
#else
    engram_gates::FastDram h_f, kv_f;
    h_f.init(graph_mem(0, streams * bytes));
    kv_f.init(graph_mem(1, (streams + 1u) * bytes));
    auto kv_read_chunk = [&](uint32_t row, uint32_t off_b, uint32_t dst) {
        noc_async_read_one_packet(kv_f.at(row, off_b), dst, chunk);
    };
    const uint32_t box = graph_arg(3);
    const uint32_t gx = graph_arg(4), gy = graph_arg(5);
#endif

#if !GRAPH_SIDE
    // BRISC (NOC_0): 1-time 80 KiB weight multicast into CB 2, then streams v (CB 3) & h (CB 0).
    // All W cores participate in the multicast barrier before checking cnt==0 so non-rectangular work never hangs.
    cb_reserve_back(2, streams * stripes);
    const uint32_t w_base = get_write_ptr(2);
    if (W == 1u) {
        const auto weight = graph_mem(2, bytes);
        for (uint32_t s = 0; s < streams; ++s)
            for (uint32_t p = 0; p < stripes; ++p)
                noc_async_read_one_packet(weight.get_noc_addr(s, p * chunk), w_base + (s * stripes + p) * chunk, chunk);
        noc_async_read_barrier();
    } else {
        auto* sem_cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 0u);
        auto* sem_rdy = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 64u);
        auto* sem_one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 128u);
        if (w == 0u) {
            const auto weight = graph_mem(2, bytes);
            for (uint32_t s = 0; s < streams; ++s)
                for (uint32_t p = 0; p < stripes; ++p)
                    noc_async_read_one_packet(weight.get_noc_addr(s, p * chunk), w_base + (s * stripes + p) * chunk, chunk);
            noc_async_read_barrier();
            const uint32_t peers = W - 1u;
            noc_semaphore_wait(sem_cnt, peers);
            noc_semaphore_set(sem_cnt, 0u);
            const auto v_lo = get_virtual_coord_from_worker_logical_coord(0u, 0u);
            const auto v_hi = get_virtual_coord_from_worker_logical_coord(gx - 1u, gy - 1u);
            auto mcast_addr = [&](uint32_t a) {
                return noc_index == 0 ? get_noc_multicast_addr(v_lo.x, v_lo.y, v_hi.x, v_hi.y, a)
                                      : get_noc_multicast_addr(v_hi.x, v_hi.y, v_lo.x, v_lo.y, a);
            };
            // Multicast 80 KiB in 5 x 16 KiB chunks (exact <= 16 KiB NoC packet limit).
            for (uint32_t off = 0u; off < streams * stripes * chunk; off += 16384u) {
                mcast::write(w_base + off, mcast_addr(w_base + off), 16384u, peers);
            }
            noc_async_write_barrier();
            noc_semaphore_set(sem_one, 1u);
            mcast::flag(box + 128u, mcast_addr(box + 64u), peers);
            noc_async_write_barrier();
            noc_semaphore_set(sem_one, 0u);
        } else {
            const auto v_root = get_virtual_coord_from_worker_logical_coord(0u, 0u);
            noc_semaphore_inc(get_noc_addr(v_root.x, v_root.y, box + 0u), 1u);
            noc_async_atomic_barrier();
            noc_semaphore_wait(sem_rdy, 1u);
            noc_semaphore_set(sem_rdy, 0u);
        }
    }
    if (!cnt) return;
    cb_push_back(2, streams * stripes);

    for (uint32_t idx = 0u; idx < cnt; ++idx) {
        const uint32_t item = lo + idx;
        if constexpr (row_mode) {
            const uint32_t row = item;
            cb_reserve_back(3, stripes);
            const uint32_t vp = get_write_ptr(3);
            for (uint32_t p = 0u; p < stripes; ++p)
                kv_read_chunk(row, streams * bytes + p * chunk, vp + p * chunk);
            noc_async_read_barrier();
            cb_push_back(3, stripes);
            for (uint32_t s = 0u; s < streams; ++s) {
                cb_reserve_back(0, stripes);
                const uint32_t hp = get_write_ptr(0);
                for (uint32_t p = 0u; p < stripes; ++p)
                    noc_async_read_one_packet(h_f.at(row, s * bytes + p * chunk), hp + p * chunk, chunk);
                noc_async_read_barrier();
                cb_push_back(0, stripes);
            }
        } else {
            const uint32_t row = item / streams, s = item % streams;
            cb_reserve_back(3, stripes);
            const uint32_t vp = get_write_ptr(3);
            for (uint32_t p = 0u; p < stripes; ++p)
                kv_read_chunk(row, streams * bytes + p * chunk, vp + p * chunk);
            cb_reserve_back(0, stripes);
            const uint32_t hp = get_write_ptr(0);
            for (uint32_t p = 0u; p < stripes; ++p)
                noc_async_read_one_packet(h_f.at(row, s * bytes + p * chunk), hp + p * chunk, chunk);
            noc_async_read_barrier();
            cb_push_back(3, stripes);
            cb_push_back(0, stripes);
        }
    }
#else
    // NCRISC (NOC_1): streams k (CB 1) on NOC_1 while opportunistically draining CB 16 -> h on NOC_1 (full-duplex).
    if (!cnt) return;
    uint32_t q_row[8], q_st[8];
    uint32_t q_head = 0u, q_tail = 0u;

    auto drain_one = [&]() {
        const uint32_t slot = q_head & 7u;
        const uint32_t r = q_row[slot], s = q_st[slot];
        ++q_head;
        cb_wait_front(16, stripes);
        const uint32_t src = get_read_ptr(16);
        for (uint32_t p = 0u; p < stripes; ++p)
            noc_async_write_one_packet(src + p * chunk, h_f.at(r, s * bytes + p * chunk), chunk);
        noc_async_writes_flushed();
        cb_pop_front(16, stripes);
    };

    auto drain_ready = [&]() {
        while (q_head < q_tail && cb_pages_available_at_front(16, stripes)) drain_one();
    };

    auto push_k = [&](uint32_t row, uint32_t s) {
        while (q_tail - q_head >= 4u) drain_one();
        while (!cb_pages_reservable_at_back(1, stripes)) drain_ready();
        cb_reserve_back(1, stripes);
        const uint32_t kp = get_write_ptr(1);
        for (uint32_t p = 0u; p < stripes; ++p)
            kv_read_chunk(row, s * bytes + p * chunk, kp + p * chunk);
        noc_async_read_barrier();
        cb_push_back(1, stripes);
        q_row[q_tail & 7u] = row;
        q_st[q_tail & 7u] = s;
        ++q_tail;
        drain_ready();
    };

    for (uint32_t idx = 0u; idx < cnt; ++idx) {
        const uint32_t item = lo + idx;
        if constexpr (row_mode) {
            for (uint32_t s = 0u; s < streams; ++s) push_k(item, s);
        } else {
            push_k(item / streams, item % streams);
        }
    }
    while (q_head < q_tail) drain_one();
    noc_async_write_barrier();
#endif
#else
    // Two passes: the steps, with both NoCs, and RAPIDTT_ENGRAM_FUSED=0.
    constexpr uint32_t page = stripes * strip * 4u;
    const auto h = graph_mem(0, streams * bytes);
    const auto kv = graph_mem(1, (streams + 1u) * bytes);
    const auto stats = graph_mem(update ? 2 : 3, page);
    auto task_coords = [](uint32_t task, uint32_t& pair, uint32_t& part, uint32_t& row,
                          uint32_t& stream, uint32_t& offset) {
        static_assert(stripes == 5 && streams == 4);
        pair = (task * 52429u) >> 18;
        part = task - pair * 5u;
        row = pair >> 2;
        stream = pair & 3u;
        offset = stream * bytes + part * chunk;
    };
#ifdef RAPIDTT_DUAL_NOC
    if constexpr (GRAPH_SIDE == 0) {
        // NCRISC (NoC0): read h (4 KB) + first half of weight (2 KB) or stats (1.28 KB).
        for (uint32_t task = graph_first(); task < graph_tasks(); task += graph_stride()) {
            uint32_t pair, part, row, stream, offset;
            task_coords(task, pair, part, row, stream, offset);
            cb_reserve_back(0, inputs);
            const uint32_t p = get_write_ptr(0);
            noc_async_read_one_packet(h.get_noc_addr(row, offset), p, chunk);
            if constexpr (update) {
                noc_async_read_one_packet(stats.get_noc_addr(pair), p + 2*chunk, page);
            } else {
                const auto weight = graph_mem(2, bytes);
                noc_async_read_one_packet(weight.get_noc_addr(stream, part*chunk), p + 2*chunk, chunk/2);
            }
            noc_async_read_barrier();
            cb_push_back(0, inputs);
        }
    } else {
        // BRISC (NoC1): 1-ahead pipelined read of kv (4 KB) + second half of weight (2 KB),
        // overlapped with TRISC compute, then drain CB16 -> DRAM.
        auto prime = [&](uint32_t task) {
            uint32_t pair, part, row, stream, offset;
            task_coords(task, pair, part, row, stream, offset);
            cb_reserve_back(1, inputs);
            const uint32_t p = get_write_ptr(1);
            if constexpr (update) {
                noc_async_read_one_packet(kv.get_noc_addr(row, streams*bytes + part*chunk), p + chunk, chunk);
            } else {
                const auto weight = graph_mem(2, bytes);
                noc_async_read_one_packet(kv.get_noc_addr(row, offset), p + chunk, chunk);
                noc_async_read_one_packet(weight.get_noc_addr(stream, part*chunk + chunk/2), p + 2*chunk + chunk/2, chunk/2);
            }
            noc_async_read_barrier();
            cb_push_back(1, inputs);
        };
        const uint32_t first = graph_first(), limit = graph_tasks(), stride = graph_stride();
        if (first < limit) {
            prime(first);
            for (uint32_t task = first; task < limit; task += stride) {
                const uint32_t next = task + stride;
                if (next < limit) prime(next);
                uint32_t pair, part, row, stream, offset;
                task_coords(task, pair, part, row, stream, offset);
                cb_wait_front(16, 1);
                if constexpr (update)
                    noc_async_write_one_packet(get_read_ptr(16), h.get_noc_addr(row, offset), chunk);
                else
                    noc_async_write_one_packet(get_read_ptr(16), stats.get_noc_addr(pair, part*strip*4), strip*4);
                noc_async_write_barrier();
                cb_pop_front(16, 1);
            }
        }
    }
    return;
#endif
    for (uint32_t task = graph_first(); task < graph_tasks(); task += graph_stride()) {
        uint32_t pair, part, row, stream, offset;
        task_coords(task, pair, part, row, stream, offset);
        if constexpr (GRAPH_SIDE == 0) {
            cb_reserve_back(0, inputs);
            const uint32_t p = get_write_ptr(0);
            noc_async_read(h.get_noc_addr(row, offset), p, chunk);
            if constexpr (update) {
                noc_async_read(kv.get_noc_addr(row, streams*bytes + part*chunk), p+chunk, chunk);
                noc_async_read(stats.get_noc_addr(pair), p+2*chunk, page);
            } else {
                const auto weight = graph_mem(2, bytes);
                noc_async_read(kv.get_noc_addr(row, offset), p+chunk, chunk);
                noc_async_read(weight.get_noc_addr(stream, part*chunk), p+2*chunk, chunk);
            }
            noc_async_read_barrier();
            cb_push_back(0, inputs);
        } else {
            cb_wait_front(16, 1);
            if constexpr (update)
                noc_async_write(get_read_ptr(16), h.get_noc_addr(row, offset), chunk);
            else
                noc_async_write(get_read_ptr(16), stats.get_noc_addr(pair, part*strip*4), strip*4);
            noc_async_write_barrier();
            cb_pop_front(16, 1);
        }
    }
#endif
}
