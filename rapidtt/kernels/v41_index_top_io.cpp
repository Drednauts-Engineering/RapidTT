#include "v41_graph.hpp"
#include "v41_attention_rope.hpp"

// In tests/test_v41_index_top.py, the two movers time the same phases of the L1 selectors.
inline void tree_stamp(uint32_t event) {
#ifdef RAPIDTT_TREE_STAMPS
    auto* log = reinterpret_cast<volatile uint32_t*>(RAPIDTT_TREE_STAMPS);
    log[GRAPH_SIDE * 16 + event] = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
#endif
}

#ifdef RAPIDTT_TREE_FUSED
#include "internal/firmware_common.h"
#include "v41_index_rank.hpp"

namespace {
constexpr uint32_t group = RAPIDTT_TREE_GROUP, per_page = 2048/group, shortlist = 512*group;
constexpr uint32_t tree_gx = RAPIDTT_TREE_GX;

// Fixed L1 workspace offsets inside CB 20 (32 KiB) and CB 21 (48 KiB).
constexpr uint32_t OFF_RAW    = 0;      // 8192 B (2048 u32s)
constexpr uint32_t OFF_STRIPE = 8192;   // local share of the group maxima
constexpr uint32_t OFF_COUNTS = 16384;  // one 16-byte record per scanning worker
constexpr uint32_t OFF_GROUPS = 24576;  // 2048 B (512 u32s)
constexpr uint32_t OFF_SEL    = 26624;  // 2048 B (512 u32s)
constexpr uint32_t OFF_CUTOFF = 28672;  //   64 B (cutoff word + pad)
constexpr uint32_t OFF_CTRL   = 28736;  //   64 B (ctrl read scratch)

// CB 21 (49152 B):
// - Pass 0 Root receives leaves 1..num_leaves-1 sorted top-512 tiles at p1 + p*2048 (32 KiB).
// The two halves scan independently. One aligned packet carries their result.
constexpr uint32_t OFF_A_LO   = 16*2048;
constexpr uint32_t OFF_E_LO   = OFF_A_LO + 2048;     // 2048 B
constexpr uint32_t OFF_A_HI   = OFF_E_LO + 2048;     // 2048 B
constexpr uint32_t OFF_E_HI   = OFF_A_HI + 2048;     // 2048 B
constexpr uint32_t OFF_SEND   = OFF_E_HI + 2048;     // 2112 B

// Semaphore byte offsets in sync tensor (64 B per core, all reset to 0 after wait).
constexpr uint32_t SEM_ROOT   = 4;
constexpr uint32_t SEM_CUTOFF = 8;
constexpr uint32_t SEM_P1     = 12;
constexpr uint32_t SEM_S1     = 16;
constexpr uint32_t SEM_GROUPS = 20;
constexpr uint32_t SEM_COUNTS = 24;

inline uint32_t extent_full(uint32_t pos) {
#ifdef RAPIDTT_SLOT_CONTEXT
    if (pos >= RAPIDTT_SLOT_CONTEXT) return 0;
#else
    if (pos >= attn::context) return 0;
#endif
    const uint32_t total = attn::visible(pos);
    constexpr uint32_t quarter = RAPIDTT_ATTN_PREFIX/4;
#ifdef RAPIDTT_TREE_BLOCKS
    const uint32_t n = total > 16384u ? (total + 7u) / 8u : 0u;
#elif defined(RAPIDTT_QUARTER)
    constexpr uint32_t base = quarter*RAPIDTT_QUARTER;
    const uint32_t n = total <= base ? 0 : total-base < quarter ? total-base : quarter;
#else
    const uint32_t n = total;
#endif
    return n > 512 ? n : 0;
}

inline uint64_t worker_addr(uint32_t row, uint32_t target_part, uint32_t l1_addr) {
    const uint32_t w = row*16 + target_part;
    const auto c = get_virtual_coord_from_worker_logical_coord(w%tree_gx, w/tree_gx);
    return get_noc_addr(c.x, c.y, l1_addr);
}

inline void await_sem(uint32_t sem_addr, uint32_t count) {
    auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
    noc_semaphore_wait(p, count);
    noc_semaphore_set(p, 0);
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
}

inline void send_trisc(uint32_t cmd, uint32_t arg) {
    cb_reserve_back(9, 1);
    auto* h = reinterpret_cast<volatile uint32_t*>(get_write_ptr(9));
    h[0] = cmd;
    h[1] = arg;
    settle(get_write_ptr(9)+4);
    cb_push_back(9, 1);
}

inline void push_msg8(uint32_t a, uint32_t b = 0) {
    cb_reserve_back(8, 1);
    auto* m = reinterpret_cast<volatile uint32_t*>(get_write_ptr(8));
    m[0] = a;
    m[1] = b;
    settle(get_write_ptr(8)+4);
    cb_push_back(8, 1);
}

inline void pop_msg8(uint32_t& a, uint32_t& b) {
    cb_wait_front(8, 1);
    invalidate_l1_cache();
    const auto* m = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(8));
    a = m[0];
    b = m[1];
    cb_pop_front(8, 1);
}

inline void push_ack10() {
    cb_reserve_back(10, 1);
    cb_push_back(10, 1);
}

inline void pop_ack10() {
    cb_wait_front(10, 1);
    cb_pop_front(10, 1);
}

inline uint32_t smag_order(uint32_t norm) {
    return norm ^ (static_cast<uint32_t>(static_cast<int32_t>(norm) >> 31) | 0x80000000u);
}

inline uint32_t fast_smag_norm(uint32_t b) {
    uint32_t k = smag_order(b);
    if (__builtin_expect((k - 0x007fffffu) > 0xff000001u, 0)) k = 0x007fffffu;
    k += (k == 0x7fffffffu);
    return k;
}

// Scan raw_scores[lo..hi-1] against normalized cutoff_bits, emitting strictly
// ascending IDs into A (score > cutoff) and E (score == cutoff, capped at 512).
inline void scan_range(const uint32_t* raw, uint32_t lo, uint32_t hi, uint32_t base,
                       uint32_t cutoff_bits, uint32_t* A, uint32_t* E,
                       uint32_t& nA, uint32_t& nE) {
    uint32_t ca = 0, ce = 0;
    if (cutoff_bits > 0u && cutoff_bits <= 0x7f800000u) {
        const uint32_t span = 0x7f800000u - cutoff_bits;
        uint32_t i = lo;
        for (; i + 4u <= hi; i += 4u) {
            const uint32_t d0 = raw[i] - cutoff_bits;
            const uint32_t d1 = raw[i + 1u] - cutoff_bits;
            const uint32_t d2 = raw[i + 2u] - cutoff_bits;
            const uint32_t d3 = raw[i + 3u] - cutoff_bits;
            if (__builtin_expect((d0 <= span) | (d1 <= span) | (d2 <= span) | (d3 <= span), 0)) {
                if (d0 <= span) { if (d0 == 0u) { if (ce < 512u) E[ce++] = base + i; } else { if (ca < 512u) A[ca++] = base + i; } }
                if (d1 <= span) { if (d1 == 0u) { if (ce < 512u) E[ce++] = base + i + 1u; } else { if (ca < 512u) A[ca++] = base + i + 1u; } }
                if (d2 <= span) { if (d2 == 0u) { if (ce < 512u) E[ce++] = base + i + 2u; } else { if (ca < 512u) A[ca++] = base + i + 2u; } }
                if (d3 <= span) { if (d3 == 0u) { if (ce < 512u) E[ce++] = base + i + 3u; } else { if (ca < 512u) A[ca++] = base + i + 3u; } }
            }
        }
        for (; i < hi; ++i) {
            const uint32_t d = raw[i] - cutoff_bits;
            if (__builtin_expect(d <= span, 0)) {
                if (d == 0u) {
                    if (ce < 512u) E[ce++] = base + i;
                } else {
                    if (ca < 512u) A[ca++] = base + i;
                }
            }
        }
    } else {
        const uint32_t ckey = smag_order(cutoff_bits);
        for (uint32_t i = lo; i < hi; ++i) {
#ifdef RAPIDTT_TREE_BLOCKS
            // The scatter tombstone normalizes to -inf in the cutoff pass.
            // It must lose even a tie with a real -inf in the ID pass.
            if (raw[i] == 0xffffffffu) continue;
#endif
            const uint32_t k = fast_smag_norm(raw[i]);
            if (__builtin_expect(k >= ckey, 0)) {
                if (k == ckey) {
                    if (ce < 512u) E[ce++] = base + i;
                } else {
                    if (ca < 512u) A[ca++] = base + i;
                }
            }
        }
    }
    nA = ca;
    nE = ce;
}

// All scanners learn the same tie budget. Their input intervals are disjoint and
// already in ID order, so a prefix sum gives the exact final position of each list.
inline void place_winners(uint32_t row, uint32_t part, uint32_t workers, uint32_t ws, uint32_t p1, uint32_t sync,
                          uint32_t nA_lo, uint32_t nA_hi, uint32_t nE_lo, uint32_t nE_hi,
                          bool do_remap, bool broadcast_groups) {
    struct Counts { uint32_t above, equal, pad[2]; };
    const uint32_t record = ws + OFF_COUNTS + part*sizeof(Counts);
    auto* all = reinterpret_cast<Counts*>(ws + OFF_COUNTS);
    all[part].above = nA_lo+nA_hi;
    all[part].equal = nE_lo+nE_hi;
    asm volatile("" ::: "memory");
    settle(record+4);
    for (uint32_t p = 0; p < workers; ++p)
        if (p != part) noc_async_write(record, worker_addr(row, p, record), sizeof(Counts));
    noc_async_write_barrier();
    for (uint32_t p = 0; p < workers; ++p)
        noc_semaphore_inc(worker_addr(row, p, sync + SEM_COUNTS), 1);
    await_sem(sync + SEM_COUNTS, workers);

    uint32_t before = 0, tied = 0;
    for (uint32_t p = 0; p < part; ++p) {
        before += all[p].above;
        tied += all[p].equal;
    }
    uint32_t total = before;
    for (uint32_t p = part; p < workers; ++p) total += all[p].above;
    const uint32_t ties = 512-total;
    uint32_t at = before + (tied < ties ? tied : ties);
    uint32_t left = tied < ties ? ties-tied : 0;
    // Match the destination offset for every NoC transfer (including after a page boundary).
    const uint32_t start = p1 + OFF_SEND + at%16*4;
    auto* list = reinterpret_cast<uint32_t*>(start);
    const auto* groups = reinterpret_cast<const uint32_t*>(ws + OFF_GROUPS);
    uint32_t used = 0;
    auto merge = [&](uint32_t a0, uint32_t e0, uint32_t nA, uint32_t nE) {
        const auto* a = reinterpret_cast<const uint32_t*>(p1 + a0);
        const auto* e = reinterpret_cast<const uint32_t*>(p1 + e0);
        if (nE > left) nE = left;
        left -= nE;
        uint32_t ia = 0, ie = 0;
        while (ia < nA || ie < nE) {
            const uint32_t id = ie == nE || (ia < nA && a[ia] < e[ie]) ? a[ia++] : e[ie++];
            list[used++] = do_remap ? groups[id/group]*group + id%group : id;
        }
    };
    merge(OFF_A_LO, OFF_E_LO, nA_lo, nE_lo);
    merge(OFF_A_HI, OFF_E_HI, nA_hi, nE_hi);
    asm volatile("" ::: "memory");
    if (used) settle(start+4*(used-1));
    for (uint32_t done = 0; done < used;) {
        const uint32_t room = broadcast_groups ? per_page - at%per_page : 512;
        const uint32_t take = used-done < room ? used-done : room;
        const uint32_t target = broadcast_groups ? at/per_page : 0;
        const uint32_t address = ws + (broadcast_groups ? OFF_GROUPS : OFF_SEL) + at*4;
        noc_async_write(start+done*4, worker_addr(row, target, address), take*4);
        done += take;
        at += take;
    }
    noc_async_write_barrier();
    for (uint32_t p = 0; p < (broadcast_groups ? 16u : 1u); ++p)
        noc_semaphore_inc(worker_addr(row, p, sync + (broadcast_groups ? SEM_GROUPS : SEM_P1)), 1);
}

template<typename DstMem>
inline void select_l1_tree(uint32_t row, uint32_t part, uint32_t num_leaves, uint32_t live_p,
                           uint32_t ws, uint32_t p1, uint32_t sync, const DstMem& dst,
                           bool do_remap, uint32_t maxima) {
    // Sorting at most eight leaves gives the cutoff of the group maxima. Divide the
    // scan that follows among all 16 workers, even if only one leaf did the sort.
    const uint32_t workers = maxima ? 16u : num_leaves;
    const uint32_t span = maxima ? (maxima+255)/256*16 : 2048;
    const uint32_t begin = part*span;
    const uint32_t count = !maxima ? live_p : begin >= maxima ? 0 : maxima-begin < span ? maxima-begin : span;
    const uint32_t raw = ws + (maxima ? OFF_STRIPE : OFF_RAW);
    const uint32_t mid = count/2;
    if constexpr (GRAPH_SIDE == 0) {
        if (part < num_leaves) {
            cb_reserve_back(0, 2);
            noc_async_read(worker_addr(row, part, ws + OFF_RAW), get_write_ptr(0), 8192u);
            noc_async_read_barrier();
            tree_stamp(1);
            send_trisc(num_leaves == 1u ? 3u : 2u, live_p);
            cb_push_back(0, 2);
        }
        await_sem(sync + SEM_CUTOFF, 1);
        tree_stamp(3);
        if (maxima) {
            for (uint32_t done = 0; done < count;) {
                const uint32_t pos = begin + done;
                const uint32_t room = 2048-pos%2048;
                const uint32_t take = count-done < room ? count-done : room;
                noc_async_read(worker_addr(row, pos/2048, ws + OFF_RAW + pos%2048*4),
                               raw+done*4, (take+15)/16*64);
                done += take;
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
        const uint32_t cutoff_bits = *reinterpret_cast<const volatile uint32_t*>(ws + OFF_CUTOFF);
        push_msg8(cutoff_bits);
        uint32_t nA_lo = 0, nE_lo = 0;
        scan_range(reinterpret_cast<const uint32_t*>(raw), 0, mid, begin, cutoff_bits,
                   reinterpret_cast<uint32_t*>(p1 + OFF_A_LO),
                   reinterpret_cast<uint32_t*>(p1 + OFF_E_LO), nA_lo, nE_lo);
        asm volatile("" ::: "memory");
        push_msg8(nA_lo, nE_lo);
    } else {
        if (part < num_leaves) {
            cb_wait_front(16, 1);
            const uint32_t out16 = get_read_ptr(16);
            tree_stamp(2);
            if (part) {
                noc_async_write(out16, worker_addr(row, 0, p1+part*2048), 2048);
                noc_async_write_barrier();
                noc_semaphore_inc(worker_addr(row, 0, sync + SEM_ROOT), 1);
            } else {
                if (num_leaves > 1) await_sem(sync + SEM_ROOT, num_leaves - 1);
                invalidate_l1_cache();
                const uint32_t cutoff = num_leaves == 1 ? *reinterpret_cast<const volatile uint32_t*>(out16)
                                                        : dsa_rank::select<512>(num_leaves, out16, p1);
                *reinterpret_cast<volatile uint32_t*>(ws + OFF_CUTOFF) = cutoff;
                settle(ws + OFF_CUTOFF);
                for (uint32_t p = 1; p < workers; ++p)
                    noc_async_write(ws + OFF_CUTOFF, worker_addr(row, p, ws + OFF_CUTOFF), 64);
                noc_async_write_barrier();
                for (uint32_t p = 0; p < workers; ++p)
                    noc_semaphore_inc(worker_addr(row, p, sync + SEM_CUTOFF), 1);
            }
            cb_pop_front(16, 1);
        }
        uint32_t cutoff_bits = 0, dummy = 0;
        pop_msg8(cutoff_bits, dummy);
        tree_stamp(4);
        uint32_t nA_hi = 0, nE_hi = 0;
        scan_range(reinterpret_cast<const uint32_t*>(raw), mid, count, begin, cutoff_bits,
                   reinterpret_cast<uint32_t*>(p1 + OFF_A_HI),
                   reinterpret_cast<uint32_t*>(p1 + OFF_E_HI), nA_hi, nE_hi);
        uint32_t nA_lo = 0, nE_lo = 0;
        pop_msg8(nA_lo, nE_lo);
        tree_stamp(5);
        place_winners(row, part, workers, ws, p1, sync, nA_lo, nA_hi, nE_lo, nE_hi, do_remap, maxima != 0);
        tree_stamp(6);
        if (!maxima && !part) {
            await_sem(sync + SEM_P1, workers);
            tree_stamp(8);
            noc_async_write(ws + OFF_SEL, dst.get_noc_addr(row + graph_arg(6)), 2048);
            noc_async_write_barrier();
        }
    }
}
} // namespace

void kernel_main() {
    tree_stamp(0);
    const uint32_t task = graph_first();
    if (task >= graph_tasks()) return;
    const auto ctrl = graph_mem(0, 1024);
    const auto src = graph_mem(1, 2048*4);
    const auto dst = graph_mem(2, 512*4);
    const uint32_t sync = graph_arg(3);
    const uint32_t slots = graph_arg(4);
    const uint32_t row_pages = graph_arg(5);
    const uint32_t row = task >> 4, part = task & 15u;
    // Scores are bank-aligned B4/B6 views. Control and ID rows stay in the
    // parent bank cycle, while worker addresses always use the local row.
    const uint32_t first_page = row*row_pages;
    const uint32_t ws = get_write_ptr(20);
    const uint32_t p1 = get_write_ptr(21);

    uint32_t n = 0;
    if constexpr (GRAPH_SIDE == 0) {
        noc_async_read(ctrl.get_noc_addr(row + graph_arg(6)), ws + OFF_CTRL, 64);
        noc_async_read_barrier();
        const auto* meta = reinterpret_cast<const volatile uint32_t*>(ws + OFF_CTRL);
        n = meta[1] < slots ? extent_full(meta[0]) : 0u;
        push_msg8(n);
    } else {
        uint32_t dummy = 0;
        pop_msg8(n, dummy);
    }

    if (n == 0u) {
        if constexpr (GRAPH_SIDE == 0) send_trisc(0u, 0u);
        return;
    }

    if (n <= shortlist) {
        const uint32_t num_leaves = (n + 2047u) >> 11;
        if (part < num_leaves) {
            const uint32_t base = part*2048u;
            const uint32_t live_p = (n - base < 2048u) ? (n - base) : 2048u;
            const uint32_t bytes = ((live_p + 15u) >> 4)*64u;
#ifndef RAPIDTT_TREE_BLOCKS
            // A single leaf has all the scores. Keep both passes on the SFPU: no cutoff round trip,
            // no scan or merge of the same worker's two halves. Block tombstones still need scan_range.
            if (num_leaves == 1u) {
                if constexpr (GRAPH_SIDE == 0) {
                    cb_reserve_back(0, 2);
                    noc_async_read(src.get_noc_addr(first_page), get_write_ptr(0), bytes);
                    noc_async_read_barrier();
                    tree_stamp(1);
                    send_trisc(4u, live_p);
                    cb_push_back(0, 2);
                    send_trisc(0u, 0u);
                } else {
                    cb_wait_front(16, 1);
                    tree_stamp(2);
                    const uint32_t addr = get_read_ptr(16);
                    auto* tile = reinterpret_cast<uint32_t*>(addr);
                    const uint32_t reverse = tile[512];
                    for (uint32_t c = 0; c < 16; ++c)
                        for (uint32_t r = 0; r < 32; ++r)
                            tile[512 + c*32 + r] = tile[(r*16 + c) ^ reverse];
                    asm volatile("" ::: "memory");
                    settle(addr + 4092);
                    tree_stamp(8);
                    noc_async_write(addr + 2048, dst.get_noc_addr(row + graph_arg(6)), 2048);
                    noc_async_write_barrier();
                    cb_pop_front(16, 1);
                }
                tree_stamp(9);
                return;
            }
#endif
            const uint32_t half_bytes = ((live_p >> 1)*4u) & ~63u;
            if constexpr (GRAPH_SIDE == 0) {
                if (half_bytes) {
                    noc_async_read(src.get_noc_addr(first_page + part, 0), ws + OFF_RAW, half_bytes);
                    noc_async_read_barrier();
                }
                pop_ack10();
            } else {
                const uint32_t rem = bytes - half_bytes;
                if (rem) {
                    noc_async_read(src.get_noc_addr(first_page + part, half_bytes), ws + OFF_RAW + half_bytes, rem);
                    noc_async_read_barrier();
                }
                push_ack10();
            }
            select_l1_tree(row, part, num_leaves, live_p, ws, p1, sync, dst, false, 0);
        }
    } else {
        // Long context (n > 32,768): S1 group maxima -> S2 top-512 groups -> S3 refine & remap.
        const uint32_t total_pages = (n + 2047u) >> 11;
        const uint32_t num_groups = (n + group - 1u) / group;
        const uint32_t max_leaves = (num_groups + 2047u) >> 11;

        // Phase S1: parallel group maxima across all 16 workers -> L1 raw_scores of leaves 0..max_leaves-1
        if constexpr (GRAPH_SIDE == 0) {
            for (uint32_t pg = part; pg < total_pages; pg += 16u) {
                const uint32_t live_pg = (n - pg*2048u < 2048u) ? (n - pg*2048u) : 2048u;
                const uint32_t bytes_pg = ((live_pg + 15u) >> 4)*64u;
                cb_reserve_back(0, 2);
                noc_async_read(src.get_noc_addr(first_page + pg), get_write_ptr(0), bytes_pg);
                noc_async_read_barrier();
                send_trisc(1u, live_pg);
                cb_push_back(0, 2);
            }
            if (part < max_leaves) {
                await_sem(sync + SEM_S1, 16u);
                push_msg8(1u);
            }
        } else {
            for (uint32_t pg = part; pg < total_pages; pg += 16u) {
                cb_wait_front(16, 1);
                const uint32_t addr = get_read_ptr(16);
                auto* tile = reinterpret_cast<uint32_t*>(addr);
                for (uint32_t i = 0; i < per_page; ++i) tile[i] = tile[(i/2)*64 + i%2];
                asm volatile("" ::: "memory");
                settle(addr + 4*(per_page-1));
                const uint32_t dst_leaf = pg >> 6;
                const uint32_t dst_off = (pg & 63u)*per_page*4u;
                noc_async_write(addr, worker_addr(row, dst_leaf, ws + OFF_RAW + dst_off), per_page*4u);
                noc_async_write_barrier();
                cb_pop_front(16, 1);
            }
            for (uint32_t dst_leaf = 0; dst_leaf < max_leaves; ++dst_leaf)
                noc_semaphore_inc(worker_addr(row, dst_leaf, sync + SEM_S1), 1);
            if (part < max_leaves) {
                uint32_t a, b;
                pop_msg8(a, b);
            }
        }

        // Phase S2: sort only for the threshold. Place winning group IDs on their owners.
        const uint32_t base = part*2048;
        const uint32_t live_max = base >= num_groups ? 0 : num_groups-base < 2048 ? num_groups-base : 2048;
        select_l1_tree(row, part, max_leaves, live_max, ws, p1, sync, dst, false, num_groups);

        // Phase S3: gather 32 shortlisted groups per leaf (Dual-NoC: NCRISC 0..15, BRISC 16..31)
        if constexpr (GRAPH_SIDE == 0) {
            await_sem(sync + SEM_GROUPS, 16u);
            push_msg8(1u);
            const auto* ids = reinterpret_cast<const uint32_t*>(ws + OFF_GROUPS + part*per_page*4u);
            for (uint32_t i = 0; i < 16u; ++i) {
                const uint32_t id = ids[i];
                noc_async_read(src.get_noc_addr(first_page + id/per_page, (id%per_page)*group*4u),
                               ws + OFF_RAW + i*group*4u, group*4u);
            }
            noc_async_read_barrier();
            push_msg8(1u);
            pop_ack10();
            uint32_t live_ref = 2048u;
            if (part == 15u && ids[per_page - 1u] == (n - 1u)/group)
                live_ref -= (0u - n) & (group - 1u);
            select_l1_tree(row, part, 16u, live_ref, ws, p1, sync, dst, true, 0);
        } else {
            uint32_t a, b;
            pop_msg8(a, b);
            asm volatile("" ::: "memory");
            const auto* ids = reinterpret_cast<const uint32_t*>(ws + OFF_GROUPS + part*per_page*4u);
            uint32_t live_ref = 2048u;
            if (part == 15u && ids[per_page - 1u] == (n - 1u)/group)
                live_ref -= (0u - n) & (group - 1u);
            const uint32_t bytes = ((live_ref + 15u) >> 4)*64u;
            for (uint32_t i = 16u; i < per_page; ++i) {
                const uint32_t id = ids[i], offset = i*group*4u;
                const uint32_t len = (i + 1u == per_page) ? (bytes - offset) : (group*4u);
                noc_async_read(src.get_noc_addr(first_page + id/per_page, (id%per_page)*group*4u),
                               ws + OFF_RAW + offset, len);
            }
            noc_async_read_barrier();
            push_ack10();
            pop_msg8(a, b);
            select_l1_tree(row, part, 16u, live_ref, ws, p1, sync, dst, true, 0);
        }
    }

    if constexpr (GRAPH_SIDE == 0) {
        send_trisc(0u, 0u);
        noc_async_atomic_barrier();
    } else {
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    }
    tree_stamp(9);
}

#elif defined(RAPIDTT_TREE_SHORT_L1)
#include "internal/firmware_common.h"

namespace {
// File-scope leaf/keys/mapped preserved for v41_chunk_fenced_io.cpp ABI.
constexpr bool leaf = RAPIDTT_TREE_LEAF, keys = RAPIDTT_TREE_KEYS, mapped = RAPIDTT_TREE_MAP;
constexpr uint32_t tree_gx = RAPIDTT_TREE_GX;
constexpr uint32_t num_leaves = RAPIDTT_TREE_LEAVES;
constexpr uint32_t max_leaves = RAPIDTT_TREE_MAX_LEAVES;
constexpr uint32_t max_owned = RAPIDTT_TREE_MAX_OWNED;
constexpr uint32_t P1_STRIDE = 2112u;  // 528 u32s (64B-aligned) per leaf slot

// CB 20 layout (raw scores + received cutoffs + batched ctrl_nc + batched ctrl_own — all NCRISC-owned):
constexpr uint32_t OFF_CUTOFF_BASE = max_leaves * 8192u;
constexpr uint32_t OFF_CTRL_NC     = OFF_CUTOFF_BASE + max_leaves * 64u;
constexpr uint32_t OFF_CTRL_OWN    = OFF_CTRL_NC + max_leaves * 64u;

// CB 21 layout (owner sorted tiles + owner P1 packets + 2x BRISC send buffers + NCRISC sel + cutoff_out):
constexpr uint32_t OFF_P1_BASE     = max_owned * num_leaves * 2048u;
constexpr uint32_t OFF_SEND        = OFF_P1_BASE + max_owned * num_leaves * P1_STRIDE;
constexpr uint32_t OFF_SEL         = OFF_SEND + 2u * P1_STRIDE;
constexpr uint32_t OFF_CO_OUT      = OFF_SEL + max_owned * 2048u;

// Per-core L1 semaphore word offsets inside sync tensor (chunk_matrix.mailbox, zeroed before exit):
inline uint32_t sem_sort_off(uint32_t oi)   { return oi * 4u; }
inline uint32_t sem_p1_off(uint32_t oi)     { return (max_owned + oi) * 4u; }
inline uint32_t sem_cutoff_off(uint32_t k)  { return (2u * max_owned + k) * 4u; }

inline uint32_t extent_short(uint32_t pos) {
#ifdef RAPIDTT_SLOT_CONTEXT
    if (pos >= RAPIDTT_SLOT_CONTEXT) return 0u;
#else
    if (pos >= attn::context) return 0u;
#endif
#ifdef RAPIDTT_TREE_SUBSET
    const uint32_t total = attn::visible(pos);
    const uint32_t n = total > 16384u ? 16384u - ((0u - total) & 7u) : total;
#else
    const uint32_t n = attn::visible(pos);
#endif
    return n > 512u ? n : 0u;
}

inline uint64_t worker_l1_addr(uint32_t w, uint32_t l1_addr) {
    const auto c = get_virtual_coord_from_worker_logical_coord(w % tree_gx, w / tree_gx);
    return get_noc_addr(c.x, c.y, l1_addr);
}

inline void push_msg8(uint32_t a) {
    cb_reserve_back(8, 1);
    *reinterpret_cast<volatile uint32_t*>(get_write_ptr(8)) = a;
    settle(get_write_ptr(8));
    cb_push_back(8, 1);
}

inline uint32_t pop_msg8() {
    cb_wait_front(8, 1);
    invalidate_l1_cache();
    const uint32_t a = *reinterpret_cast<const volatile uint32_t*>(get_read_ptr(8));
    cb_pop_front(8, 1);
    return a;
}

inline uint32_t smag_order(uint32_t norm) {
    return norm ^ (static_cast<uint32_t>(static_cast<int32_t>(norm) >> 31) | 0x80000000u);
}

inline uint32_t sorted_pos(uint32_t r) {
    return ((r & 31u) << 4) | (((r >> 5) & 3u) << 2) | (r >> 7);
}

inline uint32_t select_k512_from_sorted(uint32_t live_leaves, uint32_t sort_base) {
    const uint32_t* arr[8];
    uint32_t rev[8];
    for (uint32_t p = 0u; p < live_leaves; ++p) {
        arr[p] = reinterpret_cast<const uint32_t*>(sort_base + p * 2048u);
        rev[p] = smag_order(arr[p][0]) < smag_order(arr[p][511]) ? 511u : 0u;
    }
    if (live_leaves == 1u) {
        return arr[0][511u ^ rev[0]];
    }
    auto get_k = [&](uint32_t p, uint32_t r) -> uint32_t {
        return r < 512u ? smag_order(arr[p][sorted_pos(r) ^ rev[p]]) : 0u;
    };
    if (live_leaves == 2u) {
        uint32_t lo = 0u, hi = 512u;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1;
            const uint32_t j = 512u - mid;
            if (get_k(0u, mid) > get_k(1u, j - 1u)) lo = mid + 1u;
            else hi = mid;
        }
        const uint32_t i = lo, j = 512u - lo;
        if (i == 0u) return arr[1][511u ^ rev[1]];
        if (j == 0u) return arr[0][511u ^ rev[0]];
        const uint32_t a = arr[0][sorted_pos(i - 1u) ^ rev[0]];
        const uint32_t b = arr[1][sorted_pos(j - 1u) ^ rev[1]];
        return smag_order(a) < smag_order(b) ? a : b;
    }

    uint32_t idx[8] = {}, probe[8] = {};
    uint32_t gm0 = 0u, gm1 = 0u;
    uint32_t gb0 = 0u, gb1 = 4u;
    auto upd_group = [&](uint32_t g) {
        const uint32_t base = g << 2;
        const uint32_t p0 = probe[base], p1v = probe[base + 1u];
        const uint32_t p2 = probe[base + 2u], p3 = probe[base + 3u];
        uint32_t m01 = p0, b01 = base;
        if (p1v > m01) { m01 = p1v; b01 = base + 1u; }
        uint32_t m23 = p2, b23 = base + 2u;
        if (p3 > m23) { m23 = p3; b23 = base + 3u; }
        uint32_t m = m01, b = b01;
        if (m23 > m) { m = m23; b = b23; }
        if (g == 0u) { gm0 = m; gb0 = b; }
        else { gm1 = m; gb1 = b; }
    };
    auto pick_best = [&]() -> uint32_t {
        return (gm1 > gm0) ? gb1 : gb0;
    };

    uint32_t rem = 512u;
    for (uint32_t step = 64u; step >= 2u; step >>= 1) {
        const uint32_t thresh = live_leaves * (step - 1u) + 2u;
        if (rem < thresh) continue;
        for (uint32_t p = 0u; p < live_leaves; ++p)
            probe[p] = get_k(p, idx[p] + step - 1u);
        upd_group(0u);
        if (live_leaves > 4u) upd_group(1u);
        while (rem >= thresh) {
            const uint32_t best_p = pick_best();
            idx[best_p] += step;
            rem -= step;
            if (rem >= thresh) {
                probe[best_p] = get_k(best_p, idx[best_p] + step - 1u);
                upd_group(best_p >> 2);
            }
        }
    }
    for (uint32_t p = 0u; p < live_leaves; ++p)
        probe[p] = get_k(p, idx[p]);
    upd_group(0u);
    if (live_leaves > 4u) upd_group(1u);
    uint32_t ans_raw = 0xff800000u;
    while (rem > 0u) {
        const uint32_t best_p = pick_best();
        ans_raw = arr[best_p][sorted_pos(idx[best_p]) ^ rev[best_p]];
        ++idx[best_p];
        --rem;
        if (rem > 0u) {
            probe[best_p] = get_k(best_p, idx[best_p]);
            upd_group(best_p >> 2);
        }
    }
    return ans_raw;
}

inline uint32_t ctz32_fast(uint32_t x) {
    static constexpr uint8_t lut[32] = {
        0, 1, 28, 2, 29, 14, 24, 3, 30, 22, 20, 15, 25, 17, 4, 8,
        31, 27, 13, 23, 21, 19, 16, 7, 26, 12, 18, 6, 11, 5, 10, 9
    };
    return lut[((x & (0u - x)) * 0x077CB531u) >> 27];
}

inline void emit_strip_ids(uint32_t me, uint32_t mo, uint32_t strip_base,
                           uint32_t* out, uint32_t& cnt, uint32_t cap) {
    while ((me | mo) && cnt < cap) {
        const uint32_t ie = me ? (ctz32_fast(me) << 1) : 64u;
        const uint32_t io = mo ? ((ctz32_fast(mo) << 1) | 1u) : 64u;
        if (ie < io) {
            out[cnt++] = strip_base + ie;
            me &= me - 1u;
        } else {
            out[cnt++] = strip_base + io;
            mo &= mo - 1u;
        }
    }
}
}  // namespace

void kernel_main() {
    tree_stamp(0);
    const uint32_t me = graph_first();
    const uint32_t workers = graph_stride();
    const uint32_t work = graph_tasks();
    const auto ctrl = graph_mem(0, 1024);
    const auto src = graph_mem(1, 2048 * 4);
    const auto dst = graph_mem(2, 512 * 4);
    const uint32_t sync = graph_arg(3);
    // graph_arg(4) is the bridge mode for short trees. Subset uses compile-time mode 1.
    const uint32_t slots = graph_arg(5);
    const uint32_t batch = graph_arg(6);
    const uint32_t cb20 = get_write_ptr(20);
    const uint32_t cb21 = get_write_ptr(21);

    uint32_t leaf_live[max_leaves];
    uint32_t my_leaves = 0u;

    if constexpr (GRAPH_SIDE == 0) {
        // ==================== NCRISC (NOC_0): Phase 0 DRAM Reads + Overlapped Phase 1 + Phase 2 Dispatch + Phase 3 Merge/Write ====================
        uint32_t task_list[max_leaves];
        uint32_t ctrl_slot[max_leaves];
        uint32_t n_ctrl = 0u, prev_row = ~0u;
        for (uint32_t task = me; task < work; task += workers) {
            const uint32_t k = my_leaves++;
            task_list[k] = task;
            const uint32_t row = task / num_leaves;
            if (row != prev_row) {
                noc_async_read(ctrl.get_noc_addr(row), cb20 + OFF_CTRL_NC + n_ctrl * 64u, 16u);
                ctrl_slot[k] = n_ctrl++;
                prev_row = row;
            } else {
                ctrl_slot[k] = n_ctrl - 1u;
            }
        }
        // Batch owned-row ctrl reads in the same initial DRAM burst.
        const uint32_t rev_me = workers - 1u - me;
        uint32_t my_owned = 0u;
        for (uint32_t row = rev_me; row < batch; row += workers) {
            noc_async_read(ctrl.get_noc_addr(row), cb20 + OFF_CTRL_OWN + my_owned * 64u, 16u);
            ++my_owned;
        }
        if (n_ctrl || my_owned) {
            noc_async_read_barrier();
            invalidate_l1_cache();
        }

        uint32_t p2_rem = 0u;
        uint8_t p2_done[max_leaves];
        for (uint32_t k = 0u; k < my_leaves; ++k) {
            const uint32_t task = task_list[k];
            const uint32_t part = task % num_leaves;
            const uint32_t base = part * 2048u;
            const auto* meta = reinterpret_cast<const volatile uint32_t*>(cb20 + OFF_CTRL_NC + ctrl_slot[k] * 64u);
            const uint32_t n = meta[1] < slots ? extent_short(meta[0]) : 0u;
            const uint32_t lp = n <= base ? 0u : (n - base < 2048u ? n - base : 2048u);
            leaf_live[k] = lp;
            if (lp) {
                p2_done[k] = 0u;
                ++p2_rem;
            } else {
                p2_done[k] = 1u;
            }
        }

        uint32_t owned_live[max_owned];
        uint8_t p1_done[max_owned];
        uint8_t p3_done[max_owned];
        uint32_t p1_rem = 0u, p3_rem = 0u;
        for (uint32_t oi = 0u; oi < my_owned; ++oi) {
            const auto* meta = reinterpret_cast<const volatile uint32_t*>(cb20 + OFF_CTRL_OWN + oi * 64u);
            const uint32_t n = meta[1] < slots ? extent_short(meta[0]) : 0u;
            uint32_t ll = n ? ((n + 2047u) >> 11) : 0u;
            if (ll > num_leaves) ll = num_leaves;
            owned_live[oi] = ll;
            if (ll) {
                p1_done[oi] = 0u;
                p3_done[oi] = 0u;
                ++p1_rem;
                ++p3_rem;
            } else {
                p1_done[oi] = 1u;
                p3_done[oi] = 1u;
            }
        }

        // Non-blocking Phase 1 / Phase 2 / Phase 3 service lambdas:
        //  - Invoked both during the Phase 0 DRAM read loop (so Phase 1 cutoffs fire at t=~15 us
        //    instead of waiting for all 10 leaves to read) and in the service loop afterward.
        //  - Prioritizes p2_rem first (feeds TRISC immediately), then p1_rem, then p3_rem.
        auto service_p1 = [&]() {
            if (!p1_rem) return;
            for (uint32_t oi = 0u; oi < my_owned; ++oi) {
                if (p1_done[oi]) continue;
                const uint32_t live_leaves = owned_live[oi];
                auto* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync + sem_sort_off(oi));
                if (*sp == live_leaves) {
                    noc_semaphore_set(sp, 0u);
                    invalidate_l1_cache();
                    asm volatile("" ::: "memory");
                    const uint32_t row = rev_me + oi * workers;
                    const uint32_t cutoff_bits = select_k512_from_sorted(live_leaves, cb21 + oi * num_leaves * 2048u);
                    tree_stamp(3);
                    const uint32_t co_l1 = cb21 + OFF_CO_OUT + oi * 64u;
                    *reinterpret_cast<volatile uint32_t*>(co_l1) = cutoff_bits;
                    settle(co_l1);

                    for (uint32_t p = 0u; p < live_leaves; ++p) {
                        const uint32_t t_leaf = row * num_leaves + p;
                        const uint32_t w_leaf = t_leaf % workers;
                        const uint32_t k_leaf = t_leaf / workers;
                        noc_async_write(co_l1, worker_l1_addr(w_leaf, cb20 + OFF_CUTOFF_BASE + k_leaf * 64u), 64u);
                    }
                    noc_async_write_barrier();
                    for (uint32_t p = 0u; p < live_leaves; ++p) {
                        const uint32_t t_leaf = row * num_leaves + p;
                        const uint32_t w_leaf = t_leaf % workers;
                        const uint32_t k_leaf = t_leaf / workers;
                        noc_semaphore_inc(worker_l1_addr(w_leaf, sync + sem_cutoff_off(k_leaf)), 1u);
                    }
                    p1_done[oi] = 1u;
                    --p1_rem;
                }
            }
        };

        auto service_p2 = [&]() {
            if (!p2_rem) return;
            for (uint32_t k = 0u; k < my_leaves; ++k) {
                if (p2_done[k]) continue;
                auto* cp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync + sem_cutoff_off(k));
                if (*cp == 1u) {
                    noc_semaphore_set(cp, 0u);
                    invalidate_l1_cache();
                    asm volatile("" ::: "memory");
                    const uint32_t cutoff_bits = *reinterpret_cast<const volatile uint32_t*>(cb20 + OFF_CUTOFF_BASE + k * 64u);
                    cb_reserve_back(9, 1);
                    auto* h = reinterpret_cast<volatile uint32_t*>(get_write_ptr(9));
                    h[0] = leaf_live[k];
                    h[1] = cutoff_bits;
                    h[2] = k;
                    settle(get_write_ptr(9)+8);
                    cb_push_back(9, 1);
                    push_msg8(k);
                    tree_stamp(4);
                    p2_done[k] = 1u;
                    --p2_rem;
                }
            }
        };

        // Stream Phase 0 leaves into CB 20 (leaf 0 first for fast startup, then 2 in flight),
        // servicing Phase 1 owner tournaments while leaves arrive.
        auto push_leaf_meta = [&](uint32_t k) {
            cb_reserve_back(9, 1);
            auto* h = reinterpret_cast<volatile uint32_t*>(get_write_ptr(9));
            h[0] = leaf_live[k];
            h[1] = k;
            settle(get_write_ptr(9)+4);
            cb_push_back(9, 1);
            push_msg8(leaf_live[k]);
        };
        uint32_t k_rd = 0u;
        while (k_rd < my_leaves) {
            const uint32_t want = (k_rd == 0u) ? 1u : 2u;
            uint32_t k_end = k_rd, n_live = 0u;
            while (k_end < my_leaves && n_live < want) {
                const uint32_t live_p = leaf_live[k_end];
                if (live_p) {
                    const uint32_t bytes = ((live_p + 15u) / 16u) * 64u;
                    noc_async_read(src.get_noc_addr(task_list[k_end]), cb20 + k_end * 8192u, bytes);
                    ++n_live;
                }
                ++k_end;
            }
            if (n_live) noc_async_read_barrier();
            tree_stamp(1);
            for (uint32_t j = k_rd; j < k_end; ++j) push_leaf_meta(j);
            k_rd = k_end;
            // Overlap Phase 1 tournaments during Phase 0 DRAM reads (do not push Phase 2 CB 9/CB 8
            // until all my_leaves Phase 0 headers have been pushed so CB 9/CB 8 ordering stays exact).
            service_p1();
        }

        // Main non-blocking service loop: P2 first (immediate TRISC feed), then P1, then P3.
        while (p1_rem || p2_rem || p3_rem) {
            service_p2();
            service_p1();
            if (p3_rem) {
                for (uint32_t oi = 0u; oi < my_owned; ++oi) {
                    if (!p1_done[oi] || p3_done[oi]) continue;
                    const uint32_t live_leaves = owned_live[oi];
                    auto* pp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync + sem_p1_off(oi));
                    if (*pp == live_leaves) {
                        noc_semaphore_set(pp, 0u);
                        invalidate_l1_cache();
                        asm volatile("" ::: "memory");
                        const uint32_t row = rev_me + oi * workers;
                        const uint32_t row_p1_base = cb21 + OFF_P1_BASE + oi * num_leaves * P1_STRIDE;
                        tree_stamp(7);
                        uint32_t total_A = 0u;
                        for (uint32_t p = 0u; p < live_leaves; ++p)
                            total_A += *reinterpret_cast<const uint32_t*>(row_p1_base + p * P1_STRIDE);
                        uint32_t rem_E = total_A < 512u ? 512u - total_A : 0u;
                        const uint32_t sel_l1 = cb21 + OFF_SEL + oi * 2048u;
                        auto* sel = reinterpret_cast<uint32_t*>(sel_l1);
                        uint32_t out_i = 0u;
                        for (uint32_t p = 0u; p < live_leaves && out_i < 512u; ++p) {
                            const auto* sp = reinterpret_cast<const uint32_t*>(row_p1_base + p * P1_STRIDE);
                            const uint32_t pA = sp[0], pE = sp[1];
                            const uint32_t takeE = pE < rem_E ? pE : rem_E;
                            rem_E -= takeE;
                            const uint32_t* a = sp + 2;
                            if (takeE == 0u) {
                                uint32_t ia = 0u;
                                for (; ia + 4u <= pA; ia += 4u) {
                                    const uint32_t v0 = a[ia], v1 = a[ia + 1u], v2 = a[ia + 2u], v3 = a[ia + 3u];
                                    sel[out_i + 0u] = v0; sel[out_i + 1u] = v1;
                                    sel[out_i + 2u] = v2; sel[out_i + 3u] = v3;
                                    out_i += 4u;
                                }
                                for (; ia < pA; ++ia) sel[out_i++] = a[ia];
                            } else {
                                const uint32_t* e = sp + 2 + pA;
                                uint32_t ia = 0u, ie = 0u;
                                while (ia < pA && ie < takeE)
                                    sel[out_i++] = a[ia] < e[ie] ? a[ia++] : e[ie++];
                                while (ia < pA) sel[out_i++] = a[ia++];
                                while (ie < takeE) sel[out_i++] = e[ie++];
                            }
                        }
                        asm volatile("" ::: "memory");
                        settle(sel_l1 + 2044u);
                        tree_stamp(8);
                        noc_async_write(sel_l1, dst.get_noc_addr(row), 2048u);
                        p3_done[oi] = 1u;
                        --p3_rem;
                    }
                }
            }
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    } else {
        // ==================== BRISC (NOC_1): Pure CB 16 Consumer (Phase 0 Sorted Leaf Sends + Phase 2 Bitmask Unpack & P1 Sends) ====================
        uint32_t live_cnt = 0u;
        for (uint32_t task = me; task < work; task += workers) {
            const uint32_t k = my_leaves++;
            const uint32_t live_p = pop_msg8();
            leaf_live[k] = live_p;
            if (!live_p) continue;
            ++live_cnt;

            const uint32_t row = task / num_leaves;
            const uint32_t part = task % num_leaves;
            const uint32_t owner_w = workers - 1u - (row % workers);
            const uint32_t oi = row / workers;

            cb_wait_front(16, 1);
            const uint32_t out16 = get_read_ptr(16);
            tree_stamp(2);
            noc_async_write(out16, worker_l1_addr(owner_w, cb21 + (oi * num_leaves + part) * 2048u), 2048u);
            noc_async_write_barrier();
            cb_pop_front(16, 1);
            noc_semaphore_inc(worker_l1_addr(owner_w, sync + sem_sort_off(oi)), 1u);
        }

        // Phase 2: consume CB 16 bitmasks in exact out-of-order k sequence pushed by NCRISC on CB 8.
        for (uint32_t j = 0u; j < live_cnt; ++j) {
            const uint32_t k = pop_msg8();
            const uint32_t live_p = leaf_live[k];
            const uint32_t task = me + k * workers;
            const uint32_t row = task / num_leaves;
            const uint32_t part = task % num_leaves;
            const uint32_t base = part * 2048u;
            const uint32_t strips = (live_p + 63u) >> 6;

            cb_wait_front(16, 1);
            invalidate_l1_cache();
            const auto* mask = reinterpret_cast<const uint32_t*>(get_read_ptr(16));
            tree_stamp(5);
            const uint32_t send_buf = cb21 + OFF_SEND + (j & 1u) * P1_STRIDE;
            auto* out_pkt = reinterpret_cast<uint32_t*>(send_buf);
            uint32_t nA = 0u;
            uint32_t* dstA = out_pkt + 2;
            for (uint32_t s = 0u; s < strips; ++s) {
                const uint32_t ge = mask[s * 32u];
                const uint32_t go = mask[s * 32u + 16u];
                if (__builtin_expect((ge | go) != 0u, 0)) {
                    emit_strip_ids(ge, go, base + s * 64u, dstA, nA, 512u);
                }
            }
            const uint32_t capE = nA < 512u ? 512u - nA : 0u;
            uint32_t nE = 0u;
            uint32_t* dstE = dstA + nA;
            for (uint32_t s = 0u; s < strips && nE < capE; ++s) {
                const uint32_t ee = mask[s * 32u + 1u];
                const uint32_t eo = mask[s * 32u + 17u];
                if (__builtin_expect((ee | eo) != 0u, 0)) {
                    emit_strip_ids(ee, eo, base + s * 64u, dstE, nE, capE);
                }
            }
            cb_pop_front(16, 1);
            tree_stamp(6);
            out_pkt[0] = nA;
            out_pkt[1] = nE;
            asm volatile("" ::: "memory");
            settle(send_buf + 4u);

            const uint32_t owner_w = workers - 1u - (row % workers);
            const uint32_t oi = row / workers;
            const uint32_t send_bytes = (((2u + nA + nE) * 4u) + 15u) & ~15u;
            noc_async_write(send_buf,
                            worker_l1_addr(owner_w, cb21 + OFF_P1_BASE + (oi * num_leaves + part) * P1_STRIDE),
                            send_bytes);
            noc_async_write_barrier();
            noc_semaphore_inc(worker_l1_addr(owner_w, sync + sem_p1_off(oi)), 1u);
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    }
    tree_stamp(9);
}

#else

namespace {
constexpr bool leaf = RAPIDTT_TREE_LEAF, root = RAPIDTT_TREE_ROOT, keys = RAPIDTT_TREE_KEYS;
constexpr bool summary = RAPIDTT_TREE_SUMMARY, mapped = RAPIDTT_TREE_MAP;
constexpr uint32_t group = RAPIDTT_TREE_GROUP, per_page = 2048/group, shortlist = 512*group;
constexpr uint32_t tiles = leaf && keys ? 3 : 2;
constexpr uint32_t out_words = summary ? 2048 : root && !keys ? 64 : 512;

uint32_t extent(uint32_t pos, uint32_t mode) {
#ifdef RAPIDTT_SLOT_CONTEXT
    if (pos >= RAPIDTT_SLOT_CONTEXT) return 0;
#else
    if (pos >= attn::context) return 0;
#endif
    const uint32_t total = attn::visible(pos);
    constexpr uint32_t quarter = RAPIDTT_ATTN_PREFIX/4;
    if (mode == 4) return total/quarter*512 + (total%quarter < 512 ? total%quarter : 512);
#ifdef RAPIDTT_QUARTER
    constexpr uint32_t base = quarter*RAPIDTT_QUARTER;
    const uint32_t n = total <= base ? 0 : total-base < quarter ? total-base : quarter;
#else
    const uint32_t n = total;
#endif
    if (mode == 3) return n <= shortlist ? 0 : summary ? n : (n+group-1)/group;
    if (mode == 2) return n > 16384 ? (n+7)/8 : 0;
    if (mode == 1 && n > 16384) return 16384 - ((0u-n)&7);
    return n > 512 ? n : 0;
}
} // namespace

void kernel_main() {
    const auto ctrl = graph_mem(0, 1024);
    const auto src = graph_mem(1, leaf ? 2048*4 : 512*4);
    const auto dst = graph_mem(2, out_words*4);
    constexpr uint32_t table = leaf && keys ? 4 : 3;
#ifdef RAPIDTT_TREE_JOIN
    constexpr uint32_t args = table+1;
    static_assert(root && keys && !mapped);
#else
    constexpr uint32_t args = table + mapped;
#endif
    const uint32_t slots = graph_arg(args), mode = graph_arg(args+1);
    const uint32_t nodes = graph_arg(args+2), span = graph_arg(args+3), children = graph_arg(args+4);
    uint32_t prev = ~0u, n = 0;
    for (uint32_t task = graph_first(); task < graph_tasks(); task += graph_stride()) {
        if constexpr (GRAPH_SIDE == 0) {
            const uint32_t row = task/nodes, part = task%nodes, base = part*span;
            cb_reserve_back(8, 1);
            cb_reserve_back(9, 1);
            const uint32_t addr = get_write_ptr(8);
            auto* meta = reinterpret_cast<volatile uint32_t*>(addr);
            if (row != prev) {
                noc_async_read(ctrl.get_noc_addr(row), addr, 64);
                noc_async_read_barrier();
                n = meta[1] < slots ? extent(meta[0], mode) : 0;
#ifdef RAPIDTT_TREE_JOIN
                meta[1] = RAPIDTT_TREE_JOIN == 1 || attn::visible(meta[0]) > 16384;
                if (n && meta[1]) {
                    noc_async_read(graph_mem(table,8192).get_noc_addr(row), addr+64, 8192);
                    noc_async_read_barrier();
                }
#endif
                prev = row;
            }
            const uint32_t used = n <= base ? 0 : n-base < span ? n-base : span;
            const uint32_t child_span = span/4;
            uint32_t live = leaf ? used : ((used+child_span-1)/child_span)*512;
            const auto* ids = meta+16;
            if (mapped && n > shortlist) {
                const auto groups = graph_mem(table, 512*4);
                constexpr uint32_t count = leaf ? per_page : 512;
                noc_async_read(groups.get_noc_addr(row, part*count*4), addr+64, count*4);
                noc_async_read_barrier();
                if (leaf && part+1 == nodes && ids[per_page-1] == (n-1)/group)
                    live -= (0u-n) & (group-1);
            }
            meta[0] = live;
            if constexpr (mapped && root) meta[1] = n > shortlist;
            auto* header = reinterpret_cast<volatile uint32_t*>(get_write_ptr(9));
            header[0] = live;
            header[1] = base;
            settle(get_write_ptr(9)+4);
            cb_push_back(9, 1);
            if (!live) {
                cb_push_back(8, 1);
                continue;
            }

            cb_reserve_back(0, tiles);
            const uint32_t data = get_write_ptr(0);
            if constexpr (leaf) {
                const uint32_t bytes = ((live+15)/16)*64;
#ifdef RAPIDTT_QUARTER
                const uint32_t first = row*(RAPIDTT_ATTN_PREFIX/4/2048);
#else
                const uint32_t first = row*(RAPIDTT_ATTN_PREFIX/2048);
#endif
                if (mapped && n > shortlist) {
                    for (uint32_t i = 0; i < per_page; ++i) {
                        const uint32_t id = ids[i], offset = i*group*4;
                        const auto source = src.get_noc_addr(first+id/per_page, id%per_page*group*4);
                        noc_async_read(source, data+offset, i+1 == per_page ? bytes-offset : group*4);
                    }
                } else {
                    noc_async_read(src.get_noc_addr(mapped ? first+part : task), data, bytes);
                }
                if constexpr (keys) {
                    const auto cutoff = graph_mem(3, 64*4);
                    noc_async_read(cutoff.get_noc_addr(row), data + 2048*4, 64*4);
                }
            } else {
                const uint32_t first = row*children + part*4;
                for (uint32_t i = 0; i < live/512; ++i)
                    noc_async_read(src.get_noc_addr(first+i), data + i*512*4, 512*4);
            }
            cb_push_back(8, 1);
            noc_async_read_barrier();
            cb_push_back(0, tiles);
        } else {
            cb_wait_front(8, 1);
            const auto* meta = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(8));
            if (!meta[0]) {
                cb_pop_front(8, 1);
                continue;
            }
            cb_wait_front(16, 1);
            const uint32_t addr = get_read_ptr(16);
            auto* tile = reinterpret_cast<uint32_t*>(addr);
            if constexpr (summary) {
                for (uint32_t i = 0; i < per_page; ++i) tile[i] = tile[(i/2)*64 + i%2];
                asm volatile("" ::: "memory");
                settle(addr + 4*(per_page-1));
                noc_async_write(addr, dst.get_noc_addr(task/group, task%group*per_page*4), per_page*4);
            } else if constexpr (root && keys) {
                const uint32_t reverse = tile[512];
#ifdef RAPIDTT_TREE_JOIN
                constexpr uint32_t width = RAPIDTT_TREE_JOIN;
                const bool remap = meta[1];
#else
                constexpr uint32_t width = group;
                const bool remap = mapped && meta[1];
#endif
                const uint32_t* map = const_cast<const uint32_t*>(meta + 16);
                uint32_t* out = tile + 512;
                if (!remap) {
                    for (uint32_t c = 0; c < 16; ++c) {
                        uint32_t* dst_col = out + c*32;
                        for (uint32_t r = 0; r < 32; ++r)
                            dst_col[r] = tile[(r*16 + c) ^ reverse];
                    }
                } else {
                    for (uint32_t c = 0; c < 16; ++c) {
                        uint32_t* dst_col = out + c*32;
                        for (uint32_t r = 0; r < 32; ++r) {
                            const uint32_t id = tile[(r*16 + c) ^ reverse];
#ifdef RAPIDTT_TREE_JOIN
                            dst_col[r] = id < 2048*width ? map[id/width]*width + id%width : id;
#else
                            dst_col[r] = map[id/width]*width + id%width;
#endif
                        }
                    }
                }
                asm volatile("" ::: "memory");
                settle(addr + 4092);
                noc_async_write(addr + 512*4, dst.get_noc_addr(task), out_words*4);
            } else {
                noc_async_write(addr, dst.get_noc_addr(task), out_words*4);
            }
            cb_pop_front(8, 1);
            noc_async_write_barrier();
            cb_pop_front(16, 1);
        }
    }
}
#endif
