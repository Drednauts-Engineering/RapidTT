#ifndef CHUNK_INDEX_REPAGE
#define CHUNK_INDEX_REPAGE 0
#endif

#if CHUNK_INDEX_REPAGE
#include "v41_graph.hpp"

void kernel_main() {
    const uint32_t first = graph_first();
    const uint32_t total = graph_tasks();
    const uint32_t stride = graph_stride();
    const uint32_t src_page = graph_arg(2);
    const uint32_t dst_page = graph_arg(3);
    const uint32_t param = graph_arg(4);
    const auto src = graph_mem(0, src_page);
    const auto dst = graph_mem(1, dst_page);
    const uint32_t base0 = reinterpret_cast<uint32_t>(graph_buf());
    uint32_t slot = 0u;
    bool issued_write = false;

#if CHUNK_INDEX_REPAGE == 1
    // Double-buffered pipelined 1024 B (or power-of-two chunk) repage (src_page, dst_page divisible by chunk).
    constexpr uint32_t BATCH = 8u;
    const uint32_t chunk = param;
    const uint32_t buf_stride = BATCH * chunk;
    uint32_t t = first;
    uint32_t iter = 0u;
    while (t < total) {
        if (iter >= 2u) noc_async_writes_flushed();
        const uint32_t buf = base0 + slot * buf_stride;
        uint32_t n = 0u;
        uint32_t ts[BATCH];
        for (; n < BATCH && t < total; ++n, t += stride) {
            ts[n] = t;
            const uint32_t s = t * chunk;
            noc_async_read(src.get_noc_addr(s / src_page, s % src_page), buf + n * chunk, chunk);
        }
        noc_async_read_barrier();
        for (uint32_t j = 0u; j < n; ++j) {
            const uint32_t d = ts[j] * chunk;
            noc_async_write(buf + j * chunk, dst.get_noc_addr(d / dst_page, d % dst_page), chunk);
        }
        issued_write = true;
        slot ^= 1u;
        ++iter;
    }
#elif CHUNK_INDEX_REPAGE == 2
    // Double-buffered pipelined 16x128 B <-> 2048 B repage (param==0: pack 16x128->2048; param==1: unpack 2048->16x128).
    constexpr uint32_t BATCH = 4u;
    constexpr uint32_t PAGE = 2048u, ROW = 128u, ROWS_PER_PAGE = 16u;
    constexpr uint32_t buf_stride = BATCH * PAGE;
    uint32_t t = first;
    uint32_t iter = 0u;
    while (t < total) {
        if (iter >= 2u) noc_async_writes_flushed();
        const uint32_t buf = base0 + slot * buf_stride;
        uint32_t n = 0u;
        uint32_t ts[BATCH];
        for (; n < BATCH && t < total; ++n, t += stride) {
            ts[n] = t;
            const uint32_t pbuf = buf + n * PAGE;
            if (param == 0u) {
                for (uint32_t r = 0u; r < ROWS_PER_PAGE; ++r)
                    noc_async_read(src.get_noc_addr(t * ROWS_PER_PAGE + r), pbuf + r * ROW, ROW);
            } else {
                noc_async_read(src.get_noc_addr(t), pbuf, PAGE);
            }
        }
        noc_async_read_barrier();
        for (uint32_t j = 0u; j < n; ++j) {
            const uint32_t pbuf = buf + j * PAGE;
            if (param == 0u) {
                noc_async_write(pbuf, dst.get_noc_addr(ts[j]), PAGE);
            } else {
                for (uint32_t r = 0u; r < ROWS_PER_PAGE; ++r)
                    noc_async_write(pbuf + r * ROW, dst.get_noc_addr(ts[j] * ROWS_PER_PAGE + r), ROW);
            }
        }
        issued_write = true;
        slot ^= 1u;
        ++iter;
    }
#endif
    if (issued_write) noc_async_write_barrier();
}

#else
#include "v41_graph.hpp"
#include "v41_attention_slab.hpp"
#ifdef RAPIDTT_INDEX_FIRST
#include "v41_index_gate.hpp"
#endif
#include "internal/firmware_common.h"
#include "mcast.hpp"  // one: core (0, 0) on NoC 0, core (10, 9) on NoC 1

// Reads and writes for the FP32 matrices of the index.
// - CHUNK_INDEX_XCAST: the queries of 128 rows (k=1280, n=4096) on 11x10 cores.
//     1. Two roots send X, shuffled already: core 0 (NCRISC, NoC 0) the tiles 0..79 in chunks of 20, and tells how many are there in SEM_READY0. Core 109
//        (BRISC, NoC 1) sends the tiles 80..159 at the same time.
//     2. The others read their first W while the first chunk is on its way, and compute as soon as it is there.
//     3. 2,816 tasks (4 strips by 11 parts of the rows: 10x run_4x3 and 1x run_4x2) on 110 cores. The roots get fewer, for they shuffle.
//     4. CHUNK_INDEX_X_PAGE2K=1 reads the queries from a packet of 2 KiB pages.
// - CHUNK_INDEX_WCAST: the head weights (1,024 or 512 rows, k=5120, n=32) and the keys (512 rows, k=512, n=128) on 11x10 cores.
// - Otherwise: small shapes.
namespace {
// 16-byte-aligned semaphore/value slots inside persistent chunk_matrix.mailbox(q) (1,280 B/core).
// Every touched line in [0, 256) is strictly zeroed before kernel exit.
constexpr uint32_t SEM_ENTER0 = 0u;
constexpr uint32_t SEM_READY0 = 16u;
constexpr uint32_t SEM_ONE0   = 32u;
constexpr uint32_t SEM_W0_B   = 48u;   // XCAST: peer BRISC (NoC1) -> NCRISC (NoC0) q_list[0] s=2,3 ready
constexpr uint32_t SEM_ENTER1 = 64u;
constexpr uint32_t SEM_READY1 = 80u;
constexpr uint32_t SEM_ONE1   = 96u;
constexpr uint32_t SEM_VAL0   = 128u;  // 4x16B lines [128..192) for chunk values 1..4
constexpr uint32_t SEM_VAL1   = 192u;  // 4x16B lines [192..256) for chunk values 1..4
static_assert(SEM_ENTER0 % 16u == 0u && SEM_READY0 % 16u == 0u && SEM_ONE0 % 16u == 0u &&
              SEM_W0_B % 16u == 0u &&
              SEM_ENTER1 % 16u == 0u && SEM_READY1 % 16u == 0u && SEM_ONE1 % 16u == 0u &&
              SEM_VAL0 % 16u == 0u && SEM_VAL1 % 16u == 0u);

inline uint64_t worker_l1(uint32_t w, uint32_t addr) {
    const auto c = get_virtual_coord_from_worker_logical_coord(w % CHUNK_INDEX_GX, w / CHUNK_INDEX_GX);
    return get_noc_addr(c.x, c.y, addr);
}

inline uint64_t grid_mcast_addr(uint32_t addr) {
    const auto lo = get_virtual_coord_from_worker_logical_coord(0, 0);
    const auto hi = get_virtual_coord_from_worker_logical_coord(CHUNK_INDEX_GX - 1, CHUNK_INDEX_GY - 1);
    if constexpr (GRAPH_SIDE == 0)
        return get_noc_multicast_addr(lo.x, lo.y, hi.x, hi.y, addr);
    else
        return get_noc_multicast_addr(hi.x, hi.y, lo.x, lo.y, addr);
}

inline volatile tt_l1_ptr uint32_t* sem_ptr(uint32_t sync, uint32_t off) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync + off);
}

inline void mcast_chunked(uint32_t src_addr, uint32_t bytes, uint32_t peers) {
    for (uint32_t off = 0u; off < bytes; off += 8192u) {
        const uint32_t n = (bytes - off) < 8192u ? (bytes - off) : 8192u;
        mcast::write(src_addr + off, grid_mcast_addr(src_addr + off), n, peers);
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t strips = CHUNK_INDEX_STRIPS, blocks = CHUNK_INDEX_K, rows = CHUNK_INDEX_ROWS, xt = rows / 4 * blocks;
    static_assert(rows * CHUNK_INDEX_BANKS == 32 * CHUNK_PANELS && xt <= 160 &&
                  (CHUNK_INDEX_WCAST ? (rows == 4 && (strips == 8 || strips == 32)) : (rows % 8) == 0));
    static_assert(CHUNK_INDEX_BANKS == 1 || CHUNK_INDEX_WCAST || strips * blocks <= dsa_l1::cores * dsa_l1::pages);
#ifdef RAPIDTT_INDEX_FIRST
    if (!index_query_live<GRAPH_SIDE>(graph_mem(2, 1024), 32)) return;
#endif

    [[maybe_unused]] uint64_t chunk_fence_addr[8];
    [[maybe_unused]] uint8_t chunk_fence_mask = 0u;
    [[maybe_unused]] const uint32_t chunk_fence_l1 = GRAPH_SIDE ? get_write_ptr(12) : 0u;
    auto chunk_fence_flush = [&]() {
#ifdef __riscv
        if (chunk_fence_mask) {
            noc_async_posted_writes_flushed();
            asm volatile("fence" ::: "memory");
            for (uint32_t bk = 0u; bk < 8u; ++bk) {
                if (chunk_fence_mask & (1u << bk)) {
                    noc_async_write_one_packet<true, false>(chunk_fence_l1 + bk * 16u, chunk_fence_addr[bk], 16u);
                    noc_async_write_barrier();
                }
            }
            chunk_fence_mask = 0u;
        }
#endif
        noc_async_write_barrier();
    };
    auto drain_tile_at = [&](uint32_t bank_a, uint32_t j_row, uint32_t s) {
        cb_wait_front(16, 1);
        invalidate_l1_cache();
        const uint32_t start = bank_a * rows + j_row;
        const auto dst = graph_mem(3 + CHUNK_X_TENSORS + start / 32, strips * 16);
        for (uint32_t r = 0; r < 4; ++r) {
            const uint32_t ptr = get_read_ptr(16) + r * 1024;
            uint32_t* y = reinterpret_cast<uint32_t*>(ptr);
            uint32_t y0 = y[6], y1 = y[22], y2 = y[38], y3 = y[54];
            y[0] = y0; y[1] = y1; y[2] = y2; y[3] = y3;
            asm volatile("" ::: "memory");
            const uint32_t pg = start % 32 + r;
            const uint64_t dst_noc = dst.get_noc_addr(pg, s * 16);
#ifdef __riscv
            noc_async_write_one_packet<true, true>(ptr, dst_noc, 16u);
            const uint32_t bk = pg & 7u;
            volatile tt_l1_ptr uint32_t* d =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(chunk_fence_l1 + bk * 16u);
            d[0] = y0; d[1] = y1; d[2] = y2; d[3] = y3;
            chunk_fence_addr[bk] = dst_noc;
            chunk_fence_mask |= static_cast<uint8_t>(1u << bk);
#else
            noc_async_write(ptr, dst_noc, 16);
#endif
        }
#ifdef __riscv
        noc_async_posted_writes_flushed();
#else
        noc_async_writes_flushed();
#endif
        cb_pop_front(16, 1);
    };

#if CHUNK_INDEX_XCAST
    static_assert(noc_index == GRAPH_SIDE && blocks == 5 && rows == 128 && (strips % 4) == 0);
    constexpr uint32_t workers = CHUNK_INDEX_WORKERS;
    constexpr uint32_t peers = workers - 1u;
    constexpr uint32_t root1 = workers - 1u;
    constexpr uint32_t subs_per_quad = 11u;  // 10x run_4x3 (g=0..29) + 1x run_4x2 (g=30..31)
    constexpr uint32_t total_tasks = (strips / 4u) * subs_per_quad;  // 2,816 for strips=1024
    constexpr uint32_t root_tasks = (total_tasks >= 2u * 24u + (workers - 2u) * 11u) ? 24u : (total_tasks / workers);
    constexpr uint32_t peer_total = total_tasks - 2u * root_tasks;
    constexpr uint32_t n_peers_work = workers - 2u;
    const uint32_t me = graph_first();
    const uint32_t sync = graph_arg(1);
    const uint32_t cb0 = get_write_ptr(0);

    // Balanced task range: roots (me=0, me=109) get 24 tasks to absorb root shuffle+mcast;
    // peers split the remaining tasks evenly. Split [start_t, end_t) into Part A (starting at
    // sub==0 -> g0==0 so streaming chunk 0 unlocks compute at t=~11 us) and Part B (head tail).
    uint32_t start_t = 0u, end_t = 0u;
    if (me == 0u) {
        start_t = peer_total;
        end_t = peer_total + root_tasks;
    } else if (me == root1) {
        start_t = peer_total + root_tasks;
        end_t = total_tasks;
    } else {
        const uint32_t rank = me - 1u;
        const uint32_t base_cnt = peer_total / n_peers_work;
        const uint32_t rem = peer_total % n_peers_work;
        start_t = rank * base_cnt + (rank < rem ? rank : rem);
        end_t = start_t + base_cnt + (rank < rem ? 1u : 0u);
    }
    const uint32_t first_aligned = ((start_t + subs_per_quad - 1u) / subs_per_quad) * subs_per_quad;
    const uint32_t seg_beg[2] = {
        (first_aligned < end_t) ? first_aligned : start_t,
        (first_aligned < end_t) ? start_t : end_t
    };
    const uint32_t seg_end[2] = {
        end_t,
        (first_aligned < end_t) ? first_aligned : end_t
    };

    auto read_x_4groups = [&](uint32_t g0) {
        for (uint32_t g = g0; g < g0 + 4u; ++g) {
            const uint32_t dst_g = cb0 + g * blocks * 4096u;
            for (uint32_t r4 = 0u; r4 < 4u; ++r4) {
                const uint32_t i = g * 4u + r4;
#if CHUNK_INDEX_X_PAGE2K
                const auto src = graph_mem(3, 2048u);
                for (uint32_t k = 0u; k < blocks; ++k) {
                    const uint32_t lin = i * blocks + k;
                    noc_async_read(src.get_noc_addr(lin >> 1, (lin & 1u) << 10),
                                   dst_g + k * 4096u + r4 * 1024u, 1024u);
                }
#else
                const auto src = graph_mem(3 + i / 32u, blocks * 1024u);
                for (uint32_t k = 0u; k < blocks; ++k)
                    noc_async_read(src.get_noc_addr(i % 32u, k * 1024u),
                                   dst_g + k * 4096u + r4 * 1024u, 1024u);
#endif
            }
        }
        noc_async_read_barrier();
    };

    // 1. Both roots send X. The others read their first W meanwhile.
    if constexpr (!GRAPH_SIDE) {
        const auto w_mem = graph_mem(0, 4096);
        auto read_w_quad = [&](uint32_t quad) {
            const uint32_t s0 = quad * 4u;
            cb_reserve_back(1, 4u * blocks);
            const uint32_t p = get_write_ptr(1);
            for (uint32_t s = 0u; s < 4u; ++s)
                for (uint32_t k = 0u; k < blocks; ++k)
                    noc_async_read(w_mem.get_noc_addr((s0 + s) * blocks + k), p + (s * blocks + k) * 4096u, 4096u);
            noc_async_read_barrier();
            cb_push_back(1, 4u * blocks);
        };

        cb_reserve_back(0, xt);
        if (me == 0u) {
            read_x_4groups(0u);
            cb_reserve_back(10, 1);
            cb_push_back(10, 1);
            noc_semaphore_wait(sem_ptr(sync, SEM_ENTER0), peers);
            noc_semaphore_set(sem_ptr(sync, SEM_ENTER0), 0u);
            for (uint32_t c = 0u; c < 4u; ++c) {
                if (c + 1u < 4u) read_x_4groups(4u * (c + 1u));
                cb_wait_front(11, 1);
                cb_pop_front(11, 1);
                if (c + 1u < 4u) {
                    cb_reserve_back(10, 1);
                    cb_push_back(10, 1);
                }
                mcast_chunked(cb0 + (4u * c) * blocks * 4096u, 4u * blocks * 4096u, peers);
                noc_async_write_barrier();
                const uint32_t voff = SEM_VAL0 + c * 16u;
                noc_semaphore_set(sem_ptr(sync, voff), c + 1u);
                mcast::flag(sync + voff, grid_mcast_addr(sync + SEM_READY0), peers);
            }
            noc_async_write_barrier();
            for (uint32_t c = 0u; c < 4u; ++c) noc_semaphore_set(sem_ptr(sync, SEM_VAL0 + c * 16u), 0u);
            // Overlap Root0's first W quad read behind Root1's final X multicast.
            uint32_t root0_first_q = ~0u;
            for (uint32_t seg = 0u; seg < 2u; ++seg) {
                if (seg_beg[seg] < seg_end[seg]) {
                    root0_first_q = seg_beg[seg] / subs_per_quad;
                    read_w_quad(root0_first_q);
                    break;
                }
            }
            noc_semaphore_wait_min(sem_ptr(sync, SEM_READY1), 4u);
            noc_semaphore_set(sem_ptr(sync, SEM_READY1), 0u);
            cb_push_back(0, xt);
            bool skipped_first = false;
            for (uint32_t seg = 0u; seg < 2u; ++seg) {
                uint32_t prev_q = ~0u;
                for (uint32_t task = seg_beg[seg]; task < seg_end[seg]; ++task) {
                    const uint32_t quad = task / subs_per_quad;
                    if (quad != prev_q) {
                        if (!skipped_first && quad == root0_first_q) skipped_first = true;
                        else read_w_quad(quad);
                        prev_q = quad;
                    }
                }
            }
        } else if (me == root1) {
            noc_semaphore_inc(worker_l1(0u, sync + SEM_ENTER0), 1u);
            noc_async_atomic_barrier();
            noc_semaphore_wait_min(sem_ptr(sync, SEM_READY0), 4u);
            noc_semaphore_set(sem_ptr(sync, SEM_READY0), 0u);
            noc_semaphore_wait_min(sem_ptr(sync, SEM_READY1), 4u);
            noc_semaphore_set(sem_ptr(sync, SEM_READY1), 0u);
            cb_push_back(0, xt);
            for (uint32_t seg = 0u; seg < 2u; ++seg) {
                uint32_t prev_q = ~0u;
                for (uint32_t task = seg_beg[seg]; task < seg_end[seg]; ++task) {
                    const uint32_t quad = task / subs_per_quad;
                    if (quad != prev_q) { read_w_quad(quad); prev_q = quad; }
                }
            }
        } else {
            // Peer core: announce to Root0, at once pre-read first W quad overlapped behind
            // Root0's chunk 0 read+shuffle, then stream CB 0 chunks 0..3 (20 tiles each) + upper 80.
            noc_semaphore_inc(worker_l1(0u, sync + SEM_ENTER0), 1u);
            noc_async_atomic_barrier();

            uint32_t q_list[8];
            uint32_t n_q = 0u;
            for (uint32_t seg = 0u; seg < 2u; ++seg) {
                uint32_t prev_q = ~0u;
                for (uint32_t task = seg_beg[seg]; task < seg_end[seg]; ++task) {
                    const uint32_t quad = task / subs_per_quad;
                    if (quad != prev_q) { q_list[n_q++] = quad; prev_q = quad; }
                }
            }
            uint32_t qi = 0u;
            if (qi < n_q) {
                // Dual-NoC W quad-0 assist: NCRISC (NoC0) reads s=0,1 (40 KB), peer BRISC (NoC1) reads s=2,3 (40 KB).
                const uint32_t s0 = q_list[qi++] * 4u;
                cb_reserve_back(1, 4u * blocks);
                const uint32_t p = get_write_ptr(1);
                for (uint32_t s = 0u; s < 2u; ++s)
                    for (uint32_t k = 0u; k < blocks; ++k)
                        noc_async_read(w_mem.get_noc_addr((s0 + s) * blocks + k), p + (s * blocks + k) * 4096u, 4096u);
                noc_async_read_barrier();
                noc_semaphore_wait_min(sem_ptr(sync, SEM_W0_B), 1u);
                noc_semaphore_set(sem_ptr(sync, SEM_W0_B), 0u);
                cb_push_back(1, 4u * blocks);
            }

            // Stream Root0's 4 chunks of 20 tiles (tiles 0..79) immediately into CB 0.
            volatile tt_l1_ptr uint32_t* r0 = sem_ptr(sync, SEM_READY0);
            uint32_t pushed0 = 0u;
            while (pushed0 < 4u) {
                noc_semaphore_wait_min(r0, pushed0 + 1u);
                const uint32_t avail = *r0;
                const uint32_t lim = avail < 4u ? avail : 4u;
                while (pushed0 < lim) {
                    cb_push_back(0, 20u);
                    ++pushed0;
                }
                if (pushed0 == 1u && qi < n_q) read_w_quad(q_list[qi++]);
            }
            noc_semaphore_set(r0, 0u);

            // Wait for Root1's upper 80 tiles (tiles 80..159), then push remaining 80 tiles.
            volatile tt_l1_ptr uint32_t* r1 = sem_ptr(sync, SEM_READY1);
            noc_semaphore_wait_min(r1, 4u);
            noc_semaphore_set(r1, 0u);
            cb_push_back(0, 80u);

            while (qi < n_q) read_w_quad(q_list[qi++]);
        }
    } else {
        if (me == root1) {
            read_x_4groups(16u);
            cb_reserve_back(10, 1);
            cb_push_back(10, 1);
            noc_semaphore_wait(sem_ptr(sync, SEM_ENTER1), peers);
            noc_semaphore_set(sem_ptr(sync, SEM_ENTER1), 0u);
            for (uint32_t c = 0u; c < 4u; ++c) {
                if (c + 1u < 4u) read_x_4groups(16u + 4u * (c + 1u));
                cb_wait_front(11, 1);
                cb_pop_front(11, 1);
                if (c + 1u < 4u) {
                    cb_reserve_back(10, 1);
                    cb_push_back(10, 1);
                }
                mcast_chunked(cb0 + (16u + 4u * c) * blocks * 4096u, 4u * blocks * 4096u, peers);
                noc_async_write_barrier();
                const uint32_t voff = SEM_VAL1 + c * 16u;
                noc_semaphore_set(sem_ptr(sync, voff), c + 1u);
                mcast::flag(sync + voff, grid_mcast_addr(sync + SEM_READY1), peers);
            }
            noc_async_write_barrier();
            for (uint32_t c = 0u; c < 4u; ++c) noc_semaphore_set(sem_ptr(sync, SEM_VAL1 + c * 16u), 0u);
            // Release local NCRISC on Root1.
            noc_semaphore_inc(worker_l1(root1, sync + SEM_READY1), 4u);
            noc_async_atomic_barrier();
        } else {
            noc_semaphore_inc(worker_l1(root1, sync + SEM_ENTER1), 1u);
            if (me != 0u) {
                const bool has_q0 = (seg_beg[0] < seg_end[0]) || (seg_beg[1] < seg_end[1]);
                if (has_q0) {
                    const uint32_t q0 = (seg_beg[0] < seg_end[0] ? seg_beg[0] : seg_beg[1]) / subs_per_quad;
                    const uint32_t s0 = q0 * 4u;
                    const auto w_mem = graph_mem(0, 4096);
                    const uint32_t cb1_base = get_write_ptr(1);
                    for (uint32_t s = 2u; s < 4u; ++s)
                        for (uint32_t k = 0u; k < blocks; ++k)
                            noc_async_read(w_mem.get_noc_addr((s0 + s) * blocks + k),
                                           cb1_base + (s * blocks + k) * 4096u, 4096u);
                    noc_async_read_barrier();
                    noc_semaphore_inc(worker_l1(me, sync + SEM_W0_B), 1u);
                }
            }
            noc_async_atomic_barrier();
        }

        // Drain output tiles in exact (seg 0, seg 1) order matching TRISC.
        for (uint32_t seg = 0u; seg < 2u; ++seg) {
            for (uint32_t task = seg_beg[seg]; task < seg_end[seg]; ++task) {
                const uint32_t quad = task / subs_per_quad;
                const uint32_t sub = task % subs_per_quad;
                const uint32_t s0 = quad * 4u;
                if (sub < 10u) {
                    const uint32_t j = sub * 12u;
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        drain_tile_at(0u, j + 0u, s0 + s);
                        drain_tile_at(0u, j + 4u, s0 + s);
                        drain_tile_at(0u, j + 8u, s0 + s);
                    }
                } else {
                    const uint32_t j = 120u;
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        drain_tile_at(0u, j + 0u, s0 + s);
                        drain_tile_at(0u, j + 4u, s0 + s);
                    }
                }
            }
        }
        chunk_fence_flush();
    }

#elif CHUNK_INDEX_WCAST
    static_assert(noc_index == GRAPH_SIDE && rows == 4 && ((strips * blocks) % 8u) == 0u && (blocks % 2u) == 0u);
    constexpr uint32_t workers = CHUNK_INDEX_WORKERS;
    constexpr uint32_t peers = workers - 1u;
    constexpr uint32_t root1 = workers - 1u;
    constexpr uint32_t total_w = strips * blocks;
    constexpr uint32_t half_w = total_w / 2u;
    constexpr uint32_t half_k = blocks / 2u;
    constexpr uint32_t total_units = (strips == 8u) ? (CHUNK_INDEX_BANKS * 2u) : (CHUNK_INDEX_BANKS * 4u);
    const uint32_t me = graph_first();
    const uint32_t sync = graph_arg(1);
    const uint32_t cb1 = get_write_ptr(1);

    uint32_t start_u = 0u, end_u = 0u;
    if constexpr (strips == 8u && blocks == 20u && total_units == 512u && workers == 110u) {
        if (me != 0u && me != root1) {
            constexpr uint32_t n_peers = workers - 2u;
            const uint32_t p_rank = me - 1u;
            const uint32_t p_base = total_units / n_peers;
            const uint32_t p_rem = total_units % n_peers;
            start_u = p_rank * p_base + (p_rank < p_rem ? p_rank : p_rem);
            end_u = start_u + p_base + (p_rank < p_rem ? 1u : 0u);
        }
    } else {
        const uint32_t rank = (me == 0u) ? (workers - 2u) : (me == root1 ? (workers - 1u) : (me - 1u));
        const uint32_t base_cnt = total_units / workers;
        const uint32_t rem = total_units % workers;
        start_u = rank * base_cnt + (rank < rem ? rank : rem);
        end_u = start_u + base_cnt + (rank < rem ? 1u : 0u);
    }
    const bool has_work = (start_u < end_u);
    auto unit_g = [](uint32_t u) -> uint32_t {
        if constexpr (strips == 8u) return u >> 1;
        else return u >> 2;
    };
    const uint32_t first_g = unit_g(start_u);
    const bool pre_pair = has_work && (strips == 8u) && ((start_u & 1u) == 0u) && (start_u + 3u < end_u);
    const uint32_t pre_g_cnt = pre_pair ? 2u : 1u;
    const uint32_t pre_u_skip = pre_pair ? 4u : (((strips == 8u) && ((start_u & 1u) == 0u) && (start_u + 1u < end_u)) ? 2u : 1u);

    auto read_x_k = [&](uint32_t g, uint32_t k0, uint32_t k1, uint32_t base) {
        for (uint32_t r4 = 0u; r4 < 4u; ++r4) {
            const uint32_t i = g * 4u + r4;
            const auto src = graph_mem(3 + i / 32u, blocks * 1024u);
            for (uint32_t k = k0; k < k1; ++k)
                noc_async_read(src.get_noc_addr(i % 32u, k * 1024u), base + k * 4096u + r4 * 1024u, 1024u);
        }
        noc_async_read_barrier();
    };
    auto read_x_chunk = [&](uint32_t g_base, uint32_t cnt, uint32_t k0, uint32_t k1, uint32_t base) {
        for (uint32_t gi = 0u; gi < cnt; ++gi) {
            const uint32_t g = g_base + gi;
            const uint32_t dst_g = base + gi * blocks * 4096u;
            for (uint32_t r4 = 0u; r4 < 4u; ++r4) {
                const uint32_t i = g * 4u + r4;
                const auto src = graph_mem(3 + i / 32u, blocks * 1024u);
                for (uint32_t k = k0; k < k1; ++k)
                    noc_async_read(src.get_noc_addr(i % 32u, k * 1024u), dst_g + k * 4096u + r4 * 1024u, 1024u);
            }
        }
        noc_async_read_barrier();
    };

    auto read_x_chunk_km = [&](uint32_t g_base, uint32_t cnt, uint32_t k0, uint32_t k1, uint32_t base) {
        const auto& cb0_if = get_local_cb_interface(0);
        const uint32_t lim0 = cb0_if.fifo_limit;
        const uint32_t sz0 = cb0_if.fifo_size;
        for (uint32_t gi = 0u; gi < cnt; ++gi) {
            const uint32_t g = g_base + gi;
            for (uint32_t r4 = 0u; r4 < 4u; ++r4) {
                const uint32_t i = g * 4u + r4;
                const auto src = graph_mem(3 + i / 32u, blocks * 1024u);
                for (uint32_t k = k0; k < k1; ++k) {
                    uint32_t dst_g = base + (k * cnt + gi) * 4096u;
                    if (dst_g >= lim0) dst_g -= sz0;
                    noc_async_read(src.get_noc_addr(i % 32u, k * 1024u), dst_g + r4 * 1024u, 1024u);
                }
            }
        }
        noc_async_read_barrier();
    };
    auto push_x_units_km = [&](uint32_t u_beg) {
        constexpr uint32_t kb[4] = {0u, 2u, 6u, 10u};
        constexpr uint32_t ke[4] = {2u, 6u, 10u, 20u};
        uint32_t u = u_beg;
        while (u < end_u) {
            if ((u & 1u) == 0u && u + 3u < end_u) {
                const uint32_t g = u >> 1;
                cb_reserve_back(0, 2u * blocks);
                const uint32_t b0 = get_write_ptr(0);
                for (uint32_t c = 0u; c < 4u; ++c) {
                    read_x_chunk_km(g, 2u, kb[c], ke[c], b0);
                    cb_push_back(0, (ke[c] - kb[c]) * 2u);
                }
                u += 4u;
            } else if ((u & 1u) == 0u && u + 1u < end_u) {
                const uint32_t g = u >> 1;
                cb_reserve_back(0, blocks);
                const uint32_t b0 = get_write_ptr(0);
                for (uint32_t c = 0u; c < 4u; ++c) {
                    read_x_chunk_km(g, 1u, kb[c], ke[c], b0);
                    cb_push_back(0, ke[c] - kb[c]);
                }
                u += 2u;
            } else {
                const uint32_t g = u >> 1;
                cb_reserve_back(0, blocks);
                const uint32_t b0 = get_write_ptr(0);
                for (uint32_t c = 0u; c < 4u; ++c) {
                    read_x_chunk_km(g, 1u, kb[c], ke[c], b0);
                    cb_push_back(0, ke[c] - kb[c]);
                }
                u += 1u;
            }
        }
    };

    if constexpr (!GRAPH_SIDE) {
        const auto w_mem = graph_mem(0, 4096);
        cb_reserve_back(1, total_w);
        if constexpr (strips == 8u && blocks == 20u) {
            // W comes in four chunks (k=0..1, 2..7, 8..13, 14..19). Tile k*8+s of CB 1: the cores start with the first chunk.
            constexpr uint32_t k_beg[4] = {0u, 2u, 8u, 14u};
            constexpr uint32_t k_end[4] = {2u, 8u, 14u, 20u};
            if (me == 0u) {
                noc_semaphore_wait(sem_ptr(sync, SEM_ENTER0), peers);
                noc_semaphore_set(sem_ptr(sync, SEM_ENTER0), 0u);
                // Pre-issue k=0 before loop; overlap k+1 DRAM read behind mcast_chunked(k).
                auto issue_k0 = [&](uint32_t k) {
                    const uint32_t dst_p = cb1 + (k * 8u) * 4096u;
                    for (uint32_t s = 0u; s < 4u; ++s)
                        noc_async_read(w_mem.get_noc_addr(s * blocks + k), dst_p + s * 4096u, 4096u);
                };
                issue_k0(0u);
                for (uint32_t c = 0u; c < 4u; ++c) {
                    for (uint32_t k = k_beg[c]; k < k_end[c]; ++k) {
                        noc_async_read_barrier();
                        if (k + 1u < blocks) issue_k0(k + 1u);
                        mcast_chunked(cb1 + (k * 8u) * 4096u, 4u * 4096u, peers);
                    }
                    noc_async_write_barrier();
                    const uint32_t voff = SEM_VAL0 + c * 16u;
                    noc_semaphore_set(sem_ptr(sync, voff), c + 1u);
                    mcast::flag(sync + voff, grid_mcast_addr(sync + SEM_READY0), peers);
                    noc_semaphore_wait_min(sem_ptr(sync, SEM_READY1), c + 1u);
                    cb_push_back(1, (k_end[c] - k_beg[c]) * 8u);
                }
                noc_async_write_barrier();
                for (uint32_t c = 0u; c < 4u; ++c) noc_semaphore_set(sem_ptr(sync, SEM_VAL0 + c * 16u), 0u);
                noc_semaphore_set(sem_ptr(sync, SEM_READY1), 0u);
                push_x_units_km(start_u);
            } else if (me == root1) {
                noc_semaphore_inc(worker_l1(0u, sync + SEM_ENTER0), 1u);
                noc_async_atomic_barrier();
                for (uint32_t c = 0u; c < 4u; ++c) {
                    noc_semaphore_wait_min(sem_ptr(sync, SEM_READY0), c + 1u);
                    cb_wait_front(10, 1);
                    cb_pop_front(10, 1);
                    cb_push_back(1, (k_end[c] - k_beg[c]) * 8u);
                }
                noc_semaphore_set(sem_ptr(sync, SEM_READY0), 0u);
                push_x_units_km(start_u);
            } else {
                noc_semaphore_inc(worker_l1(0u, sync + SEM_ENTER0), 1u);
                noc_async_atomic_barrier();
                uint32_t w_c = 0u;
                auto poll_w = [&](bool block) {
                    while (w_c < 4u) {
                        if (block) {
                            noc_semaphore_wait_min(sem_ptr(sync, SEM_READY0), w_c + 1u);
                            noc_semaphore_wait_min(sem_ptr(sync, SEM_READY1), w_c + 1u);
                        } else {
                            invalidate_l1_cache();
                            if (*sem_ptr(sync, SEM_READY0) < w_c + 1u ||
                                *sem_ptr(sync, SEM_READY1) < w_c + 1u) break;
                        }
                        cb_push_back(1, (k_end[w_c] - k_beg[w_c]) * 8u);
                        ++w_c;
                    }
                };
                if (has_work) {
                    // X comes in the order of k, too: k=0..1 first. The chunks of W are looked for without waiting.
                    cb_reserve_back(0, pre_g_cnt * blocks);
                    const uint32_t base0 = get_write_ptr(0);
                    cb_reserve_back(10, 1);
                    *reinterpret_cast<volatile uint32_t*>(get_write_ptr(10)) = base0;
                    asm volatile("" ::: "memory");
                    cb_push_back(10, 1);
                    constexpr uint32_t kb[3] = {0u, 2u, 6u};
                    constexpr uint32_t ke[3] = {2u, 6u, 10u};
                    for (uint32_t ci = 0u; ci < 3u; ++ci) {
                        read_x_chunk_km(first_g, pre_g_cnt, kb[ci], ke[ci], base0);
                        cb_push_back(0, (ke[ci] - kb[ci]) * pre_g_cnt);
                        poll_w(false);
                    }
                    cb_wait_front(11, 1);
                    cb_pop_front(11, 1);
                    cb_push_back(0, (blocks - half_k) * pre_g_cnt);
                }
                poll_w(true);
                noc_semaphore_set(sem_ptr(sync, SEM_READY0), 0u);
                noc_semaphore_set(sem_ptr(sync, SEM_READY1), 0u);
                push_x_units_km(start_u + pre_u_skip);
            }
        } else if (me == 0u) {
            noc_semaphore_wait(sem_ptr(sync, SEM_ENTER0), peers);
            noc_semaphore_set(sem_ptr(sync, SEM_ENTER0), 0u);
            auto issue_p0 = [&](uint32_t p0) {
                const uint32_t dst_p = cb1 + p0 * 4096u;
                for (uint32_t j = 0u; j < 4u; ++j)
                    noc_async_read(w_mem.get_noc_addr(p0 + j), dst_p + j * 4096u, 4096u);
            };
            if (0u < half_w) issue_p0(0u);
            for (uint32_t p0 = 0u; p0 < half_w; p0 += 4u) {
                noc_async_read_barrier();
                if (p0 + 4u < half_w) issue_p0(p0 + 4u);
                mcast_chunked(cb1 + p0 * 4096u, 4u * 4096u, peers);
            }
            noc_async_write_barrier();
            noc_semaphore_set(sem_ptr(sync, SEM_ONE0), 1u);
            mcast::flag(sync + SEM_ONE0, grid_mcast_addr(sync + SEM_READY0), peers);
            noc_async_write_barrier();
            noc_semaphore_set(sem_ptr(sync, SEM_ONE0), 0u);
            noc_semaphore_wait(sem_ptr(sync, SEM_READY1), 1u);
            noc_semaphore_set(sem_ptr(sync, SEM_READY1), 0u);
            cb_push_back(1, total_w);
            for (uint32_t u = start_u; u < end_u; ++u) {
                const uint32_t g = unit_g(u);
                if (u == start_u || g != unit_g(u - 1u)) {
                    cb_reserve_back(0, blocks);
                    read_x_k(g, 0u, blocks, get_write_ptr(0));
                    cb_push_back(0, blocks);
                }
            }
        } else if (me == root1) {
            noc_semaphore_inc(worker_l1(0u, sync + SEM_ENTER0), 1u);
            noc_async_atomic_barrier();
            noc_semaphore_wait(sem_ptr(sync, SEM_READY0), 1u);
            noc_semaphore_set(sem_ptr(sync, SEM_READY0), 0u);
            cb_wait_front(10, 1);
            cb_pop_front(10, 1);
            cb_push_back(1, total_w);
            for (uint32_t u = start_u; u < end_u; ++u) {
                const uint32_t g = unit_g(u);
                if (u == start_u || g != unit_g(u - 1u)) {
                    cb_reserve_back(0, blocks);
                    read_x_k(g, 0u, blocks, get_write_ptr(0));
                    cb_push_back(0, blocks);
                }
            }
        } else {
            noc_semaphore_inc(worker_l1(0u, sync + SEM_ENTER0), 1u);
            noc_async_atomic_barrier();
            if (has_work) {
                cb_reserve_back(0, pre_g_cnt * blocks);
                const uint32_t base0 = get_write_ptr(0);
                cb_reserve_back(10, 1);
                *reinterpret_cast<volatile uint32_t*>(get_write_ptr(10)) = base0;
                asm volatile("" ::: "memory");
                cb_push_back(10, 1);
                read_x_chunk(first_g, pre_g_cnt, 0u, half_k, base0);
                cb_wait_front(11, 1);
                cb_pop_front(11, 1);
                cb_push_back(0, pre_g_cnt * blocks);
            }
            noc_semaphore_wait(sem_ptr(sync, SEM_READY0), 1u);
            noc_semaphore_set(sem_ptr(sync, SEM_READY0), 0u);
            noc_semaphore_wait(sem_ptr(sync, SEM_READY1), 1u);
            noc_semaphore_set(sem_ptr(sync, SEM_READY1), 0u);
            cb_push_back(1, total_w);
            for (uint32_t u = start_u + pre_u_skip; u < end_u; ++u) {
                const uint32_t g = unit_g(u);
                if (g != unit_g(u - 1u)) {
                    cb_reserve_back(0, blocks);
                    read_x_k(g, 0u, blocks, get_write_ptr(0));
                    cb_push_back(0, blocks);
                }
            }
        }
    } else {
        const auto w_mem = graph_mem(0, 4096);
        if constexpr (strips == 8u && blocks == 20u) {
            constexpr uint32_t k_beg[4] = {0u, 2u, 8u, 14u};
            constexpr uint32_t k_end[4] = {2u, 8u, 14u, 20u};
            if (me == root1) {
                noc_semaphore_wait(sem_ptr(sync, SEM_ENTER1), peers);
                noc_semaphore_set(sem_ptr(sync, SEM_ENTER1), 0u);
                auto issue_k1 = [&](uint32_t k) {
                    const uint32_t dst_p = cb1 + (k * 8u + 4u) * 4096u;
                    for (uint32_t s = 4u; s < 8u; ++s)
                        noc_async_read(w_mem.get_noc_addr(s * blocks + k), dst_p + (s - 4u) * 4096u, 4096u);
                };
                issue_k1(0u);
                for (uint32_t c = 0u; c < 4u; ++c) {
                    for (uint32_t k = k_beg[c]; k < k_end[c]; ++k) {
                        noc_async_read_barrier();
                        if (k + 1u < blocks) issue_k1(k + 1u);
                        mcast_chunked(cb1 + (k * 8u + 4u) * 4096u, 4u * 4096u, peers);
                    }
                    cb_reserve_back(10, 1);
                    cb_push_back(10, 1);
                    noc_async_write_barrier();
                    const uint32_t voff = SEM_VAL1 + c * 16u;
                    noc_semaphore_set(sem_ptr(sync, voff), c + 1u);
                    mcast::flag(sync + voff, grid_mcast_addr(sync + SEM_READY1), peers);
                }
                noc_async_write_barrier();
                for (uint32_t c = 0u; c < 4u; ++c) noc_semaphore_set(sem_ptr(sync, SEM_VAL1 + c * 16u), 0u);
            } else {
                noc_semaphore_inc(worker_l1(root1, sync + SEM_ENTER1), 1u);
                noc_async_atomic_barrier();
                if (me != 0u && has_work) {
                    cb_wait_front(10, 1);
                    invalidate_l1_cache();
                    const uint32_t base0 = *reinterpret_cast<const volatile uint32_t*>(get_read_ptr(10));
                    cb_pop_front(10, 1);
                    read_x_chunk_km(first_g, pre_g_cnt, half_k, blocks, base0);
                    cb_reserve_back(11, 1);
                    cb_push_back(11, 1);
                }
            }
        } else if (me == root1) {
            noc_semaphore_wait(sem_ptr(sync, SEM_ENTER1), peers);
            noc_semaphore_set(sem_ptr(sync, SEM_ENTER1), 0u);
            auto issue_p1 = [&](uint32_t p0) {
                const uint32_t dst_p = cb1 + p0 * 4096u;
                for (uint32_t j = 0u; j < 4u; ++j)
                    noc_async_read(w_mem.get_noc_addr(p0 + j), dst_p + j * 4096u, 4096u);
            };
            if (half_w < total_w) issue_p1(half_w);
            for (uint32_t p0 = half_w; p0 < total_w; p0 += 4u) {
                noc_async_read_barrier();
                if (p0 + 4u < total_w) issue_p1(p0 + 4u);
                mcast_chunked(cb1 + p0 * 4096u, 4u * 4096u, peers);
            }
            cb_reserve_back(10, 1);
            cb_push_back(10, 1);
            noc_async_write_barrier();
            noc_semaphore_set(sem_ptr(sync, SEM_ONE1), 1u);
            mcast::flag(sync + SEM_ONE1, grid_mcast_addr(sync + SEM_READY1), peers);
            noc_async_write_barrier();
            noc_semaphore_set(sem_ptr(sync, SEM_ONE1), 0u);
        } else {
            noc_semaphore_inc(worker_l1(root1, sync + SEM_ENTER1), 1u);
            noc_async_atomic_barrier();
            if (me != 0u && has_work) {
                cb_wait_front(10, 1);
                invalidate_l1_cache();
                const uint32_t base0 = *reinterpret_cast<const volatile uint32_t*>(get_read_ptr(10));
                cb_pop_front(10, 1);
                read_x_chunk(first_g, pre_g_cnt, half_k, blocks, base0);
                cb_reserve_back(11, 1);
                cb_push_back(11, 1);
            }
        }
        uint32_t u = start_u;
        if constexpr (strips == 8u) {
            while (u < end_u) {
                if ((u & 1u) == 0u && u + 3u < end_u) {
                    const uint32_t g0 = u >> 1;
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        drain_tile_at(g0, 0u, s);
                        drain_tile_at(g0 + 1u, 0u, s);
                    }
                    for (uint32_t s = 4u; s < 8u; ++s) {
                        drain_tile_at(g0, 0u, s);
                        drain_tile_at(g0 + 1u, 0u, s);
                    }
                    u += 4u;
                } else if ((u & 1u) == 0u && u + 1u < end_u) {
                    const uint32_t g0 = u >> 1;
                    for (uint32_t s = 0u; s < 8u; ++s) drain_tile_at(g0, 0u, s);
                    u += 2u;
                } else {
                    const uint32_t g0 = u >> 1, sb = (u & 1u) * 4u;
                    for (uint32_t s = 0u; s < 4u; ++s) drain_tile_at(g0, 0u, sb + s);
                    u += 1u;
                }
            }
        } else {
            while (u < end_u) {
                const uint32_t g0 = u >> 2;
                const uint32_t octad = u & 3u;
                const uint32_t sb = octad * 8u;
                for (uint32_t s = 0u; s < 8u; ++s) drain_tile_at(g0, 0u, sb + s);
                u += 1u;
            }
        }
        chunk_fence_flush();
    }

#endif
}
#endif
