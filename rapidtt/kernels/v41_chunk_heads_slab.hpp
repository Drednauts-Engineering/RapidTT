#pragma once
#include "v41_graph.hpp"
#include "internal/firmware_common.h"

namespace {
// What the producers (v41_chunk_heads_records_io.cpp) and the consumers (v41_chunk_heads_slab_io.cpp) of chunk_heads_slab.py both know: who makes what for whom, where the arguments are, and how
// the consumers of a plane gather their window.
//
// A plane has 11 x 5 cores and 32 queries. The first three rows are the consumers, of one query each, but for the last core of the third row. The two rows behind
// them are the producers. A query needs 16 groups of 32 records, as 16 tiles each. The producers of a column make them for the three consumers above them: the
// first one groups 0 to 7, the second one the others. So
//  - what they send goes up on NoC 1 and meets nothing from other columns. Along the rows of the consumers the links would be full for half of a round;
//  - the queries of a column are next to each other and choose many of the same records: only the first one of them brings a record.
//
// The consumers stage the window themselves (consumer c: 160 rows x columns [16c,16c+16) at store+WIN2), gather all of it with both data movers, and these write
// the window tiles into CB3.
// The mailbox of a consumer, whose words are 0 between two programs: box+16*(1+t) counts his groups t that are ready, box+18*16 the window rows that are staged,
// box+19*16 is the round gate from the reader to the writer. That of a producer is in v41_chunk_heads_records_io.cpp.
constexpr uint32_t COLUMNS = 11, HALF = 8;              // HALF: groups of a query that a producer makes
inline uint32_t query_of(uint32_t consumer) { return 3*(consumer%COLUMNS)+consumer/COLUMNS; }
inline uint32_t consumer_of(uint32_t query) { return query%3*COLUMNS+query/3; }
inline uint32_t queries_in(uint32_t column) { return column+1 < COLUMNS ? 3 : 2; }
inline uint32_t producer_of(uint32_t query, uint32_t group) { return 33+group/HALF*COLUMNS+query/3; }           // which core of the plane
inline uint32_t job_of(uint32_t query, uint32_t group) { return group%HALF*queries_in(query/3)+query%3; }       // which of those that it has in a round
constexpr uint32_t WREADY=18*16;
inline uint32_t w_all_dst(uint32_t s, uint32_t cb18_b, uint32_t cb19_b, uint32_t bytes) {
    if (bytes == 6144u) return (s < 21u) ? (cb18_b + s * 6144u) : (cb19_b + (s - 21u) * 6144u);
    return (s < 25u) ? (cb18_b + s * 10240u) : (cb19_b + (s - 25u) * 10240u);
}
inline uint32_t w_all_slot(uint32_t s, uint32_t my_i, uint32_t store, uint32_t cb18_b, uint32_t cb19_b, uint32_t bytes) {
    if (s == my_i) return store + 65536u;
    return w_all_dst(s, cb18_b, cb19_b, bytes);
}
// Cache-line-isolated L1 semaphore offsets in unused tail of consumer CB11 (store + 81920..82432 < 98304):
constexpr uint32_t SEMAPHORE_EAST  = 81920u;
constexpr uint32_t SEMAPHORE_WEST  = 81984u;
constexpr uint32_t SEMAPHORE_SOUTH = 82048u;
constexpr uint32_t SEMAPHORE_NORTH = 82112u;
constexpr uint32_t SEMAPHORE_SIDE  = 82176u;
constexpr uint32_t SEMAPHORE_SIDE2 = 82240u;
constexpr uint32_t SEMAPHORE_OUT1  = 82304u;
constexpr uint32_t SEMAPHORE_OUT2  = 82368u;
#if defined(RAPIDTT_SLOTS) && RAPIDTT_SLOTS > 1
#define HEADS_MULTI_SLOT 1
inline uint32_t chunk_win_row(uint32_t sl, uint32_t id) { return sl * 160u + (id % 160u); }
#else
#define HEADS_MULTI_SLOT 0
#endif
inline uint32_t rnd_arg_q(uint32_t rnd)     { return rnd ? (12u + 7u * (rnd - 1u) + 0u) : 0u; }
inline uint32_t rnd_arg_win(uint32_t rnd)   { return rnd ? (12u + 7u * (rnd - 1u) + 1u) : 1u; }
inline uint32_t rnd_arg_rec(uint32_t rnd)   { return rnd ? (12u + 7u * (rnd - 1u) + 2u) : 2u; }
inline uint32_t rnd_arg_sel(uint32_t rnd)   { return rnd ? (12u + 7u * (rnd - 1u) + 3u) : 3u; }
inline uint32_t rnd_arg_out(uint32_t rnd)   { return rnd ? (12u + 7u * (rnd - 1u) + 4u) : 5u; }
inline uint32_t rnd_arg_ctrl(uint32_t rnd)  { return rnd ? (12u + 7u * (rnd - 1u) + 5u) : 7u; }
inline uint32_t rnd_arg_coeff(uint32_t rnd) { return rnd ? (12u + 7u * (rnd - 1u) + 6u) : 11u; }
constexpr uint32_t WIN2=65536;
constexpr uint32_t slots=HEADS_SLOTS;
inline uint64_t at(uint32_t worker,uint32_t addr) {
    const uint32_t plane_off = graph_arg(10);
    worker += plane_off;
    const auto c=get_virtual_coord_from_worker_logical_coord(worker%11,worker/11);
    return get_noc_addr(c.x,c.y,addr);
}
__attribute__((noinline)) void gather_wait_ge(uint32_t addr, uint32_t target) {
    auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    do { invalidate_l1_cache(); } while (*p < target);
}
#if !CHUNK_DECODER
__attribute__((noinline)) void gather_send_batch(
    uint32_t s0, uint32_t cnt, uint32_t peer, uint32_t sem_off,
    uint32_t my_i, uint32_t store, uint32_t cb18_b, uint32_t cb19_b, uint32_t bytes) {
    for (uint32_t m = 0u; m < cnt; ++m) {
        const uint32_t s = s0 + m;
        noc_async_write_one_packet(w_all_slot(s, my_i, store, cb18_b, cb19_b, bytes),
                                   at(peer, w_all_dst(s, cb18_b, cb19_b, bytes)), bytes);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(at(peer, store + sem_off), cnt);
}
// my_i: this core. Its query says where its window begins.
__attribute__((noinline)) void gather_win2_to_cb3(
    uint32_t tile_base, uint32_t t, uint32_t k0, uint32_t k1,
    uint32_t my_i, uint32_t store, uint32_t cb18_b, uint32_t cb19_b, uint32_t h_base) {
    const uint32_t query = query_of(my_i);
    const uint32_t bytes = h_base ? 6144u : 10240u;
    for (uint32_t half = 0u; half < 2u; ++half) {
        const uint32_t h = 2u * t + half;
        const uint32_t off = (16u * (h - h_base) + query) * 64u;
        const uint32_t dest = tile_base + half * 2048u;
        for (uint32_t k = k0; k < k1; ++k) {
            noc_async_write_one_packet_with_state(w_all_slot(2u * k,      my_i, store, cb18_b, cb19_b, bytes) + off, dest + k * 4096u);
            noc_async_write_one_packet_with_state(w_all_slot(2u * k + 1u, my_i, store, cb18_b, cb19_b, bytes) + off, dest + k * 4096u + 1024u);
        }
    }
    noc_async_write_barrier();
}
#if !GRAPH_SIDE
__attribute__((noinline)) void gather_window_ncrisc(
    bool reuse, uint32_t swap, uint32_t cb3_base,
    uint32_t i, uint32_t store, uint32_t cb10_base, uint32_t cb18_base0, uint32_t cb19_base0) {
    auto* c_w_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb10_base + 128u);
    auto* c_p1_n = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb10_base + 68u);
    auto* c_p2_n = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb10_base + 72u);
    gather_wait_ge(cb10_base + 128u, 1u);
    const uint32_t w_bytes = reuse ? 6144u : 10240u;
    auto sb = [&](uint32_t s0, uint32_t cnt, uint32_t peer, uint32_t sem_off) {
        gather_send_batch(s0, cnt, peer, sem_off, i, store, cb18_base0, cb19_base0, w_bytes);
    };
    const uint32_t stride = 11u;
    const uint32_t r = i / stride, x = i % stride, row_base = r * stride;
    const uint32_t rw = (r < 2u) ? 11u : 10u;
    if (rw == 2u) {
        if (x == 0u) sb(i, 1u, i + 1u, SEMAPHORE_EAST);
        else gather_wait_ge(store + SEMAPHORE_EAST, 1u);
    } else {
        const uint32_t east_peer = row_base + ((x + 1u == rw) ? 0u : (x + 1u));
        sb(i, 1u, east_peer, SEMAPHORE_EAST);
        for (uint32_t step = 1u; step < 5u; ++step) {
            gather_wait_ge(store + SEMAPHORE_EAST, step);
            const uint32_t sx = (x >= step) ? (x - step) : (x + rw - step);
            sb(row_base + sx, 1u, east_peer, SEMAPHORE_EAST);
        }
        gather_wait_ge(store + SEMAPHORE_EAST, 5u);
    }
    *c_p1_n = 1u;
    asm volatile("fence" ::: "memory");
    gather_wait_ge(cb10_base + 324u, 1u);
    if (r == 0u) {
        sb(0u, 5u, i + 11u, SEMAPHORE_SOUTH);
        sb(5u, 6u, i + 11u, SEMAPHORE_SOUTH);
        if (x == 9u) {
            gather_wait_ge(store + SEMAPHORE_NORTH, 16u);
            sb(22u, 5u, i + 1u, SEMAPHORE_SIDE);
        } else if (x == 10u) {
            gather_wait_ge(store + SEMAPHORE_SIDE, 5u);
            sb(22u, 5u, i + 11u, SEMAPHORE_SOUTH);
        }
    } else if (r == 1u) {
        if (x < 10u) {
            sb(11u, 5u, i + 11u, SEMAPHORE_SOUTH);
            sb(16u, 6u, i + 11u, SEMAPHORE_SOUTH);
            gather_wait_ge(store + SEMAPHORE_SOUTH, 5u);
            sb(0u, 5u, i + 11u, SEMAPHORE_SOUTH);
            gather_wait_ge(store + SEMAPHORE_SOUTH, 11u);
            sb(5u, 6u, i + 11u, SEMAPHORE_SOUTH);
        } else {
            gather_wait_ge(store + SEMAPHORE_SOUTH, 16u);
        }
    } else {
        gather_wait_ge(store + SEMAPHORE_SOUTH, 22u);
    }
    noc_async_atomic_barrier();
    *c_p2_n = 1u;
    asm volatile("fence" ::: "memory");
    gather_wait_ge(cb10_base + 328u, 1u);
    noc_async_write_one_packet_set_state(get_noc_addr(0), 1024);
    if (reuse) {
        const uint32_t dst2 = cb3_base + (swap ? 0u : 2u * 65536u);
        const uint32_t dst3 = dst2 + 65536u;
        gather_win2_to_cb3(dst2, 2u, 0u, 8u, i, store, cb18_base0, cb19_base0, 4u);
        gather_wait_ge(cb10_base + 320u, 1u);
        cb_push_back(3, 16);
        gather_win2_to_cb3(dst3, 3u, 0u, 8u, i, store, cb18_base0, cb19_base0, 4u);
        gather_wait_ge(cb10_base + 320u, 2u);
        cb_push_back(3, 16);
    } else {
        for (uint32_t t = 0u; t < 4u; ++t) {
            gather_win2_to_cb3(cb3_base + t * 65536u, t, 0u, 8u, i, store, cb18_base0, cb19_base0, 0u);
            gather_wait_ge(cb10_base + 320u, t + 1u);
            cb_push_back(3, 16);
        }
    }
    *c_w_ready = 2u;
    asm volatile("fence" ::: "memory");
}
#else
__attribute__((noinline)) void gather_window_brisc(
    bool is_rnd0, bool reuse, uint32_t swap, uint32_t win_rnd, uint32_t win_start,
#if HEADS_MULTI_SLOT
    uint32_t win_slot,
#endif
    uint32_t i, uint32_t box, uint32_t store, uint32_t cb10_base, uint32_t cb18_base0, uint32_t cb19_base0) {
    const uint32_t base = win_start > 127u ? win_start - 127u : 0u;
    const auto window = graph_mem(rnd_arg_win(win_rnd), 2048);
#if HEADS_MULTI_SLOT
    if(win_rnd+1!=HEADS_ROUNDS || graph_arg(10)==0)win_slot=0;
#endif
    // Use store+32768 (10 KiB) for raw staging: 100% disjoint from double-buffered OUT_BUF[0..1] (store+0..32767).
    const uint32_t raw = store + 32768u;
    const uint32_t m_cnt = reuse ? 3u : 5u;
    const uint32_t win_row_base = reuse ? (base + 64u) : base;
    for (uint32_t m = 0u; m < m_cnt; ++m) {
        const uint32_t id = win_row_base + m_cnt * i + m;
        if (id < win_start + 32u) {
#if HEADS_MULTI_SLOT
            noc_async_read_one_packet(window.get_noc_addr(chunk_win_row(win_slot, id)), raw + m * 2048u, 2048);
#else
            noc_async_read_one_packet(window.get_noc_addr(id % 160u), raw + m * 2048u, 2048);
#endif
        } else {
            for (uint32_t z = 0u; z < 4u; ++z)
                noc_async_read_one_packet(get_noc_addr(MEM_ZEROS_BASE), raw + m * 2048u + z * 512u, 512);
        }
    }
    noc_async_read_barrier();
    for (uint32_t cc = 0u; cc < 32u; ++cc) {
        const uint32_t c = (cc + i) & 31u;
        noc_async_write_one_packet_set_state(at(c, 0), 64);
        for (uint32_t m = 0u; m < m_cnt; ++m) {
            noc_async_write_one_packet_with_state(raw + m * 2048u + c * 64u, store + WIN2 + (m_cnt * i + m) * 64u);
        }
    }
    noc_async_write_barrier();
    // On reuse (overlapped during g=4), CB18 Half 0 (64 tiles) is free once g=3 pops while g=4 stays untouched in Half 1;
    // on non-reuse rnd>0, wait for full CB18 (128 tiles) after prior round's g=4 finishes.
    if (!is_rnd0) {
        cb_reserve_back(18, reuse ? 64u : 128u);
    }
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(store + SEMAPHORE_EAST)  = 0u;
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(store + SEMAPHORE_WEST)  = 0u;
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(store + SEMAPHORE_SOUTH) = 0u;
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(store + SEMAPHORE_NORTH) = 0u;
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(store + SEMAPHORE_SIDE)  = 0u;
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(store + SEMAPHORE_SIDE2) = 0u;
    if (is_rnd0) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(store + SEMAPHORE_OUT1) = 0u;
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(store + SEMAPHORE_OUT2) = 0u;
    }
    asm volatile("fence" ::: "memory");
    for (uint32_t cc = 1u; cc < 32u; ++cc) {
        const uint32_t c = (cc + i) & 31u;
        noc_semaphore_inc(at(c, box + WREADY), 1);
    }
    auto* w_box = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + WREADY);
    noc_semaphore_wait(w_box, 31);
    invalidate_l1_cache();
    noc_semaphore_set(w_box, 0);
    noc_async_atomic_barrier();
    const uint32_t b_cb3_base = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb10_base + 64u);
    auto* c_w_ready  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb10_base + 128u);
    auto* c_win_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb10_base + 320u);
    auto* c_p1_b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb10_base + 324u);
    auto* c_p2_b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb10_base + 328u);
    *c_w_ready = 1u;
    asm volatile("fence" ::: "memory");
    const uint32_t w_bytes = reuse ? 6144u : 10240u;
    auto sb = [&](uint32_t s0, uint32_t cnt, uint32_t peer, uint32_t sem_off) {
        gather_send_batch(s0, cnt, peer, sem_off, i, store, cb18_base0, cb19_base0, w_bytes);
    };
    const uint32_t stride = 11u;
    const uint32_t r = i / stride, x = i % stride, row_base = r * stride;
    const uint32_t rw = (r < 2u) ? 11u : 10u;
    if (rw == 2u) {
        if (x == 1u) sb(i, 1u, i - 1u, SEMAPHORE_WEST);
        else gather_wait_ge(store + SEMAPHORE_WEST, 1u);
    } else {
        const uint32_t nW = (rw - 1u) >> 1;
        const uint32_t west_peer = row_base + ((x == 0u) ? (rw - 1u) : (x - 1u));
        sb(i, 1u, west_peer, SEMAPHORE_WEST);
        for (uint32_t step = 1u; step < nW; ++step) {
            gather_wait_ge(store + SEMAPHORE_WEST, step);
            const uint32_t sx = (x + step < rw) ? (x + step) : (x + step - rw);
            sb(row_base + sx, 1u, west_peer, SEMAPHORE_WEST);
        }
        gather_wait_ge(store + SEMAPHORE_WEST, nW);
    }
    *c_p1_b = 1u;
    asm volatile("fence" ::: "memory");
    gather_wait_ge(cb10_base + 68u, 1u);
    if (r == 2u) {
        sb(22u, 5u, i - 11u, SEMAPHORE_NORTH);
        sb(27u, 5u, i - 11u, SEMAPHORE_NORTH);
        if (x == 0u) {
            sb(27u, 5u, i - 1u, SEMAPHORE_SIDE2);
            sb(27u, 5u, i - 12u, SEMAPHORE_SIDE2);
        }
    } else if (r == 1u) {
        sb(11u, 5u, i - 11u, SEMAPHORE_NORTH);
        sb(16u, 6u, i - 11u, SEMAPHORE_NORTH);
        if (x < 10u) {
            gather_wait_ge(store + SEMAPHORE_NORTH, 5u);
            sb(22u, 5u, i - 11u, SEMAPHORE_NORTH);
            gather_wait_ge(store + SEMAPHORE_NORTH, 10u);
            sb(27u, 5u, i - 11u, SEMAPHORE_NORTH);
        } else {
            gather_wait_ge(store + SEMAPHORE_SIDE2, 5u);
        }
    } else {
        if (x < 10u) {
            gather_wait_ge(store + SEMAPHORE_NORTH, 21u);
        } else {
            gather_wait_ge(store + SEMAPHORE_NORTH, 11u);
            gather_wait_ge(store + SEMAPHORE_SIDE2, 5u);
        }
    }
    noc_async_atomic_barrier();
    *c_p2_b = 1u;
    asm volatile("fence" ::: "memory");
    gather_wait_ge(cb10_base + 72u, 1u);
    noc_async_write_one_packet_set_state(get_noc_addr(0), 1024);
    if (reuse) {
        const uint32_t dst2 = b_cb3_base + (swap ? 0u : 2u * 65536u);
        const uint32_t dst3 = dst2 + 65536u;
        gather_win2_to_cb3(dst2, 2u, 8u, 16u, i, store, cb18_base0, cb19_base0, 4u);
        *c_win_done = 1u;
        asm volatile("fence" ::: "memory");
        gather_win2_to_cb3(dst3, 3u, 8u, 16u, i, store, cb18_base0, cb19_base0, 4u);
        *c_win_done = 2u;
        asm volatile("fence" ::: "memory");
    } else {
        for (uint32_t t = 0u; t < 4u; ++t) {
            gather_win2_to_cb3(b_cb3_base + t * 65536u, t, 8u, 16u, i, store, cb18_base0, cb19_base0, 0u);
            *c_win_done = t + 1u;
            asm volatile("fence" ::: "memory");
        }
    }
    gather_wait_ge(cb10_base + 128u, 2u);
}
#endif
#endif
}
