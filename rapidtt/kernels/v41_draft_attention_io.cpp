// The attention of the draft model in one launch (DRAFT_CARD = 0 or 1, B = 5, 32 heads, <= 160 KV rows, dim = 512). With DRAFT_ATTN_COMMON_ARGS=1 a core knows
// its part by its place. #ifndef __riscv: for the tests on the host.
#include "v41_attention_products.hpp"
#include "v41_rope.hpp"
#include "mcast.hpp"  // one: core (0, 0)
#ifdef ARCH_BLACKHOLE
#include "internal/tt-1xx/cache.h"
#endif
#ifndef __riscv
#ifndef noc_async_read_one_packet
#define noc_async_read_one_packet noc_async_read
#endif
#ifndef noc_async_write_one_packet
#define noc_async_write_one_packet noc_async_write
#endif
#ifndef noc_async_read_set_trid
#define noc_async_read_set_trid(trid) ((void)(trid))
#endif
#ifndef noc_async_read_barrier_with_trid
#define noc_async_read_barrier_with_trid(trid) ((void)(trid), noc_async_read_barrier())
#endif
#endif

#ifndef DRAFT_ATTN_TOGETHER
#define DRAFT_ATTN_TOGETHER 0
#endif
#ifndef DRAFT_ATTN_GROUP
#define DRAFT_ATTN_GROUP 0
#endif

namespace v41_draft_attention {
#if DRAFT_ATTN_GROUP
constexpr uint32_t sink_base = DRAFT_CARD * 32 * 4;
#else
constexpr uint32_t first_fresh = DRAFT_CARD ? 10 : 0;
constexpr uint32_t sink_base = DRAFT_CARD * 32 * 4;
#endif
constexpr uint32_t grid_x = 10, grid_y = 8, workers = 80;

inline uint64_t core_addr(uint32_t row, uint32_t col, uint32_t l1_addr) {
    const uint32_t idx = row * 16 + col;
    const auto c = get_virtual_coord_from_worker_logical_coord(idx % grid_x, idx / grid_x);
    return get_noc_addr(c.x, c.y, l1_addr);
}

inline void sync_n2b() {
    if constexpr (!GRAPH_SIDE) {
        cb_reserve_back(8, 1);
        cb_push_back(8, 1);
    } else {
        cb_wait_front(8, 1);
        cb_pop_front(8, 1);
    }
}

inline void sync_b2n() {
    if constexpr (GRAPH_SIDE) {
        cb_reserve_back(10, 1);
        cb_push_back(10, 1);
    } else {
        cb_wait_front(10, 1);
        cb_pop_front(10, 1);
    }
}

#if DRAFT_ATTN_TOGETHER
// Each sequence has 16 workers per row. Only the dot products need to wait for all the Q and KV tiles.
// The other workers wait for the scores before they read KV. Never wait for a different sequence's window.
constexpr uint32_t depth = RAPIDTT_TILED_DRAFT;
inline uint64_t kv_addr(uint32_t first, uint32_t tile, uint32_t col, uint32_t kv) {
    return core_addr(first + tile % depth, col, kv + (tile / depth) * 4096u);
}
inline void ready(uint32_t first, uint32_t live, uint32_t sem_base) {
    for (uint32_t r = 0; r < depth; ++r)
        for (uint32_t c = 0; c < live; ++c)
            noc_semaphore_inc(core_addr(first + r, c, sem_base), 1);
    noc_async_atomic_barrier();
}
#else
inline void barrier_all80(uint32_t id, uint32_t sem_base) {
    auto* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_base);
    auto* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_base + 16);
    auto* one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_base + 48);
    const auto root = get_virtual_coord_from_worker_logical_coord(0, 0);
    if (id == 0) {
        noc_semaphore_wait(arrived, workers - 1);
        noc_semaphore_set(arrived, 0);
        const auto hi = get_virtual_coord_from_worker_logical_coord(grid_x - 1, grid_y - 1);
        noc_semaphore_set(one, 1);
        mcast::flag(sem_base + 48,
                                    get_noc_multicast_addr(root.x, root.y, hi.x, hi.y, sem_base + 16),
                                    workers - 1);
        noc_async_write_barrier();
        noc_semaphore_set(one, 0);
    } else {
        noc_semaphore_inc(get_noc_addr(root.x, root.y, sem_base), 1);
        noc_async_atomic_barrier();
        noc_semaphore_wait(go, 1);
        noc_semaphore_set(go, 0);
    }
}

inline uint64_t kv_addr(uint32_t, uint32_t tile, uint32_t col, uint32_t kv) {
    return core_addr(tile, col, kv);
}
#endif

inline void fill_coeff_tile(uint32_t dst_addr, const volatile uint32_t* cos_sin_pairs,
                            uint32_t inv_rms, uint32_t d, bool is_interleaved) {
    auto* w = reinterpret_cast<uint32_t*>(dst_addr);
    for (uint32_t i = 0; i < 64; ++i) w[i] = inv_rms;
    if (d >= 14) {
        const uint32_t j_base = (d == 14) ? 0 : 16;
        for (uint32_t sub = 0; sub < 4; ++sub) {
            uint32_t* r0 = w + 64 + sub * 16;
            uint32_t* r1 = w + 128 + sub * 16;
            for (uint32_t lane = 0; lane < 8; ++lane) {
                const uint32_t j0 = j_base + lane;
                const uint32_t j1 = j_base + 8 + lane;
                if (is_interleaved) {
                    r0[2 * lane] = cos_sin_pairs[2 * j0];
                    r0[2 * lane + 1] = cos_sin_pairs[2 * j0 + 1];
                    r1[2 * lane] = cos_sin_pairs[2 * j1];
                    r1[2 * lane + 1] = cos_sin_pairs[2 * j1 + 1];
                } else {
                    r0[2 * lane] = cos_sin_pairs[j0];
                    r0[2 * lane + 1] = cos_sin_pairs[32 + j0];
                    r1[2 * lane] = cos_sin_pairs[j1];
                    r1[2 * lane + 1] = cos_sin_pairs[32 + j1];
                }
            }
        }
    }
}

inline uint32_t aarg(uint32_t i) { return get_common_arg_val<uint32_t>(DRAFT_ATTN_CRA_BASE + i); }
}  // namespace v41_draft_attention

void kernel_main() {
    using namespace v41_draft_attention;
    constexpr auto acc = TensorAccessorArgs<0>();
    const uint32_t id = get_absolute_logical_y() * grid_x + get_absolute_logical_x();
    const uint32_t row = id / 16, d = id % 16;
#if DRAFT_ATTN_TOGETHER
    const uint32_t r = row % depth;
#else
    const uint32_t r = row;
#endif
    const auto ctrl = TensorAccessor(acc, aarg(0), 1024);
#if DRAFT_ATTN_GROUP
    const auto aux = TensorAccessor(acc, aarg(1), dsa_row::coeffs * 4);
#else
    const auto aux = TensorAccessor(acc, aarg(1), DRAFT_CARD ? 2048 : dsa_row::coeffs * 4);
#endif
    const auto merged = TensorAccessor(acc, aarg(2), 34560 * 4);
    const auto window = TensorAccessor(acc, aarg(3), 2048);
    const auto fresh = TensorAccessor(acc, aarg(4), 2048);
    const auto sinks = TensorAccessor(acc, aarg(5), 256);
    const auto o_out = TensorAccessor(acc, aarg(6), 8192);
    const uint32_t slots = aarg(7);
    const uint32_t sem_base = aarg(8);
#if DRAFT_ATTN_GROUP
    // The first row of this sequence: in the step, and with TOGETHER on the cores.
#if DRAFT_ATTN_TOGETHER
    const uint32_t row_base = row - r, first_fresh = aarg(9) + row_base;
#else
    const uint32_t row_base = aarg(9), first_fresh = row_base;
#endif
    constexpr uint32_t active_rows = RAPIDTT_TILED_DRAFT;
    const bool active_q = r < active_rows;
    const uint32_t gr = first_fresh + (active_q ? r : 0u);
#else
    constexpr uint32_t row_base = 0u;
    constexpr uint32_t active_rows = 5u;
    constexpr bool active_q = true;
    const uint32_t gr = r;
#endif

    const uint32_t q_hold_addr = get_write_ptr(20);
    const uint32_t kv_hold_addr = get_write_ptr(21);
    const uint32_t p_hold_addr = get_write_ptr(22);
    const uint32_t scratch = get_write_ptr(23);

    uint32_t n = 0, live = 0, valid = 0, view_pos = 0, view_local = 0, view_slot = 0;

    constexpr uint32_t q_cb = GRAPH_SIDE ? 7 : 6;
    const uint32_t stg = get_write_ptr(GRAPH_SIDE ? 1 : 0);
    const uint32_t h0 = GRAPH_SIDE ? 16 : 0;
    const uint32_t f_off = GRAPH_SIDE ? 2048 : 0;

    if constexpr (!GRAPH_SIDE) {
        noc_async_read_set_trid(1);
#if DRAFT_ATTN_GROUP
        noc_async_read(ctrl.get_noc_addr(first_fresh), scratch, 64);
#else
        noc_async_read(ctrl.get_noc_addr(0), scratch, 64);
#endif
        if (active_q && r != 0) noc_async_read(ctrl.get_noc_addr(gr), scratch + 64, 64);
        if (active_q && d >= 14) noc_async_read(ctrl.get_noc_addr(gr, dsa_row::phase_offset), scratch + 128, 256);
#if DRAFT_ATTN_GROUP
        if (active_q) noc_async_read(aux.get_noc_addr(gr), scratch + 512, dsa_row::coeffs * 4);
#elif DRAFT_CARD == 1
        noc_async_read(aux.get_noc_addr(15 + r / 4, (r % 4) * 512), scratch + 512, 512);
#else
        noc_async_read(aux.get_noc_addr(r), scratch + 512, dsa_row::coeffs * 4);
#endif
        noc_async_read_set_trid(2);
        if (active_q) {
            // Read ONE contiguous 2048B Q head (h0 + d) instead of 16x 128B strided reads.
            noc_async_read_one_packet(merged.get_noc_addr(gr, (h0 + d) * 2048u), stg, 2048u);
        }
        noc_async_read_barrier_with_trid(1);
#ifdef ARCH_BLACKHOLE
        invalidate_l1_cache();
#endif
        const auto* m0 = reinterpret_cast<const volatile uint32_t*>(scratch);
        const auto* mr = reinterpret_cast<const volatile uint32_t*>(r ? scratch + 64 : scratch);
        const tiled::View view(m0, slots);
        n = view.n;
        live = view.tiles();
        view_pos = view.pos;
        view_local = view.local;
        view_slot = m0[1];
        valid = (active_q && mr[0] < RAPIDTT_ATTN_CONTEXT + active_rows && mr[1] < slots) ? 1u : 0u;

        cb_reserve_back(8, 1);
        auto* h8 = reinterpret_cast<volatile uint32_t*>(get_write_ptr(8));
        h8[0] = n;
        h8[1] = live;
        h8[2] = valid;
        h8[3] = view_pos;
        h8[4] = view_local;
        h8[5] = view_slot;
        cb_push_back(8, 1);

        cb_reserve_back(9, 1);
        auto* h9 = reinterpret_cast<volatile uint32_t*>(get_write_ptr(9));
        h9[0] = n;
        cb_push_back(9, 1);
    } else {
        noc_async_read_set_trid(2);
        if (active_q) {
            noc_async_read_one_packet(merged.get_noc_addr(gr, (h0 + d) * 2048u), stg, 2048u);
        }
        cb_wait_front(8, 1);
        const auto* h8 = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(8));
        n = h8[0];
        live = h8[1];
        valid = h8[2];
        view_pos = h8[3];
        view_local = h8[4];
        view_slot = h8[5];
        cb_pop_front(8, 1);
    }
    if (!n) {
        noc_async_read_barrier_with_trid(2);
        noc_async_read_set_trid(0);
        return;
    }

    {
        cb_reserve_back(q_cb, 1);
        const uint32_t q_dst = get_write_ptr(q_cb);
#if DRAFT_ATTN_TOGETHER
        // Distribute the window round-robin over its rows. All its DRAM reads are in flight during Q's transpose.
        noc_async_read_set_trid(3);
        for (uint32_t tile = r; tile < live; tile += depth) {
            const uint32_t i = tile * 32 + h0 + d;
            if (i < n) {
                const uint64_t src = i >= view_local ? fresh.get_noc_addr(first_fresh + i - view_local, 0)
                    : window.get_noc_addr(view_slot * 160u + (view_pos - view_local + i) % 160u, 0);
                noc_async_read_one_packet(src, stg + (1 + tile / depth) * 2048u, 2048u);
            }
        }
#else
        const uint32_t kv_start = r * 32;
        const uint32_t kv_i = kv_start + h0 + d;
        const bool kv_live = (kv_start < n) && (kv_i < n);
        noc_async_read_set_trid(3);
        if (kv_live) {
            // Read ONE contiguous 2048B KV row (kv_start + h0 + d) instead of 16x 128B strided reads.
            const uint64_t src = (kv_i >= view_local)
                ? fresh.get_noc_addr(first_fresh + kv_i - view_local, 0)
                : window.get_noc_addr(view_slot * 160u + (view_pos - view_local + kv_i) % 160u, 0);
            noc_async_read_one_packet(src, stg + 2048u, 2048u);
        }
#endif
        if constexpr (!GRAPH_SIDE) {
            cb_reserve_back(2, 1);
            if (active_q) {
                const auto* aux_w = reinterpret_cast<const volatile uint32_t*>(scratch + 512);
                fill_coeff_tile(get_write_ptr(2), aux_w, aux_w[64], d, true);
            }
            cb_push_back(2, 1);
        }
        // Scatter Q head (h0 + d) directly into each core (r, c)'s transposed q_dst line.
        if (!active_q) {
            auto* zp = reinterpret_cast<uint32_t*>(stg);
            for (uint32_t w = 0; w < 512u; ++w) zp[w] = 0u;
        }
        noc_async_read_barrier_with_trid(2);
        const uint32_t q_off0 = q_dst + f_off + d * 64u;
        const uint32_t q_off1 = q_off0 + 1024u;
        for (uint32_t c = 0; c < 16u; ++c) {
            const uint32_t s_base = stg + c * 128u;
            noc_async_write_one_packet(s_base, core_addr(row, c, q_off0), 64u);
            noc_async_write_one_packet(s_base + 64u, core_addr(row, c, q_off1), 64u);
        }

#if DRAFT_ATTN_TOGETHER
        noc_async_read_barrier_with_trid(3);
        for (uint32_t tile = r; tile < live; tile += depth) {
            const uint32_t src = stg + (1 + tile / depth) * 2048u;
            const bool pad = tile * 32 + h0 + d >= n;
            if (pad) {
                auto* zeros = reinterpret_cast<uint32_t*>(src);
                for (uint32_t w = 0; w < 16; ++w) zeros[w] = 0;
            }
            const uint32_t dst = kv_hold_addr + (tile / depth) * 4096u + f_off + d * 64u;
            for (uint32_t c = 0; c < 16; ++c) {
                noc_async_write_one_packet(src + (pad ? 0 : c * 128u), core_addr(row, c, dst), 64u);
                noc_async_write_one_packet(src + (pad ? 0 : c * 128u + 64u), core_addr(row, c, dst + 1024), 64u);
            }
        }
#else
        // Scatter KV row (kv_start + h0 + d) directly into each core (r, c)'s transposed kv_hold line.
        if (kv_start < n) {
            if (!kv_live) {
                auto* zp = reinterpret_cast<uint32_t*>(stg + 2048u);
                for (uint32_t w = 0; w < 512u; ++w) zp[w] = 0u;
            }
            noc_async_read_barrier_with_trid(3);
            const uint32_t k_off0 = kv_hold_addr + f_off + d * 64u;
            const uint32_t k_off1 = k_off0 + 1024u;
            for (uint32_t c = 0; c < 16u; ++c) {
                const uint32_t s_base = stg + 2048u + c * 128u;
                noc_async_write_one_packet(s_base, core_addr(row, c, k_off0), 64u);
                noc_async_write_one_packet(s_base + 64u, core_addr(row, c, k_off1), 64u);
            }
        } else {
            noc_async_read_barrier_with_trid(3);
        }
#endif
        noc_async_read_set_trid(0);
        noc_async_write_barrier();
        // Each data mover has a semaphore of its own: NCRISC (side 0) sem_base+80, BRISC (side 1) sem_base+96.
        constexpr uint32_t qkv_sem_off = GRAPH_SIDE ? 96u : 80u;
        for (uint32_t c = 0; c < 16u; ++c) {
            noc_semaphore_inc(core_addr(row, c, sem_base + qkv_sem_off), 1);
        }
        auto* qkv_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_base + qkv_sem_off);
        noc_semaphore_wait(qkv_sem, 16u);
        noc_semaphore_set(qkv_sem, 0);
        noc_async_atomic_barrier();
        cb_push_back(q_cb, 1);

        if constexpr (!GRAPH_SIDE) {
            sync_n2b();
            sync_b2n();
        } else {
            sync_n2b();
            cb_wait_front(20, 1);
#if DRAFT_ATTN_TOGETHER
            ready(row_base, live, sem_base);
            if (d < live) {
                auto* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_base);
                noc_semaphore_wait(arrived, depth * 16);
                noc_semaphore_set(arrived, 0);
            }
#else
            barrier_all80(id, sem_base);
#endif
            sync_b2n();
        }
    }

    if (d < live) {
        const uint32_t c = d;
        for (uint32_t k0 = 0; k0 < 16; k0 += 4) {
            if constexpr (!GRAPH_SIDE) {
                cb_reserve_back(0, 4);
                const uint32_t dst = get_write_ptr(0);
                for (uint32_t j = 0; j < 4; ++j) {
                    const uint32_t s = (j + c) & 3;
                    noc_async_read_one_packet(core_addr(row, k0 + s, q_hold_addr), dst + s * 4096, 4096);
                }
                noc_async_read_barrier();
                cb_push_back(0, 4);
            } else {
                cb_reserve_back(1, 4);
                const uint32_t dst = get_write_ptr(1);
                for (uint32_t j = 0; j < 4; ++j) {
                    const uint32_t s = (j + r) & 3;
                    noc_async_read_one_packet(kv_addr(row_base, c, k0 + s, kv_hold_addr), dst + s * 4096, 4096);
                }
                noc_async_read_barrier();
                cb_push_back(1, 4);
            }
        }
        if constexpr (GRAPH_SIDE) {
            cb_wait_front(22, 1);
            for (uint32_t s = 0; s < 8; ++s)
                noc_semaphore_inc(core_addr(row, s, sem_base + 32), 1);
            noc_async_atomic_barrier();
        }
    }

    if (d < 8) {
        const uint32_t s = d;
        const uint32_t off = (s / 4) * 2048 + (s % 4) * 256;
        if constexpr (GRAPH_SIDE) {
            auto* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_base + 32);
            noc_semaphore_wait(sem1, live);
            noc_semaphore_set(sem1, 0);
            sync_b2n();
        } else {
            sync_b2n();
        }
        if constexpr (!GRAPH_SIDE) {
            cb_reserve_back(2, 1);
            const uint32_t base = get_write_ptr(2);
            noc_async_read_one_packet(sinks.get_noc_addr(0, sink_base + (s / 4) * 64), base, 64);
            for (uint32_t c = 0; c < live; c += 2) {
                const uint64_t src = core_addr(row, c, p_hold_addr + off);
                noc_async_read_one_packet(src, base + (1 + 2 * c) * 256, 256);
                noc_async_read_one_packet(src + 1024, base + (2 + 2 * c) * 256, 256);
            }
            noc_async_read_barrier();
#ifdef ARCH_BLACKHOLE
            invalidate_l1_cache();
#endif
            auto* sw = reinterpret_cast<volatile uint32_t*>(base);
            for (uint32_t h = 4; h > 0; --h) {
                const uint32_t v = sw[(s % 4) * 4 + h - 1];
                for (uint32_t i = 0; i < 16; ++i) sw[(h - 1) * 16 + i] = v;
            }
            cb_push_back(2, 1);

            cb_wait_front(19, 1);
            const uint32_t wbase = get_read_ptr(19);
            for (uint32_t c = 0; c < live; c += 2) {
                const uint64_t dst = core_addr(row, c, p_hold_addr + off);
                noc_async_write_one_packet(wbase + (1 + 2 * c) * 256, dst, 256);
                noc_async_write_one_packet(wbase + (2 + 2 * c) * 256, dst + 1024, 256);
            }
            noc_async_write_barrier();
            cb_pop_front(19, 1);
            sync_n2b();
        } else {
            cb_reserve_back(5, 1);
            const uint32_t base = get_write_ptr(5);
            bool rd = false;
            for (uint32_t c = 1; c < live; c += 2) {
                const uint64_t src = core_addr(row, c, p_hold_addr + off);
                noc_async_read_one_packet(src, base + (1 + 2 * c) * 256, 256);
                noc_async_read_one_packet(src + 1024, base + (2 + 2 * c) * 256, 256);
                rd = true;
            }
            if (rd) noc_async_read_barrier();
            cb_push_back(5, 1);

            cb_wait_front(16, 1);
            const uint32_t wbase = get_read_ptr(16);
            bool wr = false;
            for (uint32_t c = 1; c < live; c += 2) {
                const uint64_t dst = core_addr(row, c, p_hold_addr + off);
                noc_async_write_one_packet(wbase + (1 + 2 * c) * 256, dst, 256);
                noc_async_write_one_packet(wbase + (2 + 2 * c) * 256, dst + 1024, 256);
                wr = true;
            }
            if (wr) noc_async_write_barrier();
            cb_pop_front(16, 1);
            sync_n2b();
            for (uint32_t col = 0; col < 16; ++col)
                noc_semaphore_inc(core_addr(row, col, sem_base + 64), 1);
            noc_async_atomic_barrier();
        }
    }

    if constexpr (GRAPH_SIDE) {
        auto* sem2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_base + 64);
        noc_semaphore_wait(sem2, 8);
        noc_semaphore_set(sem2, 0);
        sync_b2n();
    } else {
        sync_b2n();
    }

    if constexpr (!GRAPH_SIDE) {
        cb_reserve_back(0, live);
        const uint32_t dst = get_write_ptr(0);
        const uint32_t start = d % live;
        for (uint32_t j = 0; j < live; ++j) {
            const uint32_t c = j + start < live ? j + start : j + start - live;
            noc_async_read_one_packet(core_addr(row, c, p_hold_addr), dst + c * 4096, 4096);
        }
        if (d >= 14) {
            cb_reserve_back(2, 1);
            fill_coeff_tile(get_write_ptr(2),
                            reinterpret_cast<const volatile uint32_t*>(scratch + 128), 0, d, false);
            cb_push_back(2, 1);
        }
        noc_async_read_barrier();
        cb_push_back(0, live);

        cb_wait_front(18, 1);
        if (valid) {
            const uint32_t base = get_read_ptr(18);
            const uint32_t stg = get_write_ptr(0);
            noc_async_read_one_packet_set_state(get_noc_addr(base), 32);
            for (uint32_t h = 0; h < 16; ++h) {
                noc_async_read_one_packet_with_state<true>(base + h * 32, stg + h * 64);
                noc_async_read_one_packet_with_state<true>(base + 512 + h * 32, stg + h * 64 + 32);
            }
            noc_async_read_barrier();
            for (uint32_t h = 0; h < 16; ++h) {
                const uint32_t gh = gr * 32 + h;
                noc_async_write_one_packet(stg + h * 64, o_out.get_noc_addr(gh / 8, (gh % 8) * 1024 + d * 64), 64);
            }
            noc_async_write_barrier();
        }
        cb_pop_front(18, 1);
    } else {
        cb_reserve_back(1, live);
        const uint32_t dst = get_write_ptr(1);
        const uint32_t start = r % live;
        for (uint32_t j = 0; j < live; ++j) {
            const uint32_t c = j + start < live ? j + start : j + start - live;
            noc_async_read_one_packet(kv_addr(row_base, c, d, kv_hold_addr), dst + c * 4096, 4096);
        }
        noc_async_read_barrier();
        cb_push_back(1, live);

        cb_wait_front(17, 1);
        if (valid) {
            const uint32_t base = get_read_ptr(17);
            const uint32_t stg = get_write_ptr(1);
            noc_async_read_one_packet_set_state(get_noc_addr(base), 32);
            for (uint32_t hh = 0; hh < 16; ++hh) {
                noc_async_read_one_packet_with_state<true>(base + 1024 + hh * 32, stg + hh * 64);
                noc_async_read_one_packet_with_state<true>(base + 1536 + hh * 32, stg + hh * 64 + 32);
            }
            noc_async_read_barrier();
            for (uint32_t hh = 0; hh < 16; ++hh) {
                const uint32_t gh = gr * 32 + 16 + hh;
                noc_async_write_one_packet(stg + hh * 64, o_out.get_noc_addr(gh / 8, (gh % 8) * 1024 + d * 64), 64);
            }
            noc_async_write_barrier();
        }
        cb_pop_front(17, 1);
        cb_pop_front(20, 1);
        if (d < live) cb_pop_front(22, 1);
    }
}
