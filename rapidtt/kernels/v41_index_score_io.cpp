#include "v41_graph.hpp"
#include "v41_attention_rope.hpp"
#ifdef RAPIDTT_PAGED_KV
#include "v41_kv_pages.hpp"
#ifndef RAPIDTT_COMPACT
// Compact rerank scores already use per-query rows produced by v41_index_blocks_keys.
template <class Pages>
inline void read_paged_panel(const Pages& keys, const volatile uint32_t* pt, uint32_t panel,
                             uint32_t first, uint32_t visible, const volatile uint32_t* blocks) {
    for (uint32_t group = 0; group < 32; group += 8) {
        const uint32_t block = (first + group) >> 3;
        const uint32_t id = blocks ? blocks[block] : block;
        const uint32_t start = id < (visible+7u)/8u ? id*8u : visible;
        const uint32_t pg = dsa_paged::pt_page(pt, start);
        for (uint32_t i = 0; i < 8u; ++i) {
            const auto src = pg < RAPIDTT_KV_PHYS_PAGES && start+i < visible ?
                keys.get_noc_addr(dsa_paged::pt_key_row(pg, start+i)) : get_noc_addr(MEM_ZEROS_BASE);
            noc_async_read(src, panel+(group+i)*512u, 512u);
        }
    }
}
#endif
#endif
#if defined(RAPIDTT_SCORE_MCAST) || (defined(RAPIDTT_COMPACT) && defined(RAPIDTT_DUAL_NOC))
#include "internal/firmware_common.h"
#endif
#ifdef RAPIDTT_SCORE_MCAST
#include "mcast.hpp"  // one: the senders of all groups take turns
#ifndef __riscv
#ifndef noc_async_read_set_trid
#define noc_async_read_set_trid(trid) ((void)(trid))
#endif
#ifndef noc_async_read_barrier_with_trid
#define noc_async_read_barrier_with_trid(trid) ((void)(trid), noc_async_read_barrier())
#endif
#ifndef cb_pages_reservable_at_back
#define cb_pages_reservable_at_back(cb, n) true
#endif
#endif
#endif

// Read a whole 128-float row per request. The unpacker tilizes the panel.
template <class Pages>
inline void read_panel(const Pages& pages, uint32_t panel, uint32_t base, uint32_t first,
                       uint32_t visible, const volatile uint32_t* blocks = nullptr) {
    static_assert(MEM_ZEROS_SIZE >= 512);
    for (uint32_t group = 0; group < 32; group += 8) {
        uint32_t start = first+group;
        if (blocks) {
            const uint32_t id = blocks[start/8];
            start = id < (visible+7)/8 ? id*8 : visible;
        }
        for (uint32_t i = 0; i < 8; ++i) {
            const auto src = start+i < visible ? pages.get_noc_addr(base+start+i) : get_noc_addr(MEM_ZEROS_BASE);
            noc_async_read(src, panel+(group+i)*512, 512);
        }
    }
}

#if defined(RAPIDTT_COMPACT) && defined(RAPIDTT_DUAL_NOC)
// Each task has its own core and reads only its row. The first of at most
// sixteen stripes fetches Q and the signed gates. The others pull from its
// CBs, which have a single producer and are read-only for the entire scan.
namespace {
constexpr uint32_t peers = 16;
inline uint64_t stripe_address(uint32_t task, uint32_t local) {
    constexpr uint32_t gx = RAPIDTT_SCORE_GX;
    const auto c = get_virtual_coord_from_worker_logical_coord(task%gx, task/gx);
    return get_noc_addr(c.x, c.y, local);
}
inline void wait_stripes(uint32_t sync, uint32_t count) {
    auto* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync);
    noc_semaphore_wait(flag, count);
    noc_semaphore_set(flag, 0);
}
} // namespace
#endif

void kernel_main() {
    constexpr uint32_t capacity = RAPIDTT_ATTN_PREFIX, page = 2048;
    constexpr uint32_t pages = RAPIDTT_SCORE_PAGES, subset = RAPIDTT_SCORE_SUBSET;
    constexpr uint32_t rows = RAPIDTT_SCORE_ROWS, panels = RAPIDTT_SCORE_PANELS;
    constexpr uint32_t group_tiles = 4*rows*panels, panel_bytes = 32*512;
    constexpr bool packed = RAPIDTT_SCORE_PACKED;
    constexpr uint32_t query_cb = RAPIDTT_SCORE_FP32 ? 24 : 0;
#ifdef RAPIDTT_KVFMT
    // kv_formats: four BFP8_b tiles (1088 B) per packed panel, no residual plane.
    constexpr uint32_t packed_tiles = 4, packed_bytes = 1088;
#else
    constexpr uint32_t packed_tiles = 8, packed_bytes = 2048;
#endif
    constexpr uint32_t key_cb = packed ? 25 : 0, key_tiles = packed ? packed_tiles*panels : group_tiles;
    constexpr uint32_t key_panel = packed ? packed_tiles*packed_bytes : panel_bytes;
#ifndef RAPIDTT_SCORE_MCAST
    static_assert(rows*panels <= 2 && (rows == 1 || (!subset && attn::context == 1048576)));
#endif
#ifdef RAPIDTT_KVFMT
    static_assert(!packed || attn::context == 1048576);
#else
    static_assert(!packed || (!subset && attn::context == 1048576));
#endif
    const auto ctrl = graph_mem(0, 1024);
    const auto query = graph_mem(1, 512);
    const auto weights = graph_mem(2, 128);
    const auto keys = graph_mem(3, packed ? packed_bytes : 512);
    const auto scores = graph_mem(4, page*4);
#if defined(RAPIDTT_PAGED_KV) && !defined(RAPIDTT_COMPACT)
    static_assert(!packed || packed_tiles == 4);
#ifndef RAPIDTT_SCORE_MCAST
    static_assert(RAPIDTT_PT_TENSOR_IDX == 5u + subset);
#endif
    const auto pt_mem = graph_mem(RAPIDTT_PT_TENSOR_IDX, 1024);
    const uint32_t pt_buf = get_write_ptr(12 + GRAPH_SIDE);
    uint32_t cached_slot = dsa_paged::INVALID;
    auto slot_table = [&](uint32_t slot) {
        return dsa_paged::pt_cached(pt_mem, slot, pt_buf, cached_slot);
    };
#endif
#ifdef RAPIDTT_SLOT_CONTEXT
    // Slot k has the entries [k*stride, (k+1)*stride) of the planes of keys and tiles (stride = S/ratio).
    constexpr uint32_t stride = uint32_t(uint64_t(RAPIDTT_SLOT_CONTEXT)*capacity/attn::context);
    static_assert(stride % 32 == 0);
#ifdef RAPIDTT_QUARTER
#error "the distributed quarter scan needs the single 1M slot"
#endif
#else
    constexpr uint32_t stride = capacity;
#endif
#ifdef RAPIDTT_SCORE_MCAST
    {
        static_assert(packed && !subset && panels == 1 && rows >= 2 && rows <= 6);
#if defined(RAPIDTT_SLOT_CONTEXT) && RAPIDTT_SLOTS > 1 && !defined(RAPIDTT_SOLO_SLOT) && !defined(RAPIDTT_SCORE_GROUPS)
#error "SCORE_MCAST with RAPIDTT_SLOTS > 1 requires RAPIDTT_SOLO_SLOT or RAPIDTT_SCORE_GROUPS"
#endif
#ifndef RAPIDTT_SCORE_GROUPS
#define RAPIDTT_SCORE_GROUPS 1
#endif
        constexpr uint32_t gx = RAPIDTT_SCORE_GX, gy = 10, workers = gx*gy;
        constexpr uint32_t n_groups = RAPIDTT_SCORE_GROUPS;
#if !defined(RAPIDTT_PAGED_KV) && (RAPIDTT_SCORE_GROUPS == 1 || RAPIDTT_SCORE_GROUPS == 2 || RAPIDTT_SCORE_GROUPS == 4)
        static_assert(n_groups == 1 || n_groups == 2 || n_groups == 4);
#else
        static_assert(n_groups >= 1 && n_groups <= 8);
#endif
        constexpr uint32_t SEM_ENTER = 0, SEM_TURN = 4, SEM_ONE = 16, SEM_Q_READY = 48;
#ifdef RAPIDTT_PAGED_KV
        // Signal is still tensor 5. Only the two scalar arguments move.
        static_assert(RAPIDTT_PT_TENSOR_IDX == 6);
        const uint32_t sync = graph_arg(5), slots = graph_arg(7);
        [[maybe_unused]] const uint32_t stripes = graph_arg(8);  // MCAST derives the split from the grid.
#else
        const uint32_t sync = graph_arg(5), slots = graph_arg(6), stripes = graph_arg(7);
#endif
        const uint32_t w = graph_first();
        if (w >= graph_tasks()) return;
        constexpr uint32_t g_base = workers / n_groups;
        constexpr uint32_t g_rem = workers % n_groups;
        uint32_t grp = 0u, g_first = 0u, gw = workers;
        if constexpr (n_groups > 1) {
            constexpr uint32_t split_hi = g_rem * (g_base + 1u);
            if (w < split_hi) {
                grp = w / (g_base + 1u);
                g_first = grp * (g_base + 1u);
                gw = g_base + 1u;
            } else {
                const uint32_t rel = w - split_hi;
                grp = g_rem + rel / g_base;
                g_first = split_hi + (grp - g_rem) * g_base;
                gw = g_base;
            }
        }
        const uint32_t lw = w - g_first;
        const uint32_t g_row0 = grp * rows;
        const uint32_t first = lw*32u, step = gw*32u;
        auto sem_ptr = [&](uint32_t off) {
            return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync + off);
        };
        auto worker_noc = [&](uint32_t target, uint32_t addr) {
            const auto c = get_virtual_coord_from_worker_logical_coord(target % gx, target / gx);
            return get_noc_addr(c.x, c.y, addr);
        };
        auto mcast_write = [&](uint32_t src_addr, uint32_t dst_addr, uint32_t len, bool is_sem) {
            const uint32_t last_w = g_first + gw - 1u;
            const uint32_t sx = w % gx, sy = w / gx;
            auto send_rect = [&](uint32_t rx0, uint32_t ry0, uint32_t rx1, uint32_t ry1) {
                const uint32_t cnt = (rx1 - rx0 + 1u) * (ry1 - ry0 + 1u);
                const bool self_in = (sx >= rx0 && sx <= rx1 && sy >= ry0 && sy <= ry1);
                const uint32_t nd = cnt - (self_in ? 1u : 0u);
                if (!nd) return;
                const auto lo_c = get_virtual_coord_from_worker_logical_coord(rx0, ry0);
                const auto hi_c = get_virtual_coord_from_worker_logical_coord(rx1, ry1);
                if (cnt == 1u) {
                    const uint64_t uaddr = get_noc_addr(lo_c.x, lo_c.y, dst_addr);
                    if (is_sem) noc_semaphore_inc(uaddr, 1u);
                    else noc_async_write(src_addr, uaddr, len);
                    return;
                }
                const uint64_t maddr = get_noc_multicast_addr(lo_c.x, lo_c.y, hi_c.x, hi_c.y, dst_addr);
                if (is_sem) mcast::flag(src_addr, maddr, nd);
                else mcast::write(src_addr, maddr, len, nd);
            };
            if constexpr (n_groups == 1) {
                send_rect(0u, 0u, gx - 1u, gy - 1u);
            } else {
                const uint32_t x0 = g_first % gx, y0 = g_first / gx;
                const uint32_t x1 = last_w % gx, y1 = last_w / gx;
                if (y0 == y1) {
                    send_rect(x0, y0, x1, y0);
                } else {
                    uint32_t ym = y0, yM = y1;
                    if (x0 > 0u) { send_rect(x0, y0, gx - 1u, y0); ym = y0 + 1u; }
                    if (x1 < gx - 1u) { send_rect(0u, y1, x1, y1); yM = y1 - 1u; }
                    if (ym <= yM) send_rect(0u, ym, gx - 1u, yM);
                }
            }
        };
        // Multicasts of different senders would meet (also across groups that share a row), so the senders take
        // turns: workers lw = 0 .. rows-1 of group 0, then of group 1 and so on. The turn moves on after the write
        // barrier. The last sender of a group also publishes its ready flag: all earlier ones have landed.
        [[maybe_unused]] auto wait_turn = [&]() {
            if (w == 0u) return;
            noc_semaphore_wait(sem_ptr(SEM_TURN), 1u);
            noc_semaphore_set(sem_ptr(SEM_TURN), 0u);
        };
        [[maybe_unused]] auto pass_turn = [&](uint32_t next) {
            if (next < workers) noc_semaphore_inc(worker_noc(next, sync + SEM_TURN), 1u);
        };
        if constexpr (GRAPH_SIDE == 0) {
            cb_reserve_back(8, 1);
            cb_reserve_back(9, 1);
            const uint32_t addr = get_write_ptr(8);
            for (uint32_t r = 0; r < rows; ++r)
                noc_async_read(ctrl.get_noc_addr(g_row0 + r), addr + r*64u, 64u);
            noc_async_read_barrier();
#ifdef RAPIDTT_PAGED_KV
            dsa_paged::invalidate();
#endif
            auto* meta = reinterpret_cast<volatile uint32_t*>(addr);
            auto* live = reinterpret_cast<volatile uint32_t*>(get_write_ptr(9));
            uint32_t n_global[rows] = {}, n_local[rows] = {}, lo[rows] = {}, hi[rows] = {};
            uint32_t global_end = 0, local_end = 0;
            uint32_t slot_k = 0;
            bool have_slot = false;
            for (uint32_t r = 0; r < rows; ++r) {
                const uint32_t pos = meta[r*16u], s = meta[r*16u + 1u], hole = meta[r*16u + 4u];
#ifdef RAPIDTT_SLOT_CONTEXT
                if (pos >= RAPIDTT_SLOT_CONTEXT || s >= slots) continue;
#else
                if (pos >= attn::context || s >= slots) continue;
#endif
                if (!have_slot) { slot_k = s; have_slot = true; }
                const uint32_t v = attn::visible(pos);
#ifdef RAPIDTT_QUARTER
                constexpr uint32_t begin = RAPIDTT_QUARTER*(capacity/4u);
                if (v <= begin) continue;
                const uint32_t count = v - begin < capacity/4u ? v - begin : capacity/4u;
#else
                const uint32_t count = v;
                if (count <= 512u) continue;
                if (hole && hole < pos && hole < 32u) {
                    const uint32_t own = v - attn::visible(pos - 1u);
                    hi[r] = count - own;
                    lo[r] = hi[r] - (attn::visible(pos - 1u) - attn::visible(pos - hole - 1u));
                }
#endif
                n_global[r] = count;
                if (count > global_end) global_end = count;
                if (first < count) {
                    n_local[r] = count;
                    if (count > local_end) local_end = count;
                }
            }
            for (uint32_t r = 0; r < rows; ++r) {
                meta[r] = n_local[r];
                meta[rows + r] = lo[r];
                meta[2u*rows + r] = hi[r];
                live[r] = n_local[r] ? (n_local[r] - first + step - 1u)/step : 0u;
            }
            meta[3u*rows] = slot_k;
            const bool do_tilize = global_end > 0u && lw < rows && n_global[lw] > 0u;
            live[6] = do_tilize ? 1u : 0u;
            live[7] = lw;
            settle(get_write_ptr(9) + 28u);
            cb_push_back(8, 1);
            cb_push_back(9, 1);
            if (!global_end) {
                // No live row: the first worker only hands the turn to the next group.
                if (lw == 0u && gw < workers) {
                    wait_turn();
                    pass_turn(g_first + gw);
                    noc_async_atomic_barrier();
                }
                return;
            }

            const uint32_t cb1_base = get_write_ptr(1);
            const uint32_t cb24_base = get_write_ptr(24);
            if (lw != 0u) {
                noc_semaphore_inc(worker_noc(g_first, sync + SEM_ENTER), 1u);
            }
            if (do_tilize) {
                cb_reserve_back(0, 4);
                read_panel(query, get_write_ptr(0), (g_row0 + lw)*32u, 0u, 32u);
            }
            if (lw == 0u) {
                for (uint32_t r = 0; r < rows; ++r) {
                    if (!n_global[r]) continue;
                    const uint32_t gate = cb1_base + (r >> 2)*2048u + (r & 3u)*256u;
                    for (uint32_t i = 0; i < 4u; ++i) {
                        noc_async_read(weights.get_noc_addr(g_row0 + r), gate + 64u*i, 64u);
                        noc_async_read(weights.get_noc_addr(g_row0 + r, 64u), gate + 1024u + 64u*i, 64u);
                    }
                }
            }
            if (do_tilize || lw == 0u) noc_async_read_barrier();
            if (do_tilize) cb_push_back(0, 4);

            if (lw < rows) {
                if (lw == 0u) {
                    // Every worker of the group runs this program, so its CBs may be written from now on.
                    noc_semaphore_wait(sem_ptr(SEM_ENTER), gw - 1u);
                    noc_semaphore_set(sem_ptr(SEM_ENTER), 0u);
                }
                if (do_tilize) {
                    cb_wait_front(10, 1);
                    cb_pop_front(10, 1);
                }
                wait_turn();
                if (lw == 0u) mcast_write(cb1_base, cb1_base, 4096u, false);
                if (do_tilize) {
                    const uint32_t qoff = cb24_base + lw*16384u;
                    mcast_write(qoff, qoff, 8192u, false);
                    mcast_write(qoff + 8192u, qoff + 8192u, 8192u, false);
                }
                noc_async_write_barrier();
                if (lw + 1u == rows) {
                    noc_semaphore_set(sem_ptr(SEM_ONE), 1u);
                    settle(sync + SEM_ONE);
                    mcast_write(sync + SEM_ONE, sync + SEM_Q_READY, 4u, true);
                    noc_async_write_barrier();
                    noc_async_atomic_barrier();  // a rectangle of one core is signalled by an atomic
                    noc_semaphore_set(sem_ptr(SEM_ONE), 0u);
                    noc_semaphore_set(sem_ptr(SEM_Q_READY), 1u);
                    pass_turn(g_first + gw);
                } else {
                    pass_turn(w + 1u);
                }
            }

            noc_semaphore_wait(sem_ptr(SEM_Q_READY), 1u);
            noc_semaphore_set(sem_ptr(SEM_Q_READY), 0u);
            if (local_end > 0u) {
                cb_reserve_back(1, 1);
                cb_push_back(1, 1);
                const uint32_t k_lim = (local_end - first + step - 1u) / step;
                const uint32_t cb25_base = get_write_ptr(25);
                const uint32_t slot_bytes = 4u * packed_bytes;
#ifdef RAPIDTT_PAGED_KV
                // Drain the single default-trid table read before the alternating K pipeline.
                const auto* pt = slot_table(slot_k);
#else
                const uint32_t slot_base = (slot_k * (stride >> 5)) * 4u;
                const uint32_t stride_tiles = (step >> 5) * 4u;
#endif
                // Mirror v41_packet_io.hpp: CB25 holds 4 panels (16 tiles); use trid 1/2 (never 0)
                // and cb_pages_reservable_at_back so at most 1 older panel is unpublished.
                cb_reserve_back(25, 4);
                for (uint32_t b = 0u; b < k_lim; ++b) {
                    bool pending = b != 0u;
                    if (pending && !cb_pages_reservable_at_back(25, 8)) {
                        noc_async_read_barrier_with_trid(1u + ((b - 1u) & 1u));
                        cb_push_back(25, 4);
                        pending = false;
                    }
                    if (b) cb_reserve_back(25, pending ? 8 : 4);
                    const uint32_t dst = cb25_base + (b & 3u) * slot_bytes;
#ifdef RAPIDTT_PAGED_KV
                    noc_async_read_set_trid(1u + (b & 1u));
                    dsa_paged::read_tiles<0, 2>(keys, pt, first + b*step, dst);
#else
                    const uint32_t base = slot_base + ((first >> 5) * 4u) + b * stride_tiles;
                    noc_async_read_set_trid(1u + (b & 1u));
                    noc_async_read(keys.get_noc_addr(base), dst, packed_bytes);
                    noc_async_read(keys.get_noc_addr(base + 2u), dst + 2u*packed_bytes, packed_bytes);
#endif
                    if (pending) {
                        noc_async_read_barrier_with_trid(1u + ((b - 1u) & 1u));
                        cb_push_back(25, 4);
                    }
                }
                noc_async_read_barrier_with_trid(1u + ((k_lim - 1u) & 1u));
                cb_push_back(25, 4);
                noc_async_read_set_trid(0);
            }
            noc_async_atomic_barrier();
        } else {
            cb_wait_front(8, 1);
#ifdef RAPIDTT_PAGED_KV
            dsa_paged::invalidate();
#else
            invalidate_l1_cache();
#endif
            const auto* meta = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(8));
            uint32_t n_local[rows], lo[rows], hi[rows];
            uint32_t local_end = 0;
            for (uint32_t r = 0; r < rows; ++r) {
                n_local[r] = meta[r];
                lo[r] = meta[rows + r];
                hi[r] = meta[2u*rows + r];
                if (n_local[r] > local_end) local_end = n_local[r];
            }
            const uint32_t slot_k = meta[3u*rows];
            cb_pop_front(8, 1);
            if (!local_end) return;
#ifdef RAPIDTT_PAGED_KV
            const auto* pt = slot_table(slot_k);
#endif

            auto issue_k = [&](uint32_t j_cur) {
                cb_reserve_back(26, 4);
                const uint32_t dst = get_write_ptr(26);
#ifdef RAPIDTT_PAGED_KV
                dsa_paged::read_tiles<1, 2>(keys, pt, j_cur, dst);
#else
                const uint32_t base = (slot_k * (stride >> 5) + (j_cur >> 5)) * 4u;
                noc_async_read(keys.get_noc_addr(base + 1u), dst + packed_bytes, packed_bytes);
                noc_async_read(keys.get_noc_addr(base + 3u), dst + 3u*packed_bytes, packed_bytes);
#endif
            };
            // Prime first 2 panels on NoC1 immediately (overlapped with NCRISC/TRISC Q/W mcast).
            issue_k(first);
            noc_async_read_barrier();
            cb_push_back(26, 4);
            if (first + step < local_end) {
                issue_k(first + step);
                noc_async_read_barrier();
                cb_push_back(26, 4);
            }
            const uint32_t stg_base = get_write_ptr(11);
            constexpr uint32_t stg_stride = 128u * rows;
            uint32_t j_idx = 0u;
            uint32_t pending_slots = 0u;
            for (uint32_t j = first; j < local_end; j += step, ++j_idx) {
                const uint32_t j2 = j + 2u*step;
                const bool has_j2 = j2 < local_end;
                if (has_j2) issue_k(j2);
                const uint32_t buf_slot = j_idx & 1u;
                const uint32_t stg = stg_base + buf_slot * stg_stride;
                bool wrote_any = false;
                uint32_t act[rows];
                uint32_t na = 0u;
                for (uint32_t r = 0u; r < rows; ++r) {
                    if (j < n_local[r]) act[na++] = r;
                }
                for (uint32_t p = 0u; p < na; p += 3u) {
                    const uint32_t cnt = (na - p >= 3u) ? 3u : (na - p);
                    cb_wait_front(16, 1);
                    if (pending_slots & (1u << buf_slot)) {
                        noc_async_write_barrier();
                        pending_slots = 0u;
                    }
#ifdef RAPIDTT_PAGED_KV
                    dsa_paged::invalidate();
#else
                    invalidate_l1_cache();
#endif
                    const auto* tile = reinterpret_cast<const uint32_t*>(get_read_ptr(16));
                    for (uint32_t b = 0u; b < cnt; ++b) {
                        const uint32_t r = act[p + b];
                        const uint32_t off0 = (b == 0u) ? 0u : (b == 1u ? 256u : 1u);
                        const uint32_t off1 = off0 + 512u;
                        auto* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stg + r*128u);
                        for (uint32_t i = 0u; i < 16u; i += 4u) {
                            const uint32_t a0 = tile[off0 + 16u*i];
                            const uint32_t a1 = tile[off0 + 16u*(i + 1u)];
                            const uint32_t a2 = tile[off0 + 16u*(i + 2u)];
                            const uint32_t a3 = tile[off0 + 16u*(i + 3u)];
                            const uint32_t b0 = tile[off1 + 16u*i];
                            const uint32_t b1 = tile[off1 + 16u*(i + 1u)];
                            const uint32_t b2 = tile[off1 + 16u*(i + 2u)];
                            const uint32_t b3 = tile[off1 + 16u*(i + 3u)];
                            out[i] = a0; out[i + 1u] = a1; out[i + 2u] = a2; out[i + 3u] = a3;
                            out[16u + i] = b0; out[17u + i] = b1; out[18u + i] = b2; out[19u + i] = b3;
                        }
                        for (uint32_t k = lo[r] > j ? lo[r] - j : 0u; k < 32u && j + k < hi[r]; ++k)
                            out[k] = 0xff800000u;
                        const auto dst = scores.get_noc_addr((g_row0 + r)*pages + j/page, (j%page)*4u);
                        const uint32_t nbytes = 4u*(n_local[r] - j < 32u ? n_local[r] - j : 32u);
                        settle(stg + r*128u + 124u);
#ifdef __riscv
                        noc_async_write_one_packet(stg + r*128u, dst, nbytes);
#else
                        noc_async_write(stg + r*128u, dst, nbytes);
#endif
                        wrote_any = true;
                    }
                    cb_pop_front(16, 1);
                }
                if (wrote_any) pending_slots |= (1u << buf_slot);
                if (has_j2) {
                    noc_async_read_barrier();
                    cb_push_back(26, 4);
                }
            }
            if (pending_slots) noc_async_write_barrier();
        }
        return;
    }
#endif
#if defined(RAPIDTT_PAGED_KV) && !defined(RAPIDTT_COMPACT)
    const uint32_t slots = graph_arg(RAPIDTT_PT_TENSOR_IDX+1), stripes = graph_arg(RAPIDTT_PT_TENSOR_IDX+2);
#else
    const uint32_t slots = graph_arg(5+subset), stripes = graph_arg(6+subset);
#endif
#ifdef RAPIDTT_COMPACT
    constexpr bool gather = false;
#else
    constexpr bool gather = subset;
#endif
#ifdef RAPIDTT_DUAL_NOC
    if constexpr (packed && !gather) {
        for (uint32_t task = graph_first(); task < graph_tasks(); task += graph_stride()) {
            const uint32_t row = task/(rows*stripes)*rows;
            const uint32_t span = row+rows <= RAPIDTT_SCORE_BATCH ? rows : 1;
            const uint32_t first = (task-row*stripes)*32, step = span*stripes*32;
            if constexpr (GRAPH_SIDE == 0) {
                cb_reserve_back(8, 1);
                cb_reserve_back(9, 1);
                const uint32_t addr = get_write_ptr(8);
                for (uint32_t r = 0; r < span; ++r) noc_async_read(ctrl.get_noc_addr(row+r), addr+r*64, 64);
                noc_async_read_barrier();
#ifdef RAPIDTT_PAGED_KV
                dsa_paged::invalidate();
#endif
                auto* meta = reinterpret_cast<volatile uint32_t*>(addr);
                auto* live = reinterpret_cast<volatile uint32_t*>(get_write_ptr(9));
                uint32_t slot = 0, n[2] = {}, lo[2] = {}, hi[2] = {};
                for (uint32_t r = 0; r < span; ++r) {
                    const uint32_t pos = meta[r*16], s = meta[r*16+1], hole = meta[r*16+4];
#ifdef RAPIDTT_SLOT_CONTEXT
                    if (pos >= RAPIDTT_SLOT_CONTEXT || s >= slots) continue;
#else
                    if (pos >= attn::context || s >= slots) continue;
#endif
                    const uint32_t v = attn::visible(pos);
#ifdef RAPIDTT_QUARTER
                    constexpr uint32_t begin = RAPIDTT_QUARTER*(capacity/4);
                    if (v <= begin) continue;
                    const uint32_t count = v-begin < capacity/4 ? v-begin : capacity/4;
                    if (first >= count) continue;
#else
                    const uint32_t count = subset && v > pages*page ? pages*page-((8-v%8)%8) : v;
                    if (count <= 512 || first >= count) continue;
                    if (hole && hole < pos && hole < 32) {
                        const uint32_t own = v-attn::visible(pos-1);
                        hi[r] = count-own;
                        lo[r] = hi[r]-(attn::visible(pos-1)-attn::visible(pos-hole-1));
                    }
#endif
                    n[r] = count;
                    slot = s;
                }
                for (uint32_t r = 0; r < rows; ++r) {
                    meta[r] = n[r];
                    live[r] = n[r] ? (n[r]-first+step-1)/step : 0;
                    meta[2+2*r] = lo[r];
                    meta[3+2*r] = hi[r];
                }
                meta[6] = slot;
                settle(addr+24);
                cb_push_back(8, 1);
                cb_push_back(9, 1);
                const uint32_t end = n[0] > n[1] ? n[0] : n[1];
                if (!end) continue;
#if defined(RAPIDTT_PAGED_KV) && !defined(RAPIDTT_COMPACT)
                const auto* pt = slot_table(slot);
#endif

                cb_reserve_back(1, rows);
                cb_reserve_back(query_cb, group_tiles);
                const auto read_q = [&]() {
                    uint32_t active = 0;
                    for (uint32_t r = 0; r < span; ++r) {
                        if (!n[r]) continue;
                        const uint32_t gate = get_write_ptr(1)+active*4096;
                        for (uint32_t i = 0; i < 4; ++i) {
                            noc_async_read(weights.get_noc_addr(row+r), gate+64*i, 64);
                            noc_async_read(weights.get_noc_addr(row+r, 64), gate+1024+64*i, 64);
                        }
                        read_panel(query, get_write_ptr(query_cb)+active*panel_bytes, (row+r)*32, 0, 32);
                        ++active;
                    }
                    noc_async_read_barrier();
                };
#ifdef RAPIDTT_COMPACT
                static_assert(rows == 1 && packed && panel_bytes == 16384);
                const uint32_t sync = graph_arg(5);
                const uint32_t leader = task - (first/32)%peers;
                const uint32_t used = (end+31)/32;
                const uint32_t limit = row*stripes + (used < stripes ? used : stripes);
                const uint32_t stop = leader+peers < limit ? leader+peers : limit;
                if (leader == task) {
                    read_q();
                    for (uint32_t p = leader+1; p < stop; ++p)
                        noc_semaphore_inc(stripe_address(p, sync), 1);
                } else {
                    wait_stripes(sync, 1);
                    const uint32_t q = get_write_ptr(query_cb), gate = get_write_ptr(1);
                    noc_async_read(stripe_address(leader, q), q, 8192);
                    noc_async_read(stripe_address(leader, q+8192), q+8192, 8192);
                    noc_async_read(stripe_address(leader, gate), gate, 2048);
                    noc_async_read_barrier();
                    noc_semaphore_inc(stripe_address(leader, sync), 1);
                }
#else
                read_q();
#endif
                cb_push_back(1, rows);
                cb_push_back(query_cb, group_tiles);
                for (uint32_t j = first; j < end; j += step*panels) {
                    cb_reserve_back(key_cb, key_tiles);
                    const uint32_t dst = get_write_ptr(key_cb);
                    for (uint32_t p = 0; p < panels; ++p) {
                        const uint32_t start = j+p*step;
                        if (start >= end) break;
                        const uint32_t panel = dst+p*key_panel;
#ifdef RAPIDTT_COMPACT
                        const uint32_t base = row*2048 + start/32*packed_tiles;
#elif defined(RAPIDTT_PAGED_KV)
                        dsa_paged::read_tiles<0, 2>(keys, pt, start, panel);
#elif defined(RAPIDTT_SLOT_CONTEXT)
                        const uint32_t base = (slot*stride+start)/32*packed_tiles;
#else
                        const uint32_t base = start/32*packed_tiles;
#endif
#if defined(RAPIDTT_COMPACT) || !defined(RAPIDTT_PAGED_KV)
                        for (uint32_t t = 0; t < packed_tiles; t += 2)
                            noc_async_read(keys.get_noc_addr(base+t), panel+t*packed_bytes, packed_bytes);
#endif
                    }
                    noc_async_read_barrier();
                    cb_push_back(key_cb, key_tiles);
                }
#ifdef RAPIDTT_COMPACT
                // Do not release the source memory until the last peer has finished.
                if (task == leader && stop > leader+1) wait_stripes(sync, stop-leader-1);
                noc_async_atomic_barrier();
#endif
            } else {
                cb_wait_front(8, 1);
#ifdef RAPIDTT_PAGED_KV
                dsa_paged::invalidate();
#else
                invalidate_l1_cache();
#endif
                const auto* meta = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(8));
                const uint32_t n[] = {meta[0], rows == 2 ? meta[1] : 0};
                const uint32_t lo[] = {meta[2], rows == 2 ? meta[4] : 0}, hi[] = {meta[3], rows == 2 ? meta[5] : 0};
#if !defined(RAPIDTT_PAGED_KV) || !defined(RAPIDTT_COMPACT)
                const uint32_t slot = meta[6];
#endif
                cb_pop_front(8, 1);
                const uint32_t end = n[0] > n[1] ? n[0] : n[1];
#if defined(RAPIDTT_PAGED_KV) && !defined(RAPIDTT_COMPACT)
                if (!end) continue;
                const auto* pt = slot_table(slot);
#endif
                auto issue_k = [&](uint32_t j_cur) {
                    cb_reserve_back(26, key_tiles);
                    const uint32_t dst = get_write_ptr(26);
                    for (uint32_t p = 0; p < panels; ++p) {
                        const uint32_t start = j_cur + p*step;
                        if (start >= end) break;
                        const uint32_t panel = dst + p*key_panel;
#ifdef RAPIDTT_COMPACT
                        const uint32_t base = row*2048 + start/32*packed_tiles;
#elif defined(RAPIDTT_PAGED_KV)
                        dsa_paged::read_tiles<1, 2>(keys, pt, start, panel);
#elif defined(RAPIDTT_SLOT_CONTEXT)
                        const uint32_t base = (slot*stride+start)/32*packed_tiles;
#else
                        const uint32_t base = start/32*packed_tiles;
#endif
#if defined(RAPIDTT_COMPACT) || !defined(RAPIDTT_PAGED_KV)
                        for (uint32_t t = 1; t < packed_tiles; t += 2)
                            noc_async_read(keys.get_noc_addr(base+t), panel+t*packed_bytes, packed_bytes);
#endif
                    }
                };
                // CB25/26 has 4 slots in Dual-NoC: prime 2 groups ahead before the drain loop,
                // then overlap issuing group j+2 with draining j's CB16 writes (single write barrier).
                const uint32_t gstep = step*panels;
                if (first < end) {
                    issue_k(first);
                    noc_async_read_barrier();
                    cb_push_back(26, key_tiles);
                    if (first + gstep < end) {
                        issue_k(first + gstep);
                        noc_async_read_barrier();
                        cb_push_back(26, key_tiles);
                    }
                }
                for (uint32_t j = first; j < end; j += gstep) {
                    const uint32_t j2 = j + 2*gstep;
                    const bool has_j2 = j2 < end;
                    if (has_j2) issue_k(j2);
                    for (uint32_t p = 0; p < panels; ++p) {
                        const uint32_t jp = j + p*step;
                        if (jp >= end) break;
                        for (uint32_t r = 0; r < span; ++r) {
                            if (jp >= n[r]) continue;
                            cb_wait_front(16, 1);
                            const uint32_t src = get_read_ptr(16);
                            const auto dst = scores.get_noc_addr((row+r)*pages+jp/page, (jp%page)*4);
                            auto* tile = reinterpret_cast<volatile uint32_t*>(src);
                            for (uint32_t i = 0; i < 16; ++i) {
                                tile[256+i] = tile[16*i];
                                tile[272+i] = tile[512+16*i];
                            }
                            for (uint32_t k = lo[r] > jp ? lo[r]-jp : 0; k < 32 && jp+k < hi[r]; ++k)
                                tile[256+k] = 0xff800000u;
                            settle(src+1024+124);
                            noc_async_write(src+1024, dst, 4*(n[r]-jp < 32 ? n[r]-jp : 32));
                            noc_async_write_barrier();
                            cb_pop_front(16, 1);
                        }
                    }
                    if (has_j2) {
                        noc_async_read_barrier();
                        cb_push_back(26, key_tiles);
                    }
                }
            }
        }
        return;
    }
#endif
    for (uint32_t task = graph_first(); task < graph_tasks(); task += graph_stride()) {
        // Pool both rows' stripes for a shared scan. An odd last row retains
        // just its own stripes. In either case every 32-key panel has one owner.
        const uint32_t row = task/(rows*stripes)*rows;
        const uint32_t span = row+rows <= RAPIDTT_SCORE_BATCH ? rows : 1;
        const uint32_t first = (task-row*stripes)*32, step = span*stripes*32;
        if constexpr (GRAPH_SIDE == 0) {
            cb_reserve_back(8, 1);
            cb_reserve_back(9, 1);
            const uint32_t addr = get_write_ptr(8);
            for (uint32_t r = 0; r < span; ++r) noc_async_read(ctrl.get_noc_addr(row+r), addr+r*64, 64);
            noc_async_read_barrier();
#ifdef RAPIDTT_PAGED_KV
            dsa_paged::invalidate();
#endif
            auto* meta = reinterpret_cast<volatile uint32_t*>(addr);
            auto* live = reinterpret_cast<volatile uint32_t*>(get_write_ptr(9));
            uint32_t slot = 0, visible = 0, n[2] = {}, lo[2] = {}, hi[2] = {};
            for (uint32_t r = 0; r < span; ++r) {
                const uint32_t pos = meta[r*16], s = meta[r*16+1], hole = meta[r*16+4];
#ifdef RAPIDTT_SLOT_CONTEXT
                if (pos >= RAPIDTT_SLOT_CONTEXT || s >= slots) continue;
#else
                if (pos >= attn::context || s >= slots) continue;
#endif
                const uint32_t v = attn::visible(pos);
#ifdef RAPIDTT_QUARTER
                // Local keys number from zero. Score even tiny edge tails:
                // a quarter containing <512 keys publishes them all.
                constexpr uint32_t begin = RAPIDTT_QUARTER*(capacity/4);
                if (v <= begin) continue;
                const uint32_t count = v-begin < capacity/4 ? v-begin : capacity/4;
                if (first >= count) continue;
#else
                // Above 16K the newest block is pinned last. Below that
                // threshold the ID page is stale and must not be read.
                const uint32_t count = subset && v > pages*page ? pages*page-((8-v%8)%8) : v;
                if (count <= 512 || first >= count) continue;
                // A leaf of a drafted tree (hole > 0) scores all keys before its position in the slot. Those of its hole, IDs [visible(lpos-1),
                // visible(pos-1)), are the newest before its own (the last ID, if it has one). A list of nominated blocks has them in its newest block, which
                // is always the last one. The writer stores -inf there. In every other row the hole is empty.
                if (hole && hole < pos && hole < 32) {
                    const uint32_t own = v-attn::visible(pos-1);
                    hi[r] = count-own;
                    lo[r] = hi[r]-(attn::visible(pos-1)-attn::visible(pos-hole-1));
                }
#endif
                n[r] = count;
                slot = s;
                if (visible < v) visible = v;
            }
            // The reader needs the union. Compute and writer still respect
            // each query's own end, including an inactive first query.
            for (uint32_t r = 0; r < rows; ++r) {
                meta[r] = n[r];
                live[r] = n[r] ? (n[r]-first+step-1)/step : 0;
            }
            // The range of -inf of every row, for the writer: words 2..5 of the first row of controls, which nobody needs any more.
            for (uint32_t r = 0; r < rows; ++r) {
                meta[2+2*r] = lo[r];
                meta[3+2*r] = hi[r];
            }
            settle(addr+8);
            cb_push_back(8, 1);
            cb_push_back(9, 1);
            const uint32_t end = n[0] > n[1] ? n[0] : n[1];
            if (!end) continue;
#if defined(RAPIDTT_PAGED_KV) && !defined(RAPIDTT_COMPACT)
            const auto* pt = slot_table(slot);
#endif

            cb_reserve_back(1, rows);
            cb_reserve_back(query_cb, group_tiles);
            uint32_t active = 0;
            for (uint32_t r = 0; r < span; ++r) {
                if (!n[r]) continue;
                const uint32_t gate = get_write_ptr(1)+active*4096;
                for (uint32_t i = 0; i < 4; ++i) {
                    noc_async_read(weights.get_noc_addr(row+r), gate+64*i, 64);
                    noc_async_read(weights.get_noc_addr(row+r, 64), gate+1024+64*i, 64);
                }
                read_panel(query, get_write_ptr(query_cb)+active*panel_bytes, (row+r)*32, 0, 32);
                ++active;
            }
            const volatile uint32_t* blocks = nullptr;
            if constexpr (gather) {
                if (visible > pages*page) {
                    const auto ids = graph_mem(5, 2048*4);
                    const uint32_t base = get_write_ptr(10);
                    blocks = reinterpret_cast<const volatile uint32_t*>(base);
                    // Each panel needs four consecutive IDs. Fetch only the
                    // aligned lines touched by this stripe, at their page offsets.
                    for (uint32_t j = first; j < end; j += step) {
                        if (j != first && (j-step)/128 == j/128) continue;
                        const uint32_t offset = j/128*64;
                        noc_async_read(ids.get_noc_addr(row, offset), base+offset, 64);
                    }
                }
            }
            noc_async_read_barrier();
#ifdef RAPIDTT_PAGED_KV
            dsa_paged::invalidate();  // Candidate block IDs
#endif
            cb_push_back(1, rows);
            cb_push_back(query_cb, group_tiles);
            for (uint32_t j = first; j < end; j += step*panels) {
                cb_reserve_back(key_cb, key_tiles);
                const uint32_t dst = get_write_ptr(key_cb);
                [[maybe_unused]] uint32_t quarter[2*4];
                for (uint32_t p = 0; p < panels; ++p) {
                    const uint32_t start = j+p*step;
                    if (start >= end) break;
                    const uint32_t panel = dst+p*key_panel;
#ifdef RAPIDTT_KVFMT
                    if constexpr (packed && gather) {
                        // kv_formats reranker: candidate block b (8 keys) is quarter b%4 of
                        // L20's BFP8_b panel b/4: face rows 8(b%2).. of faces 2(b%4/2)
                        // and +1 in each depth tile. Copy 128 payload bytes per face;
                        // the 8 exponent bytes per face follow after the barrier.
                        const uint32_t exps = get_write_ptr(11);
                        for (uint32_t g = 0; g < 4; ++g) {
                            const uint32_t c = start/8+g, id = blocks ? blocks[c] : c;
#if defined(RAPIDTT_PAGED_KV) && !defined(RAPIDTT_COMPACT)
                            const uint32_t pg = id < (visible+7)/8 ? dsa_paged::pt_page(pt, id*8u) : dsa_paged::INVALID;
                            const bool valid = pg < RAPIDTT_KV_PHYS_PAGES;
#else
                            const bool valid = id < (visible+7)/8;
#endif
                            quarter[p*4+g] = valid ? id%4 : 4;
                            for (uint32_t t = 0; t < 4; ++t) {
                                const uint32_t out = panel+t*packed_bytes+64+512*(g/2)+128*(g%2);
                                if (valid) {
#if defined(RAPIDTT_PAGED_KV) && !defined(RAPIDTT_COMPACT)
                                    const uint32_t tile = dsa_paged::pt_panel(pg, id >> 2)*4u + t;
#else
                                    const uint32_t tile = (slot*stride+id*8)/32*4+t;
#endif
                                    const uint32_t in = 64+512*(id%4/2)+128*(id%2);
                                    noc_async_read(keys.get_noc_addr(tile, in), out, 128);
                                    noc_async_read(keys.get_noc_addr(tile, in+256), out+256, 128);
                                    noc_async_read(keys.get_noc_addr(tile), exps+((p*4+g)*4+t)*64, 64);
                                } else {
                                    __builtin_memset(reinterpret_cast<void*>(out), 0, 128);
                                    __builtin_memset(reinterpret_cast<void*>(out+256), 0, 128);
                                }
                            }
                        }
                        continue;
                    }
#endif
                    if constexpr (packed) {
                        // K is already in matmul order. Even the last panel
                        // has eight tiles; the writer clips each query's tail.
#ifdef RAPIDTT_COMPACT
                        const uint32_t base = row*2048 + start/32*packed_tiles;
#elif defined(RAPIDTT_PAGED_KV)
                        dsa_paged::read_tiles<0, 1>(keys, pt, start, panel);
#elif defined(RAPIDTT_SLOT_CONTEXT)
                        const uint32_t base = (slot*stride+start)/32*packed_tiles;
#else
                        const uint32_t base = start/32*packed_tiles;
#endif
#if defined(RAPIDTT_COMPACT) || !defined(RAPIDTT_PAGED_KV)
                        for (uint32_t t = 0; t < packed_tiles; ++t)
                            noc_async_read(keys.get_noc_addr(base+t), panel+t*packed_bytes, packed_bytes);
#endif
                    } else {
#if defined(RAPIDTT_PAGED_KV) && !defined(RAPIDTT_COMPACT)
                        read_paged_panel(keys, pt, panel, start, visible, blocks);
#else
                        read_panel(keys, panel, slot*stride, start, visible, blocks);
#endif
                    }
                }
                noc_async_read_barrier();
#ifdef RAPIDTT_KVFMT
                if constexpr (packed && gather) {
#ifdef RAPIDTT_PAGED_KV
                    dsa_paged::invalidate();  // Exponent lines
#endif
                    const uint32_t exps = get_write_ptr(11);
                    for (uint32_t p = 0; p < panels && j+p*step < end; ++p) {
                        for (uint32_t g = 0; g < 4; ++g) {
                            const uint32_t q = quarter[p*4+g];
                            for (uint32_t t = 0; t < 4; ++t) {
                                auto* out = reinterpret_cast<uint8_t*>(dst+p*key_panel+t*packed_bytes)+32*(g/2)+8*(g%2);
                                const auto* in = reinterpret_cast<const uint8_t*>(exps+((p*4+g)*4+t)*64)+32*(q/2)+8*(q%2);
                                for (uint32_t f = 0; f < 2; ++f) {
                                    if (q < 4) __builtin_memcpy(out+16*f, in+16*f, 8);
                                    else __builtin_memset(out+16*f, 0, 8);
                                }
                            }
                        }
                    }
                }
#endif
                cb_push_back(key_cb, key_tiles);
            }
        } else {
            cb_wait_front(8, 1);
            // The reader RISC wrote these words: never read them from a stale line.
#ifdef RAPIDTT_PAGED_KV
            dsa_paged::invalidate();
#else
            invalidate_l1_cache();
#endif
            const auto* meta = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(8));
            const uint32_t n[] = {meta[0], rows == 2 ? meta[1] : 0};
            // [lo, hi) of each row is the hole of a leaf, empty in every other row.
            const uint32_t lo[] = {meta[2], rows == 2 ? meta[4] : 0}, hi[] = {meta[3], rows == 2 ? meta[5] : 0};
            cb_pop_front(8, 1);
            const uint32_t end = n[0] > n[1] ? n[0] : n[1];
            for (uint32_t j = first; j < end; j += step) {
                for (uint32_t r = 0; r < span; ++r) {
                    if (j >= n[r]) continue;
                    cb_wait_front(16, 1);
                    const uint32_t src = get_read_ptr(16);
                    const auto dst = scores.get_noc_addr((row+r)*pages+j/page, (j%page)*4);
                    // Gather column zero of faces 0 and 2 into unused face 1.
                    auto* tile = reinterpret_cast<volatile uint32_t*>(src);
                    for (uint32_t i = 0; i < 16; ++i) {
                        tile[256+i] = tile[16*i];
                        tile[272+i] = tile[512+16*i];
                    }
                    // A key of the hole never comes among the best 512: there are at least 513 others.
                    for (uint32_t k = lo[r] > j ? lo[r]-j : 0; k < 32 && j+k < hi[r]; ++k)
                        tile[256+k] = 0xff800000u;
                    settle(src+1024+124);
                    noc_async_write(src+1024, dst, 4*(n[r]-j < 32 ? n[r]-j : 32));
                    noc_async_write_barrier();
                    cb_pop_front(16, 1);
                }
            }
        }
    }
}
