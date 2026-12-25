// The router of the draft model for five rows, and the choice of three experts: 96 cores and 5 at (0..4, 0). A core knows its part by its place.
//   * (0..3, 1..9) and (5..10, 1..9): 30 groups of three cores above each other (y=1..3, 4..6, 7..9)
//   * (4, 2..7):                       2 of them (y=2..4, 5..7)
//   * (0..4, 0):                       5 cores that choose
// The cores of the wire (7,0) and (4,1) stay free. Every group multicasts down its column on NoC 0.
#include "api/dataflow/dataflow_api.h"
#include "internal/firmware_common.h"
#include "mcast.hpp"  // apart: each sender has the two cores below it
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
#endif
#ifdef DRAFT_ROUTE_SELECT
#include "v41_expert_router_row.hpp"
#endif

namespace {
inline uint32_t carg(uint32_t i) { return get_common_arg_val<uint32_t>(DRAFT_ROUTE_CRA_BASE + i); }

#ifndef DRAFT_ROUTE_SELECT
inline void wait_min(volatile tt_l1_ptr uint32_t* flag, uint32_t value) {
    do {
#ifdef ARCH_BLACKHOLE
        invalidate_l1_cache();
#endif
    } while (*flag < value);
}

inline void sync_n2b(bool write) {
    if (!write) {
        cb_reserve_back(8, 1);
        cb_push_back(8, 1);
    } else {
        cb_wait_front(8, 1);
        cb_pop_front(8, 1);
    }
}

inline void read_x_burst(uint32_t panel, uint32_t k0, uint32_t dst_addr, uint32_t mid) {
    for (uint32_t j = 0; j < 4u; ++j) {
        const uint32_t k = k0 + j;
        const uint32_t base = dst_addr + (j >> 1) * 4096u + (j & 1u) * 2048u;
        uint32_t face = base;
        for (uint32_t b = panel; b < 5u; b += 3u, face += 1024u) {
            const uint32_t worker = b * 20u + k;
            const auto c = get_virtual_coord_from_worker_logical_coord(worker % 11u, worker / 11u);
            noc_async_read_one_packet(get_noc_addr(c.x, c.y, mid), face, 1024u);
        }
    }
}
#endif
}  // namespace

void kernel_main() {
    constexpr bool write = get_compile_time_arg_val(0);
    constexpr auto args = TensorAccessorArgs<1>();
    const uint32_t lx = get_absolute_logical_x();
    const uint32_t ly = get_absolute_logical_y();

#ifdef DRAFT_ROUTE_SELECT
    // The five cores that choose at (0..4, 0): common args = [bias_addr, routes_addr, draft_mid, draft_box].
    using namespace hwroute;
    const uint32_t row = lx;
    const auto bias = TensorAccessor(args, carg(0), experts * 4u);
    const auto dst = TensorAccessor(args, carg(1), packet * 4u);
    const uint32_t mid = carg(2), box = carg(3);
    if constexpr (!write) {
        cb_reserve_back(0, 1);
        const uint32_t addr = get_write_ptr(0);
        noc_async_read(bias.get_noc_addr(0), addr + weights * 4u, experts * 4u);
        auto* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box);
        noc_semaphore_wait(flag, 32u);
        noc_semaphore_set(flag, 0);
        noc_async_read(get_noc_addr(mid + 1024u), addr, experts * 4u);
        noc_async_read_barrier();
        cb_push_back(0, 1);
    } else {
        cb_wait_front(16, 1);
#ifdef ARCH_BLACKHOLE
        invalidate_l1_cache();
#endif
        const uint32_t addr = get_read_ptr(16);
        auto* tile = reinterpret_cast<uint32_t*>(addr);
        auto* out = tile + staging;
        const uint32_t bad = tile[first_word(status_vec)];
        if (bad != 0) {
            for (int i = 0; i < 2 * top; ++i) out[i] = 0;
        } else {
            uint32_t ids[top];
            for (int i = 0; i < top; ++i) ids[i] = tile[first_word(i)];
            for (int i = 1; i < top; ++i) {
                const uint32_t key = ids[i];
                int j = i - 1;
                while (j >= 0 && ids[j] > key) {
                    ids[j + 1] = ids[j];
                    --j;
                }
                ids[j + 1] = key;
            }
            for (int i = 0; i < top; ++i) {
                out[i] = ids[i];
                out[top + i] = tile[weights + ids[i]];
            }
        }
        out[2 * top] = bad;
        for (int i = 2 * top + 1; i < packet; ++i) out[i] = 0;
        noc_async_write(addr + staging * 4u, dst.get_noc_addr(row), packet * 4u);
        noc_async_write_barrier();
        cb_pop_front(16, 1);
    }
#else
    // 96 router cores: common args = [w_addr, draft_mid, draft_box].
    constexpr uint32_t blocks = 20u, burst = 4u, page = 4096u;
    static_assert(page <= NOC_MAX_BURST_SIZE);
    uint32_t strip = 0, panel = 0, y0 = 0;
    if (lx == 4u) {
        const uint32_t g0 = (ly - 2u) / 3u;
        panel = (ly - 2u) % 3u;
        strip = 30u + g0;
        y0 = 2u + g0 * 3u;
    } else {
        const uint32_t col_idx = lx < 4u ? lx : lx - 1u;
        const uint32_t g0 = (ly - 1u) / 3u;
        panel = (ly - 1u) % 3u;
        strip = col_idx * 3u + g0;
        y0 = 1u + g0 * 3u;
    }
    const uint32_t w_addr = carg(0), mid = carg(1), box = carg(2);
    const uint32_t w_base = get_write_ptr(1);

    if (panel == 0u) {
        const auto w = TensorAccessor(args, w_addr, page);
        auto* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box);
        auto* stage = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 32u);
        uint32_t p1x = 0, p1y = 0, p2x = 0, p2y = 0;
        if constexpr (write) {
            const auto c1 = get_virtual_coord_from_worker_logical_coord(lx, y0 + 1u);
            const auto c2 = get_virtual_coord_from_worker_logical_coord(lx, y0 + 2u);
            p1x = c1.x; p1y = c1.y; p2x = c2.x; p2y = c2.y;
        }
        for (uint32_t c = 0; c < blocks / burst; ++c) {
            const uint32_t k0 = c * burst;
            const uint32_t wat = w_base + k0 * page;
            if constexpr (!write) {
                cb_reserve_back(0, 2);
                const uint32_t xat = get_write_ptr(0);
                const uint32_t s0 = (strip + 0u) & 3u;
                const uint32_t s2 = (strip + 2u) & 3u;
                noc_async_read_one_packet(w.get_noc_addr(strip * blocks + k0 + s0), wat + s0 * page, page);
                noc_async_read_one_packet(w.get_noc_addr(strip * blocks + k0 + s2), wat + s2 * page, page);
                read_x_burst(0u, k0, xat, mid);
                noc_async_read_barrier();
                cb_push_back(0, 2);
                sync_n2b(false);
            } else {
                cb_reserve_back(1, burst);
                const uint32_t s1 = (strip + 1u) & 3u;
                const uint32_t s3 = (strip + 3u) & 3u;
                noc_async_read_one_packet(w.get_noc_addr(strip * blocks + k0 + s1), wat + s1 * page, page);
                noc_async_read_one_packet(w.get_noc_addr(strip * blocks + k0 + s3), wat + s3 * page, page);
                noc_async_read_barrier();
                sync_n2b(true);
                cb_push_back(1, burst);
                if (c == 0) {
                    noc_semaphore_wait(arrived, 2u);
                    noc_semaphore_set(arrived, 0);
                }
                mcast::write(wat, get_noc_multicast_addr(p1x, p1y, p2x, p2y, wat), burst * page, 2u);
                noc_async_write_barrier();
                noc_semaphore_set(stage, c + 1u);
                mcast::flag(box + 32u, get_noc_multicast_addr(p1x, p1y, p2x, p2y, box + 16u), 2u);
            }
        }
        if constexpr (write) {
            noc_async_write_barrier();
            noc_semaphore_set(stage, 0);
        }
    } else {
        if constexpr (!write) {
            for (uint32_t c = 0; c < blocks / burst; ++c) {
                cb_reserve_back(0, 2);
                read_x_burst(panel, c * burst, get_write_ptr(0), mid);
                noc_async_read_barrier();
                cb_push_back(0, 2);
            }
        } else {
            const auto p0 = get_virtual_coord_from_worker_logical_coord(lx, y0);
            noc_semaphore_inc(get_noc_addr(p0.x, p0.y, box), 1);
            noc_async_atomic_barrier();
            auto* wflag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 16u);
            for (uint32_t c = 1u; c <= blocks / burst; ++c) {
                cb_reserve_back(1, burst);
                wait_min(wflag, c);
                cb_push_back(1, burst);
            }
            noc_semaphore_set(wflag, 0);
        }
    }

    if constexpr (write) {
        // Push folded 4 FP32 logits directly into each row's expert_router core (b, 0) at draft_mid + 1024 + strip*16.
        cb_wait_front(16, 1);
#ifdef ARCH_BLACKHOLE
        invalidate_l1_cache();
#endif
        auto* y = reinterpret_cast<uint32_t*>(get_read_ptr(16));
        for (uint32_t b = panel; b < 5u; b += 3u, y += 256u) {
            for (uint32_t r = 0; r < 4u; ++r) y[r] = y[r * 16u + 6u];
            const auto dst_core = get_virtual_coord_from_worker_logical_coord(b, 0u);
            noc_async_write_one_packet((uint32_t)y, get_noc_addr(dst_core.x, dst_core.y, mid + 1024u + strip * 16u), 16u);
        }
        noc_async_write_barrier();
        for (uint32_t b = panel; b < 5u; b += 3u) {
            const auto dst_core = get_virtual_coord_from_worker_logical_coord(b, 0u);
            noc_semaphore_inc(get_noc_addr(dst_core.x, dst_core.y, box), 1);
        }
        noc_async_atomic_barrier();
        cb_pop_front(16, 1);
    }
#endif
}
