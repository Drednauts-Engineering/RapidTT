#include "v41_graph.hpp"
#include "internal/firmware_common.h"
#include "v41_chunk_heads_panel.hpp"

// Four independent causal windows x 16 heads x 32 queries, ten local
// providers per window. No speculative lookup, no online order change.
namespace {
constexpr uint32_t heads=16, owners=10;
inline uint64_t at(uint32_t worker,uint32_t addr) {
    worker+=graph_arg(7);
    const auto xy=get_virtual_coord_from_worker_logical_coord(worker%11,worker/11);
    return get_noc_addr(xy.x,xy.y,addr);
}
inline void wait_count(uint32_t box,uint32_t n) {
    auto* word=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box);
    noc_semaphore_wait(word,n);invalidate_l1_cache();noc_semaphore_set(word,0);
}
inline void window_wait_ge(uint32_t addr, uint32_t target) {
    auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    do { invalidate_l1_cache(); } while (*p < target);
}
}
void kernel_main(){
    const uint32_t i=graph_first(), box=graph_arg(6), store=get_write_ptr(11);
    const FlashPanel panel(4, GRAPH_SIDE);
    const uint32_t start=panel.start, win_base=panel.slot*graph_arg(9);
    const uint32_t cb10_base = get_write_ptr(10);
    if (i >= heads) {
        // Who has the keys and values: NCRISC (NoC 0) takes j=0..7 and the rows 0..15 of the mask, BRISC (NoC 1) j=8..15 and the rows 16..31.
        // They tell the four roots {0, 4, 8, 12} of the consumers when a tile is there.
        const uint32_t h = i - heads;
        const uint32_t raw = store + 34816u;
        const uint32_t base = (start > 127u ? start - 127u : 0u) + h * 16u;
        const auto window = graph_mem(1, 2048);
        constexpr uint32_t j0 = GRAPH_SIDE ? 8u : 0u;
        constexpr uint32_t j1 = GRAPH_SIDE ? 16u : 8u;
        for (uint32_t j = j0; j < j1; ++j) {
            const uint32_t id = base + j;
            if (id < panel.end) {
                noc_async_read_one_packet(window.get_noc_addr(win_base + id % 160u), raw + 2048u * j, 2048);
            } else {
                for (uint32_t z = 0u; z < 4u; ++z)
                    noc_async_read_one_packet(get_noc_addr(MEM_ZEROS_BASE), raw + 2048u * j + 512u * z, 512);
            }
        }
        noc_async_read_barrier();
        noc_async_write_one_packet_set_state(get_noc_addr(0), 64);
        for (uint32_t j = j0; j < j1; ++j) {
            for (uint32_t f = 0u; f < 32u; ++f) {
                noc_async_write_one_packet_with_state(raw + j * 2048u + f * 64u, store + f * 1024u + j * 64u);
            }
        }
        auto* bits = reinterpret_cast<volatile uint32_t*>(store + 32768u);
        constexpr uint32_t r0 = GRAPH_SIDE ? 16u : 0u;
        constexpr uint32_t r1 = GRAPH_SIDE ? 32u : 16u;
        for (uint32_t r = r0; r < r1; ++r) {
            const uint32_t p = panel.valid(r) ? panel.pos(r) : start;
#pragma GCC unroll 16
            for (uint32_t j = 0u; j < 16u; ++j)
                bits[r * 16u + j] = (base + j <= p && p < base + j + 128u) ? 0u : 0xff800000u;
        }
        noc_async_write_barrier();
        asm volatile("fence" ::: "memory");
        if constexpr (!GRAPH_SIDE) {
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 19u * 16u) = 1u;
            asm volatile("fence" ::: "memory");
            return;
        } else {
            auto* p_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 19u * 16u);
            do { invalidate_l1_cache(); } while (*p_done < 1u);
            *p_done = 0u;
            asm volatile("fence" ::: "memory");
            const uint32_t tile_sem = box + 16u * (h >> 1);
            for (uint32_t rr = 0u; rr < 4u; ++rr)
                noc_semaphore_inc(at(((rr + h) & 3u) << 2, tile_sem), 1);
            noc_async_atomic_barrier();
            wait_count(box, 4u);
            return;
        }
    }
    const bool is_root = ((i & 3u) == 0u);
    const uint32_t root = i & ~3u;
    if constexpr (!GRAPH_SIDE) {
        // Consumer, NCRISC (NoC 0). The queries come on both NoCs. The tiles of keys and values t = 0..4 come one after the other, in this order:
        // - The four roots {0,4,8,12} take tile t from the providers 2*t and 2*t+1, push CB3 (16) and CB4 (1), and tell the three cores beside them {root+1,
        //   root+2, root+3}.
        // - These twelve take 32+2 KiB on each NoC from CB3 and CB4 of their root, and push them, too.
        // - The coefficients of the rotation (CB5) are read while phase 2 is computed.
        cb_reserve_back(8, 1);
        const uint32_t hdr = get_write_ptr(8);
        cb_reserve_back(2, 16);
        const uint32_t cb2_base = get_write_ptr(2);
        cb_reserve_back(3, 80);
        const uint32_t cb3_base = get_write_ptr(3);
        cb_reserve_back(4, 5);
        const uint32_t cb4_base = get_write_ptr(4);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb10_base + 64u) = cb2_base;
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb10_base + 68u) = cb3_base;
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb10_base + 72u) = cb4_base;
        asm volatile("fence" ::: "memory");
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 18u * 16u) = 1u;
        asm volatile("fence" ::: "memory");
        noc_async_read_one_packet(graph_mem(2, 256).get_noc_addr(0, graph_arg(8) * 64u), hdr, 64);
        const auto q = graph_mem(0, 2048);
        for (uint32_t kk = 0u; kk < 16u; ++kk) {
            const uint32_t k = (kk + i) & 15u;
            noc_async_read_one_packet(q.get_noc_addr(32u * i + k), cb2_base + 2048u * k, 2048);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        auto* line = reinterpret_cast<volatile uint32_t*>(hdr);
        line[1] = line[i];
        line[0] = 5u;
        asm volatile("fence" ::: "memory");
        cb_push_back(8, 1);
        window_wait_ge(box + 19u * 16u, 1u);
        cb_push_back(2, 16);

        for (uint32_t t = 0u; t < 5u; ++t) {
            const uint32_t seq = 2u + t;
            const uint32_t cb3_t = cb3_base + t * 65536u;
            const uint32_t cb4_t = cb4_base + t * 4096u;
            wait_count(box + 16u * t, is_root ? 2u : 1u);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 18u * 16u) = seq;
            asm volatile("fence" ::: "memory");
            if (is_root) {
                const auto src0 = at(heads + 2u * t, store);
                for (uint32_t kk = 0u; kk < 16u; ++kk) {
                    const uint32_t k = (kk + i) & 15u;
                    noc_async_read_one_packet(src0 + 2048u * k, cb3_t + 4096u * k, 2048);
                }
                for (uint32_t f = 0u; f < 2u; ++f)
                    noc_async_read_one_packet(src0 + 32768u + f * 1024u, cb4_t + f * 2048u, 1024);
            } else {
                noc_async_read(at(root, cb3_t), cb3_t, 32768u);
                noc_async_read_one_packet(at(root, cb4_t), cb4_t, 2048u);
            }
            noc_async_read_barrier();
            window_wait_ge(box + 19u * 16u, seq);
            if (is_root) {
                noc_semaphore_inc(at(i + 1u, box + 16u * t), 1);
                noc_semaphore_inc(at(i + 2u, box + 16u * t), 1);
                noc_semaphore_inc(at(i + 3u, box + 16u * t), 1);
            }
            cb_push_back(3, 16);
            cb_push_back(4, 1);
        }
        // The reads of the rotation start before the leaves are waited for: both take their time together.
        if (is_root) {
            for (uint32_t j = 0u; j < owners; ++j)
                noc_semaphore_inc(at(heads + ((j + (i >> 2)) % owners), box), 1);
        } else {
            noc_semaphore_inc(at(root, box + 16u * 7u), 1);
        }
        const auto coeff = graph_mem(3, 512);
        cb_reserve_back(5, 2);
        const uint32_t base5 = get_write_ptr(5);
        for (uint32_t col = 0u; col < 2u; ++col) {
            for (uint32_t r = 0u; r < 32u; ++r) {
                for (uint32_t f = 0u; f < 2u; ++f) {
                    const uint32_t off = (r / 16u * 32u + f * 16u + r % 16u) * 64u;
                    noc_async_read_one_packet(coeff.get_noc_addr(r, 128u * col + 64u * f), base5 + col * 4096u + off, 64);
                }
            }
        }
        if (is_root) {
            wait_count(box + 16u * 7u, 3u);
        }
        noc_async_atomic_barrier();
        noc_async_read_barrier();
        cb_push_back(5, 2);
        // Numbers from 7 on, which the tiles t=0..4 (1..6) do not have: helps BRISC to write the odd k=1,3..15 on NoC 0.
        const auto out_n = graph_mem(5, 2048);
        window_wait_ge(box + 18u * 16u, 7u);
        const uint32_t base17_n = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cb10_base + 76u);
        for (uint32_t k = 1u; k < 16u; k += 2u) {
            window_wait_ge(box + 18u * 16u, 8u + k);
            noc_async_write_one_packet(panel.clean(base17_n + k * 2048u), out_n.get_noc_addr(i * 16u + k), 2048);
        }
        noc_async_write_barrier();
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 19u * 16u) = 23u;
        asm volatile("fence" ::: "memory");
    } else {
        // Consumer, BRISC (NoC 1): the upper half of the queries, half of CB3 and CB4 for roots and leaves, and the results in BF16 from CB17, which has 16
        // tiles.
        window_wait_ge(box + 18u * 16u, 1u);
        const uint32_t cb2_base = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cb10_base + 64u);
        const uint32_t cb3_base = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cb10_base + 68u);
        const uint32_t cb4_base = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cb10_base + 72u);
        const auto q = graph_mem(0, 2048);
        for (uint32_t kk = 0u; kk < 16u; ++kk) {
            const uint32_t k = 16u + ((kk + i) & 15u);
            noc_async_read_one_packet(q.get_noc_addr(32u * i + k), cb2_base + 2048u * k, 2048);
        }
        noc_async_read_barrier();
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 19u * 16u) = 1u;
        asm volatile("fence" ::: "memory");
        for (uint32_t t = 0u; t < 5u; ++t) {
            const uint32_t seq = 2u + t;
            const uint32_t cb3_t = cb3_base + t * 65536u;
            const uint32_t cb4_t = cb4_base + t * 4096u;
            window_wait_ge(box + 18u * 16u, seq);
            if (is_root) {
                const auto src1 = at(heads + 2u * t + 1u, store);
                for (uint32_t kk = 0u; kk < 16u; ++kk) {
                    const uint32_t k = (kk + i) & 15u;
                    noc_async_read_one_packet(src1 + 2048u * k, cb3_t + 2048u + 4096u * k, 2048);
                }
                for (uint32_t f = 0u; f < 2u; ++f)
                    noc_async_read_one_packet(src1 + 32768u + f * 1024u, cb4_t + f * 2048u + 1024u, 1024);
            } else {
                noc_async_read(at(root, cb3_t + 32768u), cb3_t + 32768u, 32768u);
                noc_async_read_one_packet(at(root, cb4_t + 2048u), cb4_t + 2048u, 2048u);
            }
            noc_async_read_barrier();
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 19u * 16u) = seq;
            asm volatile("fence" ::: "memory");
        }
        const auto out = graph_mem(5, 2048);
        cb_wait_front(17, 1);
        const uint32_t base17 = get_read_ptr(17);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb10_base + 76u) = base17;
        asm volatile("fence" ::: "memory");
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 18u * 16u) = 7u;
        asm volatile("fence" ::: "memory");
        for (uint32_t k = 0u; k < 16u; k += 2u) {
            cb_wait_front(17, k + 2u);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 18u * 16u) = 8u + (k + 1u);
            asm volatile("fence" ::: "memory");
            noc_async_write_one_packet(panel.clean(base17 + k * 2048u), out.get_noc_addr(i * 16u + k), 2048);
        }
        noc_async_write_barrier();
        window_wait_ge(box + 19u * 16u, 23u);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 18u * 16u) = 0u;
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 19u * 16u) = 0u;
        asm volatile("fence" ::: "memory");
        cb_pop_front(17, 16);
    }
}
