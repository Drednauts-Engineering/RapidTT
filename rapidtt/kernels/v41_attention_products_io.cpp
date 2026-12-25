#include "v41_attention_products.hpp"
#ifdef RAPIDTT_ATT_L1
#include "v41_attention_slab.hpp"
#endif

void kernel_main() {
    constexpr bool qk = RAPIDTT_TILED_QK;
    constexpr uint32_t columns = qk ? tiled::chunks : 16;
    constexpr uint32_t depth = qk ? 16 : tiled::chunks;
    constexpr uint32_t a_pitch = qk ? 16 : tiled::pitch;
    constexpr uint32_t dst_pitch = qk ? tiled::pitch : 16;
    const auto ctrl = graph_mem(0, 1024);
#ifdef RAPIDTT_TP
    constexpr uint32_t bytes = 2048;  // M16: Q, P and PV have only two faces
#else
    constexpr uint32_t bytes = 4096;
#endif
#ifdef RAPIDTT_ATT_L1
    const uint32_t slab = graph_arg(1), slots = graph_arg(2);
    static_assert(bytes == 2048);
#else
    const auto a = graph_mem(1, bytes);
    const auto kv = graph_mem(2, 4096);
    const auto dst = graph_mem(3, bytes);
    const uint32_t slots = graph_arg(4);
#endif
    for (uint32_t task = graph_first(); task < graph_tasks(); task += graph_stride()) {
        const uint32_t group = task/columns, col = task%columns;
        if constexpr (GRAPH_SIDE == 0) {
            // One header per task, including invisible QK chunks. Both consumers
            // must release the shared line before the reader may touch it again.
#ifdef RAPIDTT_TILED_DRAFT
            constexpr uint32_t r = 0;  // All groups use the same prefix length and KV pages.
#elif defined(RAPIDTT_TP)
            const uint32_t r = group;  // One local 16-head tile group per physical row.
#else
            const uint32_t r = group/2;
#endif
            cb_reserve_back(8, 1);
            cb_reserve_back(9, 1);
            const uint32_t addr = get_write_ptr(9);
            noc_async_read(ctrl.get_noc_addr(r), addr, 64);
            noc_async_read_barrier();
            auto* info = reinterpret_cast<volatile uint32_t*>(addr);
            const uint32_t tiles = tiled::View(info, slots).tiles();
            const uint32_t live = qk ? (col < tiles ? 16 : 0) : tiles;
            info[0] = live;
            settle(addr);
            cb_push_back(8, 1);
            cb_push_back(9, 1);
            if (!live) continue;

            // Q[heads,D] @ KV[time,D]^T or P[heads,time] @ KV[time,D].
            // For PV, stride down the *same* gathered pages by 16 tiles.
            cb_reserve_back(0, depth);
#ifdef RAPIDTT_ATT_L1
            // Both movers are readers: short M16 tiles on one, the KV on
            // the other. The writer publishes CB1 before waiting for PACK.
            const uint32_t x = get_write_ptr(0);
            // Do not send every concurrent column in a row to the same
            // Q/P shard at the same instant. Rotate the issue order only;
            // UNPACK still walks contiguous slots starting at K=0.
            const uint32_t start = qk ? (col&15) : col%live;
            for (uint32_t j = 0; j < live; ++j) {
                const uint32_t k = j+start < live ? j+start : j+start-live;
                const auto tile = dsa_l1::tile(slab, qk ? dsa_l1::q : dsa_l1::p, group*a_pitch+k);
                noc_async_read(tile, x+k*bytes, bytes);
            }
            noc_async_read_barrier();
            cb_push_back(0, depth);
#else
            cb_reserve_back(1, depth);
            const uint32_t x = get_write_ptr(0), y = get_write_ptr(1);
            for (uint32_t k = 0; k < live; ++k) {
                const uint32_t page = r*tiled::pitch*16+(qk ? col*16+k : k*16+col);
                noc_async_read(a.get_noc_addr(group*a_pitch+k), x+k*bytes, bytes);
                noc_async_read(kv.get_noc_addr(page), y+k*4096, 4096);
                if ((k+1)%8 == 0) noc_async_read_barrier();
            }
            noc_async_read_barrier();
            cb_push_back(0, depth);
            cb_push_back(1, depth);
#endif
        } else {
            cb_wait_front(8, 1);
            const uint32_t live = *reinterpret_cast<const volatile uint32_t*>(get_read_ptr(8));
            cb_pop_front(8, 1);
            if (!live) continue;
#ifdef RAPIDTT_ATT_L1
            cb_reserve_back(1, depth);
            const uint32_t y = get_write_ptr(1);
            for (uint32_t k = 0; k < live; ++k) {
                const auto kv = dsa_l1::keys(slab, group*tiled::pitch+(qk ? col : k), qk ? k : col);
                noc_async_read(kv, y+k*4096, 4096);
            }
            noc_async_read_barrier();
            cb_push_back(1, depth);
            const auto output = dsa_l1::tile(slab, qk ? dsa_l1::p : dsa_l1::pv, group*dst_pitch+col);
#else
            const auto output = dst.get_noc_addr(group*dst_pitch+col);
#endif
            cb_wait_front(16, 1);
            noc_async_write(get_read_ptr(16), output, bytes);
            noc_async_write_barrier();
            cb_pop_front(16, 1);
        }
    }
}
