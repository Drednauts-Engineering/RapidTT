#ifdef RAPIDTT_TILED_FLY
#include "v41_attention_context.hpp"
#else
#include "v41_attention_products.hpp"
#endif

#ifdef RAPIDTT_ATT_L1
#include "v41_attention_slab.hpp"
#endif

void kernel_main() {
    constexpr uint32_t pages = 1 + RAPIDTT_TILED_CHUNKS/8;
#ifdef RAPIDTT_TILED_FLY
    const auto ctrl = graph_mem(0, 64);
#else
    const auto ctrl = graph_mem(0, 1024);
    const uint32_t slots = graph_arg(3);
#endif
#ifdef DRAFT_CARD
    constexpr uint32_t strips = 8, base = DRAFT_CARD*32*4;
#elif defined(RAPIDTT_TP)
    constexpr uint32_t strips = 4;
    const uint32_t base = graph_arg(4)*4;  // Sink weights are global, scores are local.
#else
    constexpr uint32_t strips = 16;
    constexpr uint32_t base = 0;
#endif
    const auto sinks = graph_mem(1, 256);
    constexpr uint32_t per = strips < 8 ? strips : 8;
#ifdef RAPIDTT_ATT_L1
    auto score = [](uint32_t i, uint32_t off) { return dsa_l1::tile(graph_arg(2), dsa_l1::p, i)+off; };
#else
    const auto scores = graph_mem(2, per*512);
    auto score = [&](uint32_t i, uint32_t off) { return scores.get_noc_addr(i, off); };
#endif
    for (uint32_t task = graph_first(); task < graph_tasks(); task += graph_stride()) {
        const uint32_t first = task/per*RAPIDTT_TILED_PITCH;
        const uint32_t offset = task%per/4*2048 + task%4*256;
        if constexpr (GRAPH_SIDE == 0) {
            cb_reserve_back(8, 1);
            cb_reserve_back(9, 1);
            const uint32_t a = get_write_ptr(8), b = get_write_ptr(9);
#if defined(RAPIDTT_TILED_DRAFT) || defined(RAPIDTT_TILED_FLY)
            noc_async_read(ctrl.get_noc_addr(0), a, 64);
#else
            noc_async_read(ctrl.get_noc_addr(task/strips), a, 64);
#endif
            noc_async_read(sinks.get_noc_addr(0, base+task%strips/4*64), b, 64);
            noc_async_read_barrier();
            auto* meta = reinterpret_cast<volatile uint32_t*>(a);
            auto* sink = reinterpret_cast<volatile uint32_t*>(b);
#ifdef RAPIDTT_TILED_FLY
            const fly::View view(meta);
#else
            const tiled::View view(meta, slots);
#endif
            if (view.n) {
                cb_reserve_back(0, pages);
                const uint32_t addr = get_write_ptr(0);
                for (uint32_t i = 0; i < view.tiles(); ++i) {
                    for (uint32_t f = 0; f < 2; ++f) {
                        noc_async_read(score(first+i, offset+f*1024),
                                       addr+(1+2*i+f)*256, 256);
                    }
                }
                auto* row = reinterpret_cast<uint32_t*>(addr);
                for (uint32_t h = 0; h < 4; ++h) {
                    const uint32_t value = sink[task%4*4+h];
                    for (uint32_t j = 0; j < 16; ++j) row[h*16+j] = value;
                }
                noc_async_read_barrier();
                cb_push_back(0, pages);
            }
            meta[0] = view.tiles();
            sink[0] = view.n;
            settle(b);
            cb_push_back(8, 1);
            cb_push_back(9, 1);
        } else {
            cb_wait_front(8, 1);
            const uint32_t live = *reinterpret_cast<const volatile uint32_t*>(get_read_ptr(8));
            cb_pop_front(8, 1);
            if (!live) continue;
            cb_wait_front(16, pages);
            const uint32_t addr = get_read_ptr(16);
            for (uint32_t i = 0; i < live; ++i) {
                for (uint32_t f = 0; f < 2; ++f) {
                    noc_async_write(addr+(1+2*i+f)*256,
                                    score(first+i, offset+f*1024), 256);
                }
            }
            noc_async_write_barrier();
            cb_pop_front(16, pages);
        }
    }
}
