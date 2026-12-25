#include "v41_attention_products.hpp"
#include "v41_attention_slab.hpp"

// One program for all rows: independent per-head SFPU rotations and 32-time
// K panels. Each task reads 32 segments (no RISC copy/tile permutation),
// the unpacker tilizes them and the writer scatters to retained worker L1.
void kernel_main() {
    constexpr uint32_t width = RAPIDTT_PANEL_TILES, parts = 16/width;
    constexpr uint32_t line = width*128;
    static_assert(RAPIDTT_TP && RAPIDTT_KVFMT && (width == 4 || width == 8));
    static_assert(MEM_ZEROS_SIZE >= 512);
    const auto coeff = graph_mem(1, 512);
    const uint32_t table = graph_arg(4+(dsa_l1::parts > 1));
    invalidate_l1_cache();
    const auto window = graph_mem(2, 2048);
    const uint32_t l1 = graph_arg(3);
    const uint32_t raw = dsa_l1::parts > 1 ? graph_arg(4)*dsa_l1::part : 0;     // the first query of this part
    const uint32_t batch = graph_tasks()/(16+parts*RAPIDTT_PANEL_GROUPS);
    for (uint32_t task = graph_first(); task < graph_tasks(); task += graph_stride()) {
        const bool rotate = task < batch*16;
        const uint32_t t = task - batch*16;
        // Time-major enumeration balances even the first partially live
        // panels across *all* physical rows, not just the first one.
        const uint32_t r = rotate ? task/16 : t/parts%batch;
        const uint32_t panel = t/parts/batch, first = panel*32, col = t%parts*width;
        if constexpr (!GRAPH_SIDE) {
            cb_reserve_back(8, 1);
            cb_reserve_back(9, 1);
            const uint32_t meta = get_write_ptr(8);
            auto* hdr = reinterpret_cast<volatile uint32_t*>(meta);
            auto* type = reinterpret_cast<volatile uint32_t*>(get_write_ptr(9));
            if (rotate) {
                cb_reserve_back(0, 1);
                const uint32_t dst = get_write_ptr(0);
                noc_async_read(coeff.get_noc_addr(r), dst, 512);
                noc_async_read(dsa_l1::tile(l1, dsa_l1::raw, raw+task), dst+512, 2048);
                hdr[0] = 1;
                type[0] = 1;
            } else {
                const auto* row = reinterpret_cast<const volatile uint32_t*>(table+64*r);
#ifdef RAPIDTT_SLOT_CONTEXT
                const tiled::View view(row, RAPIDTT_SLOTS);
                const bool live = first < view.n && view.pos < RAPIDTT_SLOT_CONTEXT;
#else
                const tiled::View view(row, 1);
                const bool live = first < view.n;
#endif
                hdr[0] = live;
                type[0] = live ? 2 : 0;
                if (!live) {
                    settle(get_write_ptr(9));
                    cb_push_back(8, 1);
                    cb_push_back(9, 1);
                    continue;
                }
                cb_reserve_back(1, width);
                const uint32_t dst = get_write_ptr(1);
                for (uint32_t j = 0; j < 32; ++j) {
                    const uint32_t i = first+j, row = dst+j*line;
                    if (i < view.local) {
                        // The last entry of the window is the row itself, at its position in the slot. The others end at lpos-1, before its position in the
                        // text. Without a hole both are (pos+1-local+i) % 160.
                        const uint32_t at = i+1 == view.local ? view.pos : view.lpos+1-view.local+i;
#ifdef RAPIDTT_SLOT_CONTEXT
                        const uint32_t page = view.slot*160 + at%160;
#else
                        const uint32_t page = at%160;
#endif
                        noc_async_read(window.get_noc_addr(page, col*128), row, line);
#if RAPIDTT_ATTN_PREFIX
                    } else if (i < view.n) {
                        // kvdec already substituted zero for any invalid ID.
                        noc_async_read(dsa_l1::tile(l1, dsa_l1::decoded, r*512+i-view.local)+col*128, row, line);
#endif
                    } else {
                        for (uint32_t off = 0; off < line; off += 512)
                            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), row+off, 512);
                    }
                }
            }
            settle(get_write_ptr(9));
            cb_push_back(8, 1);
            cb_push_back(9, 1);
            noc_async_read_barrier();
            if (rotate) cb_push_back(0, 1);
            else cb_push_back(1, width);
        } else {
            cb_wait_front(8, 1);
            const uint32_t live = *reinterpret_cast<const volatile uint32_t*>(get_read_ptr(8));
            cb_pop_front(8, 1);
            if (!live) continue;
            if (rotate) {
                cb_wait_front(16, 1);
                const uint32_t src = get_read_ptr(16);
                for (uint32_t k = 0; k < 16; ++k) {
                    const auto dst = dsa_l1::tile(l1, dsa_l1::q, r*16+k) + task%16*64;
                    noc_async_write(src+512+k*128, dst, 64);
                    noc_async_write(src+576+k*128, dst+1024, 64);
                }
                noc_async_write_barrier();
                cb_pop_front(16, 1);
            } else {
                cb_wait_front(17, width);
                const uint32_t src = get_read_ptr(17);
                for (uint32_t k = 0; k < width; ++k)
                    noc_async_write(src+4096*k, dsa_l1::keys(l1, r*20+panel, col+k), 4096);
                noc_async_write_barrier();
                cb_pop_front(17, width);
            }
        }
    }
}
