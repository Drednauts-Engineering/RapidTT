#include "v41_graph.hpp"
#ifdef RAPIDTT_ATT_L1
#include "v41_attention_slab.hpp"
#endif
#include "v41_rope.hpp"

void kernel_main() {
    constexpr bool inverse = RAPIDTT_DSA_INVERSE;
#ifdef DRAFT_CARD
    constexpr uint32_t heads = 32;
#elif defined(RAPIDTT_TP)
    constexpr uint32_t heads = 16;
#else
    constexpr uint32_t heads = 64;
#endif
#if DRAFT_CARD == 1 && !RAPIDTT_DSA_INVERSE
    const auto aux = graph_mem(0, 2048);
#else
    const auto aux = graph_mem(0, inverse ? 1024 : dsa_row::coeffs*4);
#endif
    constexpr uint32_t m = heads < 32 ? heads : 32;
#ifdef RAPIDTT_ATT_L1
    static_assert(inverse && heads == 16);
    constexpr uint32_t batch_m = RAPIDTT_ATT_L1;
    const uint32_t slab = graph_arg(1);
    const uint32_t before = dsa_l1::parts > 1 ? graph_arg(4)*16 : 0;    // heads of other parts
    auto load = [&](uint32_t page, uint32_t off) { return dsa_l1::tile(slab, dsa_l1::pv, page)+off; };
#else
    const auto src = graph_mem(1, inverse ? m*128 : 34560*4);
    auto load = [&](uint32_t page, uint32_t off) { return src.get_noc_addr(page, off); };
#endif
    [[maybe_unused]] const auto dst = graph_mem(2, inverse ? 8192 : 2048);
    for (uint32_t task = graph_first(); task < graph_tasks(); task += graph_stride()) {
        const uint32_t r = task/heads;
        if constexpr (GRAPH_SIDE == 0) {
            cb_reserve_back(0, 1);
            const uint32_t p = get_write_ptr(0), x = p+dsa_row::coeffs*4;
            if constexpr (inverse) {
                cb_reserve_back(8, 1);
                noc_async_read(aux.get_noc_addr(r), get_write_ptr(8), 64);
                noc_async_read(aux.get_noc_addr(r, dsa_row::phase_offset), p+256, 256);
                // One aligned line per face, two faces per tile. Reassemble
                // the flat head in the unpack buffer without a second copy.
                const uint32_t line = task%m/16*2048+task%16*64;
                for (uint32_t i = 0; i < 16; ++i) {
                    const uint32_t page = task/m*16+i;
                    noc_async_read(load(page, line), x+i*128, 64);
                    noc_async_read(load(page, line+1024), x+i*128+64, 64);
                }
                noc_async_read_barrier();
                dsa_row::interleave(p);
                cb_push_back(8, 1);
            } else {
#if DRAFT_CARD == 1
                noc_async_read(aux.get_noc_addr(15+r/4,r%4*512),p,512);
#else
                noc_async_read(aux.get_noc_addr(r), p, dsa_row::coeffs*4);
#endif
                noc_async_read(load(r, task%heads*2048), x, 2048);
                noc_async_read_barrier();
            }
            cb_push_back(0, 1);
        } else {
            cb_wait_front(16, 1);
            const uint32_t p = get_read_ptr(16);
            if constexpr (inverse) {
                cb_wait_front(8, 1);
                const auto* meta = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(8));
                const bool valid = meta[0] < RAPIDTT_ATTN_CONTEXT && meta[1] < graph_arg(3);
                cb_pop_front(8, 1);
#ifdef RAPIDTT_ATT_L1
                const uint32_t batch = graph_tasks()/16;
                if (valid) for (uint32_t f = 0; f < 32; ++f) {
                    const uint32_t off = (((before+task%16)*32+f)*batch_m+r)*32;
                    const auto addr = dsa_l1::middle(slab, off);
                    noc_async_write(p+dsa_row::coeffs*2+f*32, addr, 32);
                    // Short traces always publish a whole, padded m-row tile.
                    if (batch < batch_m && r+1 == batch)
                        noc_async_write(MEM_ZEROS_BASE, addr+32, (batch_m-batch)*32);
                }
#else
                if (valid) noc_async_write(p+dsa_row::coeffs*2, dst.get_noc_addr(task/8, task%8*1024), 1024);
#endif
            } else {
                noc_async_write(p+dsa_row::coeffs*4, dst.get_noc_addr(task), 2048);
            }
            noc_async_write_barrier();
            cb_pop_front(16, 1);
        }
    }
}
