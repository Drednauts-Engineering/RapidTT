#include "v41_graph.hpp"
#include "v41_expert_router_row.hpp"
#ifndef __riscv
#ifndef noc_async_read_one_packet
#define noc_async_read_one_packet noc_async_read
#endif
#ifndef noc_async_write_one_packet
#define noc_async_write_one_packet noc_async_write
#endif
#endif

#ifndef VEC_TAILS
#define VEC_TAILS 6                         // the cores that select, if the product is in this launch: v41_fpu_products_io.cpp
#endif

void kernel_main() {
    using namespace hwroute;
#ifndef MIRROR_VEC_TAIL
    const auto logits = graph_mem(0, experts*4);
#endif
    const auto bias = graph_mem(1, experts*4);
    const auto dst = graph_mem(2, packet*4);
#ifdef HW_ROUTE_DEAD
    // The chunked prefill. Tensor 3 = this card's control rows: word 1 is the slot, and word 5 says that the row is an
    // image's. The router ranks the experts of those with another bias, tensor 4.
    const auto control = graph_mem(3, 1024), image_bias = graph_mem(4, experts*4);
#endif
    for (uint32_t row = graph_first(); row < graph_tasks(); row += graph_stride()) {
        if constexpr (GRAPH_SIDE == 0) {
            cb_reserve_back(0, 1);
            const uint32_t addr = get_write_ptr(0);
#ifdef HW_ROUTE_DEAD
            // Behind the bias: the selection writes these words of the tile before it reads them.
            const uint32_t meta = addr+(weights+experts)*4;
            noc_async_read_one_packet(control.get_noc_addr(row), meta, 64);
            noc_async_read_barrier();
            invalidate_l1_cache();
            const bool image = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta)[5];
            noc_async_read_one_packet((image ? image_bias : bias).get_noc_addr(0), addr+weights*4, experts*4);
#else
            noc_async_read_one_packet(bias.get_noc_addr(0), addr+weights*4, experts*4);
#endif
#ifdef MIRROR_VEC_TAIL
            const uint32_t scratch = graph_arg(3);
            auto* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch+8320+row/VEC_TAILS*16);
            noc_semaphore_wait(flag, 24);
            noc_semaphore_set(flag, 0);
            noc_async_read_one_packet(get_noc_addr(scratch+row/VEC_TAILS*experts*4), addr, experts*4);
#else
            noc_async_read_one_packet(logits.get_noc_addr(row), addr, experts*4);
#endif
            noc_async_read_barrier();
            cb_push_back(0, 1);
        } else {
#ifdef HW_ROUTE_DEAD
            // Chunks that are not full: a row whose slot is not valid (control word 1 != 0) has no token. Route word 13 says so. Then its experts get no jobs,
            // and their sum leaves them out. CB24 = 128 B of scratch.
            static_assert(2*top+1 == 13);
            const uint32_t slot = (get_write_ptr(24)+63)&~63u;
            noc_async_read(control.get_noc_addr(row), slot, 64);
#endif
            cb_wait_front(16, 1);
            const uint32_t addr = get_read_ptr(16);
            auto* tile = reinterpret_cast<uint32_t*>(addr);
            auto* out = tile+staging;
            const uint32_t bad = tile[first_word(status_vec)];
            if (bad != 0) {
                for (int i = 0; i < 2*top; ++i) out[i] = 0;
            } else {
                // Read top winning expert IDs from packed vectors 0..top-1 and
                // sort ascending (6-element insertion sort on BRISC, ~15 cycles).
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
                    out[top+i] = tile[weights+ids[i]];
                }
            }
            out[2*top] = bad;
            for (int i = 2*top+1; i < packet; ++i) out[i] = 0;
#ifdef HW_ROUTE_DEAD
#ifndef HW_ROUTE_SLOTS
#define HW_ROUTE_SLOTS 1u
#endif
            noc_async_read_barrier();
            invalidate_l1_cache();
            out[2*top+1] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot)[1] >= HW_ROUTE_SLOTS;
#endif
            noc_async_write_one_packet(addr+staging*4, dst.get_noc_addr(row), packet*4);
            noc_async_write_barrier();
            cb_pop_front(16, 1);
        }
    }
}
