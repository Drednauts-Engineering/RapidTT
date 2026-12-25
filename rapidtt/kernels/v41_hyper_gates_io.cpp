#include "v41_graph.hpp"
#include "v41_hyper_gates.hpp"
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

void kernel_main() {
    using namespace hyper_gates;
    const auto gates = graph_mem(3, gate_words*4);
    for (uint32_t row = graph_first(); row < graph_tasks(); row += graph_stride()) {
        if constexpr (!GRAPH_SIDE) {
#if defined(HC_SQ_FWD) && defined(MIRROR_VEC_TAIL)
            // Zero DRAM H reads. Receive 20 exact 128-byte sum(H^2) vectors from helpers 40..59 in scratch+128.
            cb_reserve_back(0, 1);
            auto* tile = reinterpret_cast<volatile uint32_t*>(get_write_ptr(0));
            auto* bias = tile + scratch + gate_words;
            auto* scale = bias + gate_words;
            noc_async_read_one_packet(graph_mem(2, gate_words*4).get_noc_addr(0), (uint32_t)bias, gate_words*4);
            noc_async_read_one_packet(graph_mem(1, 64).get_noc_addr(0), (uint32_t)scale, 64);
            noc_async_read_barrier();

            uint32_t b_loc[24], s_loc[3];
            for (uint32_t k = 0; k < 24; ++k) b_loc[k] = bias[k];
            for (uint32_t k = 0; k < 3; ++k) s_loc[k] = scale[k];
            for (uint32_t r = 0; r < streams; ++r) {
                for (uint32_t k = 0; k < 8; ++k) {
                    const uint32_t i = even(r, k), j = 8+streams*r+k%streams;
                    tile[bias_at+i] = b_loc[k];
                    tile[bias_at+i+1] = b_loc[j];
                    tile[scale_at+i] = s_loc[k/streams];
                    tile[scale_at+i+1] = s_loc[2];
                }
            }

            // Wait for all 20 tile-exact 256 B vector pairs (flag at scratch+8336) and DMA 5 KB straight into CB1.
            auto* flag_sq = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(graph_arg(4) + 8336);
            noc_semaphore_wait(flag_sq, tiles);
            noc_semaphore_set(flag_sq, 0);
            cb_reserve_back(1, 2);
            noc_async_read_one_packet(get_noc_addr(graph_arg(4) + 128), get_write_ptr(1), tiles * 256u);
            noc_async_read_barrier();
            cb_push_back(1, 2);

            // Wait for reducer logits (flag at scratch+8320) and push CB0.
            auto* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(graph_arg(4) + 8320);
            noc_semaphore_wait(flag, 2);
            noc_semaphore_set(flag, 0);
            invalidate_l1_cache();
            const auto* src_lg = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(graph_arg(4));
            uint32_t lg[24];
            for (uint32_t k = 0; k < 24; ++k) lg[k] = src_lg[k];
            for (uint32_t r = 0; r < streams; ++r) {
                for (uint32_t k = 0; k < 8; ++k) {
                    const uint32_t i = even(r, k), j = 8+streams*r+k%streams;
                    tile[i] = lg[k];
                    tile[i+1] = lg[j];
                }
            }
            cb_push_back(0, 1);
#elif defined(VEC_PUSH)
            // Issue both H bursts (trid=1,2) and bias/scale (trid=3) upfront with zero serial barriers.
            const auto state = graph_mem(0, width*4);
            cb_reserve_back(0, 1);
            auto* tile = reinterpret_cast<volatile uint32_t*>(get_write_ptr(0));
            auto* logits_buf = tile+scratch;
            auto* bias = logits_buf+gate_words;
            auto* scale = bias+gate_words;
#ifdef RAPIDTT_HC_BURST
            constexpr uint32_t burst = RAPIDTT_HC_BURST;
            static_assert(tiles%burst == 0);
#ifdef RAPIDTT_HC_DUAL
            static_assert(tiles == 4*burst);
            cb_reserve_back(1, 2*burst);
            const uint32_t b1 = get_write_ptr(1);
            noc_async_read_set_trid(1);
            noc_async_read(state.get_noc_addr(row, 0), b1, burst*tile_words*4);
            noc_async_read_set_trid(2);
            noc_async_read(state.get_noc_addr(row, 2*burst*tile_words*4), b1+burst*tile_words*4, burst*tile_words*4);
            noc_async_read_set_trid(3);
            noc_async_read_one_packet(graph_mem(2, gate_words*4).get_noc_addr(0), (uint32_t)bias, gate_words*4);
            noc_async_read_one_packet(graph_mem(1, 64).get_noc_addr(0), (uint32_t)scale, 64);

            noc_async_read_barrier_with_trid(1);
            cb_push_back(1, burst);
            noc_async_read_barrier_with_trid(2);
            cb_push_back(1, burst);
            noc_async_read_barrier_with_trid(3);
            noc_async_read_set_trid(0);
#else
            for (uint32_t t = 0; t < tiles; t += burst) {
                cb_reserve_back(1, burst);
                noc_async_read(state.get_noc_addr(row, t*tile_words*4), get_write_ptr(1), burst*tile_words*4);
                noc_async_read_barrier();
                cb_push_back(1, burst);
            }
            noc_async_read_one_packet(graph_mem(2, gate_words*4).get_noc_addr(0), (uint32_t)bias, gate_words*4);
            noc_async_read_one_packet(graph_mem(1, 64).get_noc_addr(0), (uint32_t)scale, 64);
            noc_async_read_barrier();
#endif
#else
            noc_async_read_one_packet(graph_mem(2, gate_words*4).get_noc_addr(0), (uint32_t)bias, gate_words*4);
            noc_async_read_one_packet(graph_mem(1, 64).get_noc_addr(0), (uint32_t)scale, 64);
            noc_async_read_barrier();
#endif
            // Pre-populate bias & scale into CB0 while waiting for reducer logits.
            uint32_t b_loc[24], s_loc[3];
            for (uint32_t k = 0; k < 24; ++k) b_loc[k] = bias[k];
            for (uint32_t k = 0; k < 3; ++k) s_loc[k] = scale[k];
            for (uint32_t r = 0; r < streams; ++r) {
                for (uint32_t k = 0; k < 8; ++k) {
                    const uint32_t i = even(r, k), j = 8+streams*r+k%streams;
                    tile[bias_at+i] = b_loc[k];
                    tile[bias_at+i+1] = b_loc[j];
                    tile[scale_at+i] = s_loc[k/streams];
                    tile[scale_at+i+1] = s_loc[2];
                }
            }
#ifdef MIRROR_VEC_TAIL
            auto* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(graph_arg(4)+8320);
            noc_semaphore_wait(flag, 2);
            noc_semaphore_set(flag, 0);
            invalidate_l1_cache();
            const auto* src_lg = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(graph_arg(4));
            uint32_t lg[24];
            for (uint32_t k = 0; k < 24; ++k) lg[k] = src_lg[k];
            for (uint32_t r = 0; r < streams; ++r) {
                for (uint32_t k = 0; k < 8; ++k) {
                    const uint32_t i = even(r, k), j = 8+streams*r+k%streams;
                    tile[i] = lg[k];
                    tile[i+1] = lg[j];
                }
            }
#else
            noc_async_read(gates.get_noc_addr(row), (uint32_t)logits_buf, gate_words*4);
            noc_async_read_barrier();
            for (uint32_t r = 0; r < streams; ++r) {
                for (uint32_t k = 0; k < 8; ++k) {
                    const uint32_t i = even(r, k), j = 8+streams*r+k%streams;
                    tile[i] = logits_buf[k];
                    tile[i+1] = logits_buf[j];
                }
            }
#endif
            cb_push_back(0, 1);
#else
            cb_reserve_back(0, 1);
            auto* tile = reinterpret_cast<volatile uint32_t*>(get_write_ptr(0));
            auto* logits = tile+scratch;
            auto* bias = logits+gate_words;
            auto* scale = bias+gate_words;
#ifdef MIRROR_VEC_TAIL
            auto* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(graph_arg(4)+8320);
            noc_semaphore_wait(flag, 2);
            noc_semaphore_set(flag, 0);
            noc_async_read(get_noc_addr(graph_arg(4)), (uint32_t)logits, gate_words*4);
#else
            noc_async_read(gates.get_noc_addr(row), (uint32_t)logits, gate_words*4);
#endif
            noc_async_read_one_packet(graph_mem(2, gate_words*4).get_noc_addr(0), (uint32_t)bias, gate_words*4);
            noc_async_read_one_packet(graph_mem(1, 64).get_noc_addr(0), (uint32_t)scale, 64);
            noc_async_read_barrier();
            for (uint32_t r = 0; r < streams; ++r) {
                for (uint32_t k = 0; k < 8; ++k) {
                    const uint32_t i = even(r, k), j = 8+streams*r+k%streams;
                    tile[i] = logits[k];
                    tile[i+1] = logits[j];
                    tile[bias_at+i] = bias[k];
                    tile[bias_at+i+1] = bias[j];
                    tile[scale_at+i] = scale[k/streams];
                    tile[scale_at+i+1] = scale[2];
                }
            }
            cb_push_back(0, 1);

            const auto state = graph_mem(0, width*4);
#ifdef RAPIDTT_HC_BURST
            constexpr uint32_t burst = RAPIDTT_HC_BURST;
            static_assert(tiles%burst == 0);
#ifdef RAPIDTT_HC_DUAL
            cb_reserve_back(1, 2*burst);
            const uint32_t b1 = get_write_ptr(1);
            noc_async_read_set_trid(1);
            noc_async_read(state.get_noc_addr(row, 0), b1, burst*tile_words*4);
            noc_async_read_set_trid(2);
            noc_async_read(state.get_noc_addr(row, 2*burst*tile_words*4), b1+burst*tile_words*4, burst*tile_words*4);
            noc_async_read_barrier_with_trid(1);
            cb_push_back(1, burst);
            noc_async_read_barrier_with_trid(2);
            noc_async_read_set_trid(0);
            cb_push_back(1, burst);
#else
            for (uint32_t t = 0; t < tiles; t += burst) {
                cb_reserve_back(1, burst);
                noc_async_read(state.get_noc_addr(row, t*tile_words*4), get_write_ptr(1), burst*tile_words*4);
                noc_async_read_barrier();
                cb_push_back(1, burst);
            }
#endif
#else
            for (uint32_t t = 0; t < tiles; ++t) {
                cb_reserve_back(0, 1);
                noc_async_read(state.get_noc_addr(row, t*tile_words*4), get_write_ptr(0), tile_words*4);
                noc_async_read_barrier();
                cb_push_back(0, 1);
            }
#endif
#endif
        } else {
#if defined(RAPIDTT_HC_BURST) && defined(RAPIDTT_HC_DUAL)
            const auto state = graph_mem(0, width*4);
            constexpr uint32_t burst = RAPIDTT_HC_BURST;
            cb_reserve_back(2, 2*burst);
            const uint32_t b2 = get_write_ptr(2);
            noc_async_read_set_trid(1);
            noc_async_read(state.get_noc_addr(row, burst*tile_words*4), b2, burst*tile_words*4);
            noc_async_read_set_trid(2);
            noc_async_read(state.get_noc_addr(row, 3*burst*tile_words*4), b2+burst*tile_words*4, burst*tile_words*4);
            noc_async_read_barrier_with_trid(1);
            cb_push_back(2, burst);
            noc_async_read_barrier_with_trid(2);
            noc_async_read_set_trid(0);
            cb_push_back(2, burst);
#endif
            cb_wait_front(16, 1);
            auto* tile = reinterpret_cast<volatile uint32_t*>(get_read_ptr(16));
            auto* out = tile+scratch;
            for (uint32_t k = 0; k < 8; ++k) out[k] = tile[even(0, k)];
            for (uint32_t r = 0; r < streams; ++r)
                for (uint32_t k = 0; k < streams; ++k)
                    out[8+streams*r+k] = tile[even(r, k)+1];
            for (uint32_t k = 24; k < gate_words; ++k) out[k] = 0;
            noc_async_write_one_packet((uint32_t)out, gates.get_noc_addr(row), gate_words*4);
            noc_async_write_barrier();
            cb_pop_front(16, 1);
        }
    }
}
