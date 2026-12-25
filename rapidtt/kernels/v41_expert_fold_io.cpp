#include "v41_graph.hpp"
#include "v41_expert_fold.hpp"

void kernel_main() {
    using namespace expert_fold;
    constexpr uint32_t output = 4+owner;
    const auto route = graph_mem(0, 128);
    const auto map0 = graph_mem(1, 64);
    const auto packet = graph_mem(2, pitch);
    const auto y0 = graph_mem(3, width*4);
#ifdef RAPIDTT_REPLY_PAGES
    constexpr uint32_t reply_pitch = pitch;
#else
    constexpr uint32_t reply_pitch = width*4;
#endif
    constexpr uint32_t dst_pitch = owner ? width*4 : reply_pitch;
    const auto dst = graph_mem(output, dst_pitch);
    const uint32_t rank = graph_arg(output+1), limit = graph_arg(output+2)*slots;
    auto fetch_remote = [&](uint32_t row, uint32_t col, uint32_t dst_l1) {
        if constexpr (reply_pitch == pitch)
            fetch_paged(graph_mem(4, reply_pitch), row*(width*4/pitch), col*4, dst_l1);
        else
            noc_async_read_one_packet(graph_mem(4, reply_pitch).get_noc_addr(row, col*4), dst_l1, bytes);
    };
    auto write_dst = [&](uint32_t row, uint32_t col, uint32_t src_l1) {
        if constexpr (dst_pitch == pitch)
            write_paged(dst, row*(width*4/pitch), col*4, src_l1);
        else
            noc_async_write_one_packet(src_l1, dst.get_noc_addr(row, col*4), bytes);
    };
#ifdef RAPIDTT_COMBINE_DUAL
    auto fetch_other = [&](uint32_t row, uint32_t arg, uint32_t col, uint32_t dst_l1) {
#ifdef EP_TERMS
        noc_async_read_one_packet(graph_mem(4,width*4).get_noc_addr(arg, col*4), dst_l1, bytes);
#else
        fetch_packet(packet, row, arg, col, dst_l1);
#endif
    };
    if constexpr (!GRAPH_SIDE) {
        for (uint32_t t = graph_first(); t < graph_tasks(); t += graph_stride()) {
            const uint32_t row = t/strips, col = t%strips*lanes;
            cb_reserve_back(0, tiles);
            const uint32_t base = get_write_ptr(0), meta = base+meta_at*4;
            auto* ids = reinterpret_cast<volatile uint32_t*>(meta);
            const auto* index0 = ids+16;
            const auto* index1 = ids+32;
            noc_async_read_one_packet(route.get_noc_addr(row), meta, 64);
            noc_async_read_one_packet(map0.get_noc_addr(row), meta+64, 64);
#ifdef EP_TERMS
            noc_async_read_one_packet(graph_mem(EP_TERMS,64).get_noc_addr(row), meta+128, 64);
#elif defined(EP_SOLO)
            for (uint32_t s = 0; s < slots; ++s) ids[32+s] = missing;
#else
            noc_async_read_one_packet(packet.get_noc_addr(0, row*64), meta+128, 64);
#endif
            noc_async_read_barrier();

            // Build the BRISC plan and push CB2 first so BRISC wakes immediately,
            // and balance odd peer counts 50/50 across NoC0/NoC1 via (count + t) & 1.
            uint32_t count = ids[12] ? missing : 0;
            uint32_t odd_n = 0, odd_kind[3], odd_arg[3];
            uint32_t nc_n = 0, nc_kind[4], nc_arg[4];
            uint32_t remote_slot = missing;
            bool nc_remote = false;
            uint32_t nc_remote_slot = missing;
#ifdef EP_BOTH
            uint32_t terms = 0;         // of the first shard. Those of the other one follow
            for (uint32_t i = 0; i < 2*slots && count != missing; ++i) {
                if (i == slots) terms = count;
                const uint32_t s = i % slots, shard = rank ^ (i >= slots);
#else
            for (uint32_t s = 0; s < slots && count != missing; ++s) {
                const uint32_t shard = rank;
#endif
                const uint32_t id = ids[s];
                if (id >= 384) {
                    count = missing;
                    break;
                }
                if ((id & 1) != shard) continue;
                const uint32_t a = index0[s], b = index1[s];
                const bool first = a != missing;
                if ((first && b != missing) || (first ? a : b) >= limit) {
                    count = missing;
                    break;
                }
#ifdef EP_TERMS
                const uint32_t arg = first ? a : b;         // expert-major on both hubs
#else
                const uint32_t arg = first ? a : s;         // route order in the leaf's packet
#endif
                const bool brisc_slot = (owner && dual) ? (count == 3u || count == 5u)
                                      : owner ? ((count & 1u) != 0)
                                      : (((count + t) & 1u) != 0);
                if (!brisc_slot) {
                    nc_kind[nc_n] = (first ? 1u : 0u) | (count << 1);
                    nc_arg[nc_n] = arg;
                    ++nc_n;
                } else {
                    odd_kind[odd_n] = (first ? 1u : 0u) | (count << 1);
                    odd_arg[odd_n] = arg;
                    ++odd_n;
                }
                ++count;
            }
            if (count == missing) {
                odd_n = 0;
                nc_n = 0;
            } else if constexpr (owner && !dual && !both) {
                if (count < slots) {
                    if ((count & 1u) == 0) {
                        nc_remote = true;
                        nc_remote_slot = count;
                    } else {
                        remote_slot = count;
                    }
                    ++count;
                }
            }
            cb_reserve_back(2, 1);
            auto* plan = reinterpret_cast<volatile uint32_t*>(get_write_ptr(2));
            plan[0] = odd_n;
            plan[1] = remote_slot;
            for (uint32_t j = 0; j < odd_n; ++j) {
                plan[2 + 2*j] = odd_kind[j];
                plan[3 + 2*j] = odd_arg[j];
            }
            cb_push_back(2, 1);
            bool issued = false;
            for (uint32_t j = 0; j < nc_n; ++j) {
                const uint32_t packed = nc_kind[j];
                const uint32_t kind = packed & 1u, slot = packed >> 1;
                const uint32_t arg = nc_arg[j];
                if (kind) noc_async_read_one_packet(y0.get_noc_addr(arg, col*4), base+slot*bytes, bytes);
                else fetch_other(row, arg, col, base+slot*bytes);
                issued = true;
            }
            if constexpr (owner && !dual) {
                if (nc_remote) {
                    fetch_remote(row, col, base+nc_remote_slot*bytes);
                    issued = true;
                }
            }
            if (issued) noc_async_read_barrier();
            ids[0] = count;
#ifdef EP_BOTH
            ids[1] = terms;
#endif
            cb_push_back(0, tiles);
        }
    } else {
        auto prime = [&](uint32_t t) {
            const uint32_t row = t/strips, col = t%strips*lanes;
            cb_reserve_back(1, tiles);
            const uint32_t base = get_write_ptr(1);
            bool issued = false;
            if constexpr (common) {
#ifdef EP_SOLO
                noc_async_read_one_packet(graph_mem(2, width*4).get_noc_addr(row, col*4), base+slots*bytes, bytes);
#else
                fetch_packet(packet, row, slots, col, base+slots*bytes);
#endif
                issued = true;
            }
            if constexpr (owner && dual) {
                fetch_remote(row, col, base+(slots+1)*bytes);
                issued = true;
            }
            cb_wait_front(2, 1);
            const auto* plan = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(2));
            const uint32_t odd_n = plan[0];
            const uint32_t remote_slot = plan[1];
            for (uint32_t j = 0; j < odd_n; ++j) {
                const uint32_t packed = plan[2 + 2*j];
                const uint32_t kind = packed & 1u, slot = packed >> 1;
                const uint32_t arg = plan[3 + 2*j];
                if (kind) noc_async_read_one_packet(y0.get_noc_addr(arg, col*4), base+slot*bytes, bytes);
                else fetch_other(row, arg, col, base+slot*bytes);
                issued = true;
            }
            if constexpr (owner && !dual) {
                if (remote_slot != missing) {
                    fetch_remote(row, col, base+remote_slot*bytes);
                    issued = true;
                }
            }
            cb_pop_front(2, 1);
            if (issued) noc_async_read_barrier();
            cb_push_back(1, tiles);
        };
        auto drain = [&](uint32_t t) {
            const uint32_t row = t/strips, col = t%strips*lanes;
            cb_wait_front(16, 1);
            write_dst(row, col, get_read_ptr(16));
            noc_async_write_barrier();
            cb_pop_front(16, 1);
        };
        const uint32_t first = graph_first(), total = graph_tasks(), stride = graph_stride();
        if (first < total) {
            prime(first);
            for (uint32_t t = first; t < total; t += stride) {
                const uint32_t next = t + stride;
                if (next < total) prime(next);
                drain(t);
            }
        }
    }
#else
    for (uint32_t t = graph_first(); t < graph_tasks(); t += graph_stride()) {
        const uint32_t row = t/strips, col = t%strips*lanes;
        if constexpr (!GRAPH_SIDE) {
            cb_reserve_back(0, tiles);
            const uint32_t base = get_write_ptr(0), meta = base+meta_at*4;
            auto* ids = reinterpret_cast<volatile uint32_t*>(meta);
            const auto* index0 = ids+16;
            const auto* index1 = ids+32;
            noc_async_read(route.get_noc_addr(row), meta, 64);
            noc_async_read(map0.get_noc_addr(row), meta+64, 64);
            noc_async_read(packet.get_noc_addr(0, row*64), meta+128, 64);
            if constexpr (common)
                fetch_packet(packet, row, slots, col, base+slots*bytes);
            noc_async_read_barrier();

            uint32_t count = ids[12] ? missing : 0;
            for (uint32_t s = 0; s < slots && count != missing; ++s) {
                const uint32_t id = ids[s];
                if (id >= 384) {
                    count = missing;
                    break;
                }
                if ((id & 1) != rank) continue;
                const uint32_t a = index0[s], b = index1[s];
                const bool first = a != missing;
                if ((first && b != missing) || (first ? a : b) >= limit) {
                    count = missing;
                    break;
                }
                if (first) noc_async_read(y0.get_noc_addr(a, col*4), base+count*bytes, bytes);
                else fetch_packet(packet, row, s, col, base+count*bytes);
                ++count;
            }
            if (owner && count != missing && (dual || count < slots)) {
                fetch_remote(row, col, base+(dual ? slots+1 : count)*bytes);
                if constexpr (!dual) ++count;
            }
            noc_async_read_barrier();
            ids[0] = count;
            cb_push_back(0, tiles);
        } else {
            cb_wait_front(16, 1);
            write_dst(row, col, get_read_ptr(16));
            noc_async_write_barrier();
            cb_pop_front(16, 1);
        }
    }
#endif
}
