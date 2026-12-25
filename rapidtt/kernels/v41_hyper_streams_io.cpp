#include "v41_graph.hpp"
#ifndef __riscv
#ifndef noc_async_read_set_trid
#define noc_async_read_set_trid(trid) ((void)(trid))
#endif
#ifndef noc_async_read_barrier_with_trid
#define noc_async_read_barrier_with_trid(trid) ((void)(trid), noc_async_read_barrier())
#endif
#endif
#ifdef HOT_GAMMA
#include "v41_l1_gammas.hpp"
#endif
#include "v41_hyper_streams.hpp"
#if defined(TURBO_STATE) || defined(TURBO_TILE_ROUTER) || defined(TURBO_TILE_A)
#include "internal/firmware_common.h"
#include "v41_hyper_slab.hpp"
#endif
#ifdef DRAFT_ROUTER
#include "internal/firmware_common.h"
#endif

namespace hyper_streams {
#ifdef EP_FOLD
template<class Src>
inline void fetch_ep_paged(const Src& src, uint32_t start, uint32_t offset, uint32_t dst) {
    const uint32_t page = start+offset/2048, off = offset%2048;
    const uint32_t n = 2048-off < mix_bytes ? 2048-off : mix_bytes;
    noc_async_read(src.get_noc_addr(page,off),dst,n);
    if (n<mix_bytes) noc_async_read(src.get_noc_addr(page+1),dst+n,mix_bytes-n);
}

// The sum of the experts, as expert_fold has it: EP_SOLO is the hub without a leaf, EP_BOTH the only rank.
inline void gather(uint32_t tile,uint32_t row,uint32_t offset) {
    [[maybe_unused]] const auto packet = graph_mem(6,2048);
    const uint32_t meta = tile+meta_at*4;
    const uint32_t rank = graph_arg(9), limit = graph_arg(10)*6, missing = 0xffffffffu;
    auto* ids = reinterpret_cast<volatile uint32_t*>(meta);
    noc_async_read_set_trid(1);
    noc_async_read(graph_mem(2,128).get_noc_addr(row),meta,64);
    noc_async_read(graph_mem(5,64).get_noc_addr(row),meta+64,64);
#ifdef EP_TERMS
    noc_async_read(graph_mem(EP_TERMS,64).get_noc_addr(row),meta+128,64);
#elif defined(EP_SOLO)
    for (uint32_t s=0;s<6;++s) ids[32+s]=missing;
#else
    noc_async_read(packet.get_noc_addr(0,row*64),meta+128,64);
#endif
    noc_async_read_set_trid(2);
    const uint32_t base = tile+branch*mix_bytes;
#ifdef EP_SOLO
    noc_async_read(graph_mem(6,width*4).get_noc_addr(row,offset),base+6*mix_bytes,mix_bytes);
#else
    fetch_ep_paged(packet,1+70*row+60,offset,base+6*mix_bytes);
#endif
    noc_async_read_barrier_with_trid(1);
    uint32_t count = ids[12] ? missing : 0;
#ifdef EP_BOTH
    uint32_t first = 0;
    for (uint32_t i=0;i<12 && count!=missing;++i) {
        if (i==6) first=count;
        const uint32_t s=i%6, shard=rank^(i>=6);
#else
    for (uint32_t s=0;s<6 && count!=missing;++s) {
        const uint32_t shard=rank;
#endif
        const uint32_t id=ids[s], a=ids[16+s], b=ids[32+s];
        if (id>=384) {count=missing;break;}
        if ((id&1)!=shard) continue;
        if ((a!=missing && b!=missing) || (a!=missing ? a : b)>=limit) {count=missing;break;}
        const uint32_t dst=base+count++*mix_bytes;
        if (a!=missing) noc_async_read(graph_mem(7,width*4).get_noc_addr(a,offset),dst,mix_bytes);
#ifdef EP_TERMS
        else noc_async_read(graph_mem(8,width*4).get_noc_addr(b,offset),dst,mix_bytes);
#else
        else fetch_ep_paged(packet,1+70*row+10*s,offset,dst);
#endif
    }
#ifdef EP_BOTH
    ids[1]=first;
#elif defined(DUAL_SHARED)
    fetch_ep_paged(graph_mem(8,2048),10*row,offset,base+7*mix_bytes);
#else
    if (count<6) fetch_ep_paged(graph_mem(8,2048),10*row,offset,base+count++*mix_bytes);
#endif
    ids[0]=count;
    noc_async_read_barrier_with_trid(2);
    noc_async_read_set_trid(0);
}
#endif
#ifndef RAPIDTT_NORM_PAGES
#define RAPIDTT_NORM_PAGES 1
#endif
constexpr uint32_t pages = RAPIDTT_NORM_PAGES, strips = bands/pages, pitch = strips*64;
static_assert(bands%pages == 0 && pitch*pages == partials*4);

inline void mix_io() {
    const auto state = graph_mem(0, streams*width*4);
    const auto coeffs = graph_mem(1, 32*4);
#ifdef RAPIDTT_DUAL_NOC
    constexpr uint32_t half_y = (mix_bytes/2) & ~63u;
    if constexpr (GRAPH_SIDE == 0) {
        auto prime = [&](uint32_t task) {
            const uint32_t row = task/mix_bands, part = task%mix_bands, offset = part*mix_bytes;
            cb_reserve_back(0, inputs);
            const uint32_t tile = get_write_ptr(0);
            noc_async_read(coeffs.get_noc_addr(row), tile+coeff_at*band_bytes, update ? 128 : 64);
#ifdef EP_FOLD
            gather(tile,row,offset);
#else
            for (uint32_t k = 0; k < 2; ++k) {
                const uint32_t s = (k + task) & 1u;
                noc_async_read(state.get_noc_addr(row, s*width*4+offset), tile+s*mix_bytes, mix_bytes);
            }
            if constexpr (update) {
                const auto y = graph_mem(2, width*4);
                noc_async_read(y.get_noc_addr(row, offset), tile+branch*mix_bytes, half_y);
            }
#endif
            noc_async_read_barrier();
            // Transpose the live groups into even columns. SFPU broadcasts
            // one column (four gates) at a time over the whole band.
            const auto* src = reinterpret_cast<const volatile uint32_t*>(tile+coeff_at*band_bytes);
            auto* dst = reinterpret_cast<uint32_t*>(tile+gates*band_bytes);
            for (uint32_t k = collapse ? pre : post; k < (update ? comb+streams : post); ++k)
                for (uint32_t t = 0; t < streams; ++t) dst[16*t+2*k] = src[streams*k+t];
            cb_push_back(0, inputs);
        };
#ifdef RAPIDTT_DUAL_DRAIN
        auto drain = [&](uint32_t t) {
            const uint32_t row = t/mix_bands, part = t%mix_bands, offset = part*mix_bytes;
            cb_wait_front(18, outputs);
            const uint32_t tile = get_read_ptr(18)-pack_first*4096;
            if constexpr (update) {
                for (uint32_t k = 0; k < 2; ++k) {
                    const uint32_t s = (k + t) & 1u;
                    noc_async_write(tile+updated*band_bytes+s*mix_bytes, state.get_noc_addr(row, s*width*4+offset), mix_bytes);
                }
            }
            if constexpr (collapse) {
#ifdef TURBO_STATE
#ifdef EP_FOLD
                const uint32_t base=graph_arg(11);
#else
                const uint32_t base=graph_arg(5);
#endif
                noc_async_write(tile+collapsed*band_bytes, turbo::state(base,t), 1280);
#else
                const auto dst = graph_mem(2+update, width*4);
                noc_async_write(tile+collapsed*band_bytes, dst.get_noc_addr(row, offset), mix_bytes);
#endif
            }
            noc_async_write_barrier();
            cb_pop_front(18, outputs);
        };
        const uint32_t first = graph_first(), limit = graph_tasks(), stride = graph_stride();
#if defined(EP_FOLD) && !defined(RAPIDTT_STATE_AHEAD)
        for (uint32_t task = first; task < limit; task += stride) {
            prime(task);
            drain(task);
        }
#else
        if (first < limit) {
            prime(first);
            for (uint32_t task = first; task < limit; task += stride) {
                const uint32_t next = task + stride;
                if (next < limit) prime(next);
                drain(task);
            }
        }
#endif
#else
        for (uint32_t task = graph_first(); task < graph_tasks(); task += graph_stride())
            prime(task);
#endif
    } else {
        auto prime = [&](uint32_t t) {
            const uint32_t row = t/mix_bands, part = t%mix_bands, offset = part*mix_bytes;
            cb_reserve_back(1, inputs);
            const uint32_t tile = get_write_ptr(1);
#ifdef EP_FOLD
            for (uint32_t k = 0; k < streams; ++k) {
                const uint32_t s = (k + t) & 3u;
                noc_async_read(state.get_noc_addr(row, s*width*4+offset), tile+s*mix_bytes, mix_bytes);
            }
#else
            for (uint32_t k = 0; k < 2; ++k) {
                const uint32_t s = 2u + ((k + t) & 1u);
                noc_async_read(state.get_noc_addr(row, s*width*4+offset), tile+s*mix_bytes, mix_bytes);
            }
            if constexpr (update) {
                const auto y = graph_mem(2, width*4);
                noc_async_read(y.get_noc_addr(row, offset+half_y), tile+branch*mix_bytes+half_y, mix_bytes-half_y);
            }
#endif
            noc_async_read_barrier();
            cb_push_back(1, inputs);
        };
        auto drain = [&](uint32_t t) {
            const uint32_t row = t/mix_bands, part = t%mix_bands, offset = part*mix_bytes;
            cb_wait_front(16, outputs);
            const uint32_t tile = get_read_ptr(16)-pack_first*4096;
#ifdef RAPIDTT_DUAL_DRAIN
            if constexpr (update) {
                for (uint32_t k = 0; k < 2; ++k) {
                    const uint32_t s = 2u + ((k + t) & 1u);
                    noc_async_write(tile+updated*band_bytes+s*mix_bytes, state.get_noc_addr(row, s*width*4+offset), mix_bytes);
                }
            }
            if constexpr (collapse) {
#ifdef TURBO_STATE
#ifdef EP_FOLD
                const uint32_t base=graph_arg(11);
#else
                const uint32_t base=graph_arg(5);
#endif
                const auto dst = turbo::state(base,t);
                for (uint32_t j = 0; j < 5; ++j)
                    noc_async_write(tile+(squares+j)*band_bytes, dst+1280+j*64, 64);
#else
                const auto sums = graph_mem(3+update, pitch);
                for (uint32_t i = 0; i < span; ++i)
                    noc_async_write(tile+(squares+i)*band_bytes, sums.get_noc_addr(
                        row*pages+(part*span+i)/strips, (part*span+i)%strips*64), 64);
#endif
            }
#else
            if constexpr (update) {
                for (uint32_t s = 0; s < streams; ++s)
                    noc_async_write(tile+updated*band_bytes+s*mix_bytes, state.get_noc_addr(row, s*width*4+offset), mix_bytes);
            }
            if constexpr (collapse) {
#ifdef TURBO_STATE
#ifdef EP_FOLD
                const uint32_t base=graph_arg(11);
#else
                const uint32_t base=graph_arg(5);
#endif
                turbo::collapse(base,t,tile+collapsed*band_bytes,tile+squares*band_bytes);
#else
                const auto dst = graph_mem(2+update, width*4);
                const auto sums = graph_mem(3+update, pitch);
                noc_async_write(tile+collapsed*band_bytes, dst.get_noc_addr(row, offset), mix_bytes);
                for (uint32_t i=0; i<span; ++i)
                    noc_async_write(tile+(squares+i)*band_bytes, sums.get_noc_addr(
                        row*pages+(part*span+i)/strips, (part*span+i)%strips*64), 64);
#endif
            }
#endif
            noc_async_write_barrier();
            cb_pop_front(16, outputs);
        };
        const uint32_t first = graph_first(), limit = graph_tasks(), stride = graph_stride();
#if defined(EP_FOLD) && !defined(RAPIDTT_STATE_AHEAD)
        // CB0/1 has depth 1 (4 tiles) for EP_FOLD: prime and drain one task at a time.
        for (uint32_t task = first; task < limit; task += stride) {
            prime(task);
            drain(task);
        }
#else
        // CB0/1 has depth 2 for all other modes, and for EP_FOLD where a core has two tasks: prime next task before draining current.
        if (first < limit) {
            prime(first);
            for (uint32_t task = first; task < limit; task += stride) {
                const uint32_t next = task + stride;
                if (next < limit) prime(next);
                drain(task);
            }
        }
#endif
    }
#else
    for (uint32_t task = graph_first(); task < graph_tasks(); task += graph_stride()) {
        const uint32_t row = task/mix_bands, part = task%mix_bands, offset = part*mix_bytes;
        if constexpr (GRAPH_SIDE == 0) {
            cb_reserve_back(0, inputs);
            const uint32_t tile = get_write_ptr(0);
            noc_async_read(coeffs.get_noc_addr(row), tile+coeff_at*band_bytes, update ? 128 : 64);
            for (uint32_t s = 0; s < streams; ++s)
                noc_async_read(state.get_noc_addr(row, s*width*4+offset), tile+s*mix_bytes, mix_bytes);
            if constexpr (update) {
#ifdef EP_FOLD
                gather(tile,row,offset);
#else
                const auto y = graph_mem(2, width*4);
                noc_async_read(y.get_noc_addr(row, offset), tile+branch*mix_bytes, mix_bytes);
#endif
            }
            noc_async_read_barrier();
            // Transpose the live groups into even columns. SFPU broadcasts
            // one column (four gates) at a time over the whole band.
            const auto* src = reinterpret_cast<const volatile uint32_t*>(tile+coeff_at*band_bytes);
            auto* dst = reinterpret_cast<uint32_t*>(tile+gates*band_bytes);
            for (uint32_t k = collapse ? pre : post; k < (update ? comb+streams : post); ++k)
                for (uint32_t t = 0; t < streams; ++t) dst[16*t+2*k] = src[streams*k+t];
            cb_push_back(0, inputs);
        } else {
            cb_wait_front(16, outputs);
            const uint32_t tile = get_read_ptr(16)-pack_first*4096;
            if constexpr (update) {
                for (uint32_t t = 0; t < streams; ++t)
                    noc_async_write(tile+updated*band_bytes+t*mix_bytes, state.get_noc_addr(row, t*width*4+offset), mix_bytes);
            }
            if constexpr (collapse) {
#ifdef TURBO_STATE
#ifdef EP_FOLD
                const uint32_t base=graph_arg(11);
#else
                const uint32_t base=graph_arg(5);
#endif
                turbo::collapse(base,task,tile+collapsed*band_bytes,tile+squares*band_bytes);
#else
                const auto dst = graph_mem(2+update, width*4);
                const auto sums = graph_mem(3+update, pitch);
                noc_async_write(tile+collapsed*band_bytes, dst.get_noc_addr(row, offset), mix_bytes);
                for (uint32_t i=0; i<span; ++i)
                    noc_async_write(tile+(squares+i)*band_bytes, sums.get_noc_addr(
                        row*pages+(part*span+i)/strips, (part*span+i)%strips*64), 64);
#endif
            }
            noc_async_write_barrier();
            cb_pop_front(16, outputs);
        }
    }
#endif
}

inline void normalize_io() {
#ifdef HOT_GAMMA
    [[maybe_unused]] const auto x = graph_mem(0,width*4), sums = graph_mem(2,pitch);
#else
    [[maybe_unused]] const auto x = graph_mem(0,width*4), gamma = graph_mem(1,width*4), sums = graph_mem(2,pitch);
#endif
#if defined(TURBO_STATE) || defined(TURBO_TILE_ROUTER) || defined(TURBO_TILE_A)
#ifdef RAPIDTT_STATE_REQUEST
    const uint32_t base=graph_arg(5);
#else
    const uint32_t base=graph_arg(4);
#endif
#endif
    constexpr uint32_t bytes = norm_cols*4;
#ifdef RAPIDTT_DUAL_NOC
    constexpr uint32_t half_pitch = (pitch/2) & ~63u;
    if constexpr (GRAPH_SIDE == 0) {
        auto prime = [&](uint32_t task) {
            const uint32_t row = task/norm_bands, offset = (task%norm_bands)*bytes;
            cb_reserve_back(0, inputs);
            const uint32_t tile = get_write_ptr(0);
#ifdef TURBO_STATE
            noc_async_read(turbo::state(base,task), tile, 1280);
            for (uint32_t i = 0; i < 8; ++i) {
                const uint32_t idx = (task + i) & 15u;
                noc_async_read(turbo::state<false>(base,16*row+idx)+1280, tile+2560+320*idx, 320);
            }
#else
            noc_async_read(x.get_noc_addr(row, offset), tile, bytes);
            for (uint32_t i = 0; i < pages/2; ++i) {
                const uint32_t p = (task + i) % pages;
                noc_async_read(sums.get_noc_addr(row*pages+p), tile+2*bytes+p*pitch, pitch);
            }
            if constexpr (pages % 2 == 1) {
                const uint32_t p = (task + pages/2) % pages;
                noc_async_read(sums.get_noc_addr(row*pages+p, 0), tile+2*bytes+p*pitch, half_pitch);
            }
#endif
            noc_async_read_barrier();
            cb_push_back(0, inputs);
        };
#ifdef RAPIDTT_DUAL_DRAIN
        auto drain = [&](uint32_t t) {
            [[maybe_unused]] const uint32_t row = t/norm_bands, part = t%norm_bands, offset = part*bytes;
#if defined(TURBO_TILE_ROUTER)
            const auto activation = graph_mem(3, width*2);
            cb_wait_front(19, 1);
            const uint32_t src = get_read_ptr(19);
            noc_async_write(src, activation.get_noc_addr(row, offset/2), bytes/2);
#ifdef RAPIDTT_STATE_REQUEST
            const auto request = graph_mem(4, 2048);
            const uint32_t start = row*width*2+offset/2;
            const uint32_t room = 2048-start%2048;
            const uint32_t first = room < bytes/2 ? room : bytes/2;
            noc_async_write(src, request.get_noc_addr(start/2048, start%2048), first);
            if (first < bytes/2)
                noc_async_write(src+first, request.get_noc_addr(start/2048+1), bytes/2-first);
#endif
            uint32_t prev_w = 0xffffffffu;
            for (uint32_t f = 0; f < 12; ++f) {
                const uint32_t face = 20*part+f, w = face >> 4;
                if (w != prev_w) {
                    noc_async_write_one_packet_set_state<false>(turbo::shard(w, 0), 32);
                    prev_w = w;
                }
                const uint32_t off = base + ((face & 8u) ? 4096u : 0u) + (face & 7u)*256u + row*32u;
                noc_async_write_one_packet_with_state<false>(src+640+32*f, off);
                noc_async_write_one_packet_with_state<false>(src+1280+32*f, off+2048u);
            }
            noc_async_write_barrier();
            cb_pop_front(19, 1);
#elif defined(TURBO_TILE_A)
            cb_wait_front(18, 1);
            noc_async_write(get_read_ptr(18), x.get_noc_addr(row, offset), bytes);
            cb_wait_front(19, 1);
            const uint32_t src = get_read_ptr(19);
            noc_async_write_one_packet_set_state<false>(turbo::shard(part, 0), 32);
            for (uint32_t f = 0; f < 8; ++f)
                noc_async_write_one_packet_with_state<false>(src+32*f, base+32*row+256*f);
            noc_async_write_barrier();
            cb_pop_front(18, 1);
            cb_pop_front(19, 1);
#else
            cb_wait_front(18, 1);
#ifdef DRAFT_ROUTER
            static_assert(bytes == 1280 && norm_bands == 16);
            for (uint32_t at=0; at<bytes; ) {
                const uint32_t pos=offset+at, worker=row*20+pos/1024;
                const auto c=get_virtual_coord_from_worker_logical_coord(worker%11,worker/11);
                const uint32_t n=bytes-at < 1024-pos%1024 ? bytes-at : 1024-pos%1024;
                noc_async_write(get_read_ptr(18)+at,get_noc_addr(c.x,c.y,graph_arg(5)+pos%1024),n);
                at+=n;
            }
#else
            noc_async_write(get_read_ptr(18), x.get_noc_addr(row, offset), bytes);
#endif
            cb_wait_front(19, 1);
            noc_async_write_barrier();
            cb_pop_front(18, 1);
            cb_pop_front(19, 1);
#endif
        };
        const uint32_t first = graph_first(), limit = graph_tasks(), stride = graph_stride();
        if (first < limit) {
            prime(first);
            for (uint32_t task = first; task < limit; task += stride) {
                const uint32_t next = task + stride;
                if (next < limit) prime(next);
                drain(task);
            }
        }
#else
        for (uint32_t task = graph_first(); task < graph_tasks(); task += graph_stride())
            prime(task);
#endif
    } else {
        auto prime = [&](uint32_t t) {
            const uint32_t row = t/norm_bands, offset = (t%norm_bands)*bytes;
            cb_reserve_back(1, inputs);
            const uint32_t tile = get_write_ptr(1);
#ifdef HOT_GAMMA
            static_assert(bytes==1280);
            noc_async_read(hot_page<1280>(graph_arg(1),t%norm_bands),tile+bytes,bytes);
#else
            noc_async_read(gamma.get_noc_addr(0, offset), tile+bytes, bytes);
#endif
#ifdef TURBO_STATE
            for (uint32_t i = 8; i < 16; ++i) {
                const uint32_t idx = (t + i) & 15u;
                noc_async_read(turbo::state<false>(base,16*row+idx)+1280, tile+2560+320*idx, 320);
            }
#else
            if constexpr (pages % 2 == 1) {
                const uint32_t p = (t + pages/2) % pages;
                noc_async_read(sums.get_noc_addr(row*pages+p, half_pitch), tile+2*bytes+p*pitch+half_pitch, pitch-half_pitch);
            }
            for (uint32_t i = (pages+1)/2; i < pages; ++i) {
                const uint32_t p = (t + i) % pages;
                noc_async_read(sums.get_noc_addr(row*pages+p), tile+2*bytes+p*pitch, pitch);
            }
#endif
            noc_async_read_barrier();
            cb_push_back(1, inputs);
        };
        auto drain = [&](uint32_t t) {
            [[maybe_unused]] const uint32_t row = t/norm_bands, part = t%norm_bands, offset = part*bytes;
#if defined(RAPIDTT_DUAL_DRAIN) && defined(TURBO_TILE_ROUTER)
            cb_wait_front(17, 1);
            const uint32_t src = get_read_ptr(17);
            uint32_t prev_w = 0xffffffffu;
            for (uint32_t f = 12; f < 20; ++f) {
                const uint32_t face = 20*part+f, w = face >> 4;
                if (w != prev_w) {
                    noc_async_write_one_packet_set_state<false>(turbo::shard(w, 0), 32);
                    prev_w = w;
                }
                const uint32_t off = base + ((face & 8u) ? 4096u : 0u) + (face & 7u)*256u + row*32u;
                noc_async_write_one_packet_with_state<false>(src+640+32*f, off);
                noc_async_write_one_packet_with_state<false>(src+1280+32*f, off+2048u);
            }
            noc_async_write(src+1920, turbo::shard(part*5/4, base+8192+16*row), 16);
            noc_async_write_barrier();
            cb_pop_front(17, 1);
#elif defined(RAPIDTT_DUAL_DRAIN) && defined(TURBO_TILE_A)
            const auto activation = graph_mem(3, width*2);
            cb_wait_front(16, 1);
            cb_pop_front(16, 1);
            cb_wait_front(17, 1);
            const uint32_t src = get_read_ptr(17);
            noc_async_write(src, activation.get_noc_addr(row, offset/2), bytes/2);
            noc_async_write_one_packet_set_state<false>(turbo::shard(part, 0), 32);
            for (uint32_t f = 8; f < 20; ++f)
                noc_async_write_one_packet_with_state<false>(src+32*f, base+32*row+256*f);
            noc_async_write_barrier();
            cb_pop_front(17, 1);
#elif defined(RAPIDTT_DUAL_DRAIN)
            cb_wait_front(16, 1);
            cb_pop_front(16, 1);
            const auto activation = graph_mem(3, width*2);
            cb_wait_front(17, 1);
            const uint32_t src = get_read_ptr(17);
            noc_async_write(src, activation.get_noc_addr(row, offset/2), bytes/2);
#ifdef RAPIDTT_STATE_REQUEST
            const auto request = graph_mem(4, 2048);
            const uint32_t start = row*width*2+offset/2;
            const uint32_t room = 2048-start%2048;
            const uint32_t first = room < bytes/2 ? room : bytes/2;
            noc_async_write(src, request.get_noc_addr(start/2048, start%2048), first);
            if (first < bytes/2)
                noc_async_write(src+first, request.get_noc_addr(start/2048+1), bytes/2-first);
#endif
            noc_async_write_barrier();
            cb_pop_front(17, 1);
#else
#if !defined(TURBO_TILE_ROUTER)
            cb_wait_front(16, 1);
#ifdef DRAFT_ROUTER
            static_assert(bytes == 1280 && norm_bands == 16);
            for (uint32_t at=0; at<bytes; ) {
                const uint32_t pos=offset+at, worker=row*20+pos/1024;
                const auto c=get_virtual_coord_from_worker_logical_coord(worker%11,worker/11);
                const uint32_t n=bytes-at < 1024-pos%1024 ? bytes-at : 1024-pos%1024;
                noc_async_write(get_read_ptr(16)+at,get_noc_addr(c.x,c.y,graph_arg(5)+pos%1024),n);
                at+=n;
            }
#else
            noc_async_write(get_read_ptr(16), x.get_noc_addr(row, offset), bytes);
#endif
#endif
#ifdef RAPIDTT_STATE_ACTIVATION
            const auto activation = graph_mem(3, width*2);
            cb_wait_front(17, 1);
            noc_async_write(get_read_ptr(17), activation.get_noc_addr(row, offset/2), bytes/2);
#ifdef TURBO_TILE_ROUTER
            turbo::router(base,row,part,get_read_ptr(17));
#elif defined(TURBO_TILE_A)
            turbo::qa(base,row,part,get_read_ptr(17));
#endif
#ifdef RAPIDTT_STATE_REQUEST
            const auto request = graph_mem(4, 2048);
            const uint32_t start = row*width*2+offset/2;
            const uint32_t room = 2048-start%2048;
            const uint32_t first = room < bytes/2 ? room : bytes/2;
            noc_async_write(get_read_ptr(17), request.get_noc_addr(start/2048,start%2048), first);
            if (first < bytes/2)
                noc_async_write(get_read_ptr(17)+first, request.get_noc_addr(start/2048+1), bytes/2-first);
#endif
#endif
            noc_async_write_barrier();
#if !defined(TURBO_TILE_ROUTER)
            cb_pop_front(16, 1);
#endif
#ifdef RAPIDTT_STATE_ACTIVATION
            cb_pop_front(17, 1);
#endif
#endif
        };
        const uint32_t first = graph_first(), limit = graph_tasks(), stride = graph_stride();
        if (first < limit) {
            prime(first);
            for (uint32_t task = first; task < limit; task += stride) {
                const uint32_t next = task + stride;
                if (next < limit) prime(next);
                drain(task);
            }
        }
    }
#else
    for (uint32_t task = graph_first(); task < graph_tasks(); task += graph_stride()) {
        const uint32_t row = task/norm_bands, offset = (task%norm_bands)*bytes;
        if constexpr (GRAPH_SIDE == 0) {
            cb_reserve_back(0, inputs);
            const uint32_t tile = get_write_ptr(0);
#ifdef TURBO_STATE
            turbo::partials(base,task,tile);
#else
            for (uint32_t i = 0; i < pages; ++i) {
                const uint32_t p = (task + i) % pages;
                noc_async_read(sums.get_noc_addr(row*pages+p), tile+2*bytes+p*pitch, pitch);
            }
            noc_async_read(x.get_noc_addr(row, offset), tile, bytes);
#endif
#ifdef HOT_GAMMA
            static_assert(bytes==1280);
            noc_async_read(hot_page<1280>(graph_arg(1),task%norm_bands),tile+bytes,bytes);
#else
            noc_async_read(gamma.get_noc_addr(0, offset), tile+bytes, bytes);
#endif
            noc_async_read_barrier();
            cb_push_back(0, inputs);
        } else {
            cb_wait_front(16, 1);
#ifdef DRAFT_ROUTER
            // 100 L1 face shards: one contiguous 1024-byte K slab for each
            // (batch row, K/256). Reuse the target EP middle between waves.
            // No DRAM roundtrip. Normalize ends with all writes acknowledged.
            static_assert(bytes == 1280 && norm_bands == 16);
            for (uint32_t at=0; at<bytes; ) {
                const uint32_t pos=offset+at, worker=row*20+pos/1024;
                const auto c=get_virtual_coord_from_worker_logical_coord(worker%11,worker/11);
                const uint32_t n=bytes-at < 1024-pos%1024 ? bytes-at : 1024-pos%1024;
                noc_async_write(get_read_ptr(16)+at,get_noc_addr(c.x,c.y,graph_arg(5)+pos%1024),n);
                at+=n;
            }
#elif !defined(TURBO_TILE_ROUTER)
            noc_async_write(get_read_ptr(16), x.get_noc_addr(row, offset), bytes);
#endif
#ifdef RAPIDTT_STATE_ACTIVATION
            const auto activation = graph_mem(3, width*2);
            cb_wait_front(17, 1);
            noc_async_write(get_read_ptr(17), activation.get_noc_addr(row, offset/2), bytes/2);
#ifdef TURBO_TILE_ROUTER
            turbo::router(base,row,task%norm_bands,get_read_ptr(17));
#elif defined(TURBO_TILE_A)
            turbo::qa(base,row,task%norm_bands,get_read_ptr(17));
#endif
#ifdef RAPIDTT_STATE_REQUEST
            // Also emit the 2 KiB socket packet, splitting a 640-byte band
            // only at page boundaries. Every piece stays 64 B aligned.
            const auto request = graph_mem(4, 2048);
            const uint32_t start = row*width*2+offset/2;
            const uint32_t room = 2048-start%2048;
            const uint32_t first = room < bytes/2 ? room : bytes/2;
            noc_async_write(get_read_ptr(17), request.get_noc_addr(start/2048,start%2048), first);
            if (first < bytes/2)
                noc_async_write(get_read_ptr(17)+first, request.get_noc_addr(start/2048+1), bytes/2-first);
#endif
#endif
            noc_async_write_barrier();
            cb_pop_front(16, 1);
#ifdef RAPIDTT_STATE_ACTIVATION
            cb_pop_front(17, 1);
#endif
        }
    }
#endif
}
} // namespace hyper_streams

void kernel_main() {
    if constexpr (hyper_streams::mode == hyper_streams::Mode::Normalize) hyper_streams::normalize_io();
    else hyper_streams::mix_io();
}
