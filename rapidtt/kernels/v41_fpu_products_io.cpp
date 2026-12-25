#include "api/dataflow/dataflow_api.h"
#include "internal/firmware_common.h"
#ifdef VEC_STASH
#include "internal/tt-1xx/cache.h"
#endif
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

namespace {
constexpr uint32_t senders = VEC_HC ? 40 : 20, splits = VEC_HC ? 40 : 5;
constexpr uint32_t fans = VEC_HC ? 1 : 12, parts = VEC_HC ? 1 : 4;
constexpr uint32_t bands = VEC_HC ? 4 : 2, band_bytes = 1024/bands;
constexpr uint32_t reducer_base = 80;
constexpr uint32_t tail_base = VEC_HC ? 84 : 104;
// The router's selection takes a core for each row if two of the others are free, (8, 0) and (9, 0). Otherwise the first two cores have two rows.
#ifndef VEC_TAILS
#define VEC_TAILS 6
#endif
inline uint32_t tail_of(uint32_t row) { return VEC_TAILS == 8 && row > 5 ? row+2 : tail_base+row%6; }
constexpr uint32_t turn_of(uint32_t row) { return row/VEC_TAILS; }
// All semaphores fit inside the standard 8,384 B scratch shard:
//   ready=8320, consumed=8336, ready_nc=8352 (16-byte aligned lines).
constexpr uint32_t ready = 8320, consumed = 8336, ready_nc = 8352;
constexpr bool writer = get_compile_time_arg_val(0);
constexpr auto access = TensorAccessorArgs<1>();
inline uint32_t arg(uint32_t i) { return get_arg_val<uint32_t>(i); }

// HC_BESIDE: the gates share their launch with O_b, which has the cores (3, 0) to (7, 7). The 60 workers, the reducers, only two for four bands, and the tail have the other 70, row by row:
// fpu_products.beside().
#ifdef HC_BESIDE
static_assert(VEC_HC);
constexpr uint32_t reducers = 2;
#else
constexpr uint32_t reducers = bands;
#endif
inline uint64_t remote_addr(uint32_t worker, uint32_t addr) {
#ifdef HC_BESIDE
    const uint32_t i = worker < 60 ? worker : worker < tail_base ? worker-20 : worker-22, below = i-48;
    const uint32_t x = i < 48 ? i%6+(i%6 < 3 ? 0 : 5) : below%11, y = i < 48 ? i/6 : 8+below/11;
#else
#ifdef TURBO_HC
    worker+=18;
#endif
    const uint32_t x = worker%11, y = worker/11;
#endif
    const auto c = get_virtual_coord_from_worker_logical_coord(x, y);
    return get_noc_addr(c.x, c.y, addr);
}
inline uint64_t remote(uint32_t worker, uint32_t offset) { return remote_addr(worker, arg(2)+offset); }
// Where the partials of a band go: a reducer, and the place in its CB7.
constexpr uint32_t band_pages = VEC_HC ? 3 : 1;
inline uint32_t reducer_of(uint32_t band) { return reducer_base+band%reducers; }
inline uint32_t place_of(uint32_t band) { return band/reducers*band_pages*4096; }
inline void wait_count(uint32_t off, uint32_t value) {
    auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arg(2)+off);
    noc_semaphore_wait(p, value);
    noc_semaphore_set(p, 0);
}
inline void signal(uint32_t first, uint32_t stride, uint32_t count, uint32_t off) {
    for (uint32_t j = 0; j < count; ++j)
        noc_semaphore_inc(remote(first+j*stride, off), 1);
    noc_async_atomic_barrier();
}

inline void produce(uint32_t t) {
    // Packs the activation by itself: the router, if its input comes from DRAM, and the tests on the host.
    constexpr uint32_t pages = VEC_HC ? 2 : 1, bytes = pages*512;
    constexpr uint32_t cb = writer ? 6 : 5, stage_cb = writer ? 9 : 8;
    const auto src = TensorAccessor(access, arg(3), VEC_HC ? 81920 : 20480);
    const uint32_t stage = get_write_ptr(stage_cb), batch = arg(5);
    cb_reserve_back(cb, pages);
    const uint32_t base = get_write_ptr(cb);
    for (uint32_t r = 0; r < batch; ++r)
        noc_async_read(src.get_noc_addr(r, (2*t+writer)*bytes), stage+r*bytes, bytes);
    noc_async_read_barrier();
    noc_async_read_one_packet_set_state(get_noc_addr(stage), 64);
    for (uint32_t r = 0; r < 8; ++r) {
#pragma GCC unroll 8
        for (uint32_t f = 0; f < pages*8; ++f)
            noc_async_read_one_packet_with_state<false>(r < batch ? stage+r*bytes+64*f : MEM_ZEROS_BASE,
                                                         base+512*f+64*r);
    }
    noc_async_read_inc_num_issued(pages*64);
    noc_async_read_barrier();
    cb_push_back(cb, pages);
    if constexpr (writer) {
        cb_wait_front(17, 6);
        for (uint32_t i = 0; i < 2; ++i) {
            const uint32_t p = get_read_ptr(17)+i*6144;
            auto* status = reinterpret_cast<volatile uint32_t*>(p+4096);
            for (uint32_t r = 0; r < 8; ++r) status[r] = status[r*8];
            noc_async_write(p, get_noc_addr(arg(2)+i*4096), 4096);
            noc_async_write(p+4096, get_noc_addr(arg(2)+8192+64*i), 64);
        }
        noc_async_write_barrier();
        cb_pop_front(17, 6);
#ifdef VEC_PUSH
        // Wake both BRISC (ready) and NCRISC (ready_nc) on all 12 consumer product cores.
        for (uint32_t j = 0; j < fans; ++j) {
            const uint32_t dst_w = senders + t/parts + j*splits;
            noc_semaphore_inc(remote(dst_w, ready), 1);
            noc_semaphore_inc(remote(dst_w, ready_nc), 1);
        }
        noc_async_atomic_barrier();
#else
        signal(senders+t/parts, splits, fans, ready);
#endif
        wait_count(consumed, fans);
    }
}

#ifdef VEC_PUSH
inline void hc_fused(uint32_t t) {
    // A core of the gates (t = 0..39):
    // 1. The streams and the weights are asked for at the same time.
    // 2. As soon as the streams are there they are copied within L1 to CB5/CB6, and packed while the weights are still on their way.
    // 3. BRISC copies half 0 of CB17 to CB0 while half 1 is packed, hands the weights on, copies half 1, and sends all 40 partial sums to CB7 of the cores that
    //    sum them.
    constexpr uint32_t pages = 2, bytes = pages*512;
    constexpr uint32_t x_cb = writer ? 6 : 5, stage_cb = writer ? 9 : 8;
    constexpr uint32_t tiles = 16, w_cb = writer ? 4 : 1;
#ifdef VEC_BFP8
    constexpr uint32_t page_bytes = 1088;
#else
    constexpr uint32_t page_bytes = 1536;
#endif
    const auto src = TensorAccessor(access, arg(3), 81920);
    const auto w = TensorAccessor(access, arg(1), page_bytes);
    const uint32_t stage = get_write_ptr(stage_cb), batch = arg(5);
    cb_reserve_back(x_cb, pages);
    cb_reserve_back(w_cb, tiles);
    const uint32_t base = get_write_ptr(x_cb);
    const uint32_t wp = get_write_ptr(w_cb);

    noc_async_read_set_trid(1);
#ifdef HC_SQ_FWD
    // Bank-staggered H row reads break the 40-worker lockstep DRAM bank-0 stampede.
    for (uint32_t j = 0; j < batch; ++j) {
        const uint32_t r = (j + t + writer * 3) % batch;
        noc_async_read(src.get_noc_addr(r, (2*t+writer)*bytes), stage+r*bytes, bytes);
    }
#else
    for (uint32_t r = 0; r < batch; ++r)
        noc_async_read(src.get_noc_addr(r, (2*t+writer)*bytes), stage+r*bytes, bytes);
#endif

    // Stream W in 2 TRID chunks (trid=2: k=0..7, trid=3: k=8..15) split even/odd across NC/BR so
    // TRISC starts multiply_hc(k=0..7) while trid=3 (k=8..15) is still flying from DRAM.
    // Read each 1536 B HC page as ONE DRAM packet and scatter the 256 B
    // Face-3 tail (q+1280 -> q+1536) in L1 on trid=1 right after each TRID lands.
    constexpr uint32_t parity = writer ? 1u : 0u;
    noc_async_read_set_trid(2);
    for (uint32_t j = 0; j < 4; ++j) {
        const uint32_t i = (((j + t) & 3u) << 1) | parity;
#ifdef VEC_BFP8
        noc_async_read(w.get_noc_addr(t*tiles+i), wp+i*1088, 1088);
#else
        noc_async_read_one_packet(w.get_noc_addr(t*tiles+i), wp+i*2048, 1536);
#endif
    }
    noc_async_read_set_trid(3);
    for (uint32_t j = 0; j < 4; ++j) {
        const uint32_t i = 8u + ((((j + t) & 3u) << 1) | parity);
#ifdef VEC_BFP8
        noc_async_read(w.get_noc_addr(t*tiles+i), wp+i*1088, 1088);
#else
        noc_async_read_one_packet(w.get_noc_addr(t*tiles+i), wp+i*2048, 1536);
#endif
    }

    noc_async_read_barrier_with_trid(1);
    noc_async_read_set_trid(1);
    noc_async_read_one_packet_set_state(get_noc_addr(stage), 64);
    for (uint32_t r = 0; r < 8; ++r) {
#pragma GCC unroll 8
        for (uint32_t f = 0; f < pages*8; ++f)
            noc_async_read_one_packet_with_state<false>(r < batch ? stage+r*bytes+64*f : MEM_ZEROS_BASE,
                                                         base+512*f+64*r);
    }
    noc_async_read_inc_num_issued(pages*64);
    noc_async_read_barrier_with_trid(1);
    cb_push_back(x_cb, pages);

    auto fixup_w_half = [&](uint32_t base_k) {
#ifndef VEC_BFP8
        noc_async_read_set_trid(1);
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t i = base_k + (j << 1) + parity;
            const uint32_t q = wp + i * 2048;
            noc_async_read_one_packet(get_noc_addr(q + 1280), q + 1536, 256);
        }
        noc_async_read_barrier_with_trid(1);
#endif
    };

#ifdef HC_SQ_FWD
    // Issue raw H forward -> helper 40+(t/2) CB10 asynchronously, without blocking W or CB0.
    // We defer noc_async_write_barrier() + helper signal until after W trid=2,3 and CB0 are published.
    const uint32_t helper = 40 + (t >> 1);
    const uint32_t h_cb10 = get_write_ptr(10);
    const uint32_t h_sub = ((t & 1u) << 11) + (writer ? 1024u : 0u);
    for (uint32_t j = 0; j < batch; ++j) {
        const uint32_t r = (j + t + writer * 3) % batch;
        noc_async_write_one_packet(stage + r * bytes,
                                   remote_addr(helper, h_cb10 + r * 4096u + h_sub), bytes);
    }

    if constexpr (!writer) {
        noc_async_read_barrier_with_trid(2);
        fixup_w_half(0);
        cb_push_back(w_cb, 8);
        noc_async_read_barrier_with_trid(3);
        fixup_w_half(8);
        noc_async_read_set_trid(0);
        cb_push_back(w_cb, 8);
        noc_async_write_barrier();
        noc_semaphore_inc(remote(helper, ready), 1);
        noc_async_atomic_barrier();
    } else {
        noc_async_read_barrier_with_trid(2);
        fixup_w_half(0);
        cb_push_back(w_cb, 8);

        // CB19 (32x32 BF16) aliases CB0 directly: publish CB0 before waiting on trid=3 so TRISC
        // overlaps multiply_hc(k=0..7) with trid=3 (k=8..15) DRAM reads.
        uint32_t bad_mask = 0;
        cb_wait_front(17, 1);
        const uint32_t p0 = get_read_ptr(17);
        {
            const auto* status = reinterpret_cast<const volatile uint32_t*>(p0);
            for (uint32_t r = 0; r < 8; ++r) {
                if (status[r * 8] != 0) bad_mask |= (1u << r);
            }
        }
        cb_wait_front(17, 2);
        {
            const auto* status = reinterpret_cast<const volatile uint32_t*>(p0 + 2048);
            for (uint32_t r = 0; r < 8; ++r) {
                if (status[r * 8] != 0) bad_mask |= (1u << r);
            }
        }
        cb_pop_front(17, 2);
        cb_reserve_back(0, 16);
        cb_push_back(0, 16);

        noc_async_read_barrier_with_trid(3);
        fixup_w_half(8);
        noc_async_read_set_trid(0);
        cb_push_back(w_cb, 8);

        // Drain H-forward writes and wake sq_helper while TRISC finishes multiply_hc(k=8..15).
        noc_async_write_barrier();
        noc_semaphore_inc(remote(helper, ready), 1);

        cb_wait_front(16, 1);
        auto* y = reinterpret_cast<volatile uint32_t*>(get_read_ptr(16));
        if (bad_mask) {
            for (uint32_t r = 0; r < 8; ++r) {
                if (bad_mask & (1u << r)) {
                    for (uint32_t c = 0; c < 16; ++c) {
                        y[r*16+c] = 0x7fc00000u;
                        y[128+r*16+c] = 0x7fc00000u;
                    }
                }
            }
        }
        // Stagger reducer pushes across 80..83 using one_packet writes (256 B).
        const uint32_t cb7 = get_write_ptr(7);
        for (uint32_t j = 0; j < bands; ++j) {
            const uint32_t i = (j + t) & 3u;
            noc_async_write_one_packet(get_read_ptr(16) + i * band_bytes,
                                       remote_addr(reducer_of(i), cb7 + place_of(i) + t * band_bytes), band_bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(16, 1);
        for (uint32_t j = 0; j < bands; ++j) {
            const uint32_t i = (j + t) & 3u;
            noc_semaphore_inc(remote(reducer_of(i), ready), 1);
        }
        wait_count(consumed, bands);
        noc_async_atomic_barrier();
    }
#else
    if constexpr (!writer) {
        noc_async_read_barrier_with_trid(2);
        fixup_w_half(0);
        noc_async_read_barrier_with_trid(3);
        fixup_w_half(8);
        noc_async_read_set_trid(0);
        cb_push_back(w_cb, tiles);
    } else {
        cb_reserve_back(0, 16);
        const uint32_t cb0 = get_write_ptr(0);
        uint32_t bad_mask = 0;

        // Overlap half 0 copy (CB17 -> CB0) with TRISC packing half 1 and W landing.
        cb_wait_front(17, 3);
        const uint32_t p0 = get_read_ptr(17);
        noc_async_read_set_trid(1);
        noc_async_read(get_noc_addr(p0), cb0, 4096);
        {
            auto* status = reinterpret_cast<const volatile uint32_t*>(p0+4096);
            for (uint32_t r = 0; r < 8; ++r) {
                if (status[r*8] != 0) bad_mask |= (1u << r);
            }
        }

        noc_async_read_barrier_with_trid(2);
        noc_async_read_barrier_with_trid(3);
        fixup_w_half(0);
        fixup_w_half(8);
        cb_push_back(w_cb, tiles);

        cb_wait_front(17, 6);
        const uint32_t p1 = p0+6144;
        noc_async_read_set_trid(1);
        noc_async_read(get_noc_addr(p1), cb0+4096, 4096);
        {
            auto* status = reinterpret_cast<const volatile uint32_t*>(p1+4096);
            for (uint32_t r = 0; r < 8; ++r) {
                if (status[r*8] != 0) bad_mask |= (1u << r);
            }
        }
        noc_async_read_barrier_with_trid(1);
        noc_async_read_set_trid(0);
        cb_pop_front(17, 6);
        cb_push_back(0, 16);

        cb_wait_front(16, 1);
        auto* y = reinterpret_cast<volatile uint32_t*>(get_read_ptr(16));
        if (bad_mask) {
            for (uint32_t r = 0; r < 8; ++r) {
                if (bad_mask & (1u << r)) {
                    for (uint32_t c = 0; c < 16; ++c) {
                        y[r*16+c] = 0x7fc00000u;
                        y[128+r*16+c] = 0x7fc00000u;
                    }
                }
            }
        }
        // All 40 workers push directly into reducers' CB7.
        const uint32_t cb7 = get_write_ptr(7);
        for (uint32_t i = 0; i < bands; ++i)
            noc_async_write(get_read_ptr(16)+i*band_bytes,
                            remote_addr(reducer_base+i, cb7+t*band_bytes), band_bytes);
        noc_async_write_barrier();
        cb_pop_front(16, 1);
        signal(reducer_base, 1, bands, ready);
        wait_count(consumed, bands);
    }
#endif
}

#ifdef HC_SQ_FWD
inline void hc_sq_helper(uint32_t h) {
    // Helper core 40+h (h = 0..19): receives exact tile h of H[0..batch-1] from workers 2h & 2h+1,
    // computes exact hyper_gates::squares(true) on TRISC, and pushes 128 B sum_h to each hyper_gates tail core.
    if constexpr (writer) {
        const uint32_t batch = arg(5);
        cb_reserve_back(10, 8);
        wait_count(ready, 4);
        cb_push_back(10, 8);

        cb_wait_front(18, 1);
        // Zero CPU copy: each row r's sum_h is already a contiguous 256 B vector pair at CB18 + r*256.
        // Write directly into hyper_gates(84+r)'s scratch+128+h*256 (20*256 = 5120 B <= 8192 B).
        const uint32_t src_addr = get_read_ptr(18);
        for (uint32_t j = 0; j < batch; ++j) {
            const uint32_t r = (j + h) % batch;
            noc_async_write_one_packet(src_addr + r * 256u, remote(tail_base + r, 128u + h * 256u), 256u);
        }
        noc_async_write_barrier();
        cb_pop_front(18, 1);
        for (uint32_t j = 0; j < batch; ++j) {
            const uint32_t r = (j + h) % batch;
            noc_semaphore_inc(remote(tail_base + r, consumed), 1);
        }
        noc_async_atomic_barrier();
    }
}
#endif
#endif

inline void product(uint32_t t) {
#ifdef VEC_PUSH
    // Production Router / TURBO_ROUTE:
    // 1. Both NoCs issue 4 bank-staggered W chunks (2 pages = 8 tiles each, trids 1..4)
    //    in exact logical K-order (DRAM pages pre-rotated in fpu_products._pages).
    // 2. Both NoCs split the 4 L1 X shard pulls 2+2 (NCRISC -> CB0, BRISC -> CB3, trid 5).
    // 3. Publish X (trid 5) then stream W chunks 0..3 (trids 1..4) so TRISC overlaps all
    //    64 HiFi4 matmul_tiles with DRAM W reads.
    constexpr uint32_t tiles = 32, cb = writer ? 4 : 1, x_cb = writer ? 3 : 0;
#ifdef VEC_BFP8
    constexpr uint32_t page_bytes = 4352;
#else
    constexpr uint32_t page_bytes = 8192;
#endif
    constexpr uint32_t half_bytes = page_bytes/2;
    constexpr uint32_t offset = writer ? half_bytes : 0;
    const auto w = TensorAccessor(access, arg(1), page_bytes);
    cb_reserve_back(cb, tiles);
    const uint32_t p = get_write_ptr(cb);

#ifdef VEC_STASH
    // So many pages are there already: v41_weight_prefetch.hpp.
    invalidate_l1_cache();
    const uint32_t there = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(VEC_STASH))[writer];
#else
    constexpr uint32_t there = 0;
#endif

    // The weights come page by page (trids 1..8), so that the products start with the first one.
    for (uint32_t logical = there; logical < 8; ++logical) {
        noc_async_read_set_trid(logical + 1);
        const uint32_t dram_slot = (logical + t) % 8;
        noc_async_read(w.get_noc_addr(t*8 + dram_slot, offset), p + page_bytes*logical + offset, half_bytes);
    }

#ifndef TURBO_ROUTE
    wait_count(writer ? ready : ready_nc, parts);
#endif
    cb_reserve_back(x_cb, 32);
    if constexpr (!writer) cb_reserve_back(2, 8);
    const uint32_t x_dst = get_write_ptr(x_cb);
    const uint32_t flags = writer ? get_read_ptr(2) : get_write_ptr(2);
    const uint32_t first = (t % splits) * parts;
    constexpr uint32_t i_base = writer ? 2 : 0;
    noc_async_read_set_trid(9);
    for (uint32_t j = 0; j < 2; ++j) {
        const uint32_t slot = (j + t/splits) & 1u;
        const uint32_t i = i_base + slot;
#ifdef TURBO_ROUTE
        const auto c = get_virtual_coord_from_worker_logical_coord((first+i)%11, (first+i)/11);
        noc_async_read_one_packet(get_noc_addr(c.x, c.y, arg(3)), x_dst + slot*8192, 8192);
        noc_async_read_one_packet(get_noc_addr(c.x, c.y, arg(3)+8192), flags + i*128, 128);
#else
        noc_async_read_one_packet(remote(first+i, 0), x_dst + slot*8192, 8192);
        noc_async_read_one_packet(remote(first+i, 8192), flags + i*128, 128);
#endif
    }
    noc_async_read_set_trid(0);

    // Wait for our 2 L1 X shards first (~1 us) and publish to TRISC.
    noc_async_read_barrier_with_trid(9);
    cb_push_back(x_cb, 32);
    if constexpr (!writer) {
        cb_push_back(2, 8);
    }

    // Stream W pages 0..7 (4 tiles each) into TRISC as each single-page DRAM read lands.
    for (uint32_t c = 0; c < 8; ++c) {
        noc_async_read_barrier_with_trid(c + 1);
        cb_push_back(cb, 4);
    }

    if constexpr (writer) {
        // Compute bad_mask right after X lands (overlapped with TRISC matmuls).
        cb_wait_front(2, 8);
#ifndef TURBO_ROUTE
        signal(first, 1, parts, consumed);
#endif
        const auto* status = reinterpret_cast<const volatile uint32_t*>(flags);
        uint32_t bad_mask = 0;
        for (uint32_t r = 0; r < 8; ++r) {
            bool bad = false;
#ifdef TURBO_ROUTE
            for (uint32_t i = 0; i < parts; ++i) bad |= status[i*32+4*r] != 0;
#else
            for (uint32_t i = 0; i < 2*parts; ++i) bad |= status[i*16+r] != 0;
#endif
            if (bad) bad_mask |= (1u << r);
        }
        cb_pop_front(2, 8);

        cb_wait_front(16, 1);
        if (bad_mask) {
            auto* y = reinterpret_cast<volatile uint32_t*>(get_read_ptr(16));
            for (uint32_t r = 0; r < 8; ++r) {
                if (bad_mask & (1u << r)) {
                    for (uint32_t c = 0; c < 16; ++c) {
                        y[r*16+c] = 0x7fc00000u;
                        y[128+r*16+c] = 0x7fc00000u;
                    }
                }
            }
        }
        const uint32_t cb7 = get_write_ptr(7);
        for (uint32_t j = 0; j < bands; ++j) {
            const uint32_t i = (j + t) & (bands - 1);
            noc_async_write_one_packet(get_read_ptr(16)+i*band_bytes,
                remote_addr(reducer_base+t/splits*bands+i, cb7+t%splits*band_bytes), band_bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(16, 1);
        for (uint32_t j = 0; j < bands; ++j) {
            const uint32_t i = (j + t) & (bands - 1);
            noc_semaphore_inc(remote(reducer_base+t/splits*bands+i, ready), 1);
        }
        wait_count(consumed, bands);
        noc_async_atomic_barrier();
    }
#else
    // Standard !VEC_PUSH path (host fiber simulator & untailed fallback).
    constexpr uint32_t tiles = VEC_HC ? 16 : 32, cb = writer ? 4 : 1;
#ifdef VEC_BFP8
    constexpr uint32_t page_bytes = VEC_HC ? 1088 : 4352;
#else
    constexpr uint32_t page_bytes = VEC_HC ? 1536 : 8192;
#endif
    const auto w = TensorAccessor(access, arg(1), page_bytes);
    cb_reserve_back(cb, tiles);
    const uint32_t p = get_write_ptr(cb);
    if constexpr (VEC_HC) {
        for (uint32_t i = writer*8; i < writer*8+8; ++i) {
#ifdef VEC_BFP8
            noc_async_read(w.get_noc_addr(t*tiles+i), p+i*1088, 1088);
#else
            const uint32_t page = t*tiles+i, q = p+i*2048;
            noc_async_read(w.get_noc_addr(page), q, 1280);
            noc_async_read(w.get_noc_addr(page, 1280), q+1536, 256);
#endif
        }
    } else {
        constexpr uint32_t offset = writer ? page_bytes/2 : 0;
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t dram_slot = (i + t) % 8;
            noc_async_read(w.get_noc_addr(t*8+dram_slot, offset), p+page_bytes*i+offset, page_bytes/2);
        }
    }
    if constexpr (!writer) {
        noc_async_read_barrier();
        cb_push_back(cb, tiles);
    } else {
#ifndef TURBO_ROUTE
        wait_count(ready, parts);
#endif
        cb_reserve_back(0, parts*16);
        cb_reserve_back(2, parts*2);
        const uint32_t first = (t%splits)*parts;
        for (uint32_t i = 0; i < parts; ++i) {
            noc_async_read(remote(first+i, 0), get_write_ptr(0)+i*8192, 8192);
            noc_async_read(remote(first+i, 8192), get_write_ptr(2)+i*128, 128);
        }
        noc_async_read_barrier();
        cb_push_back(cb, tiles);
        cb_push_back(0, parts*16);
        cb_push_back(2, parts*2);
        signal(first, 1, parts, consumed);
        cb_wait_front(16, 1);
        cb_wait_front(2, parts*2);
        const auto* status = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(2));
        auto* y = reinterpret_cast<volatile uint32_t*>(get_read_ptr(16));
        for (uint32_t r = 0; r < 8; ++r) {
            bool bad = false;
            for (uint32_t i = 0; i < 2*parts; ++i) bad |= status[i*16+r] != 0;
            if (bad) for (uint32_t c = 0; c < 16; ++c) {
                y[r*16+c] = 0x7fc00000u;
                y[128+r*16+c] = 0x7fc00000u;
            }
        }
        cb_pop_front(2, parts*2);
        noc_async_write(get_read_ptr(16), get_noc_addr(arg(2)), 1024);
        noc_async_write_barrier();
        cb_pop_front(16, 1);
        signal(reducer_base+t/splits*bands, 1, bands, ready);
        wait_count(consumed, bands);
    }
#endif
}

#ifdef HC_BESIDE
// Both bands of a reducer have the same rows, so their logits go to the same tails.
inline void reduce_two(uint32_t t) {
    if constexpr (writer) {
        wait_count(ready, 2*splits);
        cb_reserve_back(7, 2*band_pages);
        cb_push_back(7, 2*band_pages);
        cb_reserve_back(7, 2*band_pages);                       // the compute kernel has read them all
        for (uint32_t j = 0; j < splits; ++j) noc_semaphore_inc(remote(j, consumed), 2);
        noc_async_atomic_barrier();
    } else {
        const uint32_t batch = arg(5), r0 = t*4, rows = batch > r0 ? (batch-r0 < 4 ? batch-r0 : 4) : 0;
        for (uint32_t half = 0; half < 2; ++half) {
            cb_wait_front(18, 1);
            const uint32_t p = get_read_ptr(18);
            for (uint32_t i = 0; i < rows; ++i) {
                if (half) {
                    auto* out = reinterpret_cast<volatile uint32_t*>(p+i*64);
                    for (uint32_t w = 8; w < 16; ++w) out[w] = 0;
                }
                noc_async_write_one_packet(p+i*64, remote(tail_base+r0+i, half*64), 64);
            }
            noc_async_write_barrier();
            for (uint32_t i = 0; i < rows; ++i) noc_semaphore_inc(remote(tail_base+r0+i, ready), 1);
            noc_async_atomic_barrier();
            cb_pop_front(18, 1);
        }
    }
}
#endif

inline void reduce_k(uint32_t t) {
    const uint32_t stripe = t/bands, band = t%bands;
    if constexpr (writer) {
        constexpr uint32_t pages = VEC_HC ? 3 : 1;
#ifdef VEC_PUSH
        const uint32_t first = (VEC_HC ? 0 : senders) + stripe*splits;
#else
        const uint32_t first = senders + stripe*splits;
#endif
        wait_count(ready, splits);
        cb_reserve_back(7, pages);
#ifndef VEC_PUSH
        for (uint32_t k = 0; k < splits; ++k)
            noc_async_read(remote(first+k, band*band_bytes), get_write_ptr(7)+k*band_bytes, band_bytes);
        noc_async_read_barrier();
#endif
        cb_push_back(7, pages);
#ifdef VEC_PUSH
        // Producers wrote directly into CB7; wait for TRISC cb_pop_front(7, pages) before releasing them.
        cb_reserve_back(7, pages);
#endif
        signal(first, 1, splits, consumed);
    } else {
        cb_wait_front(18, 1);
#ifndef MIRROR_VEC_TAIL
        const auto y = TensorAccessor(access, arg(4), VEC_HC ? 128 : 1536);
#endif
        const uint32_t p = get_read_ptr(18);
        const uint32_t batch = arg(5);
        const uint32_t r0 = VEC_HC ? (band % 2) * 4 : 0;
        const uint32_t max_i = band_bytes / 64;
        const uint32_t n_rows = batch > r0 ? (batch - r0 < max_i ? batch - r0 : max_i) : 0;
        for (uint32_t j = 0; j < n_rows; ++j) {
            const uint32_t i = (j + t) % n_rows;
            const uint32_t r = r0 + i;
            if (VEC_HC && band >= 2) {
                auto* out = reinterpret_cast<volatile uint32_t*>(p+i*64);
                for (uint32_t w = 8; w < 16; ++w) out[w] = 0;
            }
#ifdef MIRROR_VEC_TAIL
            const uint32_t worker = VEC_HC ? tail_base+r : tail_of(r);
            const uint32_t off = VEC_HC ? (band/2)*64 : turn_of(r)*1536+stripe*128+band*64;
            noc_async_write_one_packet(p+i*64, remote(worker, off), 64);
#else
            noc_async_write_one_packet(p+i*64, y.get_noc_addr(r, stripe*128+(VEC_HC ? band/2 : band)*64), 64);
#endif
        }
        noc_async_write_barrier();
#ifdef MIRROR_VEC_TAIL
        for (uint32_t j = 0; j < n_rows; ++j) {
            const uint32_t i = (j + t) % n_rows;
            const uint32_t r = r0 + i;
            const uint32_t worker = VEC_HC ? tail_base+r : tail_of(r);
            noc_semaphore_inc(remote(worker, ready+(VEC_HC ? 0 : turn_of(r)*16)), 1);
        }
        noc_async_atomic_barrier();
#endif
        cb_pop_front(18, 1);
    }
}
}

void kernel_main() {
    const uint32_t t = arg(0);
#ifdef VEC_PUSH
    if constexpr (VEC_HC) {
        if (t < 40) hc_fused(t);
#ifdef HC_SQ_FWD
        else if (t < 60) hc_sq_helper(t - 40);
#endif
#ifdef HC_BESIDE
        else if (t >= 80 && t < 82) reduce_two(t-80);
#else
        else if (t >= 80 && t < 84) reduce_k(t-80);
#endif
    } else {
        if (t < senders) produce(t);
        else if (t < 80) product(t-senders);
        else if (t < 80+bands*fans) reduce_k(t-80);
    }
#else
    if (t < senders) produce(t);
    else if (t < 80) product(t-senders);
    else if (t < 80+bands*fans) reduce_k(t-80);
#endif
}
