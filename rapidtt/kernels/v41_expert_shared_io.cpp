#include "api/dataflow/dataflow_api.h"
#include "internal/firmware_common.h"
#include "v41_expert_input_cast.hpp"
#include "v41_expert_shared.hpp"
#include "mcast.hpp"  // one: worker 108 (Down) or 106 (Gate/Up, or 107 with SHARED_CORNER)

namespace shared_down_xcast {
using xcast::gx;
using xcast::gy;
using xcast::workers;
using xcast::X_COUNT;
using xcast::X_GO;
using xcast::X_ONE;
using xcast::X_ARRIVE;
using xcast::X_READY;
using xcast::word;
using xcast::grid;

// Light-core multicast for Shared Down (gate == false):
// - Workers 0..99 (14/13 weight pages) and 109 (9 pages) only fire one non-blocking
//   X_COUNT increment to root=108 and at once begin their NoC0 weight reads at t~0.
// - Light 9-page workers 100..107 read 1 mid page (4608 B) each from DRAM, wait X_GO
//   from root=108, write to root's CB0, and signal X_ARRIVE.
// - Light 9-page root=108 unicasts X_GO to 100..107, waits X_COUNT==101 and X_ARRIVE==8,
//   multicasts 36,864 B (4x9216 B) to the 11x10 grid, and multicasts X_READY.
// All mailbox words (X_COUNT, X_GO, X_ONE, X_ARRIVE, X_READY) return to 0.
constexpr uint32_t first_sender = 100, senders = 8, root_w = 108;

inline uint64_t worker_noc(uint32_t w, uint32_t addr) {
    const auto c = get_virtual_coord_from_worker_logical_coord(w % gx, w / gx);
    return get_noc_addr(c.x, c.y, addr);
}

template<typename X>
inline void run(uint32_t mailbox, uint32_t w, const X& x, uint32_t cb0) {
    constexpr uint32_t page_bytes = 4608, image = senders * page_bytes, chunk = 9216;
    static_assert(image == 72 * 512 && image % chunk == 0);
    if (w == root_w) {
        noc_semaphore_wait(word(mailbox, X_COUNT), workers - 1);
        noc_semaphore_set(word(mailbox, X_COUNT), 0);
        noc_semaphore_set(word(mailbox, X_ONE), 1);
        for (uint32_t s = first_sender; s < first_sender + senders; ++s)
            noc_semaphore_inc(worker_noc(s, mailbox + X_GO), 1);
        noc_semaphore_wait(word(mailbox, X_ARRIVE), senders);
        noc_semaphore_set(word(mailbox, X_ARRIVE), 0);
        for (uint32_t at = 0; at < image; at += chunk)
            mcast::write(cb0 + at, grid(cb0 + at), chunk, workers - 1);
        noc_async_write_barrier();
        mcast::flag(mailbox + X_ONE, grid(mailbox + X_READY), workers - 1);
        noc_async_write_barrier();
        noc_semaphore_set(word(mailbox, X_ONE), 0);
        noc_semaphore_set(word(mailbox, X_READY), 1);
    } else if (w >= first_sender && w < first_sender + senders) {
        noc_semaphore_inc(worker_noc(root_w, mailbox + X_COUNT), 1);
        const uint32_t p = w - first_sender;
        const uint32_t dst = cb0 + page_bytes * p;
        noc_async_read_one_packet(x.get_noc_addr(p), dst, page_bytes);
        noc_async_read_barrier();
        noc_semaphore_wait(word(mailbox, X_GO), 1);
        noc_semaphore_set(word(mailbox, X_GO), 0);
        noc_async_write_one_packet(dst, worker_noc(root_w, dst), page_bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(worker_noc(root_w, mailbox + X_ARRIVE), 1);
    } else {
        // Heavyweight workers (w=0..99) + w=109: notify root that CB0 is safe, zero wait.
        noc_semaphore_inc(worker_noc(root_w, mailbox + X_COUNT), 1);
    }
}
} // namespace shared_down_xcast

namespace shared_gu_xcast {
using xcast::gx;
using xcast::gy;
using xcast::workers;
using xcast::X_COUNT;
using xcast::X_GO;
using xcast::X_ONE;
using xcast::X_ARRIVE;
using xcast::X_READY;
using xcast::word;
using xcast::grid;

// Light-core multicast for Shared Gate/Up (gate == true):
// - Heavyweight 28-page workers w=0..71 and spare light workers w=107..109 only fire one
//   non-blocking X_COUNT increment to root=106 and at once begin NoC0 weight reads at t~0.
// - 20 light 24-page senders w=72..91 each read 4 contiguous 128 B slices (= 512 B/row) from DRAM,
//   tile all 16 faces into their own CB0[4096*s .. +4096), wait X_GO, unicast 4 KiB to root=106,
//   and signal X_ARRIVE. (Stage temporarily in a disjoint 4 KiB slot of own CB0 before multicast.)
// - Light 16-page root=106 waits X_COUNT==109, unicasts X_GO to senders w=72..91, waits X_ARRIVE==20,
//   multicasts 80 KiB (10 x 8 KiB) to the 11x10 grid, and multicasts X_READY.
// - With SHARED_CORNER root=107, and one mover of worker 109 increments X_COUNT and waits for X_READY while the other one
//   runs another program, whose buffer is behind CB0 (expert_shared.py).
// All mailbox words return to 0. Byte-for-byte identical CB0 image to xcast::send.
constexpr uint32_t first_sender = 72, senders = 20, root_w = shared_pool::single;
constexpr uint32_t slice_bytes = 4096, row_bytes = 512, faces = 16;

inline uint64_t worker_noc(uint32_t w, uint32_t addr) {
    const auto c = get_virtual_coord_from_worker_logical_coord(w % gx, w / gx);
    return get_noc_addr(c.x, c.y, addr);
}

template<typename X>
inline void run(uint32_t mailbox, uint32_t w, const X& x, uint32_t rows, uint32_t cb0) {
    constexpr uint32_t image = senders * slice_bytes, chunk = 8192;
    static_assert(image == 80 * 1024 && image % chunk == 0);
    static_assert(row_bytes % NOC_DRAM_READ_ALIGNMENT_BYTES == 0 && 32 % NOC_L1_READ_ALIGNMENT_BYTES == 0);
    if (w == root_w) {
        noc_semaphore_wait(word(mailbox, X_COUNT), workers - 1);
        noc_semaphore_set(word(mailbox, X_COUNT), 0);
        noc_semaphore_set(word(mailbox, X_ONE), 1);
        for (uint32_t s = first_sender; s < first_sender + senders; ++s)
            noc_semaphore_inc(worker_noc(s, mailbox + X_GO), 1);
        noc_semaphore_wait(word(mailbox, X_ARRIVE), senders);
        noc_semaphore_set(word(mailbox, X_ARRIVE), 0);
        for (uint32_t at = 0; at < image; at += chunk)
            mcast::write(cb0 + at, grid(cb0 + at), chunk, workers - 1);
        noc_async_write_barrier();
        mcast::flag(mailbox + X_ONE, grid(mailbox + X_READY), workers - 1);
        noc_async_write_barrier();
        noc_semaphore_set(word(mailbox, X_ONE), 0);
        noc_semaphore_set(word(mailbox, X_READY), 1);
    } else if (w >= first_sender && w < first_sender + senders) {
        noc_semaphore_inc(worker_noc(root_w, mailbox + X_COUNT), 1);
        const uint32_t s = w - first_sender;
        const uint32_t base = cb0 + slice_bytes * s;
        const uint32_t stage = (s == senders - 1) ? cb0 : (cb0 + slice_bytes * (senders - 1));
        for (uint32_t r = 0; r < rows; ++r)
            noc_async_read_one_packet(x.get_noc_addr(r, row_bytes * s), stage + row_bytes * r, row_bytes);
        noc_async_read_barrier();
        noc_async_read_one_packet_set_state(get_noc_addr(stage), 32);
        for (uint32_t r = 0; r < rows; ++r) {
#pragma GCC unroll 4
            for (uint32_t f = 0; f < faces; ++f)
                noc_async_read_one_packet_with_state<false>(stage + row_bytes * r + 32 * f, base + (8 * f + r) * 32);
        }
        noc_async_read_inc_num_issued(faces * rows);
        noc_async_read_barrier();
        noc_semaphore_wait(word(mailbox, X_GO), 1);
        noc_semaphore_set(word(mailbox, X_GO), 0);
        noc_async_write_one_packet(base, worker_noc(root_w, base), slice_bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(worker_noc(root_w, mailbox + X_ARRIVE), 1);
    } else {
        // Heavyweight 28-page workers (w=0..71) + spare light workers: zero wait.
        noc_semaphore_inc(worker_noc(root_w, mailbox + X_COUNT), 1);
    }
}
} // namespace shared_gu_xcast

void kernel_main() {
    using namespace shared_pool;
    constexpr uint32_t side=get_compile_time_arg_val(0), cb=side?4:1;
    constexpr auto xa=TensorAccessorArgs<1>();
    constexpr auto ya=TensorAccessorArgs<decltype(xa)::next_compile_time_args_offset()>();
    const uint32_t w=get_arg_val<uint32_t>(2), rows=get_arg_val<uint32_t>(3);
    const uint32_t box=get_arg_val<uint32_t>(7),mid=get_arg_val<uint32_t>(8);
#ifdef SHARED_CORNER
    if constexpr (side) if (w==xcast::workers-1) {
        noc_semaphore_inc(shared_gu_xcast::worker_noc(shared_gu_xcast::root_w,box+xcast::X_COUNT),1);
        xcast::collect(box);
        noc_async_atomic_barrier();
        return;
    }
#endif
    const auto x=TensorAccessor(xa,get_arg_val<uint32_t>(0),gate?10240:4608);
    const auto y=TensorAccessor(ya,get_arg_val<uint32_t>(1),gate?4608:20480);
    if constexpr (!side) {
        if constexpr (gate) {
            shared_gu_xcast::run(box,w,x,rows,get_write_ptr(0));
        } else {
            shared_down_xcast::run(box,w,x,get_write_ptr(0));
        }
    } else if constexpr (gate) {
        if (w<72) {
            // Issue CB10 job-header read asynchronously on trid=15 (overlapped with all 28 weight reads).
            cb_reserve_back(10,1);
            noc_async_read_set_trid(15);
            noc_async_read_one_packet(TensorAccessor(xa,get_arg_val<uint32_t>(9),320).get_noc_addr(0),get_write_ptr(10),320);
        }
    }
    // Both NoCs fetch one half of each page. Prime all K reads upfront (<=28 packets)
    // with distinct TRIDs (1..14, zero aliasing across all 14 Down pages).
    constexpr uint32_t half = 2304;
    cb_reserve_back(cb, (gate ? 28 : 14) * 8);
    const uint32_t base = get_write_ptr(cb);
#ifdef SHARED_STASH
    // An earlier program may have brought the first ones already (v41_weight_prefetch_io.cpp), but not on worker 0, which was waiting for the input meanwhile. SHARED_STASH: the buffer with their line.
    invalidate_l1_cache();
    const uint32_t there = w ? reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_write_ptr(SHARED_STASH))[side] : 0;
#else
    constexpr uint32_t there = 0;
#endif
    uint32_t issued = 0;
    const uint32_t n_tasks = tasks(w);
    const uint32_t c0 = task(w, 0).pages / chunk;
    for (uint32_t i = 0; i < n_tasks; ++i) {
        const auto t = task(w, i);
        const uint32_t a = t.op == 0 ? get_arg_val<uint32_t>(4) : t.op == 1 ? get_arg_val<uint32_t>(5) : get_arg_val<uint32_t>(6);
        const auto matrix = TensorAccessor(xa, a, 4608);
        for (uint32_t k = 0; k < t.pages; k += chunk) {
            noc_async_read_set_trid(1 + issued % 14);
            for (uint32_t j = 0; j < chunk; ++j) {
                if (issued * chunk + j < there) continue;
                const uint32_t p = t.stripe * Own::pitch + t.start + k + j;
                noc_async_read_one_packet(matrix.get_noc_addr(p, side * half), base + (issued * chunk + j) * 4608 + side * half, half);
            }
            ++issued;
        }
    }
    noc_async_read_set_trid(0);
    if constexpr (!side) {
        for (uint32_t i = 0; i < issued; ++i) {
            noc_async_read_barrier_with_trid(1 + i % 14);
            cb_push_back(cb, chunk * 8);
        }
        noc_async_atomic_barrier();
    } else {
        if constexpr (gate) {
            if (w < 72) {
                noc_async_read_barrier_with_trid(15);
                cb_push_back(10, 1);
            }
        }
        cb_reserve_back(0, xt);
        xcast::collect(box);
        cb_push_back(0, xt);

        auto* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mid + ready);
        uint64_t sh_fence_addr[8];
        uint8_t sh_fence_mask = 0u;
        const uint32_t sh_fence_l1 = get_write_ptr(3);
        const auto t0 = task(w, 0);
        const bool need_cb2 = (n_tasks > 1 && task(w, 1).start != 0) || t0.start != 0;
        bool cb2_done = !need_cb2;
        bool t0_done = false;
        bool sent_atomic = false;

        auto load_cb2 = [&]() {
            cb_reserve_back(2, 1);
            const uint32_t wide = get_write_ptr(2);
            noc_async_read_set_trid(15);
            noc_async_read_one_packet(get_noc_addr(mid + prefix), wide, 512);
            noc_async_read_one_packet(get_noc_addr(mid + prefix + 512), wide + 1024, 512);
            for (uint32_t z = 0; z < 4096; z += 256)
                if (z >= 2048 || z % 1024 >= 512)
                    noc_async_read_one_packet(get_noc_addr(MEM_ZEROS_BASE), wide + z, 256);
            noc_async_read_barrier_with_trid(15);
            noc_async_read_set_trid(0);
            noc_semaphore_set(flag, 0);
            cb_push_back(2, 1);
            cb2_done = true;
        };

        auto finish_t0_send = [&]() {
            cb_wait_front(17, 1);
            const auto c = get_virtual_coord_from_worker_logical_coord(t0.target % 11, t0.target / 11);
            noc_async_write_one_packet(get_read_ptr(17), get_noc_addr(c.x, c.y, mid + prefix), 1024);
            noc_async_write_barrier();
            cb_pop_front(17, 1);
            noc_semaphore_inc(get_noc_addr(c.x, c.y, mid + ready), 1);
            sent_atomic = true;
            t0_done = true;
        };

        auto finish_t0_down_y = [&]() {
            cb_wait_front(16, 1);
            invalidate_l1_cache();
            const uint32_t src = get_read_ptr(16);
            for (uint32_t r = 0; r < rows; ++r) {
                const auto dest = y.get_noc_addr(r, 128 * t0.stripe);
#ifdef __riscv
                noc_async_write_one_packet<true, true>(src + r * 64, dest, 64);
                noc_async_write_one_packet<true, true>(src + (8 + r) * 64, dest + 64, 64);
                const uint32_t bk = r & 7u;
                const volatile tt_l1_ptr uint32_t* s =
                    reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src + (8 + r) * 64);
                volatile tt_l1_ptr uint32_t* d =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sh_fence_l1 + bk * 16u);
                d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = s[3];
                sh_fence_addr[bk] = dest + 64;
                sh_fence_mask |= static_cast<uint8_t>(1u << bk);
#else
                noc_async_write_one_packet(src + r * 64, dest, 64);
                noc_async_write_one_packet(src + (8 + r) * 64, dest + 64, 64);
#endif
            }
#ifdef __riscv
            noc_async_posted_writes_flushed();
#else
            noc_async_write_barrier();
#endif
            cb_pop_front(16, 1);
            t0_done = true;
        };

        for (uint32_t i = 0; i < issued; ++i) {
            noc_async_read_barrier_with_trid(1 + i % 14);
            cb_push_back(cb, chunk * 8);
            // Opportunistically overlap CB2 prefix load and Task-0 prefix send / Down y write.
            if (!cb2_done && *flag >= 1u) load_cb2();
            if (!t0_done && n_tasks > 1 && i + 1 >= c0) {
                if (t0.send()) {
                    if (cb_pages_available_at_front(17, 1)) finish_t0_send();
                } else if constexpr (!gate) {
                    if (cb_pages_available_at_front(16, 1)) finish_t0_down_y();
                }
            }
        }

        for (uint32_t i = 0; i < n_tasks; ++i) {
            if (i == 0 && t0_done) continue;
            const auto t = task(w, i);
            if (t.send()) {
                cb_wait_front(17, 1);
                const auto c = get_virtual_coord_from_worker_logical_coord(t.target % 11, t.target / 11);
                noc_async_write_one_packet(get_read_ptr(17), get_noc_addr(c.x, c.y, mid + prefix), 1024);
                noc_async_write_barrier();
                cb_pop_front(17, 1);
                noc_semaphore_inc(get_noc_addr(c.x, c.y, mid + ready), 1);
                sent_atomic = true;
            } else {
                if constexpr (gate) if (!t.op) continue;
                if (t.start && !cb2_done) {
                    noc_semaphore_wait(flag, 1);
                    load_cb2();
                }
                cb_wait_front(16, 1);
                const uint32_t src = get_read_ptr(16);
                if constexpr (gate) {
                    if (rows < 8) {
                        noc_async_read_one_packet(get_noc_addr(MEM_ZEROS_BASE), src + rows * 32, (8 - rows) * 32);
                        noc_async_read_one_packet(get_noc_addr(MEM_ZEROS_BASE), src + (8 + rows) * 32, (8 - rows) * 32);
                        noc_async_read_barrier();
                    }
                    noc_async_write_one_packet(src, y.get_noc_addr(t.stripe / 9, (t.stripe % 9) * 512), 512);
                    noc_async_write_barrier();
                } else {
                    invalidate_l1_cache();
                    for (uint32_t r = 0; r < rows; ++r) {
                        const auto dest = y.get_noc_addr(r, 128 * t.stripe);
#ifdef __riscv
                        noc_async_write_one_packet<true, true>(src + r * 64, dest, 64);
                        noc_async_write_one_packet<true, true>(src + (8 + r) * 64, dest + 64, 64);
                        const uint32_t bk = r & 7u;
                        const volatile tt_l1_ptr uint32_t* s =
                            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src + (8 + r) * 64);
                        volatile tt_l1_ptr uint32_t* d =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sh_fence_l1 + bk * 16u);
                        d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = s[3];
                        sh_fence_addr[bk] = dest + 64;
                        sh_fence_mask |= static_cast<uint8_t>(1u << bk);
#else
                        noc_async_write_one_packet(src + r * 64, dest, 64);
                        noc_async_write_one_packet(src + (8 + r) * 64, dest + 64, 64);
#endif
                    }
#ifdef __riscv
                    noc_async_posted_writes_flushed();
#else
                    noc_async_write_barrier();
#endif
                }
                cb_pop_front(16, 1);
            }
        }
#ifdef __riscv
        if constexpr (!gate) {
            if (sh_fence_mask) {
                noc_async_posted_writes_flushed();
                asm volatile("fence" ::: "memory");
                for (uint32_t bk = 0u; bk < 8u; ++bk) {
                    if (sh_fence_mask & (1u << bk)) {
                        noc_async_write_one_packet<true, false>(sh_fence_l1 + bk * 16u, sh_fence_addr[bk], 16u);
                        noc_async_write_barrier();
                    }
                }
            }
        }
#endif
        if (sent_atomic) noc_async_atomic_barrier();
    }
}
