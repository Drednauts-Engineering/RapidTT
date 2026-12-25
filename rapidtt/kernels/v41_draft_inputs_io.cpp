// The norms and rotations before the attention of the draft model.
//   * DRAFT_PREP_SEED=1: 3*B cores cut kv3[B, 1536] (3 layers x 2 KiB) into draft.kv.{0,1,2}.
//   * DRAFT_PREP_QA=1: 10 cores at (0..4, 2..3) prepare Q_a, K and V of 5 rows, and tell the wire (7,0),(4,1), which has sent the pages 0..9 meanwhile.
#include "api/dataflow/dataflow_api.h"
#include "internal/firmware_common.h"
#include "v41_rope.hpp"
#ifdef ARCH_BLACKHOLE
#include "internal/tt-1xx/cache.h"
#endif
#ifndef __riscv
#ifndef noc_async_read_one_packet
#define noc_async_read_one_packet noc_async_read
#endif
#ifndef noc_async_write_one_packet
#define noc_async_write_one_packet noc_async_write
#endif
#endif

namespace {
inline uint32_t carg(uint32_t i) { return get_common_arg_val<uint32_t>(DRAFT_PREP_CRA_BASE + i); }
}  // namespace

void kernel_main() {
    constexpr bool write = get_compile_time_arg_val(0);  // 0=NCRISC reader, 1=BRISC writer
    constexpr auto args = TensorAccessorArgs<1>();
    const uint32_t lx = get_absolute_logical_x();
    const uint32_t ly = get_absolute_logical_y();

#ifdef DRAFT_PREP_SEED
    // Common args: [0]=ctrl, [1]=kv3, [2..4]=norm0..2, [5..7]=win0..2, [8]=slots, [9]=batch, [10]=gx
    const uint32_t slots = carg(8), batch = carg(9), gx = carg(10);
    const uint32_t idx = ly * gx + lx;
    if (idx >= 3u * batch) return;
    const uint32_t layer = idx / batch, r = idx % batch;

    if constexpr (!write) {
        const auto ctrl = TensorAccessor(args, carg(0), 1024u);
        const auto kv3 = TensorAccessor(args, carg(1), 3u * 512u * 4u);
        const auto kvnorm = TensorAccessor(args, carg(2u + layer), dsa_row::head * 4u).get_noc_addr(0);
        cb_reserve_back(8, 1);
        cb_reserve_back(0, 2);
        const uint32_t p = get_write_ptr(0), x = p + dsa_row::coeffs * 4u;
        noc_async_read_one_packet(ctrl.get_noc_addr(r), get_write_ptr(8), 64u);
        noc_async_read_one_packet(ctrl.get_noc_addr(r, dsa_row::phase_offset), p + 256u, 256u);
        noc_async_read_one_packet(kv3.get_noc_addr(r, layer * 512u * 4u), x, 512u * 4u);
        noc_async_read_one_packet(kvnorm, x + 512u * 4u, 512u * 4u);
        noc_async_read_barrier();
#ifdef ARCH_BLACKHOLE
        invalidate_l1_cache();
#endif
        dsa_row::interleave(p);
        cb_push_back(8, 1);
        cb_push_back(0, 2);
    } else {
        const auto window = TensorAccessor(args, carg(5u + layer), dsa_row::head * 4u);
        cb_wait_front(8, 1);
#ifdef ARCH_BLACKHOLE
        invalidate_l1_cache();
#endif
        const auto* meta = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(8));
        const uint32_t pos = meta[0], slot = meta[1];
        cb_pop_front(8, 1);
        cb_wait_front(16, 1);
        const uint32_t x = get_read_ptr(16) + dsa_row::coeffs * 4u;
        if (pos < RAPIDTT_ATTN_CONTEXT && slot < slots) {
            noc_async_write_one_packet(x, window.get_noc_addr(slot * 160u + pos % 160u), 512u * 4u);
            noc_async_write_barrier();
        }
        cb_pop_front(16, 1);
    }
#elif defined(DRAFT_PREP_QA)
    // 10 cores at (0..4, 2..3): r = lx (0..4), kv = (ly == 3).
    // Common args: [0]=ctrl, [1]=merged, [2]=kvnorm, [3]=fresh, [4]=coeffs, [5]=wire_a0, [6]=slots, [7]=offset, [8]=box
    const uint32_t r = lx;
    const bool kv = (ly == 3u);
    const uint32_t slots = carg(6), offset = carg(7), box = carg(8);

    if constexpr (!write) {
        const auto ctrl = TensorAccessor(args, carg(0), 1024u);
        const auto merged = TensorAccessor(args, carg(1), 34560u * 4u);
        const auto kvnorm = TensorAccessor(args, carg(2), dsa_row::head * 4u).get_noc_addr(0);
        cb_reserve_back(8, 1);
        cb_reserve_back(0, 2);
        const uint32_t p = get_write_ptr(0), x = p + dsa_row::coeffs * 4u;
        noc_async_read_one_packet(ctrl.get_noc_addr(r), get_write_ptr(8), 64u);
        noc_async_read_one_packet(ctrl.get_noc_addr(r, dsa_row::phase_offset), p + 256u, 256u);
        if (kv) {
            noc_async_read_one_packet(merged.get_noc_addr(r, 34048u * 4u), x, 512u * 4u);
            noc_async_read_one_packet(kvnorm, x + 512u * 4u, 512u * 4u);
        } else {
            noc_async_read_one_packet(merged.get_noc_addr(r, 32768u * 4u), x, 1280u * 4u);
        }
        noc_async_read_barrier();
#ifdef ARCH_BLACKHOLE
        invalidate_l1_cache();
#endif
        dsa_row::interleave(p);
        cb_push_back(8, 1);
        cb_push_back(0, 2);
    } else {
        const auto fresh = TensorAccessor(args, carg(3), dsa_row::head * 4u);
        const auto coeffs = TensorAccessor(args, carg(4), dsa_row::coeffs * 4u);
        const auto wire = TensorAccessor(args, carg(5), 2048u);
        cb_wait_front(8, 1);
#ifdef ARCH_BLACKHOLE
        invalidate_l1_cache();
#endif
        const auto* meta = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(8));
        const uint32_t pos = meta[0], slot = meta[1];
        cb_pop_front(8, 1);
        cb_wait_front(16, 1);
        const uint32_t p = get_read_ptr(16), x = p + dsa_row::coeffs * 4u;
        if (pos < RAPIDTT_ATTN_CONTEXT && slot < slots) {
            if (kv) {
                noc_async_write_one_packet(x, fresh.get_noc_addr(r), 512u * 4u);
                noc_async_write_one_packet(x, wire.get_noc_addr(offset + r), 2048u);
            } else {
                noc_async_write_one_packet(p, coeffs.get_noc_addr(r), dsa_row::coeffs * 4u);
                noc_async_write_one_packet(p, wire.get_noc_addr(offset + 5u + r / 4u, (r % 4u) * 512u), 512u);
            }
            noc_async_write_barrier();
        }
        cb_pop_front(16, 1);
        // Tell the cores of the wire (7, 0) and (4, 1), when all writes have arrived.
        if (box) {
            const auto w0 = get_virtual_coord_from_worker_logical_coord(7u, 0u);
            const auto w1 = get_virtual_coord_from_worker_logical_coord(4u, 1u);
            noc_semaphore_inc(get_noc_addr(w0.x, w0.y, box), 1);
            noc_semaphore_inc(get_noc_addr(w1.x, w1.y, box), 1);
            noc_async_atomic_barrier();
        }
    }
#endif
}
