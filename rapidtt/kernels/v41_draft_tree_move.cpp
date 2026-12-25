// Moves the rows of an accepted leaf to their places: a core for every plane, all at the same time. The words are those of v41_fork: [2 + N, 16] uint32.
#include "api/dataflow/dataflow_api.h"
#include "internal/firmware_common.h"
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
inline uint32_t carg(uint32_t i) { return get_common_arg_val<uint32_t>(DRAFT_RELOC_CRA_BASE + i); }
}  // namespace

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    const uint32_t plan_addr = carg(0), n = carg(1), gx = carg(2);
    const uint32_t i = get_absolute_logical_y() * gx + get_absolute_logical_x();
    if (i >= n) return;

    const auto plan = TensorAccessor(args, plan_addr, 64u);
    const uint32_t base = get_write_ptr(0);
    auto* slots = reinterpret_cast<volatile uint32_t*>(base);
    auto* info = reinterpret_cast<volatile uint32_t*>(base + 64u);
    const uint32_t row = base + 128u;
    noc_async_read_one_packet(plan.get_noc_addr(0), base, 64u);
    noc_async_read_one_packet(plan.get_noc_addr(2u + i), base + 64u, 64u);
    noc_async_read_barrier();
#ifdef ARCH_BLACKHOLE
    invalidate_l1_cache();
#endif

    const uint32_t src = slots[0], dst = slots[1];
    const uint32_t addr = info[0], bytes = info[1], stride = info[2], pages = info[3];
    const auto mem = TensorAccessor(args, addr, bytes);
    for (uint32_t off = 0; off < pages; ++off) {
        noc_async_read_one_packet(mem.get_noc_addr(src * stride + off), row, bytes);
        noc_async_read_barrier();
        noc_async_write_one_packet(row, mem.get_noc_addr(dst * stride + off), bytes);
        noc_async_write_barrier();
    }
}
