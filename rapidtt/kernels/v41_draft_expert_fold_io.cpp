// The results of the experts of the draft model become the sum of a row, on 10x10 cores: 256 columns for each.
// CB0 = 4096 B (4 terms x 256 floats), CB8 = 64 B (rowmap/valid), CB16 = 4096 B (the first 1024 B = 256 floats are written).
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
inline uint32_t carg(uint32_t i) { return get_common_arg_val<uint32_t>(DRAFT_EXP_CRA_BASE + i); }
}  // namespace

void kernel_main() {
    constexpr bool write = get_compile_time_arg_val(0);  // 0=NCRISC reader, 1=BRISC writer
    constexpr auto args = TensorAccessorArgs<1>();
    constexpr uint32_t width = 5120u, cols = 256u, bytes = cols * 4u, bands = width / cols, slots = 15u;
    const uint32_t task = get_absolute_logical_y() * 10u + get_absolute_logical_x();
    const uint32_t row = task / bands, band = task % bands, offset = band * bytes;

    if constexpr (!write) {
        const auto rowmap = TensorAccessor(args, carg(0), 64u);
        const auto routed = TensorAccessor(args, carg(1), width * 4u);
        const auto common = TensorAccessor(args, carg(2), width * 4u);
        const auto peer = TensorAccessor(args, carg(4), 2048u);

        cb_reserve_back(8, 1);
        cb_reserve_back(0, 1);
        const uint32_t map = get_write_ptr(8), tile = get_write_ptr(0);
        noc_async_read_one_packet(rowmap.get_noc_addr(row), map, 64u);
        noc_async_read_one_packet(common.get_noc_addr(row, offset), tile + 3u * bytes, bytes);
        noc_async_read_barrier();
#ifdef ARCH_BLACKHOLE
        invalidate_l1_cache();
#endif
        auto* indices = reinterpret_cast<volatile uint32_t*>(map);
        const uint32_t s0 = indices[0], s1 = indices[1], s2 = indices[2];
        const bool valid = s0 < 2u * slots && s1 < 2u * slots && s2 < 2u * slots;
        if (valid) {
            const uint32_t idx[3] = {s0, s1, s2};
            for (uint32_t i = 0; i < 3u; ++i) {
                const uint32_t s = idx[i];
                if (s < slots) {
                    noc_async_read_one_packet(routed.get_noc_addr(s, offset), tile + i * bytes, bytes);
                } else {
                    noc_async_read_one_packet(
                        peer.get_noc_addr((s - slots) * 10u + (band >> 1), (band & 1u) * bytes),
                        tile + i * bytes, bytes);
                }
            }
            noc_async_read_barrier();
        }
        indices[0] = valid ? 1u : 0u;
        cb_push_back(8, 1);
        cb_push_back(0, 1);
    } else {
        const auto dst = TensorAccessor(args, carg(3), width * 4u);
        cb_wait_front(16, 1);
        noc_async_write_one_packet(get_read_ptr(16), dst.get_noc_addr(row, offset), bytes);
        noc_async_write_barrier();
        cb_pop_front(16, 1);
    }
}
