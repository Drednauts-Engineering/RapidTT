// The features of the target for the draft model: the sum of their three parts, the norm, and BF16. A core has a row.
#include "api/dataflow/dataflow_api.h"
#include "internal/firmware_common.h"
#ifndef __riscv
#ifndef noc_async_read_one_packet
#define noc_async_read_one_packet noc_async_read
#endif
#ifndef noc_async_write_one_packet
#define noc_async_write_one_packet noc_async_write
#endif
#endif

namespace {
inline uint32_t carg(uint32_t i) { return get_common_arg_val<uint32_t>(DRAFT_FEAT_CRA_BASE + i); }
}  // namespace

void kernel_main() {
    constexpr bool write = get_compile_time_arg_val(0);  // 0=NCRISC reader, 1=BRISC writer
    constexpr auto args = TensorAccessorArgs<1>();
    constexpr uint32_t width = 5120u, tiles = 5u, fp32_tile = 4096u, bf16_tile = 2048u;
    const uint32_t batch = carg(5), gx = carg(6);
    const uint32_t row = get_absolute_logical_y() * gx + get_absolute_logical_x();
    if (row >= batch) return;

    if constexpr (!write) {
        const auto p0 = TensorAccessor(args, carg(0), width * 4u);
        const auto p1 = TensorAccessor(args, carg(1), width * 4u);
        const auto p2 = TensorAccessor(args, carg(2), width * 4u);
        const auto gamma = TensorAccessor(args, carg(3), width * 4u);
        // Pass 1: stream the 5 FP32 tiles of parts 37, 38, 39 (3 tiles/step into CB0).
        for (uint32_t t = 0; t < tiles; ++t) {
            cb_reserve_back(0, 3);
            const uint32_t dst = get_write_ptr(0);
            const uint32_t off = t * fp32_tile;
            noc_async_read_one_packet(p0.get_noc_addr(row, off), dst, fp32_tile);
            noc_async_read_one_packet(p1.get_noc_addr(row, off), dst + fp32_tile, fp32_tile);
            noc_async_read_one_packet(p2.get_noc_addr(row, off), dst + 2u * fp32_tile, fp32_tile);
            noc_async_read_barrier();
            cb_push_back(0, 3);
        }
        // Pass 2: stream the 5 FP32 tiles of main_norm gamma (1 tile/step into CB0).
        for (uint32_t t = 0; t < tiles; ++t) {
            cb_reserve_back(0, 1);
            noc_async_read_one_packet(gamma.get_noc_addr(0, t * fp32_tile), get_write_ptr(0), fp32_tile);
            noc_async_read_barrier();
            cb_push_back(0, 1);
        }
    } else {
        const auto main_x = TensorAccessor(args, carg(4), width * 2u);
        for (uint32_t t = 0; t < tiles; ++t) {
            cb_wait_front(16, 1);
            noc_async_write_one_packet(get_read_ptr(16), main_x.get_noc_addr(row, t * bf16_tile), bf16_tile);
            noc_async_write_barrier();
            cb_pop_front(16, 1);
        }
    }
}
