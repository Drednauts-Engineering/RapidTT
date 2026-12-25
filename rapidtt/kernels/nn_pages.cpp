#include "api/dataflow/dataflow_api.h"

// Copies the pages [first, end) of a tensor to the same places of another one. Both have pages of the same size, in DRAM or L1.
// The kernel runs on NoC 0 for both directions (docs/engine.md, 5).
void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0), end = get_arg_val<uint32_t>(1);
    const uint32_t from = get_common_arg_val<uint32_t>(0), to = get_common_arg_val<uint32_t>(1);
    constexpr uint32_t page = get_compile_time_arg_val(0), together = get_compile_time_arg_val(1);
    constexpr auto from_args = TensorAccessorArgs<2>();
    constexpr auto to_args = TensorAccessorArgs<from_args.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(from_args, from, page);
    const auto dst = TensorAccessor(to_args, to, page);
    const uint32_t room = get_write_ptr(0);
    for (uint32_t i = first; i < end; i += together) {
        const uint32_t n = end - i < together ? end - i : together;
        for (uint32_t k = 0; k < n; ++k)
            noc_async_read_page(i + k, src, room + k * page);
        noc_async_read_barrier();
        for (uint32_t k = 0; k < n; ++k)
            noc_async_write_page(i + k, dst, room + k * page);
        noc_async_write_barrier();
    }
}
