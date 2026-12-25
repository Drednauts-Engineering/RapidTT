#include "api/dataflow/dataflow_api.h"
#include "v41_settle.hpp"
#ifdef RAPIDTT_INDEX_FIRST
#include "v41_index_gate.hpp"
#endif

void kernel_main() {
    constexpr bool write = get_compile_time_arg_val(0);
    constexpr auto args = TensorAccessorArgs<1>();
    const uint32_t first = get_arg_val<uint32_t>(0), stride = get_arg_val<uint32_t>(1);
    const uint32_t batch = get_arg_val<uint32_t>(2), panels = get_arg_val<uint32_t>(3);
    const uint32_t strips = get_arg_val<uint32_t>(4), blocks = get_arg_val<uint32_t>(5);
#ifdef RAPIDTT_INDEX_FIRST
    if (!index_query_live<write>(TensorAccessor(args, get_arg_val<uint32_t>(9), 1024), batch)) return;
#endif
    if constexpr (!write) {
        [[maybe_unused]] const auto x = TensorAccessor(args,get_arg_val<uint32_t>(6),blocks*1024);
        const auto w = TensorAccessor(args,get_arg_val<uint32_t>(7),4096);
        for (uint32_t i = first; i < panels*strips; i += stride) {
            const uint32_t panel = i/strips, base = i%strips*blocks;
            for (uint32_t k = 0; k < blocks; ++k) {
                cb_reserve_back(0,2);
                const uint32_t p = get_write_ptr(0);
                noc_async_read(w.get_noc_addr(base+k), p+4096, 4096);
                // One face per live row. Unused faces are never consumed.
                uint32_t face = p;
                for (uint32_t b = panel; b < batch; b += panels, face += 1024) {
                    noc_async_read(x.get_noc_addr(b,k*1024), face, 1024);
                }
                noc_async_read_barrier();
                cb_push_back(0,2);
            }
        }
    } else {
        const uint32_t padded = (strips+3)/4*4;
        const auto dst = TensorAccessor(args,get_arg_val<uint32_t>(8),padded*16);
        for (uint32_t i = first; i < panels*strips; i += stride) {
            // A disjoint 16-byte DRAM write per strip. The final strip also
            // owns any padding to the graph's 64-byte row pitch.
            const uint32_t strip = i%strips;
            const uint32_t words = strip+1 == strips ? (padded-strip)*4 : 4;
            cb_wait_front(16,1);
            auto* y = reinterpret_cast<uint32_t*>(get_read_ptr(16));
            for (uint32_t b = i/strips; b < batch; b += panels, y += 256) {
                for (uint32_t r = 0; r < 4; ++r) {
                    y[r] = y[r*16+6];
                }
                for (uint32_t j = 4; j < words; ++j) y[j] = 0;
                settle((uint32_t)(y+words-1));
                noc_async_write((uint32_t)y,dst.get_noc_addr(b,strip*16),words*4);
            }
            noc_async_write_barrier();
            cb_pop_front(16,1);
        }
    }
}
