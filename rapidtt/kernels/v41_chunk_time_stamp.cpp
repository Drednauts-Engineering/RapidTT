// A time stamp around the admission of the experts (chunk_experts.Split). One work item; each marker
// overwrites its own 64-B page; the host reads after the admission completed.
#include "v41_graph.hpp"
void kernel_main() {
    const auto tick=get_timestamp();
    auto* p=graph_buf();
    const uint32_t pos=graph_arg(2);
    p[0]=tick;p[1]=tick>>32;p[2]=pos;p[3]=0x75327374;
    noc_async_write(reinterpret_cast<uintptr_t>(p),graph_mem(0,64).get_noc_addr(pos),64);
    noc_async_write_barrier();
}
