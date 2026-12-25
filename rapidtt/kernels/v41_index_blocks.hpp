#pragma once
#include "v41_graph.hpp"
#include "v41_attention_rope.hpp"

namespace index_blocks {
constexpr uint32_t page = 2048, width = 8, top = 512;
constexpr uint32_t score_pages = attn::context/page, max_pages = score_pages/width;
static_assert(attn::context == (1u << 20) && RAPIDTT_ATTN_PREFIX == attn::context);

// Candidate buffers need not be initialized when every visible key fits.
template<class Ctrl>
inline uint32_t live(const Ctrl& ctrl, uint32_t row, uint32_t addr) {
    noc_async_read(ctrl.get_noc_addr(row), addr, 64);
    noc_async_read_barrier();
    auto* meta = reinterpret_cast<const volatile uint32_t*>(addr);
    const uint32_t pos = meta[0];
#ifdef RAPIDTT_SLOT_CONTEXT
    const uint32_t n = pos < RAPIDTT_SLOT_CONTEXT && meta[1] < RAPIDTT_SLOTS ? attn::visible(pos) : 0;
#else
    const uint32_t n = pos < attn::context && meta[1] == 0 ? attn::visible(pos) : 0;
#endif
    return n > page*width ? n : 0;
}
} // namespace index_blocks
