#pragma once
#include "v41_graph.hpp"
#include "v41_attention_rope.hpp"

namespace tiled {
constexpr uint32_t capacity = RAPIDTT_ATTN_PREFIX;
constexpr uint32_t pitch = RAPIDTT_TILED_PITCH;
constexpr uint32_t chunks = RAPIDTT_TILED_CHUNKS;
#ifdef RAPIDTT_TILED_DRAFT
constexpr uint32_t block = RAPIDTT_TILED_DRAFT;
static_assert(capacity == 0 && pitch == chunks && chunks == (128+block+31)/32);

// Row zero holds the committed length, not the position of a visible key.
// Later queries still use their own phase, even past the target context.
struct View {
    uint32_t pos, local, n;
    View(const volatile uint32_t* meta, uint32_t slots) :
        pos(meta[0]), local(pos < 128 ? pos : 128),
        n(meta[1] < slots ? local+block : 0) {}
#else
static_assert(capacity == 0 || capacity == attn::context/2 || capacity == attn::context);
static_assert(pitch == 20 && chunks == 4+(capacity > 512 ? 512 : capacity)/32);

// Visibility comes from this row, never from the last row that was written into its slot.
// Control word 4 is the hole of a row in a drafted tree: its position in the slot minus its position in the text (0 for every other row). The counts and the
// end of the window follow the position in the text, lpos; the row's own entries are at its position in the slot, pos. A hole that is not valid (more than pos,
// or 32 or more) sees nothing.
struct View {
    uint32_t pos, slot, hole, lpos, local, visible, n;
    View(const volatile uint32_t* meta, uint32_t slots) :
        pos(meta[0]), slot(meta[1]), hole(meta[4]), lpos(hole <= pos ? pos-hole : pos),
        local(lpos < 128 ? lpos+1 : 128),
        visible(attn::visible(lpos)),
        n(pos < attn::context && slot < slots && hole <= pos && hole < 32 ?
          local+(visible > 512 ? 512 : visible) : 0) {}
#endif
    uint32_t tiles() const { return (n+31)/32; }
};

// A head owns two 64-byte lines of every tile in its matrix row. No read-
// modify-write of a neighbour, even for the in-place softmax.
template <bool write, class Pages>
inline void transfer(const Pages& pages, uint32_t first, uint32_t head,
                     uint32_t* row, uint32_t tiles) {
    const uint32_t line = (head%32)/16*2048 + head%16*64;
    for (uint32_t i = 0; i < tiles; ++i) {
        for (uint32_t f = 0; f < 2; ++f) {
            const auto addr = pages.get_noc_addr(first+i, line+f*1024);
            const auto local = (uint32_t)(row+i*32+f*16);
            if constexpr (write) noc_async_write(local, addr, 64);
            else noc_async_read(addr, local, 64);
        }
    }
}
}  // namespace tiled
