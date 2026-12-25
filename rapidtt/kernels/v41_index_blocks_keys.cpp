#include "v41_graph.hpp"
#ifdef RAPIDTT_PAGED_KV
#include "v41_kv_pages.hpp"
#endif

namespace {
// Eight keys have 128 bytes in each of two faces, 256 bytes apart. Read the
// whole span once. For the first block of each pair land it directly in the
// output tile. For the other leave room for the exponents too: if both faces
// are in the top half, they are close enough to get in the same request.
constexpr uint32_t span = 384, pair_bytes = 64+576;
constexpr uint32_t exponent(uint32_t buf, uint32_t i) { return buf+pair_bytes*(i/2)+64*(i%2); }
constexpr uint32_t payload(uint32_t packed, uint32_t i) { return packed+1088*(i/4)+64+512*(i/2%2); }
constexpr uint32_t offset(uint32_t id) { return id%4 == 1 ? 192 : 64; }

inline void assemble(uint32_t packed, uint32_t buf, const volatile uint32_t* ids) {
    // Fill the two holes left by each direct transfer. The NoC does the local
    // copies while the RISC transposes the exponent lines of both tiles.
#pragma GCC unroll 4
    for (uint32_t i = 1; i < 8; i += 2) {
        const auto from = get_noc_addr(exponent(buf, i)+offset(ids[i]));
        const uint32_t to = payload(packed, i)+128;
        noc_async_read(from, to, 128);
        noc_async_read(from+256, to+256, 128);
    }
#pragma GCC unroll 8
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t id = ids[i];
        const auto src = exponent(buf, i)+32*(id/2%2)+8*(id%2);
        const auto dst = packed+1088*(i/4)+32*(i/2%2)+8*(i%2);
        const auto* a = reinterpret_cast<const volatile uint32_t*>(src);
        auto* b = reinterpret_cast<volatile uint32_t*>(dst);
        const uint32_t x = a[0], y = a[1], z = a[4], w = a[5];
        b[0] = x; b[1] = y; b[4] = z; b[5] = w;
    }
    noc_async_read_barrier();
}
}

// L20's sorted list of 2048 eight-key blocks is common to four later
// indexers. Construct their packed BFP8_b panels once, before L24. No
// numeric conversion: copy exponent and payload bytes to matching faces.
void kernel_main() {
    const auto ctrl = graph_mem(0,1024), keys = graph_mem(1,1088);
    const auto blocks = graph_mem(2,8192), out = graph_mem(3,1088);
    const uint32_t buf = get_write_ptr(GRAPH_SIDE), packed = buf+128, room = packed+2*1088;
    static_assert(128+2*1088+4*pair_bytes <= 5504 && MEM_ZEROS_SIZE >= 512);
#ifdef RAPIDTT_PAGED_KV
    static_assert(dsa_paged::RATIO == 1u);
    const auto pt_mem = graph_mem(4, 1024);
    const uint32_t pt_buf = buf+5632;
    uint32_t cached_slot = dsa_paged::INVALID;
#endif
    // One column tile of each of four consecutive panels: consume a whole
    // 64-byte line of block IDs. Start different groups on different rows.
    const uint32_t k = graph_first()%4, rows = graph_tasks()/512, step = graph_stride()/4;
    if (graph_first()/4 >= step) return;
    const auto zeros = get_noc_addr(MEM_ZEROS_BASE);
    const auto* meta = reinterpret_cast<const volatile uint32_t*>(buf);
#ifdef __riscv
    uint32_t last[2] = {0xffffffffu, 0xffffffffu};
#endif
    for (uint32_t group = graph_first()/4; group < rows*128; group += step) {
        const uint32_t j = 4*(group%128), shifted = group/128 + (group%16)*rows/16;
        const uint32_t row = shifted < rows ? shifted : shifted-rows;
        noc_async_read(ctrl.get_noc_addr(row), buf, 64);
        noc_async_read_barrier();
#ifdef RAPIDTT_PAGED_KV
        dsa_paged::invalidate();
#endif
        const uint32_t n = meta[0]+1;
#ifdef RAPIDTT_SLOT_CONTEXT
        const uint32_t slot = meta[1];
        if (slot >= RAPIDTT_SLOTS || n <= 512 || n > RAPIDTT_SLOT_CONTEXT || j*32 >= n) continue;
#else
        if (meta[1] || n <= 512 || n > 1048576 || j*32 >= n) continue;
#endif
#ifdef RAPIDTT_PAGED_KV
        const auto* pt = dsa_paged::pt_cached(pt_mem, slot, pt_buf, cached_slot);
#endif
        // Tile of the eight-key block, or the local zero page for an invalid nomination.
        const auto source = [&](uint32_t id) -> uint64_t {
            if (id >= (n+7)/8) return zeros;
#ifdef RAPIDTT_PAGED_KV
            const uint32_t pg = dsa_paged::pt_page(pt, id*8);
            if (pg >= RAPIDTT_KV_PHYS_PAGES) return zeros;
            const uint32_t panel = dsa_paged::pt_panel(pg, id/4);
#elif defined(RAPIDTT_SLOT_CONTEXT)
            constexpr uint32_t stride = uint64_t(RAPIDTT_SLOT_CONTEXT)*RAPIDTT_ATTN_PREFIX/RAPIDTT_ATTN_CONTEXT;
            const uint32_t panel = slot*(stride/32)+id/4;
#else
            const uint32_t panel = id/4;
#endif
            return keys.get_noc_addr(4*panel+k);
        };
        if (n > 16384) {
            noc_async_read(blocks.get_noc_addr(row, j/4*64), buf+64, 64);
            noc_async_read_barrier();
#ifdef RAPIDTT_PAGED_KV
            dsa_paged::invalidate();
#endif
        }
        for (uint32_t p = j; p < j+4 && 32*p < n; p += 2) {
            const uint32_t count = 32*(p+1) < n ? 2 : 1;
            if (n <= 16384) {
                for (uint32_t t = 0; t < count; ++t) {
                    const auto tile = source(4*(p+t));
                    const uint32_t dst = packed+1088*t;
                    if (tile != zeros) noc_async_read(tile, dst, 1088);
                    else {
                        noc_async_read(zeros, dst, 512);
                        noc_async_read(zeros, dst+512, 512);
                        noc_async_read(zeros, dst+1024, 64);
                    }
                }
                noc_async_read_barrier();
            } else {
                const auto* ids = meta+16+4*(p-j);
#pragma GCC unroll 8
                for (uint32_t i = 0; i < 8; ++i) {
                    const uint32_t id = ids[i];
                    const auto tile = source(id);
                    const uint32_t src = 64+512*(id/2%2)+128*(id%2);
                    const uint32_t exp = exponent(room, i);
                    if (i%2 && id%4 < 2 && tile != zeros) {
                        noc_async_read(tile, exp, src+span);
                    } else {
                        noc_async_read(tile, exp, 64);
                        const uint32_t dst = i%2 ? exp+offset(id) : payload(packed, i);
                        noc_async_read(tile == zeros ? zeros : tile+src, dst, span);
                    }
                }
                noc_async_read_barrier();
#ifdef RAPIDTT_PAGED_KV
                dsa_paged::invalidate();
#endif
                assemble(packed, room, ids);
            }
            for (uint32_t t = 0; t < count; ++t) {
                const uint32_t page = 4*(row*512+p+t)+k;
#ifdef __riscv
                noc_async_write_one_packet<true, true>(packed+1088*t, out.get_noc_addr(page), 1088);
                last[t] = page;
#else
                noc_async_write(packed+1088*t, out.get_noc_addr(page), 1088);
#endif
            }
#ifdef __riscv
            noc_async_posted_writes_flushed();
#else
            noc_async_write_barrier();
#endif
        }
    }
#ifdef __riscv
    // p is even and k is fixed. Each slot always goes to its own bank and
    // still holds the last tile written there, even after a one-tile tail.
    for (uint32_t t = 0; t < 2; ++t)
        if (last[t] != 0xffffffffu) noc_async_write_one_packet(packed+1088*t, out.get_noc_addr(last[t]), 64);
    noc_async_write_barrier();
#endif
}
