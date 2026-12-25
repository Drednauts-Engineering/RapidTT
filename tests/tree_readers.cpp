// The real readers and writers of v41_rope_keys_io, v41_record_values_io, v41_index_score_io and v41_fork on the host (tests/tree_mock.hpp), called
// through ctypes by tests/test_v41_draft_tree.py.
// Build: c++ -std=c++20 -shared -fPIC -I<stubs> -I<kernels> -I<tests> -DTREE_KERNEL=<1..4> <program defines>.
//
// Only data movement runs for real. Between the reader and the writer a model stands in for the arithmetic on tiles: the bytes pass through
// unchanged for the programs bundle and kvdec, and for index_score there is a hash for each key of exactly the bytes that the reader has
// brought (the row of the key in its BFP8 tiles, the panel of queries and the gates that belong to it), with the loop and the pairs of
// v41_index_score_compute.
#include "tree_mock.hpp"

#define GRAPH_SIDE 0
#include "v41_graph.hpp"
#include "v41_attention_rope.hpp"
#if TREE_KERNEL == 1
#include "v41_attention_products.hpp"
#include "v41_attention_slab.hpp"
#elif TREE_KERNEL == 2 && defined(RAPIDTT_ATT_L1)
#include "v41_attention_slab.hpp"
#endif
#undef GRAPH_SIDE

#if TREE_KERNEL == 1
#define TREE_SOURCE "v41_rope_keys_io.cpp"
#elif TREE_KERNEL == 2
#define TREE_SOURCE "v41_record_values_io.cpp"
#elif TREE_KERNEL == 3
#define TREE_SOURCE "v41_index_score_io.cpp"
#elif TREE_KERNEL == 4
#define TREE_SOURCE "v41_fork.cpp"
#else
#define TREE_SOURCE "v41_index_keys_io.cpp"
#endif

namespace reader {
#define GRAPH_SIDE 0
#include TREE_SOURCE
#undef GRAPH_SIDE
}  // namespace reader
#if TREE_KERNEL != 4
namespace writer {
#define GRAPH_SIDE 1
#include TREE_SOURCE
#undef GRAPH_SIDE
}  // namespace writer
#endif

namespace {
uint64_t mix(uint64_t h, const uint8_t* p, uint64_t n) {
    for (uint64_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

// A finite score from 64 bits (no NaN, no infinity, no negative zero); ties are possible but rare.
uint32_t score_bits(uint64_t h) {
    h ^= h >> 29;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 32;
    const float v = (float)((int64_t)(h % 2000001) - 1000000) / 4096.0f;
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    return bits == 0x80000000u ? 0 : bits;
}

#if TREE_KERNEL == 3
// v41_index_score_compute's kv_formats packed loop (no FP32 direct path, no tilize detail): per task the live panel
// counts of both rows, the gates (CB1) and the query panels (CB0 -> tiled CB24), then per key group one
// output tile per (key panel, query) pair, with the same pairing, query slot and gate slot choices.
void score_compute(uint32_t tasks) {
    constexpr uint32_t rows = RAPIDTT_SCORE_ROWS, panels = RAPIDTT_SCORE_PANELS;
    constexpr uint32_t group_tiles = 4*rows*panels, packed_tiles = 4, tile_bytes = 1088;
    static_assert(RAPIDTT_SCORE_PACKED && !RAPIDTT_SCORE_FP32);
    for (uint32_t task = 0; task < tasks; ++task) {
        cb_wait_front(9, 1);
        const auto* live = (const volatile uint32_t*)(uintptr_t)get_read_ptr(9);
        const uint32_t a = live[0], b = rows == 2 ? live[1] : 0;
        cb_pop_front(9, 1);
        const uint32_t blocks = a > b ? a : b;
        if (!blocks) continue;
        cb_wait_front(1, rows);
        const uint8_t* gates = (const uint8_t*)(uintptr_t)get_read_ptr(1);
        const uint32_t count = a && b ? 2 : 1;
        cb_wait_front(0, group_tiles);
        const uint8_t* query = (const uint8_t*)(uintptr_t)get_read_ptr(0);
        uint64_t qh[2] = {}, gh[2] = {};
        for (uint32_t s = 0; s < 2; ++s) {
            qh[s] = mix(0xcbf29ce484222325ull, query+s*32*512, s < count ? 32*512 : 0);
            // CB1 holds one 4 KiB gate tile per active row: rows 0..3 of faces 0 and 1 are written.
            gh[s] = mix(0x84222325cbf29ce4ull, gates+s*4096, s < count ? 256 : 0);
            gh[s] = mix(gh[s], gates+s*4096+1024, s < count ? 256 : 0);
        }
        cb_pop_front(0, group_tiles);
        for (uint32_t i = 0; i < blocks; i += panels) {
            const bool two_keys = panels == 2 && i+1 < blocks;
            const bool two_queries = i < a && i < b;
            const bool pair = two_keys || two_queries;
            const uint32_t q = a && i >= a ? 1 : 0;
            cb_wait_front(25, packed_tiles*panels);
            const uint8_t* keys = (const uint8_t*)(uintptr_t)get_read_ptr(25);
            for (uint32_t o = 0; o < (pair ? 2u : 1u); ++o) {
                const uint8_t* panel = keys+(o ? (panels-1)*packed_tiles*tile_bytes : 0);
                const uint32_t qs = o ? rows-1 : q, gs = o ? (rows == 2 ? 1 : q) : q;
                cb_reserve_back(16, 1);
                auto* out = (uint32_t*)(uintptr_t)get_write_ptr(16);
                std::memset(out, 0xa5, 4096);
                for (uint32_t k = 0; k < 32; ++k) {
                    uint64_t h = qh[qs]^(gh[gs]*3);
                    for (uint32_t t = 0; t < packed_tiles; ++t) {
                        const uint8_t* tile = panel+t*tile_bytes;
                        for (uint32_t f = 0; f < 2; ++f) {
                            const uint32_t face = (k/16)*2+f;
                            h = mix(h, tile+16*face+k%16, 1);
                            h = mix(h, tile+64+256*face+16*(k%16), 16);
                        }
                    }
                    out[(k/16)*512+(k%16)*16] = score_bits(h);
                }
                cb_push_back(16, 1);
            }
            cb_pop_front(25, packed_tiles*panels);
        }
        cb_pop_front(1, rows);
    }
}
#endif
}  // namespace

extern "C" {
// One low (MAP_32BIT) arena and one worker-L1 slab, both owned by the caller and shared by every
// program library of a pipeline (score -> kvdec -> bundle use the same slab, one program at a time).
int tm_init(void* arena, uint64_t bytes, void* slab) {
    if ((uintptr_t)arena+bytes > 0xffffffffull || bytes < (1 << 20) || !slab) return -1;
    mock::arena = (uint8_t*)arena;
    mock::arena_size = bytes;
    mock::arena_used = 0;
    mock::zeros = mock::low(65536);
    std::memset(mock::zeros, 0, 65536);
    mock::slab = (uint8_t*)slab;
    return 0;
}
void* tm_slab() { return mock::slab; }
uint32_t tm_slab_base() { return mock::SLAB; }
void tm_handle(int h, void* p, uint64_t bytes) { mock::handles[h] = (uint8_t*)p; mock::handle_bytes[h] = bytes; }
void tm_reset() { mock::reset(65536); }
void tm_cb(int cb, uint32_t page, int logging) { mock::cbs[cb].page = page; mock::cbs[cb].logging = logging; }
uint64_t tm_log(int cb, void* out, uint64_t max) {
    const auto& log = mock::cbs[cb].log;
    if (out) std::memcpy(out, log.data(), log.size() < max ? log.size() : max);
    return log.size();
}
uint64_t tm_pending(int cb) {
    uint64_t n = 0;
    for (const auto& c : mock::cbs[cb].fifo) n += c.pages;
    return n-mock::cbs[cb].front_off;
}
void tm_args(const uint32_t* a, int n) { std::memcpy(mock::args, a, 4*(n < 96 ? n : 96)); }
uint64_t tm_invalidates() { return mock::invalidates; }
void tm_run(int side) {
    mock::noc = side;
    if (!side) reader::kernel_main();
#if TREE_KERNEL != 4
    else writer::kernel_main();
#endif
    if (mock::faults) std::abort();
}
// The compute stage between reader and writer (see the header comment).
void tm_compute(uint32_t tasks) {
#if TREE_KERNEL == 1
    for (uint32_t t = 0; t < tasks; ++t) {
        cb_wait_front(9, 1);
        const uint32_t type = *(const volatile uint32_t*)(uintptr_t)get_read_ptr(9);
        cb_pop_front(9, 1);
        constexpr uint32_t width = RAPIDTT_PANEL_TILES;
        const uint32_t in = type == 1 ? 0 : 1, out = type == 1 ? 16 : 17, n = type == 1 ? 1 : width;
        if (!type) continue;
        cb_wait_front(in, n);
        cb_reserve_back(out, n);
        std::memcpy((void*)(uintptr_t)get_write_ptr(out), (void*)(uintptr_t)get_read_ptr(in), (uint64_t)4096*n);
        cb_pop_front(in, n);
        cb_push_back(out, n);
    }
#elif TREE_KERNEL == 2
    for (uint32_t t = 0; t < tasks; ++t) {
        cb_wait_front(9, 1);
        const uint32_t live = *(const volatile uint32_t*)(uintptr_t)get_read_ptr(9);
        cb_pop_front(9, 1);
        if (!live) continue;
        cb_wait_front(0, 1);
        cb_wait_front(1, 1);
        const uint8_t* codes = (const uint8_t*)(uintptr_t)get_read_ptr(0);
        const uint8_t* image = (const uint8_t*)(uintptr_t)get_read_ptr(1);
        for (uint32_t pass = 0; pass < 4; ++pass) {
            cb_reserve_back(16, 2);
            auto* out = (uint8_t*)(uintptr_t)get_write_ptr(16);
            std::memset(out, 0, 8192);
            for (uint32_t k = 0; k < 4; ++k) {
                const uint32_t e = 4*pass+k;
                uint8_t* row = out+(k/2)*4096+(k%2)*2048;
                std::memcpy(row, codes+e*256, 256);
                std::memcpy(row+256, image+(e/4)*512+(e%4)*128, 128);
            }
            cb_push_back(16, 2);
        }
        cb_pop_front(0, 1);
        cb_pop_front(1, 1);
    }
#elif TREE_KERNEL == 3
    score_compute(tasks);
#elif TREE_KERNEL == 5
    // A per-key packer model (one shared exponent byte and 16 sign+7-bit bytes per key and face): the
    // real conversion is per face row as well, i.e. never across keys. The world model writes the same.
    for (uint32_t t = 0; t < tasks; ++t) {
        cb_wait_front(9, 1);
        const uint32_t page = *(const volatile uint32_t*)(uintptr_t)get_read_ptr(9);
        cb_pop_front(9, 1);
        if (!page) continue;
        cb_wait_front(0, 1);
        const uint32_t* fp = (const uint32_t*)(uintptr_t)get_read_ptr(0);
        cb_reserve_back(16, 1);
        auto* out = (uint8_t*)(uintptr_t)get_write_ptr(16);
        std::memset(out, 0, 1088);
        for (uint32_t face = 0; face < 4; ++face) {
            for (uint32_t r = 0; r < 16; ++r) {
                const uint32_t* x = fp+face*256+r*16;
                uint32_t e = 0;
                for (uint32_t i = 0; i < 16; ++i) e = ((x[i] >> 23) & 0xff) > e ? ((x[i] >> 23) & 0xff) : e;
                out[16*face+r] = (uint8_t)e;
                for (uint32_t i = 0; i < 16; ++i)
                    out[64+256*face+16*r+i] = (uint8_t)(((x[i] >> 16) & 0x7f) | ((x[i] >> 24) & 0x80));
            }
        }
        cb_pop_front(0, 1);
        cb_push_back(16, 1);
    }
#else
    (void)tasks;
#endif
}
}
