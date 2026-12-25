#include "v41_line_buffer.hpp"
#include "v41_chunk_expert_bins.hpp"

namespace {
// Job tables. EP_TWICE: a pass over the rows has room for EXPERTS_TERMS results. The experts that do not fit get a table of their own, for a second
// pass over the same rows, and their results go behind those of the first one.
#ifdef EP_TWICE
constexpr uint32_t buckets = 2;
#else
constexpr uint32_t buckets = 1;
#endif
constexpr uint32_t experts = 384;
#ifdef RAPIDTT_PANEL_CACHE
constexpr uint32_t cache_arg = 7+buckets;
constexpr uint32_t args = cache_arg+2;
#else
constexpr uint32_t args = 7+buckets;
#endif

// Only the L1 copy is writable. Incoming modes 0..5 leave room for the
// one-based job index, reset for free with each fresh bank read.
struct Expert {
    uint32_t mode, gate, up, down;
    uint32_t index() const { return mode >> 8; }
    void bind(uint32_t j) { mode |= j << 8; }
};
static_assert(sizeof(Expert) == 16);

// The stream reader consumes one 320-byte page. Only page zero carries a count.
struct Job {
    uint32_t gate, up, down, first, n;
    uint32_t coeff[32], rows[32];
    uint32_t gate_kind, down_kind, fill[3];
    uint32_t x, mid, y, count, next, fill_down;  // next is a temporary L1 link.
};
static_assert(sizeof(Job) == 80*4);

struct Slot {
    uint32_t gate, up, down, owner;
};

inline void count_job(uint32_t* stats, bool ram, [[maybe_unused]] const Job& job) {
    // Rocket uses separate local and TI-subset u32 counts. Counters are
    // per-layer: even 6 jobs per row at 1M positions fits comfortably.
    if (!ram) {
        ++stats[0];
        if (job.gate_kind == 1) ++stats[1];
        return;
    }
    auto* count = stats + (ram ? 2 : 0);
    if (++count[0] == 0) ++count[1];
    if (ram) {
        // Actual post-LRU pressure: matrix counts per format, density-independent.
        auto add = [&](uint32_t i, uint32_t n) {
            stats[i] += n;
            if (stats[i] < n) ++stats[i+1];
        };
        auto role = [&](uint32_t kind, uint32_t copies, uint32_t stripes) {
            add(kind == 1 ? 4 : kind == 2 ? 6 : 8, copies);
            if (kind == 1) add(10, copies*stripes);
        };
        role(job.gate_kind, 2, 72);
        role(job.down_kind, 1, 160);
    }
}

#ifdef RAPIDTT_PANEL_CACHE
// The same as in v41_expert_jobs.cpp. A chunk takes the experts that it finds in the replaceable homes, but puts none there: it uses nearly all
// experts of the layer, and nobody whom it uses would have to leave. So its uses do not count for who leaves next, either.
struct PanelCache {
    uint32_t hits, fills, bypasses, evictions, clock, capacity, discarded, pad[9];
    Slot slots[64];
    uint32_t history[experts], reserved[16];

    void discard() {
        for (auto& slot : slots) {
            if (slot.owner < experts) {
                history[slot.owner] = 0;
                ++discarded;
            }
            slot.owner = experts;
        }
    }

    bool valid(uint32_t i) const {
        // The graph pins these validated addresses for the whole capture.
        const uint32_t arg = args+4+3*i;
        const auto& s = slots[i];
        return s.gate && s.up && s.down && !((s.gate | s.up | s.down) & 63) &&
               s.gate == graph_arg(arg) && s.up == graph_arg(arg+1) && s.down == graph_arg(arg+2);
    }

    // Is the expert in one of the homes?
    void resolve(uint32_t eid, Job& job) {
        const uint32_t pos = (history[eid] & 127)-1;
        if (pos >= capacity || slots[pos].owner != eid || !valid(pos)) {
            ++bypasses;
            return;
        }
        const auto& slot = slots[pos];
        job.gate = slot.gate;
        job.up = slot.up;
        job.down = slot.down;
        job.fill[0] = 0;
        ++hits;
    }
};
static_assert(sizeof(PanelCache) == 672*4);
#endif

constexpr uint32_t bring = 0x42524754;      // fill[1] of a job whose weights are on their way to GDDR: v41_chunk_expert_lists hands it on to v41_chunk_expert_products_io
constexpr uint32_t busy = EXPERTS_TERMS/6u;      // results that each of the six bands of Gate and Up has of a full pass

#ifdef EP_TWICE
// The pass of each job 1..used: 0 or 1, and 2 for those that would be in the second one if it has no room for them either. Returns how many
// results the first one leaves out. If the results fit, their panels do, too (chunk_expert_products.caps).
//
// One band of cores computes all of an expert, so a pass takes at least as long as its largest one does. The busy experts come first: the first
// pass is full, and the other bands have something to compute beside them. Then those that a program reads from host RAM, for the first pass has
// more to compute meanwhile. Those whose weights are still on their way to the card are last, by their IDs: once one has to wait, all behind it do.
inline uint32_t divide(const Job* jobs, uint32_t used, const Expert* bank, uint8_t* pass) {
    uint32_t room = EXPERTS_TERMS, left = 0u;
    for (uint32_t turn = 0u; turn < 4u; ++turn) {
        bool open = true;
        for (uint32_t e = 0u; e < experts; ++e) {
            const uint32_t j = bank[e].index();
            if (!j) continue;
            const uint32_t n = jobs[j].n;
            if (turn != (n > busy ? 0u : jobs[j].fill[0] ? 1u : jobs[j].fill[1] == bring ? 3u : 2u)) continue;
            const bool fits = open && n <= room;
            if (fits) room -= n;
            else left += n;
            pass[j] = fits ? 0u : 1u;
            open = fits || turn < 3u;
        }
    }
    if (left > EXPERTS_TERMS)
        for (uint32_t j = 1u; j <= used; ++j) pass[j] *= 2u;
    return left;
}
#endif

inline void clear_job(Job& job) {
    auto* words = reinterpret_cast<uint32_t*>(&job);
    for (uint32_t i = 0; i < 80; i += 4) {
        words[i] = 0; words[i+1] = 0; words[i+2] = 0; words[i+3] = 0;
    }
}
}


#if defined(ARCH_BLACKHOLE) && !defined(WINDOW_SURVEY) && defined(EXPERTS_MBOX_ARG)
// The jobs of 4,096 rows on the eight cores (0..7, 0). They count in the mailbox of chunk_expert_products.py, which is zero again at the end. One core does it for a short chunk
// (stride == 1).
template<uint32_t W>
static void dispatch_parallel() {
    constexpr uint32_t stride = 32u, links = 6u, slots = experts / 2u;
    static_assert((W == 8u || W == 16u || W == 32u) && CHUNK_ROWS == 4096);
    const uint32_t w = graph_first();
    const uint32_t batch = graph_arg(args);
    if (!batch || batch != 4096u || w >= W) return;
    constexpr uint32_t slice = 4096u / W;
    const uint32_t r0 = w * slice;
    const uint32_t used_pages = (6u * batch + 46u) / 40u;

    const auto route = graph_mem(0, 128);
    const auto weights = graph_mem(1, experts * 16u);
    const auto rowmap = graph_mem(5, 64);

    // Identical 64-B-aligned offsets across all W cores (0..7, 0..W/8-1); O_PEER_PBUF removed (direct O_PAIRS).
    // W=8: 417,600 B | W=16: 397,120 B (both << 593,920 B << 1,015,808 B).
    constexpr uint32_t PBUF_BYTES  = slice * links * 8u;
    constexpr uint32_t SUM_STRIDE  = 3136u;  // 768*3 (first,last,cnt) + 768 l_ord + 64 l_n
    constexpr uint32_t O_ROUTES    = 0u;
    constexpr uint32_t O_SUMMARY   = O_ROUTES + slice * 128u;
    constexpr uint32_t O_PBUF      = O_SUMMARY + SUM_STRIDE;
    constexpr uint32_t O_INV       = O_PBUF + PBUF_BYTES;
    constexpr uint32_t O_BASE      = O_INV + slice * links * 4u;
    constexpr uint32_t O_BANK      = O_BASE + 1024u;
    constexpr uint32_t O_PETS      = O_BANK + experts * 16u;
    constexpr uint32_t O_RING      = O_PETS + 64u;
    constexpr uint32_t O_ALL_SUM   = O_RING + 4096u;
    constexpr uint32_t O_PAIRS     = O_ALL_SUM + W * SUM_STRIDE;
    constexpr uint32_t O_JOBS      = O_PAIRS + 196864u;
    constexpr uint32_t O_CACHE     = O_JOBS + 61760u;
    constexpr uint32_t O_FAILED    = O_CACHE + 2688u;
    constexpr uint32_t O_STATS     = O_FAILED + 64u;
    constexpr uint32_t O_ALL_BASE  = O_STATS + 64u;
    constexpr uint32_t O_LUTS      = O_ALL_BASE + W * 768u;
    constexpr uint32_t O_TMP16     = O_LUTS + 1152u;
    constexpr uint32_t O_SEEN_KEY  = O_TMP16 + 3072u;
    constexpr uint32_t O_SEEN_META = O_SEEN_KEY + 1536u;
    static_assert(O_SEEN_META + 3072u <= (W == 32u ? 458752u : 425984u));
    static_assert(slice * 128u >= (slice * links + experts) * 8u);

    const uintptr_t l1 = reinterpret_cast<uintptr_t>(route_buf());
    auto* my_routes = reinterpret_cast<uint32_t*>(l1 + O_ROUTES);
    auto* my_sum    = reinterpret_cast<uint16_t*>(l1 + O_SUMMARY);
    auto* my_pbuf   = reinterpret_cast<uint32_t*>(l1 + O_PBUF);
    auto* my_inv    = reinterpret_cast<uint32_t*>(l1 + O_INV);
    auto* my_base   = reinterpret_cast<uint16_t*>(l1 + O_BASE);
    auto* bank      = reinterpret_cast<Expert*>(l1 + O_BANK);
    [[maybe_unused]] auto* pets_line = reinterpret_cast<uint32_t*>(l1 + O_PETS);
    [[maybe_unused]] auto* ring      = reinterpret_cast<uint32_t*>(l1 + O_RING);

    const uint32_t mbox          = graph_arg(EXPERTS_MBOX_ARG);
    const uint32_t sem_done_addr = mbox;
    const uint32_t sem_go_addr   = mbox + 64u;
    auto* sem_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_done_addr);
    auto* sem_go   = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go_addr);
    const auto c0_v = get_virtual_coord_from_worker_logical_coord(0u, 0u);


    // Core 0 issues metadata reads + MEM_ZEROS_BASE pairs clear overlapped with route reads.
#ifdef RAPIDTT_PANEL_CACHE
    auto* cache  = reinterpret_cast<PanelCache*>(l1 + O_CACHE);
    auto* failed = reinterpret_cast<uint32_t*>(l1 + O_FAILED);
    const auto cache_addr  = graph_mem(cache_arg, sizeof(PanelCache)).get_noc_addr(0);
    const auto failed_addr = graph_mem(cache_arg + 1, 64).get_noc_addr(0);
    if (w == 0u) {
        noc_async_read(cache_addr, reinterpret_cast<uintptr_t>(cache), sizeof(PanelCache));
        noc_async_read(failed_addr, reinterpret_cast<uintptr_t>(failed), 64);
    }
#endif
    auto* stats = reinterpret_cast<uint32_t*>(l1 + O_STATS);
    const auto stats_addr = graph_mem(6 + buckets, 64).get_noc_addr(0);
    if (w == 0u) noc_async_read(stats_addr, reinterpret_cast<uintptr_t>(stats), 64);
    auto* pairs = reinterpret_cast<uint32_t*>(l1 + O_PAIRS);
    auto* jobs  = reinterpret_cast<Job*>(l1 + O_JOBS);
    if (w == 0u) {
#ifdef MEM_ZEROS_BASE
        const uint32_t pbytes = 320u * used_pages;
        const uintptr_t pdst = reinterpret_cast<uintptr_t>(pairs);
        for (uint32_t off = 0; off < pbytes; off += MEM_ZEROS_SIZE) {
            const uint32_t n = pbytes - off < MEM_ZEROS_SIZE ? pbytes - off : MEM_ZEROS_SIZE;
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), pdst + off, n);
        }
        // The jobs are cleared (193 * 320 = 61,760 B) while the routes are read.
        constexpr uint32_t jbytes = 193u * 320u;
        const uintptr_t jdst = reinterpret_cast<uintptr_t>(jobs);
        for (uint32_t off = 0; off < jbytes; off += MEM_ZEROS_SIZE) {
            const uint32_t n = jbytes - off < MEM_ZEROS_SIZE ? jbytes - off : MEM_ZEROS_SIZE;
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), jdst + off, n);
        }
#else
        for (uint32_t i = 0; i < 80u * used_pages; ++i) pairs[i] = 0u;
        for (uint32_t i = 0; i < 193u * 80u; ++i) reinterpret_cast<uint32_t*>(jobs)[i] = 0u;
#endif
    }
#ifdef EP_MIRROR_CARD
#if EP_MIRROR_CARD == 1
    noc_async_read(route.get_noc_addr(0) + 64u, reinterpret_cast<uintptr_t>(pets_line), 64u);
#endif
#endif
    noc_async_read(weights.get_noc_addr(0), reinterpret_cast<uintptr_t>(bank), experts * 16u);

    bool rbanked = true;
    for (uint32_t b = 0; b < 8u; ++b)
        for (uint32_t k = 1; k < 8u; ++k)
            rbanked &= route.get_noc_addr(b + 8u * k) == route.get_noc_addr(b) + 128u * k;
    auto row_l = [&](uint32_t rl) -> uint32_t* {
        return my_routes + stride * (rbanked ? ((rl & ~63u) | ((rl & 7u) << 3) | ((rl >> 3) & 7u)) : rl);
    };
    if (rbanked) {
        for (uint32_t g = 0; g < slice; g += 64u) {
            for (uint32_t b = 0; b < 8u; ++b)
                noc_async_read(route.get_noc_addr(r0 + g + b),
                               reinterpret_cast<uintptr_t>(my_routes + stride * (g + 8u * b)), 8u * 128u);
        }
    } else {
        for (uint32_t rl = 0; rl < slice; ++rl) {
            noc_async_read(route.get_noc_addr(r0 + rl), reinterpret_cast<uintptr_t>(my_routes + stride * rl), stride * 4u);
            if ((rl & 63u) == 63u) noc_async_read_barrier();
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    auto* mode_lut = reinterpret_cast<uint8_t*>(l1 + O_LUTS);
    auto* scan_lut = mode_lut + experts;
    auto* keep_lut = scan_lut + experts;
    for (uint32_t e = 0; e < experts; ++e) {
        const uint8_t m = static_cast<uint8_t>(bank[e].mode);
        mode_lut[e] = m;
#ifdef EP_MIRROR_CARD
#if EP_MIRROR_CARD == 1
        const bool ok = m && (m & 15u) != 3u && !((m & 8u) && !((pets_line[e >> 5] >> (e & 31u)) & 1u));
        scan_lut[e] = ok ? 1u : 0u;
        keep_lut[e] = ok ? 1u : 0u;
#else
        // c0 mirror: scan all m!=0 so core 0 sees c1-only (m&15)==3 & mirrored experts in exact encounter order.
        scan_lut[e] = m ? 1u : 0u;
        keep_lut[e] = (m && (m & 15u) != 3u) ? 1u : 0u;
#endif
#else
        scan_lut[e] = m ? 1u : 0u;
        keep_lut[e] = m ? 1u : 0u;
#endif
    }

    // Phase 1a: a LocalRec{e, first, last, cnt} of 8 B for every expert that a core has rows of, behind a header of 64 B with their number l_n.
    struct LocalRec { uint16_t e, first, last, cnt; };
    auto* l_sum_base = (w == 0u) ? reinterpret_cast<uint8_t*>(l1 + O_ALL_SUM) : reinterpret_cast<uint8_t*>(my_sum);
    auto* l_n_ptr    = reinterpret_cast<uint32_t*>(l_sum_base);
    auto* l_recs     = reinterpret_cast<LocalRec*>(l_sum_base + 64u);
    auto* l_idx      = reinterpret_cast<uint16_t*>(l1 + O_TMP16);
    auto* last_rl    = l_idx + experts;
    {
        auto* i32 = reinterpret_cast<uint32_t*>(l_idx);
        auto* r32 = reinterpret_cast<uint32_t*>(last_rl);
        for (uint32_t i = 0; i < experts / 2u; ++i) {
            i32[i] = 0xffffffffu;
            r32[i] = 0xffffffffu;
        }
    }
    uint32_t l_n = 0u;
    for (uint32_t rl = 0; rl < slice; ++rl) {
        const uint32_t* src = row_l(rl);
        if (src[12] || src[13]) continue;
        const uint32_t base_node = 6u * rl;
        for (uint32_t s = 0; s < 6u; ++s) {
            const uint32_t e = src[s];
            if (e >= experts || !scan_lut[e]) continue;
            if (last_rl[e] == rl) continue;
            last_rl[e] = static_cast<uint16_t>(rl);
            const uint16_t nd = static_cast<uint16_t>(base_node + s);
            uint16_t ix = l_idx[e];
            if (ix == 0xffffu) {
                ix = static_cast<uint16_t>(l_n++);
                l_idx[e] = ix;
                l_recs[ix] = {static_cast<uint16_t>(e), nd, nd, 1u};
            } else {
                l_recs[ix].last = nd;
                ++l_recs[ix].cnt;
            }
        }
    }
    l_n_ptr[0] = l_n;

    if (w != 0u) {
        // Send compact header + live LocalRec entries only (64-B aligned).
        const uint32_t send_b = 64u + ((l_n * 8u + 63u) & ~63u);
        const uint64_t dst_sum = get_noc_addr(c0_v.x, c0_v.y, static_cast<uint32_t>(l1 + O_ALL_SUM + w * SUM_STRIDE));
        noc_async_write(reinterpret_cast<uintptr_t>(l_sum_base), dst_sum, send_b);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(c0_v.x, c0_v.y, sem_done_addr), 1u);
        noc_async_atomic_barrier();
    }

    // Helper: Pass 1b packs this worker's active pairs contiguously by expert into my_pbuf and records (e<<16)|lp in my_inv.
    auto run_pass1b = [&]() {
        auto* l_off    = reinterpret_cast<uint16_t*>(l1 + O_TMP16);
        auto* cur      = l_off + experts;
        auto* last_rl2 = cur + experts;
        uint32_t acc = 0u;
        for (uint32_t i = 0; i < l_n; ++i) {
            const uint32_t e = l_recs[i].e;
            l_off[e] = static_cast<uint16_t>(acc);
            cur[e] = static_cast<uint16_t>(acc);
            last_rl2[e] = 0xffffu;
            if (keep_lut[e]) acc += l_recs[i].cnt;
        }
        for (uint32_t rl = 0; rl < slice; ++rl) {
            const uint32_t* src = row_l(rl);
            uint32_t* inv_r = my_inv + 6u * rl;
            if (src[12] || src[13]) {
                inv_r[0] = 0xffffffffu; inv_r[1] = 0xffffffffu; inv_r[2] = 0xffffffffu;
                inv_r[3] = 0xffffffffu; inv_r[4] = 0xffffffffu; inv_r[5] = 0xffffffffu;
                continue;
            }
            const uint32_t g_r6 = 6u * (r0 + rl);
            for (uint32_t s = 0; s < 6u; ++s) {
                const uint32_t e = src[s];
                if (e >= experts || !keep_lut[e] || last_rl2[e] == rl) {
                    inv_r[s] = 0xffffffffu;
                    continue;
                }
                last_rl2[e] = static_cast<uint16_t>(rl);
                const uint32_t pos = cur[e]++;
                my_pbuf[2u * pos]      = src[6u + s];
                my_pbuf[2u * pos + 1u] = g_r6 + s;
                inv_r[s] = (e << 16) | (pos - l_off[e]);
            }
        }
    };

    // Helper: Phase 3b converts my_inv using base_off and writes this worker's 512 rows of inv/rowmap to DRAM.
    auto write_slice_map = [&](const uint16_t* bo_ptr) {
        for (uint32_t i = 0; i < 6u * slice; ++i) {
            const uint32_t v = my_inv[i];
            if (v == 0xffffffffu) continue;
            const uint32_t bo = bo_ptr[v >> 16];
            my_inv[i] = (bo == 0xffffu) ? 0xffffffffu : (bo + (v & 0xffffu));
        }
#ifdef EXPERTS_DEFER_ROWMAP
        (void)rowmap;
        const auto inv_acc = graph_addr(graph_arg(EXPERTS_INV_ARG), 2048u);
        if constexpr ((slice * links * 4u) % 2048u == 0u) {
            constexpr uint32_t inv_pages = (slice * links * 4u) / 2048u;
            const uint32_t p0 = w * inv_pages;
            for (uint32_t p = 0; p < inv_pages; ++p)
                noc_async_write(reinterpret_cast<uintptr_t>(my_inv + 512u * p), inv_acc.get_noc_addr(p0 + p), 2048u);
        } else {
            constexpr uint32_t inv_halves = (slice * links * 4u) / 1024u;
            static_assert((slice * links * 4u) % 1024u == 0u);
            const uint32_t h0 = w * inv_halves;
            for (uint32_t h = 0; h < inv_halves; ++h) {
                const uint32_t half = h0 + h;
                noc_async_write(reinterpret_cast<uintptr_t>(my_inv + 256u * h),
                                inv_acc.get_noc_addr(half >> 1) + ((half & 1u) << 10), 1024u);
            }
        }
        noc_async_write_barrier();
#else
        bool banked = true;
        for (uint32_t b = 0; b < 8u; ++b)
            for (uint32_t k = 1; k < 8u; ++k)
                banked &= rowmap.get_noc_addr(b + 8u * k) == rowmap.get_noc_addr(b) + 64u * k;
        if (banked) {
            // my_routes (64 KiB) is dead after Pass 1b; stage all 8 x 64-row groups (32 KiB) into my_routes.
            for (uint32_t g = 0; g < slice; g += 64u) {
                auto* gbuf = my_routes + (g << 4);
                const uint32_t* inv_g = my_inv + 6u * g;
                for (uint32_t r_off = 0; r_off < 64u; ++r_off) {
                    auto* line = gbuf + (((r_off & 7u) << 3) | (r_off >> 3)) * 16u;
                    const uint32_t r32_6 = 6u * (r_off & 31u);
                    const uint32_t* iv = inv_g + 6u * r_off;
                    for (uint32_t i = 0; i < 6u; ++i) {
                        const uint32_t pos = iv[i];
                        const bool ok = pos < buckets * EXPERTS_TERMS;
                        line[i] = ok ? (r32_6 + i) : 0xffffffffu;
                        line[i + 6u] = ok ? pos : 0u;
                    }
                    line[12] = 0u; line[13] = 0u; line[14] = 0u; line[15] = 0u;
                }
                for (uint32_t b = 0; b < 8u; ++b) {
                    const uint32_t r = r0 + g + 63u;
                    noc_async_write(reinterpret_cast<uintptr_t>(gbuf + b * 8u * 16u), rowmap.get_noc_addr(r - 63u + b), 8u * 64u);
                }
            }
            noc_async_write_barrier();
        } else {
            for (uint32_t rl = 0; rl < slice; ++rl) {
                const uint32_t r = r0 + rl;
                auto* line = ring + (rl & 63u) * 16u;
                const uint32_t r32_6 = 6u * (r & 31u);
                const uint32_t* iv = my_inv + 6u * rl;
                for (uint32_t i = 0; i < 6u; ++i) {
                    const uint32_t pos = iv[i];
                    const bool ok = pos < buckets * EXPERTS_TERMS;
                    line[i] = ok ? (r32_6 + i) : 0xffffffffu;
                    line[i + 6u] = ok ? pos : 0u;
                }
                line[12] = 0u; line[13] = 0u; line[14] = 0u; line[15] = 0u;
                noc_async_write(reinterpret_cast<uintptr_t>(line), rowmap.get_noc_addr(r), 64u);
                if ((rl & 63u) == 63u) noc_async_write_barrier();
            }
            noc_async_write_barrier();
        }
#endif
    };

    if (w != 0u) {
        // Overlap Pass 1b with Core 0 Phase 2.
        run_pass1b();
        noc_semaphore_wait(sem_go, 1u);
        noc_semaphore_set(sem_go, 0u);
        invalidate_l1_cache();
        // Every run of the same core and expert goes straight to its place in core 0. Source and destination have the same alignment to 16 B: an odd run goes
        // by way of my_routes[0..27 KiB], which nobody needs any more.
        const auto* l_off = reinterpret_cast<const uint16_t*>(l1 + O_TMP16);
        auto* align_buf = reinterpret_cast<uint64_t*>(my_routes);
        uint32_t ab_cur = 0u;
        for (uint32_t i = 0; i < l_n; ++i) {
            const uint32_t e = l_recs[i].e;
            if (!keep_lut[e]) continue;
            const uint32_t cnt = l_recs[i].cnt;
            if (!cnt) continue;
            const uint32_t bo = my_base[e];
            if (bo != 0xffffu) {
                const uint32_t src_off = l_off[e];
                uintptr_t src_a = reinterpret_cast<uintptr_t>(my_pbuf + 2u * src_off);
                if ((src_off ^ bo) & 1u) {
                    if ((ab_cur ^ bo) & 1u) ++ab_cur;
                    const auto* s64 = reinterpret_cast<const uint64_t*>(my_pbuf) + src_off;
                    uint64_t* d64 = align_buf + ab_cur;
                    for (uint32_t z = 0; z < cnt; ++z) d64[z] = s64[z];
                    src_a = reinterpret_cast<uintptr_t>(d64);
                    ab_cur += cnt;
                }
                const uint64_t dst_p = get_noc_addr(c0_v.x, c0_v.y,
                    static_cast<uint32_t>(l1 + O_PAIRS + 8u * bo));
                noc_async_write(src_a, dst_p, 8u * cnt);
            }
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(c0_v.x, c0_v.y, sem_done_addr), 1u);
        noc_async_atomic_barrier();
        // Write our 512-row slice of inv / rowmap in parallel with core 0.
        write_slice_map(my_base);
        return;
    }

    // Core 0: wait for all 7 workers' Phase 1a summaries and reset sem_done before releasing sem_go.
    noc_semaphore_wait(sem_done, W - 1u);
    noc_semaphore_set(sem_done, 0u);
    invalidate_l1_cache();

    // Merges the records of all cores in their order. How many rows each has goes to O_ALL_BASE, which nobody needs any more.
    auto* all_base  = reinterpret_cast<uint16_t*>(l1 + O_ALL_BASE);
    auto* seen_key  = reinterpret_cast<uint32_t*>(l1 + O_SEEN_KEY);
    auto* seen_eid  = reinterpret_cast<uint16_t*>(l1 + O_SEEN_META);
    auto* g_last    = seen_eid + experts;
    auto* seen_flag = reinterpret_cast<uint8_t*>(l1 + O_TMP16);
    auto* tot_cnt   = reinterpret_cast<uint16_t*>(l1 + O_TMP16 + experts);
    auto* p_mask    = reinterpret_cast<uint32_t*>(l1 + O_TMP16 + 3u * experts);  // 1536 B (supports W=32)
#ifdef EP_TWICE
    auto* pass      = reinterpret_cast<uint8_t*>(l1 + O_TMP16 + 7u * experts);   // 384 B (total 3,072 B == O_TMP16)
#endif
    {
        auto* sf32 = reinterpret_cast<uint32_t*>(seen_flag);
        for (uint32_t i = 0; i < experts / 4u; ++i) sf32[i] = 0u;
        auto* tc32 = reinterpret_cast<uint32_t*>(tot_cnt);
        for (uint32_t i = 0; i < experts / 2u; ++i) tc32[i] = 0u;
        for (uint32_t i = 0; i < experts; ++i) p_mask[i] = 0u;
    }
    uint32_t n_seen = 0u;
    for (uint32_t k = 0; k < W; ++k) {
        const auto* b8 = reinterpret_cast<const uint8_t*>(l1 + O_ALL_SUM + k * SUM_STRIDE);
        const uint32_t nk = reinterpret_cast<const uint32_t*>(b8)[0];
        const auto* r32 = reinterpret_cast<const uint32_t*>(b8 + 64u);
        const uint32_t gf_base = 6u * slice * k;
        const uint32_t bit_k = 1u << k;
        uint16_t* ab_k = all_base + k * experts;
        for (uint32_t j = 0; j < nk; ++j) {
            const uint32_t w0 = r32[2u * j];
            const uint32_t w1 = r32[2u * j + 1u];
            const uint32_t e = w0 & 0xffffu;
            const uint32_t f = w0 >> 16;
            const uint32_t l = w1 & 0xffffu;
            const uint32_t c = w1 >> 16;
            if (!seen_flag[e]) {
                seen_flag[e] = 1u;
                seen_key[n_seen] = gf_base + f;
                seen_eid[n_seen] = static_cast<uint16_t>(e);
                ++n_seen;
            }
            g_last[e] = static_cast<uint16_t>(gf_base + l);
            tot_cnt[e] += static_cast<uint16_t>(c);
            p_mask[e] |= bit_k;
            ab_k[e] = static_cast<uint16_t>(c);
        }
    }

#ifdef EP_MIRROR_CARD
#if EP_MIRROR_CARD == 0
    {
        auto* pets = pets_line;
        auto* todo = seen_eid + 2u * experts;
        uint32_t cost[2] = {0u, graph_arg(args + 1)}, nt = 0u;
        auto weight = [](uint32_t m) { return (m & 240u) == 240u ? 42u : 25u + ((m & 32u) ? 9u : 0u) + ((m & 128u) ? 5u : 0u); };
        for (uint32_t i = 0; i < 12u; ++i) pets[i] = 0u;
        for (uint32_t i = 12u; i < 16u; ++i) pets[i] = my_routes[16u + i];
        for (uint32_t i = 0; i < n_seen; ++i) {
            const uint32_t e = seen_eid[i];
            const uint8_t m = mode_lut[e];
            if (m & 8u) todo[nt++] = static_cast<uint16_t>(e);
            else if ((m & 15u) == 5u) {
                bool hit = false;
#ifdef RAPIDTT_PANEL_CACHE
                const uint32_t slot = (cache->history[e] & 127u) - 1u;
                hit = !failed[0] && slot < cache->capacity && cache->capacity <= 64u &&
                      cache->capacity == graph_arg(args + 3) && cache->slots[slot].owner == e && cache->valid(slot);
#endif
                cost[0] += hit ? 25u : 145u;
            } else {
                cost[(m & 15u) == 3u] += weight(m);
            }
        }
        for (uint32_t i = 0; i < nt; ++i) {
            const uint32_t e = todo[i], m = mode_lut[e], card = cost[1] < cost[0];
            cost[card] += weight(m);
            if (card) pets[e / 32u] |= 1u << (e % 32u);
            ++stats[12u + card];
            if ((m & 1u) != card) ++stats[14u + card];
        }
        noc_async_write(reinterpret_cast<uintptr_t>(pets), route.get_noc_addr(0) + 64u, 64u);
    }
#endif
#endif

    // Build jobs[1..used] in exact global encounter order.
    uint32_t used = 0u;
    auto* job_eid = seen_eid + 3u * experts;
    for (uint32_t i = 0; i < n_seen; ++i) {
        const uint32_t eid = seen_eid[i];
        const uint8_t m = mode_lut[eid];
#ifdef EP_MIRROR_CARD
        if ((m & 15u) == 3u || ((m & 8u) && ((pets_line[eid >> 5] >> (eid & 31u)) & 1u) != EP_MIRROR_CARD)) {
            // Skipped expert must report 0xffffu to workers that scanned it (c0 mirror mode).
            for (uint32_t pm = p_mask[eid]; pm; pm &= pm - 1u)
                all_base[static_cast<uint32_t>(__builtin_ctz(pm)) * experts + eid] = 0xffffu;
            continue;
        }
#endif
        const uint32_t idx = ++used;
        job_eid[idx] = static_cast<uint16_t>(eid);
        auto& entry = bank[eid];
        auto& job = jobs[idx];
        // O_JOBS[0..192] was already cleared via MEM_ZEROS_BASE overlapped with route reads.
        job.gate = entry.gate;
        job.up   = entry.up;
        job.down = entry.down;
        const bool ram = (entry.mode & 15u) == 5u;
        if (ram) {
            job.fill[0] = entry.gate >> 24;
            job.gate = (entry.gate & 0xffffffu) << 6;
        }
        auto format = [](uint32_t code) { return code == 3u ? 1u : code * 2u; };
        job.gate_kind = format((entry.mode >> 4) & 3u);
        job.down_kind = format((entry.mode >> 6) & 3u);
        if ((entry.mode & 15u) == 4u) job.fill[1] = bring;
#ifdef RAPIDTT_PANEL_CACHE
        if (ram) job.fill_down = eid;
#else
        count_job(stats, ram, job);
#endif
        job.x   = graph_arg(2);
        job.mid = graph_arg(3);
        job.y   = graph_arg(4);
        entry.bind(idx);
        job.n = tot_cnt[eid];
        job.rows[0] = seen_key[i];
        job.rows[1] = g_last[eid];
    }

#ifdef RAPIDTT_PANEL_CACHE
    if (failed[0]) {
        cache->discard();
        failed[0] = 0u;
        noc_async_write(reinterpret_cast<uintptr_t>(failed), failed_addr, 64u);
    }
    const bool enabled = cache->capacity <= 64u && cache->capacity == graph_arg(args + 3);
    for (uint32_t j = 1u; j <= used; ++j) {
        auto& job = jobs[j];
        const uint32_t eid = job.fill_down;
        job.fill_down = 0u;
        if (job.fill[0]) {
            if (enabled && job.fill[0] <= 128u) cache->resolve(eid, job);
            else ++cache->bypasses;
        }
        count_job(stats, job.fill[0] != 0u, job);
    }
    noc_async_write(reinterpret_cast<uintptr_t>(cache), cache_addr, sizeof(PanelCache));
#endif
    noc_async_write(reinterpret_cast<uintptr_t>(stats), stats_addr, 64u);

#ifdef EP_TWICE
    const uint32_t left = divide(jobs, used, bank, pass);
#endif
    // Assign job.first, format queues, and per-worker output base offsets in-place (zero all_base32 memset).
    uint32_t heads[buckets][4] = {}, tails[buckets][4] = {};
    uint32_t first[buckets] = {}, group[buckets] = {};
    for (uint32_t j = 1u; j <= used; ++j) {
        auto& job = jobs[j];
#ifdef EP_TWICE
        const uint32_t t = pass[j];
        if (t == buckets) {
            for (uint32_t m = p_mask[job_eid[j]]; m; m &= m - 1u)
                all_base[static_cast<uint32_t>(__builtin_ctz(m)) * experts + job_eid[j]] = 0xffffu;
            continue;
        }
#else
        constexpr uint32_t t = 0u;
#endif
        job.first = first[t];
        job.coeff[9] = group[t];
        job.coeff[8] = job.coeff[10] = group[t];
        group[t] += (job.n + 7u) / 8u;
        const uint32_t eid = job_eid[j];
        uint32_t cur = first[t] + t * EXPERTS_TERMS;
        for (uint32_t m = p_mask[eid]; m; m &= m - 1u) {
            const uint32_t k = static_cast<uint32_t>(__builtin_ctz(m));
            const uint32_t slot_idx = k * experts + eid;
            const uint32_t c = all_base[slot_idx];
            all_base[slot_idx] = static_cast<uint16_t>(cur);
            cur += c;
        }
        first[t] = cur - t * EXPERTS_TERMS;
        const uint32_t format = (job.gate_kind ? 2u : 0u) + (job.down_kind ? 1u : 0u);
        if (tails[t][format]) jobs[tails[t][format]].next = j;
        else heads[t][format] = j;
        tails[t][format] = j;
    }

    // Send per-worker base_off (768 B) to workers 1..W-1 and release them to Phase 3.
    for (uint32_t k = 1u; k < W; ++k) {
        const auto kv = get_virtual_coord_from_worker_logical_coord(k & 7u, k >> 3);
        noc_async_write(reinterpret_cast<uintptr_t>(all_base + k * experts),
                        get_noc_addr(kv.x, kv.y, static_cast<uint32_t>(l1 + O_BASE)), experts * 2u);
    }
    noc_async_write_barrier();
    for (uint32_t k = 1u; k < W; ++k) {
        const auto kv = get_virtual_coord_from_worker_logical_coord(k & 7u, k >> 3);
        noc_semaphore_inc(get_noc_addr(kv.x, kv.y, sem_go_addr), 1u);
    }
    noc_async_atomic_barrier();

    // Overlap Core 0's Pass 1b + job header DRAM writes with workers 1..7 sending my_pbuf.
    run_pass1b();
#ifdef EP_TWICE
    uint32_t headers[buckets] = {}, counts[buckets] = {};
    const decltype(graph_mem(6, sizeof(Job))) tables[] = {graph_mem(6, sizeof(Job)), graph_mem(7, sizeof(Job))};
    for (uint32_t t = 0; t < buckets; ++t) {
        uint32_t &header0 = headers[t], &count0 = counts[t];
        const auto& jobs_acc = tables[t];
#else
    uint32_t header0 = 0u, count0 = 0u;
    const auto jobs_acc = graph_mem(6, sizeof(Job));
    {
        constexpr uint32_t t = 0u;
#endif
        for (uint32_t grp = 0; grp < 4u; ++grp) {
            const uint32_t format = grp ^ (grp >> 1);
            for (uint32_t j = heads[t][format]; j; ) {
                auto& job = jobs[j];
                const uint32_t next = job.next;
                job.next = 0u;
                const uint32_t page = count0++;
                if (!page) header0 = j;
                else noc_async_write(reinterpret_cast<uintptr_t>(&job), jobs_acc.get_noc_addr(page), sizeof(Job));
                if ((page & 63u) == 63u) noc_async_write_barrier();
                j = next;
            }
        }
    }
    write_slice_map(all_base);

    // Wait for workers 1..7 direct O_PAIRS writes, reset sem_done, then copy only Core 0's own runs.
    noc_semaphore_wait(sem_done, W - 1u);
    noc_semaphore_set(sem_done, 0u);
    invalidate_l1_cache();

    {
        const auto* l_off0 = reinterpret_cast<const uint16_t*>(l1 + O_TMP16);
        const auto* src_p64 = reinterpret_cast<const uint64_t*>(my_pbuf);
        auto* dst_p64 = reinterpret_cast<uint64_t*>(pairs);
        for (uint32_t i = 0; i < l_n; ++i) {
            const uint32_t e = l_recs[i].e;
            if (!keep_lut[e]) continue;
            const uint32_t cnt = l_recs[i].cnt;
            if (!cnt) continue;
            const uint32_t bo = all_base[e];
            if (bo != 0xffffu) {
                const uint64_t* s = src_p64 + l_off0[e];
                uint64_t* d = dst_p64 + bo;
                for (uint32_t z = 0; z < cnt; ++z) d[z] = s[z];
            }
        }
    }

#ifdef EP_TWICE
    jobs[headers[0]].coeff[0] = left;       // v41_chunk_expert_lists tells the host
    for (uint32_t t = 0; t < buckets; ++t) {
        const uint32_t header0 = headers[t], count0 = counts[t], used_pages = (first[t] + 39u) / 40u;
        const auto& jobs_acc = tables[t];
        const auto* pairs = reinterpret_cast<const uint32_t*>(l1 + O_PAIRS) + 2u * t * EXPERTS_TERMS;
#else
    {
#endif
        for (uint32_t i = 0; i < used_pages; ++i) {
            if ((i & 63u) == 63u) noc_async_write_barrier();
            noc_async_write(reinterpret_cast<uintptr_t>(pairs + 80u * i), jobs_acc.get_noc_addr(slots + i), sizeof(Job));
        }
        auto& header = jobs[header0];
        if (count0) header.count = count0;
        noc_async_write(reinterpret_cast<uintptr_t>(&header), jobs_acc.get_noc_addr(0), sizeof(Job));
    }
    noc_async_write_barrier();
}
#endif  // ARCH_BLACKHOLE && !WINDOW_SURVEY && EXPERTS_MBOX_ARG

void kernel_main() {
#if defined(ARCH_BLACKHOLE) && !defined(WINDOW_SURVEY) && defined(EXPERTS_MBOX_ARG)
    if (graph_stride() == 32u) {
        dispatch_parallel<32u>();
        return;
    }
    if (graph_stride() == 16u) {
        dispatch_parallel<16u>();
        return;
    }
    if (graph_stride() == 8u) {
        dispatch_parallel<8u>();
        return;
    }
#endif
    if (graph_first() != 0) return;
    // Whole 128-B route pages in L1 (was 64 B) so 8 pages of one DRAM bank arrive in one read.
    constexpr uint32_t stride=32, links=6, lanes=32;
    const uint32_t batch=graph_arg(args);
    if (!batch || batch>CHUNK_ROWS || batch%128) return;
    const auto route = graph_mem(0, 128);
    const auto weights = graph_mem(1, experts*16);
    const auto rowmap = graph_mem(5, 64);
    // Even without mirror or LRU, stats, bank, inverse and CSR rows
    // are 64-byte DRAM transactions. Do not assume CB0 starts mod 64.
    auto* buf = route_buf();
#ifdef RAPIDTT_PANEL_CACHE
    auto* cache = reinterpret_cast<PanelCache*>(buf);
    buf += sizeof(PanelCache)/4;
    auto* failed = buf;
    buf += 16;
    const auto cache_addr = graph_mem(cache_arg, sizeof(PanelCache)).get_noc_addr(0);
    const auto failed_addr = graph_mem(cache_arg+1, 64).get_noc_addr(0);
    noc_async_read(cache_addr, reinterpret_cast<uintptr_t>(cache), sizeof(PanelCache));
    noc_async_read(failed_addr, reinterpret_cast<uintptr_t>(failed), 64);
#endif
    auto* stats = buf;
    buf += 16;
    const auto stats_addr = graph_mem(6+buckets, 64).get_noc_addr(0);
    noc_async_read(stats_addr, reinterpret_cast<uintptr_t>(stats), 64);
    auto* bank = reinterpret_cast<Expert*>(buf);
    auto* routes = reinterpret_cast<uint32_t*>(bank+experts);
    auto* inverse = routes+stride*batch;
    [[maybe_unused]] auto* pets_line=inverse;
    inverse+=16;
#ifdef EP_MIRROR_CARD
#if EP_MIRROR_CARD == 1
    noc_async_read(route.get_noc_addr(0)+64,reinterpret_cast<uintptr_t>(pets_line),64);
#endif
#endif
    auto* jobs = reinterpret_cast<Job*>(inverse+links*batch);
    static_assert(CHUNK_ROWS % 32 == 0 && CHUNK_ROWS <= 4096);
    // At most 192 distinct experts belong to this rank. Reuse inverse as
    // linked-list storage until compacting; payload holds 40 pairs per page.
    [[maybe_unused]] constexpr uint32_t slots = experts/2, pages = (6*CHUNK_ROWS+46)/40;
    auto* pairs = reinterpret_cast<uint32_t*>(jobs+1+slots);
    const uint32_t used_pages=(6*batch+46)/40;
#ifndef WINDOW_SURVEY
#ifdef MEM_ZEROS_BASE
    {
        const uint32_t pbytes = 320u * used_pages;
        const uintptr_t pdst = reinterpret_cast<uintptr_t>(pairs);
        for (uint32_t off = 0; off < pbytes; off += MEM_ZEROS_SIZE) {
            const uint32_t n = pbytes - off < MEM_ZEROS_SIZE ? pbytes - off : MEM_ZEROS_SIZE;
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), pdst + off, n);
        }
    }
#else
    for (uint32_t i=0; i<80*used_pages; ++i) pairs[i]=0;
#endif
#endif

    noc_async_read(weights.get_noc_addr(0), reinterpret_cast<uintptr_t>(bank), experts*16);
    // When route pages b, b+8, ..., b+56 are consecutive 128-B slots of one bank (checked, not
    // assumed), read each bank's 8 pages of a 64-row group at once; L1 row of r is then bank-major in its group.
    bool rbanked = true;
    for (uint32_t b = 0; b < 8; ++b)
        for (uint32_t k = 1; k < 8; ++k)
            rbanked &= route.get_noc_addr(b+8*k) == route.get_noc_addr(b)+128*k;
    auto row = [&](uint32_t r) -> uint32_t* {
        return routes+stride*(rbanked ? (r&~63u)|((r&7u)<<3)|((r>>3)&7u) : r);
    };
    if (rbanked) {
        for (uint32_t g = 0; g < batch; g += 64) {
            for (uint32_t b = 0; b < 8; ++b)
                noc_async_read(route.get_noc_addr(g+b), reinterpret_cast<uintptr_t>(routes+stride*(g+8*b)), 8*128);
            if ((g&511)==448) noc_async_read_barrier();
        }
    } else {
        for (uint32_t r = 0; r < batch; ++r) {
            noc_async_read(route.get_noc_addr(r), reinterpret_cast<uintptr_t>(routes+stride*r), stride*4);
            if ((r&63)==63) noc_async_read_barrier();
        }
    }
#ifdef WINDOW_SURVEY
    // The admission test needs only counts. Keep (previous row + 1,
    // count) in scratch instead of creating the CSR and all its links.
    static_assert(links*1024>=2*experts);
    for (uint32_t i=0;i<2*experts;++i) inverse[i]=0;
#else
#ifdef MEM_ZEROS_BASE
    // Seed first 1024 B of inverse with 0xffffffffu (write-through to L1), then L1->L1 DMA blast the rest
    // overlapped with the in-flight DRAM route reads.
    {
        const uint32_t total_w = links * batch;
        const uint32_t seed_w = total_w < 256u ? total_w : 256u;
        for (uint32_t i = 0; i < seed_w; i += 4) {
            inverse[i] = 0xffffffffu; inverse[i+1] = 0xffffffffu;
            inverse[i+2] = 0xffffffffu; inverse[i+3] = 0xffffffffu;
        }
        const uint32_t inv_base = reinterpret_cast<uintptr_t>(inverse);
        const uint64_t src_noc = get_noc_addr(inv_base);
        const uint32_t total_b = total_w * 4u;
        for (uint32_t off = seed_w * 4u; off < total_b; off += 1024u) {
            const uint32_t n = total_b - off < 1024u ? total_b - off : 1024u;
            noc_async_read_one_packet(src_noc, inv_base + off, n);
        }
    }
#else
    for (uint32_t i = 0; i < links*batch; ++i) inverse[i] = 0xffffffffu;
#endif
#endif
    clear_job(jobs[0]);
    noc_async_read_barrier();
    invalidate_l1_cache();

    // Compact 384-byte mode LUT fits entirely in Baby RISC-V L1 D-cache (avoiding 6 KB bank[] thrash).
    uint8_t mode_lut[experts];
    for (uint32_t e = 0; e < experts; ++e) mode_lut[e] = static_cast<uint8_t>(bank[e].mode);

#ifdef EP_MIRROR_CARD
    // Leader alone sees authoritative LRU state. Words 16..27 of row zero
    // carry one bit per expert; duplicates (also across rows) stay together.
    auto* pets = pets_line;
#if EP_MIRROR_CARD == 0
    auto* todo = reinterpret_cast<uint32_t*>(jobs+1); // no job created yet
    uint32_t cost[2] = {0,graph_arg(args+1)}, nt=0;
    auto weight = [](uint32_t m) { return (m&240u)==240u ? 42u : 25u+((m&32u) ? 9 : 0)+((m&128u) ? 5 : 0); };
    for (uint32_t i=0; i<12; ++i) pets[i]=0;
    // Once every expert with a bank entry has been seen, later rows add
    // nothing (first occurrences only): stop. Same sums, same encounter order of todo.
    uint8_t unseen_lut[experts];
    uint32_t unseen = 0;
    for (uint32_t e = 0; e < experts; ++e) {
        const uint8_t m = mode_lut[e];
        unseen_lut[e] = m;
        unseen += (m != 0);
    }
    // Route word 13 = dead row of a masked chunk (expert_router HW_ROUTE_DEAD): skipped like word 12.
    for (uint32_t r=0;r<batch && unseen;++r) {
        const uint32_t* src = row(r);
        if (src[12] || src[13]) continue;
        for (uint32_t s=0;s<6;++s) {
            const uint32_t e = src[s];
            if (e>=experts) continue;
            const uint8_t m = unseen_lut[e];
            if (!m) continue;
            unseen_lut[e] = 0;
            --unseen;
            if (m&8u) todo[nt++]=e;
            else if ((m&15u)==5) {
                bool hit = false;
#ifdef RAPIDTT_PANEL_CACHE
                const uint32_t slot = (cache->history[e]&127u)-1;
                hit = !failed[0] && slot<cache->capacity && cache->capacity<=64 &&
                    cache->capacity==graph_arg(args+3) && cache->slots[slot].owner==e && cache->valid(slot);
#endif
                cost[0] += hit ? 25u : 145u;
            } else cost[(m&15u)==3]+=weight(m);
        }
    }
    for (uint32_t i=0;i<nt;++i) {
        const uint32_t e=todo[i], m=mode_lut[e], card=cost[1]<cost[0];
        cost[card]+=weight(m);
        if (card) pets[e/32] |= 1u<<(e%32);
        ++stats[12+card];
        if ((m&1)!=card) ++stats[14+card];
    }
    noc_async_write(reinterpret_cast<uintptr_t>(pets),route.get_noc_addr(0)+64,64);
#endif
#endif
    // Pre-filter active experts into a single 384-byte D-cache-resident LUT:
    //   0   = inactive or belongs to peer card (skipped in 1 load)
    //   255 = active on this card, not yet bound to a job
    //   1..192 = active & bound to job index `slot_lut[eid]`
    uint8_t slot_lut[experts];
    for (uint32_t e = 0; e < experts; ++e) {
        const uint8_t m = mode_lut[e];
        if (!m) { slot_lut[e] = 0; continue; }
#ifdef EP_MIRROR_CARD
        if ((m & 15u) == 3u || ((m & 8u) && ((pets[e >> 5] >> (e & 31u)) & 1u) != EP_MIRROR_CARD)) {
            slot_lut[e] = 0;
            continue;
        }
#endif
        slot_lut[e] = 255u;
    }
#ifndef WINDOW_SURVEY
    uint16_t chunk_last_row[slots + 1u];
    uint16_t job_cnt[slots + 1u];
    uint32_t tail_node[slots + 1u];
#endif
    // Store the inverse-map offset temporarily in rows, preserving route order.
    uint32_t used = 0;
    for (uint32_t r = 0; r < batch; ++r) {
        const auto* src = row(r);
        if (src[12] || src[13]) continue;
        const uint32_t r6 = links * r;
        for (uint32_t s = 0; s < 6; ++s) {
            const uint32_t eid = src[s];
            if (eid >= experts) continue;
            uint8_t idx = slot_lut[eid];
            if (!idx) continue;
#ifdef WINDOW_SURVEY
            if(inverse[2*eid]==r+1)continue;
            inverse[2*eid]=r+1;
            ++inverse[2*eid+1];
            continue;
#else
            if (idx == 255u) {
                auto& entry = bank[eid];
                idx = static_cast<uint8_t>(++used);
                slot_lut[eid] = idx;
                auto& job = jobs[idx];
                clear_job(job);
                job.gate = entry.gate;
                job.up = entry.up;
                job.down = entry.down;
                const bool ram = (entry.mode & 15u) == 5;
                if (ram) {
                    job.fill[0] = entry.gate >> 24;
                    job.gate = (entry.gate & 0xffffffu) << 6;
                }
                auto format = [](uint32_t code) { return code == 3 ? 1u : code*2u; };
                job.gate_kind = format((entry.mode >> 4)&3u);
                job.down_kind = format((entry.mode >> 6)&3u);
                if ((entry.mode & 15u) == 4u) job.fill[1] = bring;  // a quarter, in homes not yet given to the next layer
#ifdef RAPIDTT_PANEL_CACHE
                if (ram) job.fill_down = eid;  // Temporary until the index is complete.
#else
                count_job(stats, ram, job);
#endif
                job.x = graph_arg(2);
                job.mid = graph_arg(3);
                job.y = graph_arg(4);
                entry.bind(idx);
                const uint32_t node = r6 + s;
                job.rows[0] = node;
                tail_node[idx] = node;
                chunk_last_row[idx] = static_cast<uint16_t>(r);
                job_cnt[idx] = 1u;
            } else {
                if (chunk_last_row[idx] == r) continue;
                const uint32_t node = r6 + s;
                inverse[tail_node[idx]] = node;
                tail_node[idx] = node;
                chunk_last_row[idx] = static_cast<uint16_t>(r);
                ++job_cnt[idx];
            }
#endif
        }
    }
#ifndef WINDOW_SURVEY
    for (uint32_t j = 1; j <= used; ++j) {
        jobs[j].n = job_cnt[j];
        jobs[j].rows[1] = tail_node[j];
    }
#endif

#ifdef WINDOW_SURVEY
    // Dry run through the exact authoritative mirror policy. Only the
    // transient pets row and the count page are published. Never alter
    // the LRU, request headers, supply stats or a live expert panel.
    uint32_t pairs_live=0, panels_live=0;
    for(uint32_t i=0;i<experts;++i){
        uint32_t n=inverse[2*i+1];
        used+=n!=0;
        pairs_live+=n;
        panels_live+=(n+31)/32;
    }
    jobs[0].n=pairs_live; jobs[0].first=panels_live;
    jobs[0].gate=0x55354354; jobs[0].up=used; jobs[0].down=batch;
    noc_async_write(reinterpret_cast<uintptr_t>(&jobs[0]),graph_mem(6,sizeof(Job)).get_noc_addr(0),sizeof(Job));
    noc_async_write_barrier();return;
#endif
#ifdef RAPIDTT_PANEL_CACHE
    if (failed[0]) {
        cache->discard();
        failed[0] = 0;
        noc_async_write(reinterpret_cast<uintptr_t>(failed), failed_addr, 64);
    }
    const bool enabled = cache->capacity <= 64 && cache->capacity == graph_arg(args+3);
    for (uint32_t j = 1; j <= used; ++j) {
        auto& job = jobs[j];
        const uint32_t eid = job.fill_down;
        job.fill_down = 0;
        if (job.fill[0]) {
            if (enabled && job.fill[0] <= 128) cache->resolve(eid, job);
            else ++cache->bypasses;
        }
        count_job(stats, job.fill[0] != 0, job);
    }
    noc_async_write(reinterpret_cast<uintptr_t>(cache), cache_addr, sizeof(PanelCache));
#endif
    noc_async_write(reinterpret_cast<uintptr_t>(stats), stats_addr, 64);

    // Build stable format queues while assigning outputs in encounter order.
    uint32_t heads[4] = {}, tails[4] = {};
    uint32_t first = 0;
    uint32_t group = 0;
    for (uint32_t j = 1; j <= used; ++j) {
        auto& job = jobs[j];
        job.first = first;
        job.coeff[9]=group;  // word 14; assigned before format sort
        job.coeff[8]=job.coeff[10]=group;
        group+=(job.n+7)/8;
        uint32_t node=job.rows[0];
        for (uint32_t i=0; i<job.n; ++i) {
            // Exact division by 6 for all node < 32768 (CHUNK_ROWS <= 4096 => node < 24576).
            const uint32_t r = (links == 6u) ? ((node * 10923u) >> 16) : (node / links);
            const uint32_t s = node - r * links;
            const uint32_t next = inverse[node];
            pairs[2*first]=row(r)[6+s];
            pairs[2*first+1]=6*r+s;
            // Preserve the local slot and publish a bijection into compact Y.
            inverse[node]=first;
            node=next;
            ++first;
        }
        const uint32_t format = (job.gate_kind ? 2u : 0u) + (job.down_kind ? 1u : 0u);
        if (tails[format]) jobs[tails[format]].next = j;
        else heads[format] = j;
        tails[format] = j;
    }


    // Group formats so IQ jobs are consecutive for either stripe schedule:
    // BF16, Down-only IQ, both IQ, Gate+Up-only IQ. Output indices stay fixed.
    uint32_t headers[buckets] = {}, counts[buckets] = {};
    for (uint32_t group = 0; group < 4; ++group) {
        const uint32_t format = group ^ (group >> 1);
        for (uint32_t j = heads[format]; j; ) {
            auto& job = jobs[j];
            const uint32_t next = job.next;
            job.next = 0;
            // A single table covers the whole batch, not just n == 1.
            const uint32_t k = 0;
            const uint32_t page = counts[k]++;
            if (!page) headers[k] = j;
            else noc_async_write(reinterpret_cast<uintptr_t>(&job),
                                 graph_mem(6+k, sizeof(Job)).get_noc_addr(page), sizeof(Job));
            if ((page&63)==63) noc_async_write_barrier();
            j = next;
        }
    }
    noc_async_write_barrier();
    for (uint32_t i=0; i<used_pages; ++i) {
        if ((i&63)==63) noc_async_write_barrier();
        noc_async_write(reinterpret_cast<uintptr_t>(pairs+80*i),
                        graph_mem(6, sizeof(Job)).get_noc_addr(slots+i),sizeof(Job));
    }
    // Delay each first page until its count is final. Empty queues share jobs[0].
    for (uint32_t k = 0; k < buckets; ++k) {
        auto& header = jobs[headers[k]];
        if (counts[k]) header.count = counts[k];
        noc_async_write(reinterpret_cast<uintptr_t>(&header),
                        graph_mem(6+k, sizeof(Job)).get_noc_addr(0), sizeof(Job));
    }
    noc_async_write_barrier();
#ifdef EXPERTS_DEFER_ROWMAP
    // Publish the final inverse map (6 words per row, 2 KiB pages) instead of the rowmap;
    // the v41_chunk_expert_places workers of the next program (v41_chunk_expert_lists) expand it into the same rowmap bytes.
    (void)rowmap;
    {
        const auto inv = graph_addr(graph_arg(EXPERTS_INV_ARG), 2048);
        const uint32_t bytes = 24*batch;
        for (uint32_t p = 0; p*2048 < bytes; ++p)
            noc_async_write(reinterpret_cast<uintptr_t>(inverse+512*p), inv.get_noc_addr(p),
                            bytes-p*2048 < 2048 ? bytes-p*2048 : 2048);
        noc_async_write_barrier();
    }
#else
    // When the rowmap's pages b, b+8, ..., b+56 are consecutive 64-B slots
    // (eight interleaved DRAM banks, unpadded pages: checked here, not assumed), stage each
    // 64-row group bank-major and write each bank's eight pages at once. Otherwise per row.
    static_assert(CHUNK_ROWS%64==0);
    bool banked = true;
    for (uint32_t b = 0; b < 8; ++b)
        for (uint32_t k = 1; k < 8; ++k)
            banked &= rowmap.get_noc_addr(b+8*k) == rowmap.get_noc_addr(b)+64*k;
    auto* ring = pairs + 80 * pages;
    if (banked) {
        // routes (512 KiB) is dead after compaction; stage all 64-row banked groups into routes
        // (<= 256 KiB) so we only barrier every 8 groups (64 packets) instead of 64 serialized barriers.
        for (uint32_t g = 0; g < batch; g += 64) {
            auto* gbuf = routes + (g << 4);
            const uint32_t* inv_g = inverse + 6u * g;
            for (uint32_t r_off = 0; r_off < 64; ++r_off) {
                auto* line = gbuf + (((r_off & 7u) << 3) | (r_off >> 3)) * 16u;
                const uint32_t r32_6 = 6u * (r_off & 31u);
                const uint32_t* iv = inv_g + 6u * r_off;
                for (uint32_t i = 0; i < 6; ++i) {
                    const uint32_t pos = iv[i];
                    const bool ok = pos < EXPERTS_TERMS;
                    line[i] = ok ? (r32_6 + i) : 0xffffffffu;
                    line[i + 6] = ok ? pos : 0u;
                }
                line[12] = 0u; line[13] = 0u; line[14] = 0u; line[15] = 0u;
            }
            for (uint32_t b = 0; b < 8; ++b) {
                const uint32_t r = g + 63u;
                noc_async_write(reinterpret_cast<uintptr_t>(gbuf + b * 8u * 16u), rowmap.get_noc_addr(r-63+b), 8 * 64);
            }
            if ((g & 448u) == 448u) noc_async_write_barrier();
        }
        noc_async_write_barrier();
    } else {
        for (uint32_t r = 0; r < batch; ++r) {
            auto* line = ring + (r & 63u) * 16u;
            const uint32_t r32_6 = 6u * (r & 31u);
            const uint32_t* iv = inverse + 6u * r;
            for (uint32_t i = 0; i < 6; ++i) {
                const uint32_t pos = iv[i];
                const bool ok = pos < EXPERTS_TERMS;
                line[i] = ok ? (r32_6 + i) : 0xffffffffu;
                line[i + 6] = ok ? pos : 0u;
            }
            line[12] = 0u; line[13] = 0u; line[14] = 0u; line[15] = 0u;
            noc_async_write(reinterpret_cast<uintptr_t>(line), rowmap.get_noc_addr(r), 64);
            if ((r & 63u) == 63u) noc_async_write_barrier();
        }
        noc_async_write_barrier();
    }
#endif  // EXPERTS_DEFER_ROWMAP
}
