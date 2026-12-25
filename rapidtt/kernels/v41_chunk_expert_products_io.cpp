#include "v41_graph.hpp"
#include "v41_input_cast.hpp"
#include "mcast.hpp"  // apart: Down has one root for a rectangle or a row. ring: Gate and Up have five in a row or in a column
#include "v41_chunk_expert_groups.hpp"
#if !GRAPH_SIDE
#include "host_read.hpp"
#endif
#include "v41_packet_io.hpp"
#if EXPERT_WARM == 2
#include "v41_home_io.hpp"
#endif
#ifdef EXPERTS_BROUGHT
#include "v41_expert_fetch.hpp"
#endif

namespace u4 {
template<uint32_t W, uint32_t H, uint32_t NOC>
struct NocCast {
    static constexpr uint32_t cores = W * H, peers = cores - 1;
    static_assert(peers >= 1 && W >= 1 && H >= 1 && W <= 16 && H <= 16);

    uint32_t box;
    uint32_t x0, y0;
    uint32_t index;

    inline bool root() const { return NOC == 0 ? (index == 0) : (index == cores - 1); }

    inline volatile tt_l1_ptr uint32_t* word(uint32_t line) const {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + line);
    }
    inline uint64_t at_root(uint32_t addr) const {
        const auto c = NOC == 0
            ? get_virtual_coord_from_worker_logical_coord(x0, y0)
            : get_virtual_coord_from_worker_logical_coord(x0 + W - 1, y0 + H - 1);
        return get_noc_addr(c.x, c.y, addr);
    }
    inline uint64_t at_group(uint32_t addr) const {
        const auto lo = get_virtual_coord_from_worker_logical_coord(x0, y0);
        const auto hi = get_virtual_coord_from_worker_logical_coord(x0 + W - 1, y0 + H - 1);
        // Blackhole: NoC 0 multicasts lo->hi, NoC 1 multicasts hi->lo.
        if constexpr (NOC == 0)
            return get_noc_multicast_addr(lo.x, lo.y, hi.x, hi.y, addr);
        else
            return get_noc_multicast_addr(hi.x, hi.y, lo.x, lo.y, addr);
    }
    inline void announce() const {
        noc_semaphore_inc(at_root(box + pcast::COUNT), 1);
        noc_async_atomic_barrier();
    }
    inline void collect() const {
        noc_semaphore_wait(word(pcast::READY), 1);
        noc_semaphore_set(word(pcast::READY), 0);
    }
    inline void wait_peers() const {
        noc_semaphore_wait(word(pcast::COUNT), peers);
        noc_semaphore_set(word(pcast::COUNT), 0);
    }
    inline void send_chunk(uint32_t at, uint32_t n) const {
        for (uint32_t off = 0; off < n; off += RAPIDTT_CAST_CHUNK) {
            const uint32_t m = n - off < RAPIDTT_CAST_CHUNK ? n - off : RAPIDTT_CAST_CHUNK;
            mcast::write(at + off, at_group(at + off), m, peers);
        }
    }
    inline void signal_ready() const {
        noc_async_write_barrier();
        noc_semaphore_set(word(pcast::ONE), 1);
        mcast::flag(box + pcast::ONE, at_group(box + pcast::READY), peers);
        noc_async_write_barrier();
        noc_semaphore_set(word(pcast::ONE), 0);
    }
};

struct FastDram {
    static_assert(NUM_DRAM_BANKS == 8);
    uint64_t base[8];
    uint32_t stride8;
    template<typename Acc>
    inline void init(const Acc& acc) {
        for (uint32_t b = 0; b < 8; ++b) base[b] = acc.get_noc_addr(b, 0);
        stride8 = static_cast<uint32_t>(acc.get_noc_addr(8, 0) - base[0]);
    }
    inline uint64_t at(uint32_t page, uint32_t rem = 0u) const {
        return base[page & 7u] + (page >> 3) * stride8 + rem;
    }
};

// What this processor has written there is in L1 before the NoC sends it (nn_io.hpp).
inline void settle(const volatile tt_l1_ptr uint32_t* there) {
    [[maybe_unused]] const uint32_t x = *there;
#ifdef __riscv
    asm volatile("and x0, x0, %0" : : "r"(x) : "memory");
#endif
}
}  // namespace u4

// Both data movers of a core that computes experts, each on a NoC of its own: they bring the weights of its stripes and X, and carry the outputs away.
// A band of two rows does the same jobs, one after the other (v41_chunk_expert_lists.cpp).
void kernel_main() {
    constexpr bool gate = U3_GATE;
    constexpr uint32_t group = 4;
    constexpr uint32_t gx = gate ? 9 : 10, nt = gate ? 1 : 2;
    constexpr uint32_t blocks = gate ? 20 : 9, xt = blocks * 8, n = gate ? 72 : 160;
    const uint32_t worker = graph_first();

    constexpr uint32_t chunk = EXPERTS_TI_CHUNK;
    static_assert(noc_index == GRAPH_SIDE);
    static_assert(EXPERTS_BANDS == 5 || (EXPERTS_BANDS == 6 && gate));
    const uint32_t band = worker / (2 * gx);
    const uint32_t which = (worker / gx) & 1u;
    const uint32_t col = worker % gx;
    const uint32_t box = graph_arg(5);
    const uint32_t cb2_base = get_write_ptr(2);
    // What an expert's page of u4.addr says: each processor reads it for itself.
    const uint32_t my_line = cb2_base + (GRAPH_SIDE == 0 ? 0u : (gate ? 69u : 71u) * 64u);
    // b_sync (64 B): [0..1] slot 0 (b, sc), [2..3] slot 1 (b, sc), [4] monotonic b_seq
    // n_sync (64 B): [0] monotonic n_seq (independent of b_seq for race-free 2-deep trid=1/2 pipelining)
    auto* b_sync = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb2_base + 192u);
    auto* n_sync = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb2_base + 256u);
    const uint32_t my_lut0 = cb2_base + (GRAPH_SIDE == 0 ? 320u : 2368u);
    const uint32_t my_lut1 = my_lut0 + 1024u;
    constexpr uint32_t V_OFF = (GRAPH_SIDE == 0 ? 160u : 640u);
#if !GRAPH_SIDE
    [[maybe_unused]] constexpr uint32_t H_OFF = 80u, R_OFF = 320u;
#endif

    // Logical coordinates of this core's `two` peer (same col, opposite which in the band).
    const uint32_t peer_x = (EXPERTS_BANDS == 6 && band == 5) ? (9u + (1u - which)) : col;
    const uint32_t peer_y = (EXPERTS_BANDS == 6 && band == 5) ? col : (band * 2u + (1u - which));
    const auto peer_v = get_virtual_coord_from_worker_logical_coord(peer_x, peer_y);

#if !GRAPH_SIDE
    if constexpr (gate) {
        cb_reserve_back(24, 1);
        noc_async_read_one_packet(graph_mem(4, 2048).get_noc_addr(0), get_write_ptr(24), 2048);
        noc_async_read_barrier();
        cb_push_back(24, 1);
    }
    // Load task queue into aliased CB10/CB11 and push both for TRISC (CB10) and NCRISC (CB11).
    cb_reserve_back(10, 1);
    cb_reserve_back(11, 1);
    const uint32_t lines = get_write_ptr(10);
    noc_async_read_one_packet(graph_mem(6, 1024).get_noc_addr(band + (gate ? 0u : 6u)), lines, 1024);     // v41_chunk_expert_lists.cpp
    noc_async_read_barrier();
    invalidate_l1_cache();
    // Zero on-core BRISC<->NCRISC handshake counters in CB2 before releasing CB11 to NCRISC.
    b_sync[4] = 0u;
    n_sync[0] = 0u;
    asm volatile("" ::: "memory");
    cb_push_back(10, 1);
    cb_push_back(11, 1);
    const auto* jobs = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(lines);
#else
    [[maybe_unused]] u4::FastDram y_fast;
    if constexpr (!gate) {
        y_fast.init(graph_mem(1, 20480));
    } else {
        y_fast.init(graph_mem(1, 2048));
    }
    cb_wait_front(11, 1);
    invalidate_l1_cache();
    const auto* jobs = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(11));
    const uint32_t tuple = get_write_ptr(22);
#endif

#if !GRAPH_SIDE
    // ---- X. Gate and Up: a row of a flat band, or a column of the upright one, gets a panel in five pieces, and CB0 has a place for each. Every second core brings
    // one of them: it reads the piece into its own place, and sends it to the others, all five at the same time. v41_chunk_expert_products_compute.cpp gives the places back one by one, so the
    // next pieces come while it computes with the last ones. Before a core sends, every other one has said that this place is free there. The word for that belongs to
    // the place alone: so a core that is ahead cannot speak for one that is not (docs/engine.md, 5). A row does not wait for the other one.
    [[maybe_unused]] constexpr uint32_t PIECE = 32u, PLACES = gate ? xt / PIECE : 1u, FREE = 720u, SAID = 736u, THERE = 752u, ENDS = 832u;
    static_assert(!gate || (PLACES * PIECE == xt && 2u * PLACES - 1u == gx));
    [[maybe_unused]] auto word_at = [](uint32_t address) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address); };
    [[maybe_unused]] const uint32_t x_base = get_write_ptr(0);
    [[maybe_unused]] uint32_t rounds = 0u;                                  // panels of the program that are here
    [[maybe_unused]] uint64_t to_row = 0u, to_sender[PLACES] = {};
    if constexpr (gate) {
        const bool upright = EXPERTS_BANDS == 6 && band == 5u;
        auto core = [&](uint32_t i) {
            return upright ? get_virtual_coord_from_worker_logical_coord(9u + which, i) : get_virtual_coord_from_worker_logical_coord(i, band * 2u + which);
        };
        const auto first = core(0u), last = core(gx - 1u);
        to_row = get_noc_multicast_addr(first.x, first.y, last.x, last.y, 0u);
        for (uint32_t i = 0; i < PLACES; ++i) {
            const auto c = core(2u * i);
            to_sender[i] = get_noc_addr(c.x, c.y, box + FREE);
        }
    }
    [[maybe_unused]] auto get_panels = [&](uint32_t panel, uint32_t count) {
        constexpr uint32_t TRID = 5u, peers = gx - 1u;
        enum { IDLE, READING, READ, SENDING } state = IDLE;
        const uint32_t mine = col % 2u ? PLACES : col / 2u, total = count * PLACES;     // mine: the place whose pieces this core brings
        u4::FastDram src;
        if (mine < PLACES) src.init(graph_mem(0, 2048));
        uint32_t asked = 0u, got = 0u, ask = 0u, get = 0u;                  // pieces, and the places of the next ones
        bool own = false;                                                   // the piece that this core brings is in its own place
        while (got < total || state != IDLE) {
            if (asked < total && asked < got + PLACES && (ask != mine || state == IDLE) && cb_pages_reservable_at_back(0, (asked - got + 1u) * PIECE)) {
                if (ask == mine) {
                    const uint32_t first = panel * xt + ask * PIECE, at = x_base + ask * PIECE * 2048u;
                    noc_async_read_set_trid(TRID);
                    for (uint32_t k = 0; k < PIECE; ++k) noc_async_read_one_packet(src.at(first + k), at + k * 2048u, 2048);
                    noc_async_read_set_trid(0u);
                    state = READING;
                } else {
                    noc_semaphore_inc(to_sender[ask], 1);
                }
                ++asked;
                if (++ask == PLACES) { ask = 0u; ++panel; }
            }
            invalidate_l1_cache();
            if (state == READING && ncrisc_noc_read_with_transaction_id_flushed(noc_index, TRID)) { state = READ; own = true; }
            if (state == READ && *word_at(box + FREE) == peers) {
                *word_at(box + FREE) = 0u;
                const uint32_t at = x_base + mine * PIECE * 2048u;
                for (uint32_t off = 0; off < PIECE * 2048u; off += RAPIDTT_CAST_CHUNK) mcast::write(at + off, to_row + at + off, RAPIDTT_CAST_CHUNK, peers);
                state = SENDING;
            }
            if (state == SENDING && ncrisc_noc_nonposted_writes_flushed(noc_index)) {       // the answers of all are here, also those for the last flag
                auto* said = word_at(box + SAID);
                *said = *said + 1u;
                u4::settle(said);
                mcast::flag(box + SAID, to_row + box + THERE + mine * 16u, peers);
                state = IDLE;
            }
            if (got < asked && (get == mine ? own : *word_at(box + THERE + get * 16u) != rounds)) {
                cb_push_back(0, PIECE);
                if (get == mine) own = false;
                ++got;
                if (++get == PLACES) { get = 0u; ++rounds; }
            }
        }
    };
    // Down: a panel at a time, for which CB0 has two places.
    auto do_bcast = [&](uint32_t panel, auto& cast) {
        cb_reserve_back(0, xt);
        const uint32_t a = get_write_ptr(0);
        constexpr uint32_t P = 24u;
        constexpr uint32_t pieces = xt / P;
        static_assert(xt % P == 0);
        if (cast.root()) {
            u4::FastDram src;
            src.init(graph_mem(0, 2048));
            auto issue_piece = [&](uint32_t pc) {
                const uint32_t s0 = pc * P;
                for (uint32_t k = s0; k < s0 + P; ++k)
                    noc_async_read_one_packet(src.at(panel * xt + k, 0u), a + k * 2048u, 2048);
            };
            issue_piece(0);
            for (uint32_t pc = 0; pc < pieces; ++pc) {
                noc_async_read_barrier();
                if (pc + 1u < pieces) issue_piece(pc + 1u);
                if (pc == 0u) cast.wait_peers();
                cast.send_chunk(a + pc * P * 2048u, P * 2048u);
                noc_async_write_barrier();
                noc_semaphore_set(cast.word(pcast::ONE), pc + 1u);
                mcast::flag(cast.box + pcast::ONE, cast.at_group(cast.box + pcast::READY), cast.peers);
                noc_async_write_barrier();
                cb_push_back(0, P);
            }
            noc_semaphore_set(cast.word(pcast::ONE), 0);
        } else {
            cast.announce();
            for (uint32_t pc = 0; pc < pieces; ++pc) {
                noc_semaphore_wait_min(cast.word(pcast::READY), pc + 1u);
                cb_push_back(0, P);
            }
            noc_semaphore_set(cast.word(pcast::READY), 0);
        }
    };

    auto broadcast = [&](uint32_t panel, [[maybe_unused]] bool is_rect, uint32_t count = 1u) {
        [[maybe_unused]] auto go = [&](const auto& cast) {
            if constexpr (!gate) for (uint32_t z = 0; z < count; ++z) do_bcast(panel + z, cast);
        };
        if constexpr (gate) get_panels(panel, count);
        else if (is_rect) go(u4::NocCast<gx, 2, 0>{box + R_OFF, 0, band * 2u, which * gx + col});
        else go(u4::NocCast<gx, 1, 0>{box + H_OFF, 0, band * 2u + which, col});
    };
#else
    // Non-blocking cross-expert CB16 drain queue on NCRISC (16 entries, high watermark 8 for 2-panel H32 batching).
    uint32_t q_panel[16], q_stripe[16];
    uint32_t q_head = 0, q_tail = 0, loaded_panel = 0xffffffffu;
    uint32_t cb22_end_q[4] = {0u, 0u, 0u, 0u}, cb22_wr = 0u;
    [[maybe_unused]] uint64_t bank_fence_addr[8];
    [[maybe_unused]] uint8_t bank_touched = 0u;
    [[maybe_unused]] const uint32_t fence_l1 = cb2_base + 4416u; // 8 x 16 B aligned in CB2[69..70]

    auto drain_one = [&]() {
        const uint32_t idx = q_head & 15u;
        const uint32_t panel = q_panel[idx], stripe = q_stripe[idx];
        ++q_head;
        if constexpr (!gate) {
            if (panel != loaded_panel) {
                noc_async_read_one_packet(graph_mem(2, 256).get_noc_addr(panel), tuple, 256);
                noc_async_read_barrier();
                invalidate_l1_cache();
                loaded_panel = panel;
            }
        }
        cb_wait_front(16, nt);
        const uint32_t tile = get_read_ptr(16);
        if constexpr (gate) {
            noc_async_write_one_packet(tile, y_fast.at(panel * 72u + stripe, 0u), 2048);
            noc_async_write_barrier();
        } else {
            // Untilized 256-B rows from pack_untilize_dest<2>(16, 1): 1 x 256B write per row.
            invalidate_l1_cache();
            const auto* ix = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(tuple);
            const uint32_t col_off = stripe * 128u;
            int8_t last_r[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
            uint64_t last_dst[8];
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t term = ix[2u * r + 1u] >> 16;
                if (term == 65535u) break;
                const uint64_t dst_r = y_fast.at(term, col_off);
#ifdef __riscv
                noc_async_write_one_packet<true, true>(tile + r * 256u, dst_r, 256);
#else
                noc_async_write_one_packet(tile + r * 256u, dst_r, 256);
#endif
                const uint32_t bk = term & 7u;
                last_r[bk] = static_cast<int8_t>(r);
                last_dst[bk] = dst_r;
            }
#ifdef __riscv
            for (uint32_t bk = 0u; bk < 8u; ++bk) {
                if (last_r[bk] >= 0) {
                    const volatile tt_l1_ptr uint32_t* s =
                        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(tile + static_cast<uint32_t>(last_r[bk]) * 256u);
                    volatile tt_l1_ptr uint32_t* d =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(fence_l1 + bk * 16u);
                    d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = s[3];
                    bank_fence_addr[bk] = last_dst[bk];
                    bank_touched |= static_cast<uint8_t>(1u << bk);
                }
            }
            // One tile at a time: writes a tile ahead, under transaction IDs of their own, have hung the cards.
            noc_async_posted_writes_flushed();
#else
            noc_async_write_barrier();
#endif
        }
        cb_pop_front(16, nt);
    };

    auto drain_ready = [&]() {
        while (q_head < q_tail && cb_pages_available_at_front(16, nt))
            drain_one();
    };

    auto enqueue_drain = [&](uint32_t panel, uint32_t stripe) {
        while (q_tail - q_head >= (gate ? 8u : 4u)) drain_one();
        q_panel[q_tail & 15u] = panel;
        q_stripe[q_tail & 15u] = stripe;
        ++q_tail;
        drain_ready();
    };

    auto reserve_cb = [&](uint32_t cb_id, uint32_t ntiles) {
        while (!cb_pages_reservable_at_back(cb_id, ntiles)) {
            if (q_head < q_tail && cb_pages_available_at_front(16, nt))
                drain_one();
        }
        cb_reserve_back(cb_id, ntiles);
    };

    auto read_slots = [&](uint32_t panel, uint32_t end_q) {
        if constexpr (gate) {
            const uint32_t s = cb22_wr & 3u;
            while (q_head < cb22_end_q[s]) drain_one();
            reserve_cb(22, 1);
            const uint32_t dst = get_write_ptr(22);
            noc_async_read_one_packet(graph_mem(2, 256).get_noc_addr(panel), dst, 256);
            noc_async_read_barrier();
            cb_push_back(22, 1);
            cb22_end_q[s] = end_q;
            ++cb22_wr;
        } else {
            (void)panel;
            (void)end_q;
        }
    };
#endif

    // For native weights, of which each processor reads a half: b_seq (2-slot header ping-pong BRISC->NCRISC) & n_seq (NCRISC->BRISC).
    uint32_t b_seq = 0u, n_seq = 0u, b_hdr_idx = 0u;
#if !GRAPH_SIDE
    auto signal_bseq = [&](uint32_t b, uint32_t sc = 0u) {
        const uint32_t nxt = ++b_seq;
        const uint32_t slot = b_hdr_idx * 2u;
        b_hdr_idx ^= 1u;
        b_sync[slot + 0u] = b;
        b_sync[slot + 1u] = sc;
        asm volatile("" ::: "memory");
        b_sync[4] = nxt;
    };
    auto wait_nseq = [&]() {
        const uint32_t want = ++n_seq;
        while (true) {
            invalidate_l1_cache();
            if (n_sync[0] >= want) break;
        }
    };
#else
    auto wait_bseq = [&](uint32_t& sc_out) -> uint32_t {
        const uint32_t want = ++b_seq;
        while (true) {
            invalidate_l1_cache();
            if (b_sync[4] >= want) break;
            drain_ready();
        }
        const uint32_t slot = b_hdr_idx * 2u;
        b_hdr_idx ^= 1u;
        sc_out = b_sync[slot + 1u];
        return b_sync[slot + 0u];
    };
    auto signal_nseq = [&]() {
        const uint32_t done = ++n_seq;
        asm volatile("" ::: "memory");
        n_sync[0] = done;
    };
#endif

    [[maybe_unused]] uint32_t last_ring_cb = 0u;
    // The ring for the weights has room for four stripes. Of compact experts both processors count them, and of the others the pages, by which they know what is
    // still in use there.
    const uint32_t ring = get_write_ptr(19);
    uint32_t made = 0u;
    [[maybe_unused]] uint32_t native = 0u;
    auto still = [](uint32_t cb, uint32_t pages) { return static_cast<uint16_t>(pages - *get_cb_tiles_acked_ptr(cb)); };      // of so many that ever came
    const uint32_t tasks = jobs[0];
    for (uint32_t t = 0; t < tasks; ++t) {
        const uint32_t code = jobs[t + 1u];
        const bool two = code & (1u << 16);
        const uint32_t p = (code & 511u) + (two ? which : 0u);
        const uint32_t panels = two ? 1u : 1u + ((code >> 9) & 127u);
        const uint32_t start = two ? 0u : which * 4u, runs = two ? 8u : 4u;
        const bool ti = code & (1u << 27), cold = code & (1u << 28);
        const uint32_t fmt_is_2 = (code >> 17) & 1u;
        // Stripes whose weights are in L1 at once.
        const uint32_t width = gate ? u4::held(panels, fmt_is_2 ? 2u : 4u) : u4::down(panels, ti && !cold);
        [[maybe_unused]] const uint32_t my_wcb = gate || fmt_is_2 ? 6u : 1u;
        // What a stripe takes there. Two stripes of BFP4 tiles lie behind each other in the ring of Gate and Up, and leave its end free (v41_chunk_expert_groups.hpp).
        [[maybe_unused]] const uint32_t stripe_pages = gate ? u4::ring_pages(fmt_is_2 ? 2u : 4u) : 2u * xt;
        [[maybe_unused]] auto stripe_at = [&](uint32_t i) {
            return get_write_ptr(my_wcb) - (gate && !fmt_is_2 ? (i & 1u) * (stripe_pages * 320u - 2u * xt * 576u) : 0u);
        };
        const uint32_t pitch = fmt_is_2 ? 2560u : 4608u;

        const auto* ptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(my_line);
#if GRAPH_SIDE
        noc_async_read_one_packet(graph_mem(3, 64).get_noc_addr((code >> 19) & 255u), my_line, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (ti) {
            if (last_ring_cb == 6u) while (still(6u, native)) drain_ready();
            last_ring_cb = 19u;
        } else if (gate || fmt_is_2) {
            last_ring_cb = 6u;
        }
#else
        // Minimal exact cross-expert ring fences on BRISC:
        //   CB[6,19,17] alias one 4-stripe W plane; CB1 is separate (BFP4 of Down & cold PCIe only).
        //   No full-ring drain on TI->TI & BFP2->BFP2, so adjacent experts stay pipelined.
        if (ti) {
            if (last_ring_cb == 6u) cb_reserve_back(6, group * 2u * xt);
            if (cold && !gate) cb_reserve_back(1, group * 2u * xt);
            last_ring_cb = 19u;
        } else if (gate || fmt_is_2) {
            if (last_ring_cb == 19u) cb_reserve_back(19, group * 2u * xt);
            last_ring_cb = 6u;
        }
        noc_async_read_one_packet(graph_mem(3, 64).get_noc_addr((code >> 19) & 255u), my_line, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (cold) {
            noc_async_read_one_packet(graph_mem(7, 64).get_noc_addr(ptr[3] - 1u), my_line + 64u, 64);
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
        uint32_t pending_cb23 = 0;
#endif

        // Helper: fetch/decode one stripe `i` on this RISC.
        auto load_stripe = [&](uint32_t i) {
            const uint32_t stripe = (col + i * gx) * nt;
            if (ti) {
                // T1792-I packets straight from host RAM: BRISC alone brings them.
#if !GRAPH_SIDE
                constexpr uint32_t packet = 1792u, span = blocks * packet + 1024u;
                cb_reserve_back(19, 2u * xt);
                const uint32_t b = get_write_ptr(19), raw = get_write_ptr(1);
                auto zero_fault = [&](uint32_t dst_a) {
                    for (uint32_t j = 0; j < span; j += 256u) {
                        if ((j & 16383u) == 0) noc_async_read_barrier();
                        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dst_a + j, 256);
                    }
                    noc_async_read_barrier();
                    const uint32_t flag = my_line + 128u;
                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag) = 1;
                    noc_async_write(flag, graph_mem(8, 64).get_noc_addr(0), 4);
                    if (ptr[7]) noc_async_write(flag, graph_addr(ptr[7], 64).get_noc_addr(0), 4);
                    noc_async_write_barrier();
                };
                // 1. Read op=0 from PCIe and push all `blocks` pages of op=0 to CB20 (TRISC starts at chunk 0).
                const uint32_t off0 = ptr[gate ? 0u : 2u], s0 = stripe;
                bool ok0 = weight_read(ptr + 16, off0 + s0 * blocks * packet, raw, blocks * packet);
                ok0 &= weight_read(ptr + 16, off0 + 1440u * packet, raw + blocks * packet, 1024);
                noc_async_read_barrier();
                if (!ok0) zero_fault(raw);
                for (uint32_t k0 = 0; k0 < blocks; k0 += chunk) {
                    cb_reserve_back(20, chunk);
                    const uint32_t scratch = get_write_ptr(20);
                    for (uint32_t k = 0; k < chunk; ++k)
                        noc_async_read_one_packet(get_noc_addr(raw + (k0 + k) * packet), scratch + k * 2048u, packet);
                    noc_async_read_barrier();
                    cb_push_back(20, chunk);
                }
                // 2. Issue op=1 PCIe DMA now so it overlaps with op=0 headers (BRISC) and op=0 SFPU decode (TRISC).
                const uint32_t off1 = ptr[gate ? 1u : 2u], s1 = stripe + (gate ? 0u : 1u);
                const uint32_t raw1 = raw + span;
                bool ok1 = weight_read(ptr + 16, off1 + s1 * blocks * packet, raw1, blocks * packet);
                ok1 &= weight_read(ptr + 16, off1 + 1440u * packet, raw1 + blocks * packet, 1024);
                invalidate_l1_cache();
                for (uint32_t k = 0; k < blocks; ++k)
                    for (uint32_t l = 0; l < 8; ++l)
                        ti_header(raw + blocks * packet, raw + k * packet + 1540u + l * 32u,
                                  b + k * 2560u + l * 320u);
                // 3. Complete op=1 PCIe DMA, chunk-push to CB20, and build op=1 headers.
                noc_async_read_barrier();
                if (!ok1) zero_fault(raw1);
                for (uint32_t k0 = 0; k0 < blocks; k0 += chunk) {
                    cb_reserve_back(20, chunk);
                    const uint32_t scratch = get_write_ptr(20);
                    for (uint32_t k = 0; k < chunk; ++k)
                        noc_async_read_one_packet(get_noc_addr(raw1 + (k0 + k) * packet), scratch + k * 2048u, packet);
                    noc_async_read_barrier();
                    cb_push_back(20, chunk);
                    invalidate_l1_cache();
                    for (uint32_t k = k0; k < k0 + chunk; ++k)
                        for (uint32_t l = 0; l < 8; ++l)
                            ti_header(raw1 + blocks * packet, raw1 + k * packet + 1540u + l * 32u,
                                      b + (blocks + k) * 2560u + l * 320u);
                }
                const bool ok = ok0 && ok1;
                if (ptr[7]) {
                    cb_wait_front(23, 2);
                    cb_pop_front(23, 2);
                    if (ok) {
                        u4::FastDram to_fast;
                        for (uint32_t op = 0; op < 2; ++op) {
                            to_fast.init(graph_addr(ptr[gate ? 4u + op : 6u], 2560));
                            const uint32_t s = stripe + (gate ? 0u : op);
                            for (uint32_t k = 0; k < blocks; ++k) {
                                const uint32_t page = k * n + (s & ~7u) + ((s + 3u * k + 5u) & 7u);
                                noc_async_write_one_packet(b + (op * blocks + k) * 2560u, to_fast.at(page, 0u), 2560);
                            }
                        }
                        noc_async_write_barrier();
                    }
                } else {
                    pending_cb23 += 2u;
                    if (pending_cb23 >= 6u) {
                        cb_wait_front(23, 2);
                        cb_pop_front(23, 2);
                        pending_cb23 -= 2u;
                    }
                }
                cb_push_back(19, 2u * xt);
#endif
                ++made;
            } else if (!two) {
                // Native GDDR (!two): BRISC reads op=0 on NoC0, NCRISC reads op=1 on NoC1 (FastDram, <=8 pkts/barrier).
                constexpr uint32_t my_op = GRAPH_SIDE;
#if !GRAPH_SIDE
                cb_reserve_back(my_wcb, stripe_pages);
                const uint32_t b = stripe_at(i);
                signal_bseq(b);
#else
                uint32_t unused_sc = 0u;
                const uint32_t b = wait_bseq(unused_sc);
#endif
                const uint32_t dst_b = b + my_op * blocks * pitch;
                u4::FastDram weight;
                weight.init(graph_addr(ptr[gate ? my_op : 2u], pitch));
                const uint32_t s = stripe + (gate ? 0u : my_op);
                for (uint32_t k = 0; k < blocks; ++k) {
                    const uint32_t page = k * n + (s & ~7u) + ((s + 3u * k + 5u) & 7u);
                    noc_async_read_one_packet(weight.at(page, 0u), dst_b + k * pitch, pitch);
                    if ((k & 7u) == 7u) noc_async_read_barrier();
                }
                if ((blocks & 7u) != 0u) noc_async_read_barrier();
#if !GRAPH_SIDE
                wait_nseq();
                cb_push_back(my_wcb, stripe_pages);
#else
                signal_nseq();
                if (my_wcb == 6u) native += stripe_pages;
#endif
            } else {
                // Native GDDR paired M64 (two): symmetric 1-to-1 Dual-NoC peer exchange (FastDram, <=8 pkts/barrier).
                constexpr uint32_t my_op = GRAPH_SIDE;
                const bool i_send = (GRAPH_SIDE == 0) ? (which == 0) : (which == 1);
                const uint32_t vbox = box + V_OFF;
                auto vword = [&](uint32_t line) {
                    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(vbox + line);
                };
                auto send_peer = [&](uint32_t src_addr, uint32_t nbytes) {
                    for (uint32_t off = 0; off < nbytes; off += RAPIDTT_CAST_CHUNK) {
                        const uint32_t m = nbytes - off < RAPIDTT_CAST_CHUNK ? nbytes - off : RAPIDTT_CAST_CHUNK;
                        noc_async_write(src_addr + off, get_noc_addr(peer_v.x, peer_v.y, src_addr + off), m);
                    }
                };
                auto wait_vsem = [&](volatile tt_l1_ptr uint32_t* sem) {
#if GRAPH_SIDE
                    while (true) {
                        invalidate_l1_cache();
                        if (*sem >= 1u) break;
                        drain_ready();
                    }
                    noc_semaphore_set(sem, 0);
#else
                    noc_semaphore_wait(sem, 1);
                    noc_semaphore_set(sem, 0);
#endif
                };
#if !GRAPH_SIDE
                cb_reserve_back(my_wcb, stripe_pages);
                const uint32_t b = stripe_at(i);
                signal_bseq(b);
#else
                uint32_t unused_sc = 0u;
                const uint32_t b = wait_bseq(unused_sc);
#endif
                if (i_send) {
                    const uint32_t dst_b = b + my_op * blocks * pitch;
                    u4::FastDram weight;
                    weight.init(graph_addr(ptr[gate ? my_op : 2u], pitch));
                    const uint32_t s = stripe + (gate ? 0u : my_op);
                    constexpr uint32_t h0 = blocks / 2u;
                    for (uint32_t k = 0; k < h0; ++k) {
                        const uint32_t page = k * n + (s & ~7u) + ((s + 3u * k + 5u) & 7u);
                        noc_async_read_one_packet(weight.at(page, 0u), dst_b + k * pitch, pitch);
                        if ((k & 7u) == 7u) noc_async_read_barrier();
                    }
                    if ((h0 & 7u) != 0u) noc_async_read_barrier();
                    for (uint32_t k = h0; k < blocks; ++k) {
                        const uint32_t page = k * n + (s & ~7u) + ((s + 3u * k + 5u) & 7u);
                        noc_async_read_one_packet(weight.at(page, 0u), dst_b + k * pitch, pitch);
                        if (((k - h0) & 7u) == 7u) noc_async_read_barrier();
                    }
                    wait_vsem(vword(pcast::COUNT));
                    send_peer(dst_b, h0 * pitch);
                    noc_async_read_barrier();
                    send_peer(dst_b + h0 * pitch, (blocks - h0) * pitch);
                    noc_async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(peer_v.x, peer_v.y, vbox + pcast::READY), 1);
                    noc_async_atomic_barrier();
                } else {
                    noc_semaphore_inc(get_noc_addr(peer_v.x, peer_v.y, vbox + pcast::COUNT), 1);
                    noc_async_atomic_barrier();
                    wait_vsem(vword(pcast::READY));
                }
#if !GRAPH_SIDE
                wait_nseq();
                cb_push_back(my_wcb, stripe_pages);
#else
                signal_nseq();
                if (my_wcb == 6u) native += stripe_pages;
#endif
            }
        };

        // Stripes of a compact expert from its GDDR home. The processors take turns: each has a ring of its own for the packets, CB20 or CB21, and brings every second
        // chunk of pages. They do not wait for each other. As soon as a packet is there, its exponents are made beside it (a tile has 16 words, by their indices into
        // a table of the expert), while the weights of the expert before are still in use. When their place is free, the NoC brings them there.
        // together: stripes of which v41_chunk_expert_products_compute.cpp makes the weights in one go. Then it uses them: so all their exponents have landed before their last chunk goes on.
        [[maybe_unused]] auto load_made = [&](uint32_t from, uint32_t count, uint32_t together) {
            constexpr uint32_t mine = 20u + GRAPH_SIDE, turns = blocks / chunk, bytes = chunk * 2560u, trids = EXPERTS_TI_TRID;
            static_assert(blocks % chunk == 0u && trids >= 2u && trids <= 4u && EXPERTS_CB20_PAGES / chunk >= trids && EXPERTS_CB20_PAGES % chunk == 0u);
#ifdef EXPERTS_BROUGHT
            // The packets of host RAM as v41_expert_fetch.cpp leaves them: each in the page that a TB1920 packet of this home would have.
            const bool brought = ptr[4] == aside::MARK;
#else
            constexpr bool brought = false;
#endif
            const bool is_tb = EXPERT_WARM == 2 && !brought;
            const uint32_t packet = is_tb ? 1920u : 1792u, home = is_tb || brought ? 1920u : 1792u;
            u4::FastDram w[2];
            w[0].init(graph_addr(ptr[gate ? 0u : 2u], home));
            w[1].init(graph_addr(ptr[gate ? 1u : 2u], home));
            const uint32_t limit = get_local_cb_interface(mine).fifo_limit, size = get_local_cb_interface(mine).fifo_size;
            const uint32_t total = count * turns;                       // a stripe has as many chunks for each processor, those of both matrices together
            uint32_t asked = 0u, ready = 0u, sent = 0u;
            auto place = [&](uint32_t j) {                              // of chunk j, one of those that are not sent yet
                const uint32_t at = get_write_ptr(mine) + (j - sent) * bytes;
                return at >= limit ? at - size : at;
            };
            auto matrix = [&](uint32_t j) { return 2u * (j % turns) + GRAPH_SIDE >= turns ? 1u : 0u; };
            auto block = [&](uint32_t j) { return (2u * (j % turns) + GRAPH_SIDE - matrix(j) * turns) * chunk; };      // the first of its pages
            while (sent < total) {
                if (asked < total && asked - ready < trids && cb_pages_reservable_at_back(mine, (asked - sent + 1u) * chunk)) {
                    const uint32_t op = matrix(asked), first = block(asked), at = place(asked), s = (col + (from + asked / turns) * gx) * nt + (gate ? 0u : op);
                    noc_async_read_set_trid((asked & 3u) + 1u);
                    if (!asked) {
                        noc_async_read_one_packet(w[0].at(1440u + ((s + GRAPH_SIDE * 4u) & 7u)), my_lut0, 1024u);
                        noc_async_read_one_packet(w[1].at(1440u + ((s + 3u + GRAPH_SIDE * 4u) & 7u)), my_lut1, 1024u);
                    }
                    for (uint32_t r = 0; r < chunk; ++r) {
                        const uint32_t k = first + r;
                        noc_async_read_one_packet(w[op].at(k * n + (s & ~7u) + ((s + 3u * k + 5u) & 7u)), at + r * 2048u, packet);
                    }
                    noc_async_read_set_trid(0u);
                    ++asked;
                }
                if (ready < asked && ncrisc_noc_read_with_transaction_id_flushed(noc_index, (ready & 3u) + 1u)) {
                    invalidate_l1_cache();
                    const uint32_t lut = matrix(ready) ? my_lut1 : my_lut0, at = place(ready);
                    for (uint32_t r = 0; r < chunk; ++r) {
                        const uint32_t page = at + r * 2048u, to = at + chunk * 2048u + r * 512u;
#if EXPERT_WARM == 2
                        if (is_tb) for (uint32_t l = 0; l < 8u; ++l) tbio::header(lut, page + tbio::index + l * 16u, to + l * 64u);
                        else
#endif
                        for (uint32_t l = 0; l < 8u; ++l) ti_header(lut, page + 1540u + l * 32u, to + l * 64u);
                    }
#if !GRAPH_SIDE
                    if (ready % turns == 0u) *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at + 2044u) = is_tb;       // v41_chunk_expert_products_compute.cpp asks for that
#endif
                    u4::settle(reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(at + bytes - 4u));
                    ++ready;
                }
                if (sent < ready && still(19u, (made + sent / turns + 1u) * 2u * xt) <= group * 2u * xt) {
                    const uint32_t at = place(sent) + chunk * 2048u, to = ring + (made + sent / turns) % group * (2u * xt * 320u) + (matrix(sent) * blocks + block(sent)) * 2560u;
                    noc_async_write_one_packet_set_state(get_noc_addr(to), 64);
                    for (uint32_t l = 0; l < 8u * chunk; ++l) noc_async_write_one_packet_with_state(at + l * 64u, to + l * 320u);
                    if ((sent + 1u) % (together * turns) == 0u) noc_async_write_barrier();
                    else noc_async_writes_flushed();                                        // the place of the packets is free when v41_chunk_expert_products_compute.cpp has read them
                    cb_push_back(mine, chunk);
#if !GRAPH_SIDE
                    if (sent % turns + 1u == turns) cb_push_back(19, 2u * xt);
#endif
                    ++sent;
                }
#if GRAPH_SIDE
                drain_ready();
#endif
            }
            made += count;
        };

        // Batched native GDDR (!ti && !two) burst reader: FastDram + <=8 pkts/barrier.
        auto load_native_batch = [&](uint32_t i0, uint32_t cnt) {
            constexpr uint32_t my_op = GRAPH_SIDE;
#if !GRAPH_SIDE
            cb_reserve_back(my_wcb, cnt * stripe_pages);
            const uint32_t base_b = get_write_ptr(my_wcb);
            signal_bseq(base_b);
#else
            uint32_t unused_sc = 0u;
            const uint32_t base_b = wait_bseq(unused_sc);
#endif
            u4::FastDram weight;
            weight.init(graph_addr(ptr[gate ? my_op : 2u], pitch));
            uint32_t inflight = 0u;
            for (uint32_t m = 0; m < cnt; ++m) {
                const uint32_t stripe = (col + (i0 + m) * gx) * nt;
                const uint32_t dst_b = base_b + (m * 2u + my_op) * blocks * pitch;
                const uint32_t s = stripe + (gate ? 0u : my_op);
                for (uint32_t k = 0; k < blocks; ++k) {
                    const uint32_t page = k * n + (s & ~7u) + ((s + 3u * k + 5u) & 7u);
                    noc_async_read_one_packet(weight.at(page, 0u), dst_b + k * pitch, pitch);
                    if (++inflight == 8u) {
                        noc_async_read_barrier();
                        inflight = 0u;
                    }
                }
            }
            if (inflight) noc_async_read_barrier();
#if !GRAPH_SIDE
            wait_nseq();
            cb_push_back(my_wcb, cnt * stripe_pages);
#else
            signal_nseq();
            if (my_wcb == 6u) native += cnt * stripe_pages;
#endif
        };

        if constexpr (gate) {
            for (uint32_t base = start; base < start + runs; base += width) {
                // The weights of a compact expert are made behind each other. Others are there at once: so the first two stripes do not wait for the next two.
                const uint32_t ahead = ti ? width : 2u;
                const bool new_x = panels > 1u || base == start;                // a single panel stays for all stripes
                auto load = [&](uint32_t from, uint32_t count) {
                    if (ti && !cold) load_made(from, count, count);
                    else if (!ti && !two) load_native_batch(from, count);
                    else for (uint32_t i = from; i < from + count; ++i) load_stripe(i);
                };
                load(base, ahead);
#if !GRAPH_SIDE
                if (new_x) broadcast(p, !two);
#else
                if (new_x) read_slots(p, q_tail + (panels > 1u ? width : runs));
#endif
                if (ahead < width) load(base + ahead, width - ahead);
#if !GRAPH_SIDE
                if (panels > 1u) broadcast(p + 1u, true, panels - 1u);
#else
                for (uint32_t z = 0u; z < panels; ++z) {
                    if (z + 1u < panels) read_slots(p + z + 1u, q_tail + 2u * width);
                    for (uint32_t i = base; i < base + width; ++i) enqueue_drain(p + z, (col + i * gx) * nt);
                }
#endif
            }
        } else if (panels == 1u) {
            // Load stripe 0 first + broadcast X so TRISC matmul overlaps the next stripes.
            if (ti && !cold) load_made(start, 1u, 1u);
            else load_stripe(start);
#if !GRAPH_SIDE
            broadcast(p, !two);
#else
            enqueue_drain(p, (col + start * gx) * nt);
#endif
            if (ti && !cold) load_made(start + 1u, runs - 1u, 1u);
            const uint32_t one_by_one = !ti && !two ? 2u : runs;                // then batched 2..3
            for (uint32_t i = start + 1u; i < start + one_by_one; ++i) {
                if (!ti || cold) load_stripe(i);
#if GRAPH_SIDE
                enqueue_drain(p, (col + i * gx) * nt);
#endif
            }
            if (one_by_one < runs) {
                load_native_batch(start + 2u, 2u);
#if GRAPH_SIDE
                enqueue_drain(p, (col + (start + 2u) * gx) * nt);
                enqueue_drain(p, (col + (start + 3u) * gx) * nt);
#endif
            }
        } else {
            for (uint32_t base = start; base < start + runs; base += width) {
                if (!ti) load_native_batch(base, group);
                else if (!cold) load_made(base, width, width);
                else for (uint32_t i = base; i < base + width; ++i) load_stripe(i);
#if !GRAPH_SIDE
                broadcast(p, true, panels);
#else
                for (uint32_t z = 0u; z < panels; ++z)
                    for (uint32_t i = base; i < base + width; ++i)
                        enqueue_drain(p + z, (col + i * gx) * nt);
#endif
            }
        }
#if !GRAPH_SIDE
        while (pending_cb23) {
            cb_wait_front(23, 2);
            cb_pop_front(23, 2);
            pending_cb23 -= 2u;
        }
#endif
    }
#if !GRAPH_SIDE
    if constexpr (gate) {                               // all flags are 0 between the programs
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        for (uint32_t line = FREE; line < ENDS; line += 16u) *word_at(box + line) = 0u;
        u4::settle(word_at(box + ENDS - 16u));
    }
#else
    while (q_head < q_tail) drain_one();
#ifdef __riscv
    if constexpr (!gate) {
        if (bank_touched) {
            noc_async_posted_writes_flushed();
            asm volatile("fence" ::: "memory");
            for (uint32_t bk = 0u; bk < 8u; ++bk) {
                if (bank_touched & (1u << bk)) {
                    noc_async_write_one_packet<true, false>(fence_l1 + bk * 16u, bank_fence_addr[bk], 16u);
                    noc_async_write_barrier();
                }
            }
        }
    }
#endif
    noc_async_write_barrier();
    cb_pop_front(11, 1);
#endif
}
