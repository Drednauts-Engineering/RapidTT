#include "v41_graph.hpp"
#include "v41_input_cast.hpp"
#include "mcast.hpp"  // apart: X along rows, then W along columns
// Reads and writes for a matrix times 512 rows, on the columns 0..9 (column 10 is for the links) and 8 or 10 rows of cores.
// - MATRIX_RAW_X=1 (Q_a): the pages of 2 KiB of the rows come from t.packet, half of them on each NoC into CB5 and CB6, and the cores tilize them.
// - The places of the weights are computed once per launch.
// - The next weights are read two slots ahead (WDEPTH >= 3), before the wait for the others.
// - A page of more than 8,192 B is read in packets of 8,192 B at most.
namespace pf4 {
template<uint32_t W, uint32_t H, uint32_t NOC>
struct NocCast {
    static constexpr uint32_t cores = W*H, peers = cores - 1;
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
    inline void signal_ready_val(uint32_t v) const {
        noc_async_write_barrier();
        noc_semaphore_set(word(pcast::ONE), v);
        mcast::flag(box + pcast::ONE, at_group(box + pcast::READY), peers);
        noc_async_write_barrier();
        noc_semaphore_set(word(pcast::ONE), 0);
    }
    inline void signal_ready() const { signal_ready_val(1u); }
    inline void collect_val(uint32_t v, bool last) const {
        noc_semaphore_wait_min(word(pcast::READY), v);
        if (last) noc_semaphore_set(word(pcast::READY), 0u);
    }
    inline void publish(uint32_t src, uint32_t bytes) const {
        send_chunk(src, bytes);
        signal_ready();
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
    inline uint64_t at(uint32_t page, uint32_t rem) const {
        return base[page & 7u] + (page >> 3) * stride8 + rem;
    }
};
}  // namespace pf4

void kernel_main() {
    [[maybe_unused]] constexpr uint32_t gx=MATRIX_X, gy=MATRIX_Y, rt=MATRIX_R, nt=MATRIX_N, kt=MATRIX_KT;
    constexpr bool gate=CHUNK_MODE==1, query=CHUNK_MODE==5;
    constexpr uint32_t wn=nt*(1+gate);
    constexpr uint32_t xt=CHUNK_K/32;
    static_assert((gy==8 || (gy==10 && gx==10 && rt==2)) && gx>=7 && gx<=10 && xt%kt==0 && (wn==1 || wn==2));
#ifndef MATRIX_KC
#define MATRIX_KC (CHUNK_K/32)
#endif
#ifndef MATRIX_FLUSH
#define MATRIX_FLUSH 0
#endif
#ifndef MATRIX_UNTILIZE
#define MATRIX_UNTILIZE 0
#endif
#ifndef MATRIX_UNTILIZE2
#define MATRIX_UNTILIZE2 0
#endif
#ifndef MATRIX_APIPE
#define MATRIX_APIPE 0
#endif
#ifndef MATRIX_DUAL
#define MATRIX_DUAL 0
#endif
#ifndef MATRIX_DUAL_WR
#define MATRIX_DUAL_WR 0
#endif
#ifndef MATRIX_NOC0_WR
#define MATRIX_NOC0_WR 0
#endif
#ifndef MATRIX_DUAL_QWR
#define MATRIX_DUAL_QWR 0
#endif
#ifndef MATRIX_DUAL_BFWR
#define MATRIX_DUAL_BFWR 0
#endif
#ifndef MATRIX_TAIL_RSPLIT
#define MATRIX_TAIL_RSPLIT 0
#endif
#ifndef MATRIX_LAG2
#define MATRIX_LAG2 0
#endif
#ifndef MATRIX_XSTREAM
#define MATRIX_XSTREAM 0
#endif
#ifndef MATRIX_XCHUNKS
#define MATRIX_XCHUNKS 1
#endif
#ifndef MATRIX_KSPLIT
#define MATRIX_KSPLIT 0
#endif
#ifndef MATRIX_GSPLIT
#define MATRIX_GSPLIT 0
#endif
#ifndef MATRIX_RAW_X
#define MATRIX_RAW_X 0
#endif
#ifndef MATRIX_LANES12
#define MATRIX_LANES12 0
#endif
#ifndef MATRIX_QB_BAL
#define MATRIX_QB_BAL 0
#endif
#ifndef MATRIX_REV_LANE
#define MATRIX_REV_LANE 0
#endif
#ifndef MATRIX_CT2
#define MATRIX_CT2 0
#endif
    constexpr uint32_t in_count  = MATRIX_RAW_X ? 1u : CHUNK_PANELS;
    constexpr uint32_t out_base  = in_count;
    constexpr uint32_t join_base = in_count + CHUNK_PANELS;
    constexpr uint32_t count     = in_count + CHUNK_PANELS * (query ? 2u : 1u);
    static_assert(!MATRIX_UNTILIZE || (MATRIX_FLUSH && CHUNK_MODE!=1 && CHUNK_MODE!=3 && CHUNK_MODE!=5));
    static_assert(!MATRIX_UNTILIZE2 || (MATRIX_UNTILIZE && MATRIX_DUAL_WR && rt==2 && nt==2));
    static_assert(!MATRIX_DUAL_WR || (MATRIX_DUAL && MATRIX_UNTILIZE && nt==2 && MATRIX_WDEPTH>=2));
    static_assert(!MATRIX_DUAL_QWR || (MATRIX_DUAL && query && nt==2 && MATRIX_WDEPTH>=2));
    static_assert(!MATRIX_DUAL_BFWR || (MATRIX_DUAL && (gate || CHUNK_MODE==3) && rt==2 && (nt==1 || (nt==2 && !gate)) && MATRIX_WDEPTH>=2));
    static_assert(!MATRIX_TAIL_RSPLIT || ((MATRIX_DUAL_BFWR || MATRIX_DUAL_QWR || (MATRIX_UNTILIZE && MATRIX_DUAL_WR && !MATRIX_UNTILIZE2)) && !MATRIX_KSPLIT));
    static_assert(!MATRIX_LAG2 || (MATRIX_DUAL && !MATRIX_KSPLIT && ((MATRIX_UNTILIZE && MATRIX_DUAL_WR) || MATRIX_DUAL_BFWR)));
    static_assert(!MATRIX_XSTREAM || MATRIX_DUAL);
    static_assert(!MATRIX_KSPLIT || (MATRIX_DUAL && !MATRIX_XSTREAM && CHUNK_GROUPS==1 && rt==2 && nt==2 && wn==2 && CHUNK_K==8192));
    static_assert(!MATRIX_GSPLIT || (MATRIX_DUAL && !MATRIX_KSPLIT && CHUNK_GROUPS==2 && gx==10 && (nt==1 || (nt==2 && CHUNK_MODE==3))));
    static_assert(!MATRIX_RAW_X || (MATRIX_DUAL && !MATRIX_XSTREAM && !MATRIX_KSPLIT && !MATRIX_GSPLIT && query && rt==2 && kt==32 && xt%32==0));
    constexpr uint32_t kc=MATRIX_KC, chunks=xt/kc;
    static_assert(xt%kc==0 && kc%kt==0 && kc%8==0);
#if MATRIX_XSTREAM
    static_assert(chunks % MATRIX_XCHUNKS == 0);
    constexpr uint32_t x_step = chunks / MATRIX_XCHUNKS;
#endif
    const uint32_t col=graph_first()%gx, row=graph_first()/gx;
#if MATRIX_LANES12
    static_assert(MATRIX_DUAL && gx==10 && gy==10 && rt==2 && !MATRIX_KSPLIT);
    if (row >= 8u && col >= 8u) return;
    const bool is_extra = (row >= 8u);
    const uint32_t r_grp = is_extra ? col : row;
    constexpr uint32_t active_gy = 8u;
    constexpr uint32_t total_lanes = 12u;
#else
    [[maybe_unused]] constexpr bool is_extra = false;
    const uint32_t r_grp = row;
    constexpr uint32_t active_gy = gy;
    constexpr uint32_t total_lanes = gx;
#endif
    [[maybe_unused]] const uint32_t pitch=graph_arg(count+2), columns=graph_arg(count+3), box=graph_arg(count+4);
    const uint32_t range=graph_tasks()/CHUNK_GROUPS;

#if MATRIX_DUAL
    static_assert(noc_index == GRAPH_SIDE);
    // Disjoint 80-B mailbox blocks (u2b_router owns [0,80) and [400,480)):
    //   NoC0 X: gx=7..10 -> 80 + (gx-7)*80
    //   NoC1 X: gx=7..10 -> 560 + (gx-7)*80
    //   NoC0 W: 400 (shared layout gy=8)
    //   NoC1 W: 960
    constexpr uint32_t x_box_off = GRAPH_SIDE == 0
        ? (pcast::BASE + (gx - 7) * pcast::BLOCK)
        : (560u + (gx - 7) * pcast::BLOCK);
    constexpr uint32_t w_box_off = GRAPH_SIDE == 0
        ? (pcast::BASE + 4 * pcast::BLOCK)
        : 960u;
    constexpr uint32_t XCB = GRAPH_SIDE == 0 ? 0u : 2u;
    constexpr uint32_t WCB = GRAPH_SIDE == 0 ? 1u : 4u;
    constexpr uint32_t OCB = MATRIX_NOC0_WR ? 16u : (GRAPH_SIDE == 0 ? 18u : 16u);
    constexpr bool do_write = MATRIX_NOC0_WR
        ? (GRAPH_SIDE == 0)
        : ((GRAPH_SIDE == 1) || (MATRIX_DUAL_WR != 0) || (MATRIX_DUAL_QWR != 0) || (MATRIX_DUAL_BFWR != 0));
#ifdef CHUNK_COMPRESS_PAIR
    [[maybe_unused]] const uint32_t row_stride_bytes = columns / 2;
#else
    [[maybe_unused]] const uint32_t row_stride_bytes = columns;
#endif
    [[maybe_unused]] const uint32_t dpage = do_write ? (row_stride_bytes / pitch) : 0;
    [[maybe_unused]] const uint32_t drem  = do_write ? (row_stride_bytes % pitch) : 0;
    [[maybe_unused]] const bool fast_row_stride = (dpage == 1 && drem == 0);
    // NoC 1 has lost writes into the GDDR, or stalled, while many of them waited for their answers. So those have none (posted), and in the end the last packet
    // to each bank goes there once more, one at a time and with an answer: then all are there. CB16 still has it, for nothing comes behind it.
    [[maybe_unused]] uint32_t last_src[8] = {};
    [[maybe_unused]] uint64_t last_dst[8];
    [[maybe_unused]] auto write_out = [&](uint32_t src, uint64_t dst, uint32_t bank) {
        if constexpr (GRAPH_SIDE) {
            noc_async_write_one_packet<true, true>(src, dst, 256);
            last_src[bank] = src;
            last_dst[bank] = dst;
        } else {
            noc_async_write_one_packet(src, dst, 256);
        }
    };
    [[maybe_unused]] auto out_left = []() {
        if constexpr (GRAPH_SIDE) noc_async_posted_writes_flushed();
        else noc_async_writes_flushed();
    };
    auto read_w = [](uint64_t src_addr, uint32_t dst_addr) {
        if constexpr (CHUNK_PITCH <= 8192) {
            noc_async_read_one_packet(src_addr, dst_addr, CHUNK_PITCH);
        } else if constexpr (CHUNK_PITCH <= NOC_MAX_BURST_SIZE) {
            constexpr uint32_t h = ((CHUNK_PITCH / 2) + 63u) & ~63u;
            noc_async_read_one_packet(src_addr, dst_addr, h);
            noc_async_read_one_packet(src_addr + h, dst_addr + h, CHUNK_PITCH - h);
        } else {
            noc_async_read(src_addr, dst_addr, CHUNK_PITCH);
        }
    };

    // Precompute W cast (vertical 1x8 on y<8; horizontal 8x1 on y=8..9 when MATRIX_LANES12), FastDram W, and WCB base.
    pf4::NocCast<1, active_gy, GRAPH_SIDE> w_vert{box + w_box_off, is_extra ? 0u : col, 0u, is_extra ? 0u : row};
#if MATRIX_LANES12
    pf4::NocCast<8, 1, GRAPH_SIDE> w_horiz{box + w_box_off, 0u, is_extra ? row : 8u, is_extra ? col : 0u};
    auto w_is_root     = [&]() -> bool { return is_extra ? w_horiz.root() : w_vert.root(); };
    auto w_wait_peers  = [&]() { if (is_extra) w_horiz.wait_peers(); else w_vert.wait_peers(); };
    auto w_send_chunk  = [&](uint32_t src, uint32_t n) { if (is_extra) w_horiz.send_chunk(src, n); else w_vert.send_chunk(src, n); };
    auto w_signal_rdy  = [&]() { if (is_extra) w_horiz.signal_ready(); else w_vert.signal_ready(); };
    auto w_publish     = [&](uint32_t src, uint32_t n) { if (is_extra) w_horiz.publish(src, n); else w_vert.publish(src, n); };
    auto w_announce    = [&]() { if (is_extra) w_horiz.announce(); else w_vert.announce(); };
    auto w_collect     = [&]() { if (is_extra) w_horiz.collect(); else w_vert.collect(); };
#else
    auto w_is_root     = [&]() -> bool { return w_vert.root(); };
    auto w_wait_peers  = [&]() { w_vert.wait_peers(); };
    auto w_send_chunk  = [&](uint32_t src, uint32_t n) { w_vert.send_chunk(src, n); };
    auto w_signal_rdy  = [&]() { w_vert.signal_ready(); };
    auto w_publish     = [&](uint32_t src, uint32_t n) { w_vert.publish(src, n); };
    auto w_announce    = [&]() { w_vert.announce(); };
    auto w_collect     = [&]() { w_vert.collect(); };
#endif
    pf4::FastDram w_fast0;
#ifdef CHUNK_COMPRESS_PAIR
    pf4::FastDram w_fast1;
#endif
    if (w_is_root()) {
#ifdef CHUNK_COMPRESS_PAIR
        w_fast0.init(graph_mem(count, CHUNK_PITCH));
        w_fast1.init(graph_mem(count + 1u, CHUNK_PITCH));
#else
        w_fast0.init(graph_mem(count + ((wn == 2 && gate) ? GRAPH_SIDE : 0u), CHUNK_PITCH));
#endif
    }
    const uint32_t wcb_base = get_write_ptr(WCB);
    constexpr uint32_t w_slot_bytes = wn * (kc / 8u) * CHUNK_PITCH;
    uint32_t w_chunk_idx = 0;
    auto w_slot = [&](uint32_t idx) -> uint32_t {
        return wcb_base + (idx % MATRIX_WDEPTH) * w_slot_bytes;
    };
    constexpr uint32_t w_mcast_off = (wn == 2) ? (GRAPH_SIDE * (kc / 8u) * CHUNK_PITCH) : (GRAPH_SIDE * (kc / 16u) * CHUNK_PITCH);
    constexpr uint32_t w_mcast_bytes = (wn == 2) ? ((kc / 8u) * CHUNK_PITCH) : ((kc / 16u) * CHUNK_PITCH);

    auto issue_w_dram = [&](uint32_t s, uint32_t c, uint32_t b) {
        if constexpr (wn == 2) {
            constexpr uint32_t n = GRAPH_SIDE;
            constexpr uint32_t npages = kc / 8u;
            const uint32_t dst_b = b + n * npages * CHUNK_PITCH;
#ifdef CHUNK_COMPRESS_PAIR
            const auto& wf = ((s + n) < 16u) ? w_fast0 : w_fast1;
            const uint32_t start = ((s + n) & 15u) * ((xt / 8u) | 1u) + c * npages;
#else
            const auto& wf = w_fast0;
            const uint32_t start = (s + (gate ? 0u : n)) * ((xt / 8u) | 1u) + c * npages;
#endif
            for (uint32_t j = 0; j < npages; ++j)
                read_w(wf.at(start + j, 0u), dst_b + j * CHUNK_PITCH);
        } else {
            constexpr uint32_t npages = kc / 8u;
            static_assert(wn != 1 || (npages & 1u) == 0);
            constexpr uint32_t half = npages / 2u;
            constexpr uint32_t j0 = GRAPH_SIDE * half;
            const uint32_t dst_b = b + j0 * CHUNK_PITCH;
            const uint32_t start = s * ((xt / 8u) | 1u) + c * npages + j0;
            for (uint32_t j = 0; j < half; ++j)
                read_w(w_fast0.at(start + j, 0u), dst_b + j * CHUNK_PITCH);
        }
    };

    // Push current W chunk (s, c), prefetching next chunk (ns, nc) into slot(w_chunk_idx+1) before
    // vertical.wait_peers() + vertical.publish() whenever MATRIX_WDEPTH >= 3 and has_next.
    auto push_w_pipe = [&](uint32_t s, uint32_t c, bool& prefetched, bool has_next, uint32_t ns, uint32_t nc) {
        if constexpr (MATRIX_WDEPTH >= 3 && CHUNK_MODE != 1) {
            if (w_is_root()) {
                if (!prefetched) {
                    cb_reserve_back(WCB, wn * kc);
                    issue_w_dram(s, c, w_slot(w_chunk_idx));
                }
                const uint32_t cur_b = w_slot(w_chunk_idx);
                noc_async_read_barrier();
                if constexpr (!MATRIX_KSPLIT && CHUNK_MODE != 5) {
                    w_wait_peers();
                    w_publish(cur_b + w_mcast_off, w_mcast_bytes);
                }
                if (has_next) {
                    cb_reserve_back(WCB, 2u * wn * kc);
                    issue_w_dram(ns, nc, w_slot(w_chunk_idx + 1u));
                    prefetched = true;
                } else {
                    prefetched = false;
                }
                if constexpr (MATRIX_KSPLIT || CHUNK_MODE == 5) {
                    w_wait_peers();
                    w_publish(cur_b + w_mcast_off, w_mcast_bytes);
                }
            } else {
                cb_reserve_back(WCB, wn * kc);
                w_announce();
                w_collect();
                prefetched = false;
            }
            cb_push_back(WCB, wn * kc);
            ++w_chunk_idx;
        } else {
            // WDEPTH == 2 (e.g. BF16 Comp): FastDram w_fast + 2-half read/mcast streaming.
            (void)prefetched; (void)has_next; (void)ns; (void)nc;
            cb_reserve_back(WCB, wn * kc);
            const uint32_t b = get_write_ptr(WCB);
            if (w_is_root()) {
                if constexpr (wn == 2) {
                    constexpr uint32_t n = GRAPH_SIDE;
                    constexpr uint32_t npages = kc / 8u;
                    const uint32_t dst_b = b + n * npages * CHUNK_PITCH;
#ifdef CHUNK_COMPRESS_PAIR
                    const auto& wf = ((s + n) < 16u) ? w_fast0 : w_fast1;
                    const uint32_t start = ((s + n) & 15u) * ((xt / 8u) | 1u) + c * npages;
#else
                    const auto& wf = w_fast0;
                    const uint32_t start = (s + (gate ? 0u : n)) * ((xt / 8u) | 1u) + c * npages;
#endif
                    if constexpr (npages >= 4) {
                        constexpr uint32_t h0 = npages / 2u;
                        for (uint32_t j = 0; j < h0; ++j)
                            read_w(wf.at(start + j, 0u), dst_b + j * CHUNK_PITCH);
                        noc_async_read_barrier();
                        for (uint32_t j = h0; j < npages; ++j)
                            read_w(wf.at(start + j, 0u), dst_b + j * CHUNK_PITCH);
                        w_wait_peers();
                        w_send_chunk(dst_b, h0 * CHUNK_PITCH);
                        noc_async_read_barrier();
                        w_send_chunk(dst_b + h0 * CHUNK_PITCH, (npages - h0) * CHUNK_PITCH);
                        w_signal_rdy();
                    } else {
                        for (uint32_t j = 0; j < npages; ++j)
                            read_w(wf.at(start + j, 0u), dst_b + j * CHUNK_PITCH);
                        noc_async_read_barrier();
                        w_wait_peers();
                        w_publish(dst_b, npages * CHUNK_PITCH);
                    }
                } else {
                    constexpr uint32_t npages = kc / 8u, half = npages / 2u, j0 = GRAPH_SIDE * half;
                    const uint32_t dst_b = b + j0 * CHUNK_PITCH;
                    const uint32_t start = s * ((xt / 8u) | 1u) + c * npages + j0;
                    if constexpr (half >= 4) {
                        constexpr uint32_t h0 = half / 2u;
                        for (uint32_t j = 0; j < h0; ++j)
                            read_w(w_fast0.at(start + j, 0u), dst_b + j * CHUNK_PITCH);
                        noc_async_read_barrier();
                        for (uint32_t j = h0; j < half; ++j)
                            read_w(w_fast0.at(start + j, 0u), dst_b + j * CHUNK_PITCH);
                        w_wait_peers();
                        w_send_chunk(dst_b, h0 * CHUNK_PITCH);
                        noc_async_read_barrier();
                        w_send_chunk(dst_b + h0 * CHUNK_PITCH, (half - h0) * CHUNK_PITCH);
                        w_signal_rdy();
                    } else {
                        for (uint32_t j = 0; j < half; ++j)
                            read_w(w_fast0.at(start + j, 0u), dst_b + j * CHUNK_PITCH);
                        noc_async_read_barrier();
                        w_wait_peers();
                        w_publish(dst_b, half * CHUNK_PITCH);
                    }
                }
            } else {
                w_announce();
                w_collect();
            }
            cb_push_back(WCB, wn * kc);
            ++w_chunk_idx;
        }
    };

    constexpr uint32_t g_iters = MATRIX_GSPLIT ? 1u : CHUNK_GROUPS;
    constexpr uint32_t gcols = MATRIX_GSPLIT ? (total_lanes / 2u) : total_lanes;
#if MATRIX_GSPLIT
    const uint32_t gcol = is_extra ? 5u : (col % 5u);
#elif MATRIX_REV_LANE
    const uint32_t raw_lane = is_extra ? (10u + (row - 8u)) : col;
    const uint32_t gcol = 11u - raw_lane;
#else
    const uint32_t gcol = is_extra ? (10u + (row - 8u)) : col;
#endif
    for (uint32_t g_it = 0; g_it < g_iters; ++g_it) {
#if MATRIX_GSPLIT
        const uint32_t group = is_extra ? (row - 8u) : (col / 5u);
#else
        const uint32_t group = g_it;
#endif
        for (uint32_t p = r_grp * rt; p < CHUNK_PANELS; p += active_gy * rt) {
#if MATRIX_GSPLIT
            constexpr uint32_t gs_x_off = GRAPH_SIDE == 0 ? 480u : 880u;
            pf4::NocCast<5, 1, GRAPH_SIDE> horizontal{box + gs_x_off, group * 5u, r_grp, is_extra ? 0u : (col % 5u)};
#else
            pf4::NocCast<gx, 1, GRAPH_SIDE> horizontal{box + x_box_off, 0u, r_grp, is_extra ? 0u : col};
#endif
#if MATRIX_LANES12
            // Extra X cast from horizontal.root() on y=r_grp to y=8..9 (lanes 10..11) via mailbox [1200..1264).
            constexpr uint32_t ex_count_off = GRAPH_SIDE ? 1232u : 1200u;
            constexpr uint32_t ex_ready_off = GRAPH_SIDE ? 1248u : 1216u;
            constexpr uint32_t ex_peers = MATRIX_GSPLIT ? 1u : 2u;
            const auto ep0 = get_virtual_coord_from_worker_logical_coord(r_grp, MATRIX_GSPLIT ? (8u + group) : 8u);
            const auto ep1 = get_virtual_coord_from_worker_logical_coord(r_grp, 9u);
            const uint32_t ex_root_x = MATRIX_GSPLIT ? (group * 5u + (GRAPH_SIDE ? 4u : 0u)) : (GRAPH_SIDE ? (gx - 1u) : 0u);
            const auto ex_root = get_virtual_coord_from_worker_logical_coord(ex_root_x, r_grp);
            auto* ex_count_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + ex_count_off);
            auto* ex_ready_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + ex_ready_off);
            auto ex_wait_peers = [&]() {
                noc_semaphore_wait(ex_count_sem, ex_peers);
                noc_semaphore_set(ex_count_sem, 0u);
            };
            auto ex_send_chunk = [&](uint32_t at, uint32_t n) {
                for (uint32_t off = 0; off < n; off += RAPIDTT_CAST_CHUNK) {
                    const uint32_t m = n - off < RAPIDTT_CAST_CHUNK ? n - off : RAPIDTT_CAST_CHUNK;
                    if constexpr (MATRIX_GSPLIT) {
                        noc_async_write_one_packet(at + off, get_noc_addr(ep0.x, ep0.y, at + off), m);
                    } else {
                        const uint64_t maddr = (GRAPH_SIDE == 0)
                            ? get_noc_multicast_addr(ep0.x, ep0.y, ep1.x, ep1.y, at + off)
                            : get_noc_multicast_addr(ep1.x, ep1.y, ep0.x, ep0.y, at + off);
                        mcast::write(at + off, maddr, m, 2u);
                    }
                }
            };
            auto ex_signal_ready = [&]() {
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(ep0.x, ep0.y, box + ex_ready_off), 1u);
                if constexpr (!MATRIX_GSPLIT)
                    noc_semaphore_inc(get_noc_addr(ep1.x, ep1.y, box + ex_ready_off), 1u);
                noc_async_atomic_barrier();
            };
            auto ex_announce = [&]() {
                noc_semaphore_inc(get_noc_addr(ex_root.x, ex_root.y, box + ex_count_off), 1u);
                noc_async_atomic_barrier();
            };
            auto ex_collect = [&]() {
                noc_semaphore_wait(ex_ready_sem, 1u);
                noc_semaphore_set(ex_ready_sem, 0u);
            };
            auto ex_collect_val = [&](uint32_t v, bool last) {
                noc_semaphore_wait_min(ex_ready_sem, v);
                if (last) noc_semaphore_set(ex_ready_sem, 0u);
            };
#else
            auto ex_wait_peers   = [&]() {};
            auto ex_send_chunk   = [&](uint32_t, uint32_t) {};
            auto ex_signal_ready = [&]() {};
            auto ex_announce     = [&]() {};
            auto ex_collect      = [&]() {};
            auto ex_collect_val  = [&](uint32_t, bool) {};
#endif
            const bool is_x_root = (!is_extra) && horizontal.root();
            // Precompute fast 8-bank DRAM tables once per (group, p) for output writes
            [[maybe_unused]] pf4::FastDram y_fast[rt];
            [[maybe_unused]] pf4::FastDram q_fast[rt];
            if constexpr (do_write) {
                if constexpr (MATRIX_DUAL_BFWR) {
                    if constexpr (nt == 2 || MATRIX_NOC0_WR) {
                        y_fast[0].init(graph_mem(out_base + p, 2048));
                        y_fast[1].init(graph_mem(out_base + p + 1u, 2048));
                    } else {
                        y_fast[GRAPH_SIDE].init(graph_mem(out_base + p + GRAPH_SIDE, 2048));
                    }
                } else if constexpr (query) {
                    for (uint32_t r = 0; r < rt; ++r) {
                        y_fast[r].init(graph_mem(out_base + p + r, 2048));
                        q_fast[r].init(graph_mem(join_base + p + r, 34560 * 4));
                    }
                } else {
                    for (uint32_t r = 0; r < rt; ++r)
                        y_fast[r].init(graph_mem(out_base + p + r, pitch));
                }
            }

            // Issue output writes for stripe ps without waiting for noc_async_writes_flushed() (used by MATRIX_LAG2)
            [[maybe_unused]] auto issue_out_writes = [&](uint32_t ps) {
#if MATRIX_UNTILIZE2
                cb_wait_front(OCB, nt * rt);
                constexpr uint32_t r_begin = MATRIX_NOC0_WR ? 0u : GRAPH_SIDE;
                constexpr uint32_t r_end   = MATRIX_NOC0_WR ? rt : (GRAPH_SIDE + 1u);
                for (uint32_t r = r_begin; r < r_end; ++r) {
                    const uint32_t src = get_read_ptr(OCB) + r * 8192u;
                    const auto& yf = y_fast[r];
                    if (fast_row_stride) {
                        const uint32_t col_off = ps * 128u;
                        for (uint32_t grp = 0; grp < 4; ++grp) {
                            const uint32_t add = col_off + grp * yf.stride8;
                            const uint32_t sbase = src + grp * 2048u;
#pragma GCC unroll 8
                            for (uint32_t bi = 0; bi < 8; ++bi) {
                                const uint32_t b = (bi + gcol + r_grp) & 7u;
                                write_out(sbase + b * 256u, yf.base[b] + add, b);
                            }
                        }
                    } else {
                        uint32_t pg = (ps * 128u) / pitch, rm = (ps * 128u) % pitch;
                        for (uint32_t j = 0; j < 32; ++j) {
                            write_out(src + j * 256u, yf.at(pg, rm), pg & 7u);
                            pg += dpage; rm += drem;
                            if (rm >= pitch) { rm -= pitch; ++pg; }
                        }
                    }
                }
#elif MATRIX_UNTILIZE
                cb_wait_front(OCB, nt * rt);
                const uint32_t base_src = get_read_ptr(OCB);
                constexpr uint32_t n_begin = (MATRIX_DUAL_WR && !MATRIX_NOC0_WR) ? GRAPH_SIDE : 0u;
                constexpr uint32_t n_end   = (MATRIX_DUAL_WR && !MATRIX_NOC0_WR) ? (GRAPH_SIDE + 1u) : nt;
                for (uint32_t n = n_begin; n < n_end; ++n) {
                    const uint32_t t = ps + n;
#ifdef CHUNK_COMPRESS_PAIR
                    const uint32_t start_off = (t / 16) * 32u * row_stride_bytes + (t % 16) * 128u;
#else
                    const uint32_t start_off = t * 128u;
#endif
                    for (uint32_t r = 0; r < rt; ++r) {
                        const uint32_t src = base_src + (MATRIX_CT2 ? (r * nt + n) : (n * rt + r)) * 4096;
                        const auto& yf = y_fast[r];
                        if (fast_row_stride) {
                            const uint32_t pg0 = start_off / pitch;
                            const uint32_t col_off = start_off % pitch;
                            const uint32_t base_grp = pg0 >> 3;
                            for (uint32_t grp = 0; grp < 4; ++grp) {
                                const uint32_t add = col_off + (base_grp + grp) * yf.stride8;
                                const uint32_t sbase = src + grp * 1024;
#pragma GCC unroll 8
                                for (uint32_t b = 0; b < 8; ++b)
                                    noc_async_write_one_packet(sbase + b * 128, yf.base[b] + add, 128);
                            }
                        } else {
                            uint32_t pg = start_off / pitch, rm = start_off % pitch;
                            for (uint32_t j = 0; j < 32; ++j) {
                                noc_async_write_one_packet(src + j * 128, yf.at(pg, rm), 128);
                                pg += dpage; rm += drem;
                                if (rm >= pitch) { rm -= pitch; ++pg; }
                            }
                        }
                    }
                }
#elif MATRIX_DUAL_BFWR
                if constexpr (nt == 2) {
                    cb_wait_front(OCB, 4);
                    if constexpr (MATRIX_NOC0_WR) {
                        const uint32_t src = get_read_ptr(OCB);
                        noc_async_write_one_packet(src,         y_fast[0].at(ps,      0), 2048u);
                        noc_async_write_one_packet(src + 2048u, y_fast[1].at(ps,      0), 2048u);
                        noc_async_write_one_packet(src + 4096u, y_fast[0].at(ps + 1u, 0), 2048u);
                        noc_async_write_one_packet(src + 6144u, y_fast[1].at(ps + 1u, 0), 2048u);
                    } else {
                        const uint32_t src = get_read_ptr(OCB) + GRAPH_SIDE * 4096u;
                        noc_async_write_one_packet(src, y_fast[0].at(ps + GRAPH_SIDE, 0), 2048u);
                        noc_async_write_one_packet(src + 2048u, y_fast[1].at(ps + GRAPH_SIDE, 0), 2048u);
                    }
                } else {
                    cb_wait_front(OCB, 2);
                    if constexpr (MATRIX_NOC0_WR) {
                        const uint32_t src = get_read_ptr(OCB);
                        noc_async_write_one_packet(src,         y_fast[0].at(ps, 0), 2048u);
                        noc_async_write_one_packet(src + 2048u, y_fast[1].at(ps, 0), 2048u);
                    } else {
                        const uint32_t src = get_read_ptr(OCB) + GRAPH_SIDE * 2048u;
                        noc_async_write_one_packet(src, y_fast[GRAPH_SIDE].at(ps, 0), 2048u);
                    }
                }
#else
                (void)ps;
#endif
            };

            // Drain one output tile (non-untilize, non-DUAL_BFWR: Query or single-RISC fallback)
            [[maybe_unused]] auto drain_one = [&](uint32_t ps, uint32_t n, uint32_t r) {
#if !MATRIX_UNTILIZE && !MATRIX_DUAL_BFWR
                cb_wait_front(16, 1);
                const uint32_t src = get_read_ptr(16), t = ps + n;
                if constexpr (gate || CHUNK_MODE == 3) {
                    noc_async_write_one_packet(src, y_fast[r].at(t, 0), 2048);
                } else {
                    if constexpr (query) if (t < 40) {
                        cb_wait_front(17, 1);
                        noc_async_write_one_packet(get_read_ptr(17), y_fast[r].at(t, 0), 2048);
                    }
                    if constexpr (query) {
                        const auto& qf = q_fast[r];
                        const uint32_t col_off = (1024 + t) * 128;
                        for (uint32_t j = 0; j < 32; ++j) {
                            const uint32_t line = src + (j >> 4) * 2048 + (j & 15) * 64;
                            const uint64_t dst = qf.at(j, col_off);
                            noc_async_write_one_packet(line, dst, 64);
                            noc_async_write_one_packet(line + 1024, dst + 64, 64);
                        }
                    } else {
                        const auto& yf = y_fast[r];
                        const uint32_t start_off = t * 128u;
                        uint32_t pg = start_off / pitch, rm = start_off % pitch;
                        for (uint32_t j = 0; j < 32; ++j) {
                            const uint32_t line = src + (j >> 4) * 2048 + (j & 15) * 64;
                            const uint64_t dst = yf.at(pg, rm);
                            noc_async_write_one_packet(line, dst, 64);
                            noc_async_write_one_packet(line + 1024, dst + 64, 64);
                            pg += dpage; rm += drem;
                            if (rm >= pitch) { rm -= pitch; ++pg; }
                        }
                    }
                }
                noc_async_writes_flushed();
                if constexpr (query) if (t < 40) cb_pop_front(17, 1);
                cb_pop_front(16, 1);
#else
                (void)ps; (void)n; (void)r;
#endif
            };

            [[maybe_unused]] auto drain_out = [&](uint32_t ps) {
                if constexpr (!do_write) {
                    (void)ps;
                    return;
                }
#if MATRIX_UNTILIZE || MATRIX_DUAL_BFWR
                issue_out_writes(ps);
                out_left();
                cb_pop_front(OCB, (MATRIX_UNTILIZE || MATRIX_DUAL_BFWR) ? (nt * rt) : 2u);
#else
                for (uint32_t n = 0; n < nt; ++n) for (uint32_t r = 0; r < rt; ++r)
                    drain_one(ps, n, r);
#endif
            };

#if MATRIX_KSPLIT
            // O_b in parts of K: 4 chunks, the weights 4 deep, two buffers for the rows, and the weights of the next chunk read ahead.
            const uint32_t s0 = group * range + col * nt;
            bool has_prev = false;
            uint32_t prev_s = 0;
            bool w_pref = false;
            for (uint32_t c = 0; c < chunks; ++c) {
                cb_reserve_back(XCB, rt * kc);
                const uint32_t a = get_write_ptr(XCB);
                if (horizontal.root()) {
                    constexpr uint32_t r_side = GRAPH_SIDE;
                    const uint32_t dst_base = a + r_side * kc * 2048u;
                    constexpr uint32_t P = 16;
                    constexpr uint32_t pieces = kc / P;
                    pf4::FastDram x_fast;
                    x_fast.init(graph_mem(c * 4 + (p + r_side) / 4, 2048));
                    const uint32_t id_base = ((p + r_side) % 4) * 64u;
                    auto issue_ks = [&](uint32_t piece) {
                        const uint32_t kk0 = piece * P;
                        for (uint32_t j = 0; j < P; ++j)
                            noc_async_read_one_packet(x_fast.at(id_base + kk0 + j, 0), dst_base + (kk0 + j) * 2048u, 2048u);
                    };
                    issue_ks(0);
                    for (uint32_t piece = 0; piece < pieces; ++piece) {
                        noc_async_read_barrier();
                        if (piece + 1 < pieces) issue_ks(piece + 1);
                        if (piece == 0) horizontal.wait_peers();
                        horizontal.send_chunk(dst_base + piece * P * 2048u, P * 2048u);
                    }
                    horizontal.signal_ready();
                } else {
                    horizontal.announce();
                    if (!w_pref && w_is_root() && s0 < (group + 1) * range) {
                        cb_reserve_back(WCB, wn * kc);
                        issue_w_dram(s0, c, w_slot(w_chunk_idx));
                        w_pref = true;
                    }
                    horizontal.collect();
                }
                cb_push_back(XCB, rt * kc);

                for (uint32_t s = s0; s < (group + 1) * range; s += gx * nt) {
                    uint32_t ns = s + gx * nt, nc = c;
                    if (ns >= (group + 1) * range) { ns = s0; nc = c + 1u; }
                    const bool has_next = (nc < chunks);
                    push_w_pipe(s, c, w_pref, has_next, ns, nc);
                    if (c + 1 == chunks) {
                        if (has_prev) {
                            drain_out(prev_s);
                        }
                        has_prev = true;
                        prev_s = s;
                    }
                }
            }
            if (has_prev) {
                drain_out(prev_s);
                has_prev = false;
            }
#else
            const uint32_t s0 = group * range + gcol * nt;
            bool w_pref = false;
#if MATRIX_RAW_X
            // Rows as they come (raw_x): pages of 2 KiB, 32 tiles wide, from t.packet into CB5/CB6, the first 16 rows of a tile on NoC 0 and the others on NoC
            // 1.
            // Cores that do not send X read their first weights during the last chunk.
            {
                constexpr uint32_t RAW_CB = GRAPH_SIDE == 0 ? 5u : 6u;
                constexpr uint32_t rowpages = CHUNK_K * 2u / 2048u;
                pf4::FastDram x_raw_fd;
                if (is_x_root) x_raw_fd.init(graph_mem(0, 2048));
                for (uint32_t c = 0; c < xt / 32u; ++c) {
                    for (uint32_t ri = 0; ri < 2u; ++ri) {
                        cb_reserve_back(RAW_CB, 32);
                        const uint32_t dst = get_write_ptr(RAW_CB) + GRAPH_SIDE * (16u * 2048u);
                        if (is_x_root) {
                            const uint32_t base_row = (p + ri) * 32u + GRAPH_SIDE * 16u;
                            for (uint32_t r = 0; r < 8u; ++r)
                                noc_async_read_one_packet(x_raw_fd.at((base_row + r) * rowpages + c, 0u), dst + r * 2048u, 2048u);
                            noc_async_read_barrier();
                            for (uint32_t r = 8u; r < 16u; ++r)
                                noc_async_read_one_packet(x_raw_fd.at((base_row + r) * rowpages + c, 0u), dst + r * 2048u, 2048u);
                            horizontal.wait_peers();
                            ex_wait_peers();
                            horizontal.send_chunk(dst, 8u * 2048u);
                            ex_send_chunk(dst, 8u * 2048u);
                            noc_async_read_barrier();
                            horizontal.send_chunk(dst + 8u * 2048u, 8u * 2048u);
                            ex_send_chunk(dst + 8u * 2048u, 8u * 2048u);
                            horizontal.signal_ready();
                            ex_signal_ready();
                        } else {
                            if (!is_extra) {
                                horizontal.announce();
                                horizontal.collect();
                            } else {
                                ex_announce();
                                ex_collect();
                            }
                        }
                        cb_push_back(RAW_CB, 32);
                    }
                }
            }
#else
            cb_reserve_back(XCB, rt * xt);
            const uint32_t a = get_write_ptr(XCB);
            auto issue_x_range = [&](uint32_t i0, uint32_t i1) {
                for (uint32_t idx = i0; idx < i1; ++idx) {
                    const uint32_t kk = idx % kt, r = idx / kt % rt, k = idx / (kt * rt) * kt + kk;
#if CHUNK_K == 8192
                    const auto x = graph_mem(k / 64 * 4 + (p + r) / 4, 2048);
                    const uint32_t id = (p + r) % 4 * 64 + k % 64;
#else
                    const auto x = graph_mem(p + r, 2048);
                    const uint32_t id = group * xt + k;
#endif
                    noc_async_read_one_packet(x.get_noc_addr(id), a + idx * 2048, 2048);
                }
            };
#if !MATRIX_XSTREAM
            // Non-streaming Dual-NoC X broadcast (when chunks == 1, e.g., Qb, Down)
            if (is_x_root) {
                constexpr uint32_t T = rt * xt;
                constexpr uint32_t P = MATRIX_APIPE ? (MATRIX_APIPE <= T/2 ? MATRIX_APIPE : (T/2 ? T/2 : T)) : ((T + 1) / 2);
                constexpr uint32_t pieces = (T + P - 1) / P;
                constexpr uint32_t first_p = GRAPH_SIDE;
                if constexpr (first_p < pieces) {
                    const uint32_t e0 = (first_p + 1) * P < T ? (first_p + 1) * P : T;
                    issue_x_range(first_p * P, e0);
                    for (uint32_t piece = first_p; piece < pieces; piece += 2) {
                        noc_async_read_barrier();
                        if (piece + 2 < pieces) {
                            const uint32_t s2 = (piece + 2) * P;
                            const uint32_t e2 = s2 + P < T ? s2 + P : T;
                            issue_x_range(s2, e2);
                        }
                        if (piece == first_p) {
                            horizontal.wait_peers();
                            ex_wait_peers();
                        }
                        const uint32_t at = a + piece * P * 2048;
                        const uint32_t n = (piece + 1 < pieces ? P : T - piece * P) * 2048;
                        horizontal.send_chunk(at, n);
                        ex_send_chunk(at, n);
                    }
                    horizontal.signal_ready();
                    ex_signal_ready();
                } else {
                    horizontal.wait_peers();
                    ex_wait_peers();
                    horizontal.signal_ready();
                    ex_signal_ready();
                }
            } else if (!is_extra) {
                horizontal.announce();
#if MATRIX_WDEPTH >= 3 && (CHUNK_MODE == 4 || CHUNK_MODE == 2)
                if (!w_pref && w_is_root() && s0 < (group + 1) * range) {
                    cb_reserve_back(WCB, wn * kc);
                    issue_w_dram(s0, 0u, w_slot(w_chunk_idx));
                    w_pref = true;
                }
#endif
                horizontal.collect();
            } else {
                ex_announce();
#if MATRIX_WDEPTH >= 3 && (CHUNK_MODE == 4 || CHUNK_MODE == 2)
                if (!w_pref && w_is_root() && s0 < (group + 1) * range) {
                    cb_reserve_back(WCB, wn * kc);
                    issue_w_dram(s0, 0u, w_slot(w_chunk_idx));
                    w_pref = true;
                }
#endif
                ex_collect();
            }
            cb_push_back(XCB, rt * xt);
#endif
#endif

            // 2. Dual-NoC Weight (W) [+ interleaved stripe-0 X streaming] + W[next] prefetch + lagged output drain
            constexpr bool use_lag = do_write && (MATRIX_WDEPTH >= 2);
            constexpr uint32_t my_tiles = (MATRIX_DUAL_QWR && !MATRIX_NOC0_WR) ? rt : (nt * rt);
            constexpr bool pace_drain = use_lag && !MATRIX_UNTILIZE && !MATRIX_DUAL_BFWR && (chunks >= my_tiles) && (my_tiles > 1);
            constexpr uint32_t s_step = gcols * nt;
#if MATRIX_TAIL_RSPLIT
            const uint32_t tail_items = (range / nt) % gcols;
            const uint32_t s_end = (group + 1) * range - tail_items * nt;
#elif MATRIX_QB_BAL
            const uint32_t s_end = 192u;
#else
            const uint32_t s_end = (group + 1) * range;
#endif
#if MATRIX_LAG2
            constexpr uint32_t out_step = nt * rt;
            uint32_t q_s[2] = {0, 0};
            uint32_t q_cnt = 0;
            bool inflight_wr = false;
            auto flush_inflight = [&]() {
                if (inflight_wr) {
                    out_left();
                    cb_pop_front(OCB, out_step);
                    inflight_wr = false;
                }
            };
            auto start_drain = [&](uint32_t ps) {
                flush_inflight();
                issue_out_writes(ps);
                inflight_wr = true;
            };
#else
            bool has_prev = false;
            uint32_t prev_s = 0;
#endif
#if MATRIX_XSTREAM
            bool x_pref = false;
#endif
            for (uint32_t s = s0; s < s_end; s += s_step) {
                for (uint32_t c = 0; c < chunks; ++c) {
#if MATRIX_XSTREAM
                    if (s == s0 && (c % x_step) == 0) {
                        constexpr uint32_t xb_tiles = x_step * rt * kc;
                        constexpr uint32_t half_t = xb_tiles / 2;
                        const uint32_t xi = c / x_step;
                        const bool is_last_x = (xi + 1u == MATRIX_XCHUNKS);
                        const uint32_t t0 = c * rt * kc + GRAPH_SIDE * half_t;
                        if (is_x_root) {
                            constexpr uint32_t P = (MATRIX_APIPE && half_t >= 32)
                                ? (MATRIX_APIPE <= half_t / 2 ? MATRIX_APIPE : half_t / 2)
                                : (half_t >= 16 ? half_t / 2 : half_t);
                            constexpr uint32_t pieces = (half_t + P - 1) / P;
                            if (x_pref) {
                                x_pref = false;
                                noc_async_read_barrier();
                                horizontal.wait_peers();
                                ex_wait_peers();
                                for (uint32_t piece = 0; piece < pieces; ++piece) {
                                    const uint32_t off_t = piece * P;
                                    const uint32_t cnt_t = (piece + 1 < pieces) ? P : (half_t - off_t);
                                    horizontal.send_chunk(a + (t0 + off_t) * 2048, cnt_t * 2048);
                                    ex_send_chunk(a + (t0 + off_t) * 2048, cnt_t * 2048);
                                }
                            } else {
                                const uint32_t e0 = P < half_t ? P : half_t;
                                issue_x_range(t0, t0 + e0);
                                for (uint32_t piece = 0; piece < pieces; ++piece) {
                                    noc_async_read_barrier();
                                    if (piece + 1 < pieces) {
                                        const uint32_t s1 = (piece + 1) * P;
                                        const uint32_t e1 = s1 + P < half_t ? s1 + P : half_t;
                                        issue_x_range(t0 + s1, t0 + e1);
                                    }
                                    // Peers announce every X chunk after the W chunks before it. So all W columns of
                                    // this NoC have landed when an X row starts, and no W column starts before all X
                                    // rows have landed (its peers collect this chunk first): see mcast.hpp.
                                    if (piece == 0u) {
                                        horizontal.wait_peers();
                                        ex_wait_peers();
                                    }
                                    const uint32_t off_t = piece * P;
                                    const uint32_t cnt_t = (piece + 1 < pieces) ? P : (half_t - off_t);
                                    horizontal.send_chunk(a + (t0 + off_t) * 2048, cnt_t * 2048);
                                    ex_send_chunk(a + (t0 + off_t) * 2048, cnt_t * 2048);
                                }
                            }
                            horizontal.signal_ready_val(xi + 1u);
                            ex_signal_ready();
                        } else if (!is_extra) {
                            horizontal.announce();
                            horizontal.collect_val(xi + 1u, is_last_x);
                        } else {
                            ex_announce();
                            ex_collect_val(xi + 1u, is_last_x);
                        }
                        cb_push_back(XCB, xb_tiles);
                        if constexpr (CHUNK_PITCH == 16384) {
                            if (is_x_root && !w_is_root() && xi + 1u < MATRIX_XCHUNKS) {
                                const uint32_t t0_next = (c + x_step) * rt * kc + GRAPH_SIDE * half_t;
                                issue_x_range(t0_next, t0_next + half_t);
                                x_pref = true;
                            }
                        }
                    }
#endif
                    uint32_t ns = s, nc = c + 1u;
                    if (nc == chunks) { nc = 0u; ns = s + s_step; }
                    bool has_next = (ns < s_end);
#if MATRIX_TAIL_RSPLIT
                    if (!has_next && gcol < 2u * tail_items) {
                        ns = s_end + (gcol >> 1) * nt;
                        nc = 0u;
                        has_next = true;
                    }
#endif
                    push_w_pipe(s, c, w_pref, has_next, ns, nc);
#if MATRIX_LAG2
                    if constexpr (do_write) {
                        if (c == 0 && q_cnt == 2) {
                            start_drain(q_s[0]);
                            q_s[0] = q_s[1];
                            q_cnt = 1;
                        }
                    }
#else
                    if constexpr (use_lag) {
                        if constexpr (pace_drain) {
                            if (has_prev && c < my_tiles) {
                                drain_one(prev_s, c / rt, c % rt);
                                if (c + 1 == my_tiles) has_prev = false;
                            }
                        } else if (has_prev && c == 0) {
                            drain_out(prev_s);
                            has_prev = false;
                        }
                    }
#endif
                }
#if MATRIX_LAG2
                if constexpr (do_write) {
                    q_s[q_cnt++] = s;
                }
#else
                if constexpr (do_write) {
                    if constexpr (use_lag) {
                        has_prev = true;
                        prev_s = s;
                    } else {
                        drain_out(s);
                    }
                }
#endif
            }
#if MATRIX_QB_BAL
            {
                // The 128 pairs on 12 cores: 8, 8, 8, 9, 11, 11, 11, 11, 12, 13, 13, 13, as long as each core needs for them. They are 0, 2..254, each once.
                static constexpr uint8_t qb_off[12] = {0, 0, 0, 0, 1, 4, 7, 10, 13, 17, 22, 27};
                static constexpr uint8_t qb_cnt[12] = {0, 0, 0, 1, 3, 3, 3,  3,  4,  5,  5,  5};
                const uint32_t ex_n = qb_cnt[gcol];
                const uint32_t ex_base = 192u + 2u * qb_off[gcol];
                for (uint32_t ei = 0u; ei < ex_n; ++ei) {
                    const uint32_t es = ex_base + 2u * ei;
                    const bool has_next_ex = (ei + 1u < ex_n);
                    const uint32_t ns_ex = has_next_ex ? (es + 2u) : 0u;
                    push_w_pipe(es, 0u, w_pref, has_next_ex, ns_ex, 0u);
                    if constexpr (do_write) {
                        if (q_cnt == 2) {
                            start_drain(q_s[0]);
                            q_s[0] = q_s[1];
                            q_cnt = 1;
                        }
                        q_s[q_cnt++] = es;
                    }
                }
            }
#endif
#if MATRIX_TAIL_RSPLIT
            if (gcol < 2u * tail_items) {
                const uint32_t s_tail = s_end + (gcol >> 1) * nt;
                const uint32_t r_tail = gcol & 1u;
                for (uint32_t c = 0; c < chunks; ++c) {
                    push_w_pipe(s_tail, c, w_pref, (c + 1u < chunks), s_tail, c + 1u);
#if MATRIX_LAG2
                    if constexpr (do_write) {
                        if (c == 0 && q_cnt == 2) {
                            start_drain(q_s[0]);
                            q_s[0] = q_s[1];
                            q_cnt = 1;
                        }
                    }
#else
                    if constexpr (use_lag) {
                        if constexpr (pace_drain) {
                            if (has_prev && c < my_tiles) {
                                drain_one(prev_s, c / rt, c % rt);
                                if (c + 1 == my_tiles) has_prev = false;
                            }
                        } else if (c == 0 && has_prev) {
                            drain_out(prev_s);
                            has_prev = false;
                        }
                    }
#endif
                }
                if constexpr (do_write) {
#if MATRIX_LAG2
                    for (uint32_t qi = 0; qi < q_cnt; ++qi) start_drain(q_s[qi]);
                    q_cnt = 0;
                    flush_inflight();
#else
                    if (has_prev) { drain_out(prev_s); has_prev = false; }
#endif
                    cb_wait_front(OCB, 2);
#if MATRIX_DUAL_BFWR
                    if constexpr (MATRIX_NOC0_WR) {
                        noc_async_write_one_packet(get_read_ptr(OCB), y_fast[r_tail].at(s_tail, 0), 2048u);
                        noc_async_writes_flushed();
                    } else if (GRAPH_SIDE == r_tail) {
                        noc_async_write_one_packet(get_read_ptr(OCB), y_fast[GRAPH_SIDE].at(s_tail, 0), 2048u);
                        noc_async_writes_flushed();
                    }
#elif MATRIX_UNTILIZE
                    {
                        constexpr uint32_t tn_begin = MATRIX_NOC0_WR ? 0u : GRAPH_SIDE;
                        constexpr uint32_t tn_end   = MATRIX_NOC0_WR ? nt : (GRAPH_SIDE + 1u);
                        const auto& yf = y_fast[r_tail];
                        for (uint32_t tn = tn_begin; tn < tn_end; ++tn) {
                            const uint32_t src = get_read_ptr(OCB) + tn * 4096u;
                            const uint32_t t = s_tail + tn;
                            const uint32_t start_off = t * 128u;
                            if (fast_row_stride) {
                                const uint32_t pg0 = start_off / pitch;
                                const uint32_t col_off = start_off % pitch;
                                const uint32_t base_grp = pg0 >> 3;
                                for (uint32_t grp = 0; grp < 4; ++grp) {
                                    const uint32_t add = col_off + (base_grp + grp) * yf.stride8;
                                    const uint32_t sbase = src + grp * 1024u;
#pragma GCC unroll 8
                                    for (uint32_t b = 0; b < 8; ++b)
                                        noc_async_write_one_packet(sbase + b * 128u, yf.base[b] + add, 128u);
                                }
                            } else {
                                uint32_t pg = start_off / pitch, rm = start_off % pitch;
                                for (uint32_t j = 0; j < 32; ++j) {
                                    noc_async_write_one_packet(src + j * 128u, yf.at(pg, rm), 128u);
                                    pg += dpage; rm += drem;
                                    if (rm >= pitch) { rm -= pitch; ++pg; }
                                }
                            }
                        }
                        noc_async_writes_flushed();
                    }
#elif MATRIX_DUAL_QWR
                    {
                        const auto& qf = q_fast[r_tail];
                        for (uint32_t tn = 0u; tn < nt; ++tn) {
                            const uint32_t src = get_read_ptr(OCB) + tn * 4096u;
                            const uint32_t t = s_tail + tn;
                            const uint32_t col_off = (1024u + t) * 128u;
                            for (uint32_t j = 0; j < 32u; ++j) {
                                const uint32_t line = src + (j >> 4) * 2048u + (j & 15u) * 64u;
                                const uint64_t dst = qf.at(j, col_off);
                                noc_async_write_one_packet(line, dst, 64u);
                                noc_async_write_one_packet(line + 1024u, dst + 64u, 64u);
                            }
                        }
                        noc_async_writes_flushed();
                    }
#endif
                    cb_pop_front(OCB, 2);
                }
            }
#endif
#if MATRIX_LAG2
            if constexpr (do_write) {
                for (uint32_t qi = 0; qi < q_cnt; ++qi) start_drain(q_s[qi]);
                flush_inflight();
            }
#else
            if constexpr (use_lag) {
                if (has_prev) {
                    drain_out(prev_s);
                    has_prev = false;
                }
            }
#endif
#endif
        }
    }
    if constexpr (MATRIX_FLUSH && do_write) {
        if constexpr (GRAPH_SIDE) {
            out_left();
            for (uint32_t b = 0; b < 8; ++b) {
                if (!last_src[b]) continue;
                noc_async_write_one_packet(last_src[b], last_dst[b], 256);
                noc_async_write_barrier();
            }
        }
        noc_async_write_barrier();
    }
#else
    // One NoC. For LINEAR matrices whose rows are not a multiple of 1,024 wide (chunk_matrix._use_linear_dual); V4.1 has none.
    for(uint32_t group=0;group<CHUNK_GROUPS;++group) {
        for(uint32_t p=row*rt;p<CHUNK_PANELS;p+=gy*rt) {
#if !GRAPH_SIDE
            static_assert(noc_index==0);
            cb_reserve_back(0,rt*xt);
            const uint32_t a=get_write_ptr(0);
            pcast::Cast<gx,1> horizontal{box+pcast::BASE+(gx-7)*pcast::BLOCK,0,row,col};
            if(horizontal.root()) {
                for(uint32_t r=0;r<rt;++r) for(uint32_t k=0;k<xt;++k) {
#if CHUNK_K==8192
                    const auto x=graph_mem(k/64*4+(p+r)/4,2048);
                    const uint32_t id=(p+r)%4*64+k%64;
#else
                    const auto x=graph_mem(p+r,2048);
                    const uint32_t id=group*xt+k;
#endif
                    noc_async_read(x.get_noc_addr(id),a+((k/kt*rt+r)*kt+k%kt)*2048,2048);
                    if(k%32==31)noc_async_read_barrier();
                }
                noc_async_read_barrier();horizontal.wait_peers();horizontal.publish(a,rt*xt*2048);
            } else {horizontal.announce();horizontal.collect();}
            cb_push_back(0,rt*xt);
#endif
            for(uint32_t s=group*range+col*nt;s<(group+1)*range;s+=gx*nt) {
#if !GRAPH_SIDE
                for(uint32_t c=0;c<chunks;++c) {
                cb_reserve_back(1,2*kc);
                const uint32_t b=get_write_ptr(1);
                pcast::Cast<1,gy> vertical{box+pcast::BASE+4*pcast::BLOCK,col,0,row};
                if(vertical.root()) {
                    for(uint32_t n=0;n<2;++n) {
                        const auto w=graph_mem(count+(gate?n:0),CHUNK_PITCH);
                        const uint32_t start=(s+(gate?0:n))*((xt/8)|1)+c*(kc/8);
                        for(uint32_t j=0;j<kc/8;++j)
                            noc_async_read(w.get_noc_addr(start+j),b+(n*(kc/8)+j)*CHUNK_PITCH,CHUNK_PITCH);
                        noc_async_read_barrier();
                    }
                    vertical.wait_peers();vertical.publish(b,2*kc*(CHUNK_PITCH/8));
                } else {vertical.announce();vertical.collect();}
                cb_push_back(1,2*kc);
                }
#else
                for(uint32_t n=0;n<nt;++n)for(uint32_t r=0;r<rt;++r) {
                    cb_wait_front(16,1);
                    const uint32_t src=get_read_ptr(16),t=s+n;
                    const auto y=graph_mem(CHUNK_PANELS+p+r,pitch);
                    if constexpr(gate || CHUNK_MODE==3)noc_async_write(src,y.get_noc_addr(t),2048);
                    else {
                        if constexpr(query)if(t<40){
                            cb_wait_front(17,1);noc_async_write(get_read_ptr(17),y.get_noc_addr(t),2048);
                        }
                        for(uint32_t j=0;j<32;++j){
                            const uint32_t off=j*columns+t*128;
                            const uint32_t line=src+j/16*2048+j%16*64;
                            const auto dst=query?graph_mem(2*CHUNK_PANELS+p+r,34560*4).get_noc_addr(j,(1024+t)*128)
                                                :y.get_noc_addr(off/pitch,off%pitch);
                            noc_async_write(line,dst,64);noc_async_write(line+1024,dst+64,64);
                        }
                    }
                    noc_async_write_barrier();
                    if constexpr(query)if(t<40)cb_pop_front(17,1);
                    cb_pop_front(16,1);
                }
#endif
            }
        }
    }
#endif
}
