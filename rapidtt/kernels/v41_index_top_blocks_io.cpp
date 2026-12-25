#include "v41_index_blocks.hpp"
#include "v41_index_rank.hpp"
#include "internal/firmware_common.h"

// Select 2048 blocks in chronological order. Each core has two workers. For up to
// sixteen pages, sort them in parallel on the SFPU and let the root decide the
// threshold. Beyond that use four rounds of radix counts on the same workers.
namespace {
using dsa_rank::ordered;
constexpr uint32_t workers = RAPIDTT_BLOCK_WORKERS, bins = 256, sums = 16;
constexpr uint32_t keep = 2048, part = (index_blocks::max_pages * keep + workers * 16 - 1) / (workers * 16) * 16;
static_assert(workers >= sums && workers <= 64 && !(workers % 2));

constexpr uint32_t leaves = workers/2 < 16 ? workers/2 : 16;
constexpr uint32_t scratch = RAPIDTT_BLOCK_SCRATCH;
static_assert(leaves*keep*4 <= 2*scratch);
inline uint32_t work(uint32_t side) { return get_write_ptr(20) + side*scratch; }

struct Row {
    uint32_t key[part], live[part], histogram[bins], extra[3][bins];
    uint32_t stripes[workers][sums], totals[bins];
    uint32_t cutoff[16], grants[workers][4];
    uint32_t ids[keep+16], out[keep];
};
static_assert(sizeof(Row) <= RAPIDTT_BLOCK_SCRATCH);

enum Event { Stripes, Totals, Cutoff, Counts, Grant, Written };

struct Group {
    uint32_t base, sync;

    uint64_t at(uint32_t i, uint32_t address) const {
        const uint32_t core = base + i/2;
        const auto c = get_virtual_coord_from_worker_logical_coord(core%11, core/11);
        return get_noc_addr(c.x, c.y, address);
    }

    // Both movers have their own buffer and semaphore words, at the same addresses on every core.
    void send(uint32_t i, const uint32_t* from, uint32_t* to, uint32_t bytes) const {
        const uint32_t offset = reinterpret_cast<uint32_t>(to) - work(GRAPH_SIDE);
        noc_async_write(reinterpret_cast<uint32_t>(from), at(i, work(i%2) + offset), bytes);
    }

    void tell(uint32_t n, Event event) const {
        noc_async_write_barrier();
        for (uint32_t i = 0; i < n; ++i) noc_semaphore_inc(at(i, sync + (i%2)*32 + event*4), 1);
    }

    void wait(uint32_t n, Event event) const {
        auto* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync + GRAPH_SIDE*32 + event*4);
        noc_semaphore_wait(flag, n);
        noc_semaphore_set(flag, 0);
        invalidate_l1_cache();
        asm volatile("" ::: "memory");
    }
};

// The first byte is shared by many of the maxima. Four separate counts let the RISC load
// all four old values before storing any, even if all the bytes were the same.
inline void first_byte(Row& a, uint32_t count) {
    for (uint32_t i = 0; i < bins; ++i) a.histogram[i] = 0;
    uint32_t i = 0;
    if (count >= 256) {
        for (auto& h : a.extra) for (uint32_t& x : h) x = 0;
        for (; i+4 <= count; i += 4) {
            const uint32_t x = ordered(a.key[i]), y = ordered(a.key[i+1]);
            const uint32_t z = ordered(a.key[i+2]), w = ordered(a.key[i+3]);
            auto& hx = a.histogram[x>>24];
            auto& hy = a.extra[0][y>>24];
            auto& hz = a.extra[1][z>>24];
            auto& hw = a.extra[2][w>>24];
            const uint32_t u = hx, v = hy, r = hz, s = hw;
            a.key[i] = x;
            a.key[i+1] = y;
            a.key[i+2] = z;
            a.key[i+3] = w;
            hx = u+1;
            hy = v+1;
            hz = r+1;
            hw = s+1;
        }
#pragma GCC unroll 4
        for (uint32_t b = 0; b < bins; ++b)
            a.histogram[b] += a.extra[0][b] + a.extra[1][b] + a.extra[2][b];
    }
    for (; i < count; ++i) {
        a.key[i] = ordered(a.key[i]);
        ++a.histogram[a.key[i]>>24];
    }
}

inline void round(const Group& g, Row& a, uint32_t me, uint32_t shift, uint32_t& prefix, uint32_t& rank) {
    for (uint32_t i = 0; i < sums; ++i)
        g.send(i, a.histogram + i*sums, a.stripes[me], sums*4);
    g.tell(sums, Stripes);
    if (me < sums) {
        g.wait(workers, Stripes);
        auto* dst = a.totals + me*sums;
        for (uint32_t i = 0; i < sums; ++i) dst[i] = a.stripes[0][i];
        for (uint32_t p = 1; p < workers; ++p) {
#pragma GCC unroll 16
            for (uint32_t i = 0; i < sums; ++i) dst[i] += a.stripes[p][i];
        }
        g.send(0, dst, dst, sums*4);
        g.tell(1, Totals);
    }
    if (!me) {
        g.wait(sums, Totals);
        for (uint32_t b = bins; b--;) {
            if (rank <= a.totals[b]) {
                a.cutoff[0] = prefix | (b << shift);
                a.cutoff[1] = rank;
                break;
            }
            rank -= a.totals[b];
        }
        for (uint32_t p = 0; p < workers; ++p) g.send(p, a.cutoff, a.cutoff, 16);
        g.tell(workers, Cutoff);
    }
    g.wait(1, Cutoff);
    prefix = a.cutoff[0];
    rank = a.cutoff[1];
}

// The maxima producer has already mapped NaNs to -inf, removed signed zeros
// and pinned the latest block. Only the last page needs padding for the sort.
inline void launch_sort(uint32_t count) {
    cb_reserve_back(9, 1);
    *reinterpret_cast<volatile uint32_t*>(get_write_ptr(9)) = count;
    cb_push_back(9, 1);
}

// All the pages fit into the root's two radix workspaces. Once it knows the
// cutoff none of them are needed again, and the same space holds the grants.
inline uint32_t sorted_cutoff(const Group& g, Row& a, uint32_t me, uint32_t n, uint32_t pages, uint32_t row) {
    const uint32_t leaf = me/2;
    if constexpr (GRAPH_SIDE == 0) {
        const uint32_t count = n - leaf*keep < keep ? n - leaf*keep : keep;
        cb_reserve_back(0, 2);
        const uint32_t buf = get_write_ptr(0);
        noc_async_read(graph_mem(1, keep*4).get_noc_addr(row*index_blocks::max_pages + leaf), buf, (count+15)/16*64);
        noc_async_read_barrier();
        cb_push_back(0, 2);
        launch_sort(count);
    } else {
        cb_wait_front(16, 2);
        const uint32_t tile = get_read_ptr(16);
        if (leaf) {
            noc_async_write(tile, g.at(0, work(0) + leaf*keep*4), keep*4);
            noc_async_write_barrier();
            noc_semaphore_inc(g.at(1, g.sync + 32 + Stripes*4), 1);
        } else {
            // Send all page-ready notifications to worker 1 (the writer).
            g.wait(pages-1, Stripes);
            const uint32_t cutoff = dsa_rank::select<keep>(pages, tile, work(0));
            a.cutoff[0] = ordered(cutoff);
            asm volatile("" ::: "memory");
            for (uint32_t p = 0; p < 2*pages; ++p) g.send(p, a.cutoff, a.cutoff, 16);
            g.tell(2*pages, Cutoff);
        }
        cb_pop_front(16, 2);
    }
    g.wait(1, Cutoff);
    return a.cutoff[0];
}

inline uint32_t radix(const Group& g, Row& a, uint32_t me, uint32_t row, uint32_t n,
                      uint32_t& start, uint32_t& count, uint32_t& rank) {
    using namespace index_blocks;
    const uint32_t buf = work(GRAPH_SIDE);
    const uint32_t span = (n+workers*16-1)/(workers*16)*16;
    start = span*me;
    count = start >= n ? 0 : n-start < span ? n-start : span;
    const auto maxima = graph_mem(1, page*4);
    for (uint32_t done = 0; done < count;) {
        const uint32_t i = start+done, room = page - i%page;
        const uint32_t size = count-done < room ? count-done : room;
        noc_async_read(maxima.get_noc_addr(row*max_pages + i/page, i%page*4), buf + done*4, (size+15)/16*64);
        done += size;
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    // block_max already normalized signed zeros and NaNs and gave the latest block +inf.
    // Flip negatives and bias positives: unsigned order is now the SFPU sign-magnitude order.
    uint32_t prefix = 0;
    first_byte(a, count);
    round(g, a, me, 24, prefix, rank);
    uint32_t left = count;
    for (int shift = 16; shift >= 0; shift -= 8) {
        for (uint32_t i = 0; i < bins; ++i) a.histogram[i] = 0;
        const uint32_t* keys = shift == 16 ? a.key : a.live;
        uint32_t used = 0;
        for (uint32_t i = 0; i < left; ++i) {
            const uint32_t rest = keys[i]-prefix;
            const uint32_t b = rest >> shift;
            if (b < bins) {
                ++a.histogram[b];
                if (shift) a.live[used++] = keys[i];
            }
        }
        left = used;
        round(g, a, me, shift, prefix, rank);
    }

    return prefix;
}

constexpr uint32_t tied = 1u<<31;

template<bool sort>
inline uint32_t collect(Row& a, uint32_t start, uint32_t count, uint32_t prefix, uint32_t rank, uint32_t& equal) {
    // Keep the ties with the candidates, in input order, until the grants arrive.
    // CB 0 has one full page; the compute thread reads it but never rewrites it.
    const auto* raw = reinterpret_cast<const uint32_t*>(get_read_ptr(0)) + GRAPH_SIDE*(keep/2);
    uint32_t saved = 0;
#pragma GCC unroll 4
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t key = sort ? ordered(raw[i]) : a.key[i];
        if (key > prefix) a.live[saved++] = start+i;
        else if (key == prefix && equal < rank) {
            a.live[saved++] = (start+i) | tied;
            ++equal;
        }
    }
    return saved;
}
} // namespace

void kernel_main() {
    using namespace index_blocks;
    const uint32_t core = graph_first(), row = core/(workers/2);
    if (core >= graph_tasks()) return;
    const Group g{row*(workers/2), graph_arg(3)};
    const uint32_t me = (core-g.base)*2 + GRAPH_SIDE;
    const uint32_t n = (live(graph_mem(0, 1024), row, get_write_ptr(8)+GRAPH_SIDE*64) + width-1)/width;
    const uint32_t pages = (n+keep-1)/keep;
    const bool sort = pages <= leaves;
    const uint32_t active = sort ? 2*pages : workers;
    if (me >= active || !sort) {
        if constexpr (GRAPH_SIDE == 0) launch_sort(0);
        if (me >= active) return;
    }
    auto& a = *reinterpret_cast<Row*>(work(GRAPH_SIDE));
    uint32_t rank = keep, start, count, saved, equal = 0;
    if (sort) {
        const uint32_t prefix = sorted_cutoff(g, a, me, n, pages, row);
        start = me*(keep/2);
        count = start >= n ? 0 : n-start < keep/2 ? n-start : keep/2;
        saved = collect<true>(a, start, count, prefix, rank, equal);
    } else {
        const uint32_t prefix = radix(g, a, me, row, n, start, count, rank);
        saved = collect<false>(a, start, count, prefix, rank, equal);
    }

    a.grants[me][0] = saved-equal;
    a.grants[me][1] = equal;
    g.send(0, a.grants[me], a.grants[me], 16);
    g.tell(1, Counts);
    if (!me) {
        g.wait(active, Counts);
        // Radix already subtracted every score above the cutoff from rank.
        if (sort) {
            for (uint32_t p = 0; p < active; ++p) rank -= a.grants[p][0];
        }
        uint32_t offset = 0;
        for (uint32_t p = 0; p < active; ++p) {
            auto* grant = a.grants[p];
            const uint32_t take = grant[1] < rank ? grant[1] : rank;
            const uint32_t size = grant[0]+take;
            grant[0] = offset;
            grant[1] = take;
            g.send(p, grant, grant, 16);
            offset += size;
            rank -= take;
        }
        g.tell(active, Grant);
    }
    g.wait(1, Grant);
    const uint32_t at = a.grants[me][0];
    uint32_t ties = a.grants[me][1];
    uint32_t* list = a.ids + at%16;
    uint32_t used = 0;
    for (uint32_t i = 0; i < saved; ++i) {
        const uint32_t id = a.live[i];
        if (id & tied) {
            if (!ties) continue;
            --ties;
        }
        list[used++] = id & ~tied;
    }
    if (used) g.send(0, list, a.out + at, used*4);
    g.tell(1, Written);
    if (!me) {
        g.wait(active, Written);
        a.out[keep-1] = n-1;   // pinned even if more than 2048 blocks scored +inf
        noc_async_write(reinterpret_cast<uint32_t>(a.out), graph_mem(2, keep*4).get_noc_addr(row), keep*4);
        noc_async_write_barrier();
    }
    noc_async_atomic_barrier();
}
