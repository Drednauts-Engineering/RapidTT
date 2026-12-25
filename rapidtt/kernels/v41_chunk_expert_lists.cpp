// What the programs behind it do for a pass over the experts (chunk_expert_products.py), from the jobs of its dispatch (v41_chunk_expert_jobs.cpp):
//   u4.slots  a page for each panel, up to 32 rows of one expert: the factor of each row, and where it is | its place among the results << 16.
//   u4.addr   where the weights of each expert are.
//   u4.work   what every band does: pages 0 to 5 for Gate and Up, 6 to 10 for Down. First how many jobs, then a word for each: its first panel |
//             panels-1 << 9 | two panels, one for each row of the band << 16 | BFP2 << 17 | the input of Down is rotated << 18 | expert << 19 |
//             compact << 27 | in host RAM << 28. The end of page 0 tells the host what there was.
// Core 0 makes the pages of Gate and Up, core 1 those of Down, and each of the others copies its share of the rows. None waits for another one: so if the dispatch
// has left a row that does not exist, the word for faults says so.
#include "v41_graph.hpp"

namespace {
// How long a job keeps its band busy: if it has one panel, or else for the weights and for each panel. In 1/10 us (tests/test_v41_chunk_expert_products.py, Costs).
struct Cost {
    uint32_t one, weights, panel;
    uint32_t of(uint32_t panels) const { return panels == 1 ? one : weights+panels*panel; }
};
enum : uint32_t { COMPACT, BROUGHT, BFP2, BFP4, RAM, KINDS };       // BROUGHT: with the packets of host RAM (chunk_expert_fetch.py)
constexpr Cost GATE_UP[KINDS] = {{750, 510, 337}, {1460, 1075, 332}, {490, 250, 306}, {710, 480, 310}, {5000, 4500, 337}};
constexpr Cost DOWN[KINDS] = {{395, 320, 143}, {640, 490, 141}, {515, 230, 148}, {470, 310, 139}, {1500, 1350, 143}};

// Writes a page. What this processor has written there is in L1 before the NoC sends it (nn_io.hpp).
inline void send(uint32_t from, uint64_t to, uint32_t bytes) {
    static uint32_t inflight = 0;
    [[maybe_unused]] const uint32_t last = *reinterpret_cast<const volatile uint32_t*>(from+bytes-4);
#ifdef __riscv
    asm volatile("and x0, x0, %0" : : "r"(last) : "memory");
#endif
    noc_async_write_one_packet(from, to, bytes);
    if (++inflight % 64 == 0) noc_async_write_barrier();
}

// Pages of the dispatch's table: those of the jobs, and then those with the rows of all.
inline void fetch(uint32_t first, uint32_t pages, uint32_t to) {
    const auto src = graph_mem(0, 320);
    for (uint32_t i = 0; i < pages; ++i) {
        noc_async_read_one_packet(src.get_noc_addr(first+i), to+320*i, 320);
        if ((i & 63) == 63) noc_async_read_barrier();
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
}

// The bits of a job that say what an expert is: whether the input of Down is rotated, and whether it is compact, or even in host RAM.
constexpr uint32_t word_of(uint32_t kinds) {
    const uint32_t down = kinds>>4;
    return (down != BFP4)<<18 | (down != BFP2 && down != BFP4)<<27 | (down == RAM)<<28;
}

constexpr uint32_t EXPERTS = 192, PAGE = 256, GATE_UP_BANDS = 6, DOWN_BANDS = 5, BUCKETS = 96, SPLITS = 32;
static_assert(CHUNK_ROWS % 32 == 0 && CHUNK_ROWS/32 < 256 && (CHUNK_ROWS & (CHUNK_ROWS-1)) == 0 && EXPERTS_PANELS <= 512);

// What the schedule needs of the experts, in the memory of this processor: it reads that in a fraction of the time that the L1 takes.
struct Expert { uint16_t first; uint8_t panels, kinds; };                   // kinds: that of Gate and Up, and << 4 that of Down
static Expert experts[EXPERTS];
static uint8_t heads[BUCKETS], behind[EXPERTS];

// The place of a job in the order of the longest ones: steps of 13 us up to .8 ms, then of .1 ms.
inline uint32_t bucket(uint32_t takes) {
    if (takes < 8192) return takes>>7;
    const uint32_t more = 64+((takes-8192)>>10);
    return more < BUCKETS ? more : BUCKETS-1;
}

// The pages of the bands of one program. The longest jobs go first, each to the band with the least to do. If a band would still be busy with an expert
// when all others are done, it gets only as many of its panels as it has time for, and another one goes on: that has to get the weights, too.
template <uint32_t BANDS>
inline void share(uint32_t* pages, uint32_t* lists, uint32_t count, const Cost* costs, uint32_t shift) {
    uint32_t total = 0, load[BANDS], jobs[BANDS], splits = 0;
    for (uint32_t b = 0; b < BANDS; ++b) load[b] = jobs[b] = 0;
    for (uint32_t i = 0; i < BUCKETS; ++i) heads[i] = 0;
    for (uint32_t j = 0; j < count; ++j) {
        const uint32_t takes = costs[experts[j].kinds >> shift & 15].of(experts[j].panels), at = bucket(takes);
        total += takes;
        behind[j] = heads[at];
        heads[at] = j+1;
    }
    uint32_t fair = total/BANDS;
    for (uint32_t i = BUCKETS; i--;) {
        for (uint32_t j = heads[i]; j; j = behind[j-1]) {
            const Expert& expert = experts[j-1];
            const uint32_t kind = expert.kinds >> shift & 15, word = word_of(expert.kinds) | (kind != BFP4)<<17 | (j-1)<<19;
            const Cost& cost = costs[kind];
            uint32_t first = expert.first, left = expert.panels;
            while (left) {
                uint32_t band = 0, least = load[0], n = left;
                for (uint32_t b = 1; b < BANDS; ++b) if (load[b] < least) { band = b; least = load[b]; }
                uint32_t takes = cost.of(n);
                if (least+takes > fair+cost.weights && n > 1 && kind != RAM && splits < SPLITS) {
                    const uint32_t begun = least+cost.weights;
                    if (begun+cost.panel > fair) fair = begun+(left+BANDS-1)/BANDS*cost.panel;         // there is no time left: so all bands get some more
                    n = (fair-begun)/cost.panel;
                    takes = cost.of(n);
                    fair += cost.weights/BANDS;
                    ++splits;
                }
                lists[PAGE*band+jobs[band]++] = word | first | (n-1)<<9 | (n == 2 && (kind == BFP2 || kind == BFP4))<<16;
                load[band] = least+takes;
                first += n;
                left -= n;
            }
        }
    }
    // The bands begin at different places of their lists: so they do not all compute with many panels at first, and all need new weights at the end.
    for (uint32_t b = 0; b < BANDS; ++b) {
        const uint32_t n = jobs[b], shifted = n*b/BANDS;
        const auto* from = lists+PAGE*b;
        auto* to = pages+PAGE*b;
        *to++ = n;
        for (uint32_t i = shifted; i < n; ++i) *to++ = from[i];
        for (uint32_t i = 0; i < shifted; ++i) *to++ = from[i];
    }
}
// The rows of the panels lo to hi: those of an expert lie behind each other, and each expert begins a panel.
inline void rows(const uint32_t* jobs, uint32_t count, uint32_t part, uint32_t parts, uint32_t scratch) {
    uint32_t panels = 0, live = 0, sources = 0;
    for (uint32_t j = 0; j < count; ++j) {
        const uint32_t n = jobs[80*j+4];
        if (!n || n > CHUNK_ROWS || jobs[80*j+3] != live) return;              // the others say that it is bad
        live += n; panels += (n+31)>>5;
    }
    if (panels > EXPERTS_PANELS || live > EXPERTS_TERMS) return;
    const uint32_t lo = panels*part/parts, hi = panels*(part+1)/parts;
    const auto g_slots = graph_mem(2, 256);
    uint32_t loaded = 0, last = 0, to = scratch;
    for (uint32_t j = 0, m = 0; j < count && m < hi; ++j) {
        const uint32_t first = jobs[80*j+3], n = jobs[80*j+4], end = m+((n+31)>>5);
        for (uint32_t p = m > lo ? m : lo; p < end && p < hi; ++p, to += 256) {
            uint32_t row = first+32*(p-m);
            const uint32_t stop = row+32 < first+n ? row+32 : first+n;
            if (stop > last) {                                              // 16 pages of the table at a time: 640 rows
                loaded = row/40; last = 40*(loaded+16);
                const uint32_t all = (live+39)/40;
                fetch(EXPERTS+loaded, all-loaded < 16 ? all-loaded : 16, scratch+256*(hi-lo));
            }
            const auto* from = reinterpret_cast<const uint32_t*>(scratch+256*(hi-lo)+8*(row-40*loaded));
            auto* out = reinterpret_cast<uint32_t*>(to);
            for (; row < stop; ++row, from += 2, out += 2) {
                const uint32_t source = from[1];
                sources |= source | (source+2*CHUNK_ROWS);
                out[0] = from[0]; out[1] = source | row<<16;
            }
            for (; out < reinterpret_cast<uint32_t*>(to+256); out += 2) { out[0] = 0; out[1] = 0xffffffffu; }
            send(to, g_slots.get_noc_addr(p), 256);
        }
        m = end;
    }
    if (sources >= 8*CHUNK_ROWS) {                 // for some row s >= 6*CHUNK_ROWS: there are no such rows, for each has six experts
        noc_async_write_barrier();
        *reinterpret_cast<volatile uint32_t*>(scratch) = 1;
        send(scratch, graph_mem(4, 64).get_noc_addr(0), 4);
    }
}
}  // namespace

void kernel_main() {
    const uint32_t core = graph_first(), addr = get_write_ptr(0), tabs = addr+320*EXPERTS, weights = tabs+2*GATE_UP_BANDS*1024;
    fetch(0, 1, addr);
    const auto* jobs = reinterpret_cast<const uint32_t*>(addr);
    const uint32_t count = jobs[77], most = graph_arg(5);
    bool bad = count > EXPERTS;
    if (!bad && count > 1) fetch(1, count-1, addr+320);
    if (core >= 2) {
        if (!bad) rows(jobs, count, core-2, graph_tasks()-2, tabs);
        noc_async_write_barrier();
        return;
    }
    const auto g_addr = graph_mem(1, 64);
    uint32_t cold = 0, compact = 0, fill = 0, live = 0, m = 0;
    for (uint32_t j = 0; j < count && !bad; ++j) {
        const auto* h = jobs+80*j;
        const uint32_t n = h[4], panels = (n+31u)>>5, gu = h[69], dn = h[70], seg = h[71];
        const bool ti = gu == 1 && dn == 1;
        if (!n || n > CHUNK_ROWS || h[3] != live || m+panels > EXPERTS_PANELS || n+live > EXPERTS_TERMS ||
            (seg && (!ti || seg > most)) || (!ti && ((gu != 2 && gu != 4) || (dn != 2 && dn != 4))) ||
            ((h[0] | h[1] | h[2]) & 63) || (!seg && (!h[0] || !h[1] || !h[2])) ||
            (h[78] && (!seg || !h[72] || !h[73] || !h[79] || ((h[72] | h[73] | h[78] | h[79]) & 63)))) { bad = true; break; }
        if (core) {
            auto* w = reinterpret_cast<uint32_t*>(weights)+16*j;
            w[0] = h[0]; w[1] = h[1]; w[2] = h[2]; w[3] = seg;
            w[4] = h[72]; w[5] = h[73]; w[6] = h[79]; w[7] = h[78];
            send(weights+64*j, g_addr.get_noc_addr(j), 64);
        }
        const uint32_t kind = seg ? RAM : h[72] ? BROUGHT : COMPACT;
        experts[j] = {uint16_t(m), uint8_t(panels), uint8_t(ti ? kind | kind<<4 : (gu == 2 ? BFP2 : BFP4) | (dn == 2 ? BFP2 : BFP4)<<4)};
        live += n; cold += seg != 0; compact += ti; fill += h[78] != 0; m += panels;
    }
    auto* work = reinterpret_cast<uint32_t*>(tabs);
    const uint32_t bands = core ? DOWN_BANDS : GATE_UP_BANDS;
    if (bad) for (uint32_t b = 0; b < bands; ++b) work[PAGE*b] = 0;
    else if (core) share<DOWN_BANDS>(work, work+PAGE*DOWN_BANDS, count, DOWN, 4);
    else share<GATE_UP_BANDS>(work, work+PAGE*GATE_UP_BANDS, count, GATE_UP, 0);
    if (!core) {
#ifdef EP_TWICE
        work[247] = jobs[5];                    // results that the dispatch has left for a second pass
#endif
        work[248] = bad ? 0 : m; work[249] = live; work[250] = compact; work[251] = count;
        work[252] = cold; work[253] = fill; work[254] = bad; work[255] = 0x55344550;
    }
    const auto g_work = graph_mem(3, 1024);
    for (uint32_t b = 0; b < bands; ++b) send(tabs+1024*b, g_work.get_noc_addr(core*GATE_UP_BANDS+b), 1024);
    noc_async_write_barrier();
}
