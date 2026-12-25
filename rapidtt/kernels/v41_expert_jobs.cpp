// Which experts of this card the rows need, and which rows each of them: the table of jobs that Gate and Down read. One core.
//
// DISPATCH_WAITS: the first of the arguments of v41_direct_wait.cpp. The routes come from another card, and this kernel waits for them itself, when it has
// read all else. DISPATCH_KEEP: an argument, where it leaves a copy of them, for the next layer gets its routes in the same place.
//
// EP_MIRROR_CARD: the number of this card, in a layer with experts that both cards of the host have. The hub picks one of the cards for each of these.
// DISPATCH_PICKS: an argument, the address of a line in the GDDR with a bit for each expert that the leaf computes. On the hub the word follows that
// tells the cores in the same launch to send it, and where they are (Direct.maker()).
#include "v41_line_buffer.hpp"
#ifdef DISPATCH_WAITS
#include "v41_direct_board.hpp"
#endif

namespace {
// One table of jobs. What this number leaves of loops looks superfluous, but without it the compiler builds another program.
constexpr uint32_t tables = 1;
#ifdef RAPIDTT_PANEL_CACHE
constexpr uint32_t cache_arg = 8;
constexpr uint32_t args = cache_arg+2, homes_arg = args+3;
#else
constexpr uint32_t args = 8;
#endif
}  // namespace
#include "v41_expert_replacement.hpp"

#ifdef EP_GAPS
// No dispatch may change these homes before both ranks have their lists.
void kernel_main() {
    auto* cache = reinterpret_cast<PanelCache*>(route_buf());
    auto* failed = reinterpret_cast<uint32_t*>(cache+1);
    auto* bits = failed+16;
    noc_async_read(graph_mem(0, sizeof(PanelCache)).get_noc_addr(0), reinterpret_cast<uintptr_t>(cache), sizeof(PanelCache));
    noc_async_read(graph_mem(1, 64).get_noc_addr(0), reinterpret_cast<uintptr_t>(failed), 64);
    noc_async_read(graph_mem(2, 64).get_noc_addr(0), reinterpret_cast<uintptr_t>(bits), 64);
    noc_async_read_barrier();
    if (!failed[0] && cache->capacity <= 64) {
        for (uint32_t i = 0; i < cache->capacity; ++i) {
            uint32_t id = cache->slots[i].owner;
#ifdef RAPIDTT_FORESEE
            // A guessed expert stays here. This rank's dispatch will wait for its records, even if it has not arrived yet.
            if (cache->guesses[i].owner) id = cache->guesses[i].owner-1;
#endif
            if (id < experts) bits[id/32] &= ~(1u << (id%32));
        }
    }
    noc_async_write(reinterpret_cast<uintptr_t>(bits), graph_mem(3, 64).get_noc_addr(0), 64);
    noc_async_write_barrier();
}
#else
namespace {

// A page of the table. Only page zero carries a count.
struct Job {
    uint32_t gate, up, down, first, n;
    uint32_t coeff[32], rows[32];
    uint32_t gate_kind, down_kind, fill[3];
    uint32_t x, mid, y, count, next, fill_down;  // next is a temporary L1 link.
};
static_assert(sizeof(Job) == 80*4);

// whole: the borrowed cores bring it. They read a dictionary once.
inline void count_job(uint32_t* stats, bool ram, const Job& job, bool whole = false) {
    // Rocket uses separate local and TI-subset u32 counts. Counters are
    // per-layer: even 6 jobs per row at 1M positions fits comfortably.
    if (!ram) {
        ++stats[0];
        if (job.gate_kind == 1) ++stats[1];
        return;
    }
    if (++stats[ram ? 2 : 0] == 0) ++stats[ram ? 3 : 1];       // ram is true here: see tables
    // Actual post-LRU pressure: matrix counts per format, density-independent.
    auto add = [&](uint32_t i, uint32_t n) {
        stats[i] += n;
        if (stats[i] < n) ++stats[i+1];
    };
    auto role = [&](uint32_t kind, uint32_t copies, uint32_t stripes) {
        add(kind == 1 ? 4 : kind == 2 ? 6 : 8, copies);
        if (kind == 1) add(10, copies*stripes);
    };
    role(job.gate_kind, 2, whole ? 1 : 72);
    role(job.down_kind, 1, whole ? 1 : 160);
}

#ifdef RAPIDTT_PANEL_CACHE
#ifdef RAPIDTT_ASIDE
// The experts that get a home in this step. The borrowed cores bring them while the next programs run: first what Gate and Up need of all of
// them, then Down.
struct Bring : Queue {
    uint32_t who[64], n;                        // their jobs

    void post(Job* jobs) {
        if (!n) return;
        const uint32_t first = line[0];
        for (uint32_t i = 0; i < n; ++i) {
            Job& job = jobs[who[i]];
            const uint32_t segment = job.fill[0];
            records[2*i] = {segment, job.gate, job.fill[1], 20};
            records[2*i+1] = {segment, job.up, job.fill[2], 20};
            // A temporary home holds the packets as they come. No fill_down: no second write of the compact packets, for any matrix.
            const uint32_t down = job.fill_down ? job.fill_down : job.coeff[aside::DOWN_RECORD-5];
            records[2*n+i] = {segment, job.down, down, 9};
            job.gate = job.fill[1];
            job.up = job.fill[2];
            job.down = down;
            job.fill[0] = aside::BROUGHT;
            job.coeff[aside::GATE_RECORD-5] = first+2*i;
            job.coeff[aside::DOWN_RECORD-5] = first+2*n+i;
        }
        send(3*n);
    }
};
static_assert(offsetof(Job, coeff) == 5*4);
#endif
#endif

inline void clear_job(Job& job) {
    // Private L1 scratch buffer: non-volatile unrolled stores avoid 80 forced barriers per active expert.
    auto* words = reinterpret_cast<uint32_t*>(&job);
#ifdef EXPERT_WARM_TB
    for (uint32_t i = 0; i < 80; i += 4) {
        words[i] = 0; words[i+1] = 0; words[i+2] = 0; words[i+3] = 0;
    }
#else
    for (uint32_t i = 0; i < 80; ++i) words[i] = 0;
#endif
}
}

void kernel_main() {
    if (graph_first() != 0) return;
    const uint32_t batch = graph_arg(args);
    const auto route = graph_mem(0, 128);
    const auto weights = graph_mem(1, experts*16);
    const auto rowmap = graph_mem(5, 64);
#ifdef RAPIDTT_PANEL_CACHE
    auto* buf = route_buf();
    auto* cache = reinterpret_cast<PanelCache*>(buf);
    buf += sizeof(PanelCache)/4;
    auto* failed = buf;
    buf += 16;
    const auto cache_addr = graph_mem(cache_arg, sizeof(PanelCache)).get_noc_addr(0);
    const auto failed_addr = graph_mem(cache_arg+1, 64).get_noc_addr(0);
    noc_async_read(cache_addr, reinterpret_cast<uintptr_t>(cache), sizeof(PanelCache));
    noc_async_read(failed_addr, reinterpret_cast<uintptr_t>(failed), 64);
#ifdef RAPIDTT_ASIDE
    auto& bring = *reinterpret_cast<Bring*>(buf);
    buf += (sizeof(Bring)+63)/64*16;
    bring.begin();
    bring.n = 0;
#endif
#else
#ifdef EP_MIRROR_CARD
    auto* buf = route_buf();
#else
    auto* buf = graph_buf();
#endif
#endif
    auto* stats = buf;
    buf += 16;
    const auto stats_addr = graph_mem(7, 64).get_noc_addr(0);
    noc_async_read(stats_addr, reinterpret_cast<uintptr_t>(stats), 64);
#ifdef EP_MIRROR_CARD
    auto* const picks = buf;
    buf += 16;
    const uint64_t picks_addr = graph_mem(DISPATCH_PICKS, 64).get_noc_addr(0);
#endif
#ifdef EP_MISSES
    auto* misses = buf;
    buf += 32;
#endif
    auto* bank = reinterpret_cast<Expert*>(buf);
    auto* routes = reinterpret_cast<uint32_t*>(bank+experts);
    auto* inverse = routes+32*batch;
    auto* jobs = reinterpret_cast<Job*>(inverse+16*batch);

    noc_async_read(weights.get_noc_addr(0), reinterpret_cast<uintptr_t>(bank), experts*16);
#ifdef DISPATCH_WAITS
    const auto wait = [](uint32_t i) { return graph_arg(DISPATCH_WAITS+i); };
    for (uint32_t i = 0; i < WAIT_MANY && board::arrived(wait(0), wait(1), wait(2), wait(3+i)); ++i) {}
#endif
#ifdef EP_MISSES
    for (uint32_t i = 0; i < 2; ++i)
        noc_async_read(graph_mem(EP_MISSES+i, 64).get_noc_addr(0), reinterpret_cast<uintptr_t>(misses+16*i), 64);
#endif
    for (uint32_t r = 0; r < batch; ++r)
        noc_async_read(route.get_noc_addr(r), reinterpret_cast<uintptr_t>(routes+32*r), 128);
#if defined(EP_MIRROR_CARD) && EP_MIRROR_CARD == 1
    noc_async_read(picks_addr, reinterpret_cast<uintptr_t>(picks), 64);
#endif
    uint32_t live[experts/32] = {};
    for (uint32_t i = 0; i < 16*batch; ++i) inverse[i] = 0xffffffffu;
    clear_job(jobs[0]);
    noc_async_read_barrier();
#ifdef DISPATCH_KEEP
    for (uint32_t r = 0; r < batch; ++r)
        noc_async_write(reinterpret_cast<uintptr_t>(routes+32*r), graph_mem(DISPATCH_KEEP, 128).get_noc_addr(r), 128);
#endif

#ifdef EP_MIRROR_CARD
    // Leader alone sees authoritative LRU state. Duplicates (also across rows) stay together.
#if EP_MIRROR_CARD == 0
    uint32_t cost[2] = {0,graph_arg(args+1)}, todo[96], nt=0;
#ifdef EXPERT_WARM_TB
    auto weight = [](uint32_t m) { return (m&240u)==240u ? 23u : 25u+((m&32u) ? 9 : 0)+((m&128u) ? 5 : 0); };
#else
    auto weight = [](uint32_t m) { return (m&240u)==240u ? 42u : 25u+((m&32u) ? 9 : 0)+((m&128u) ? 5 : 0); };
#endif
    for (uint32_t i=0; i<16; ++i) picks[i]=0;
    for (uint32_t r=0;r<batch;++r) if (!routes[32*r+12]) {
        for (uint32_t s=0;s<6;++s) {
            const uint32_t e = routes[32*r+s];
            if (e>=experts) continue;
            const uint32_t m=bank[e].mode, bit=1u<<(e%32);
            if (!m || (live[e/32]&bit)) continue;
            live[e/32] |= bit;
            if (m&8u) todo[nt++]=e;
            else if ((m&15u)==5) {
                bool hit = false;
#ifdef RAPIDTT_PANEL_CACHE
                const uint32_t slot = (cache->history[e]&127u)-1;
                hit = !failed[0] && slot<cache->capacity && cache->capacity<=64 &&
                    cache->capacity==graph_arg(args+3) && cache->slots[slot].owner==e && cache->valid(slot);
#endif
                cost[0]+=hit ? 25u : 145u;
            } else cost[(m&15u)==3]+=weight(m);
        }
    }
    for (uint32_t i=0;i<nt;++i) {
        const uint32_t e=todo[i], m=bank[e].mode, card=cost[1]<cost[0];
        cost[card]+=weight(m);
        if (card) picks[e/32] |= 1u<<(e%32);
        ++stats[12+card];
        if ((m&1)!=card) ++stats[14+card];
    }
    noc_async_write(reinterpret_cast<uintptr_t>(picks), picks_addr, 64);
    noc_async_write_barrier();
    for (uint32_t lane = 0; lane < 2; ++lane)
        noc_semaphore_inc(get_noc_addr(graph_arg(DISPATCH_PICKS+2+2*lane), graph_arg(DISPATCH_PICKS+3+2*lane), graph_arg(DISPATCH_PICKS+1)), 1);
#endif
#endif
#ifdef EP_MISSES
    // Both hubs see the same lists and routes. Count each expert once. Hits stay where they are; move up to half the difference of the misses.
    uint32_t move[experts/32] = {}, todo[8*6], n = 0, loads[2] = {};
    for (uint32_t r = 0; r < batch; ++r) if (!routes[32*r+12]) {
        for (uint32_t s = 0; s < 6; ++s) {
            const uint32_t e = routes[32*r+s];
            if (e >= experts) continue;
            const uint32_t word = e/32, bit = 1u << (e%32), rank = e&1;
            if ((live[word]&bit) || !(misses[rank*16+word]&bit)) continue;
            live[word] |= bit;
            if (bank[e].mode & 8u) {
                if (!(misses[EP_HELPER*16+word]&bit)) {
                    move[word] |= bit;
                    continue;
                }
                todo[n++] = e;
            }
            ++loads[rank];
        }
    }
    for (uint32_t i = 0; i < n && loads[1-EP_HELPER] >= loads[EP_HELPER]+2; ++i) {
        const uint32_t e = todo[i];
        move[e/32] |= 1u << (e%32);
        loads[EP_HELPER] += 2;
    }
#endif
    // Store the inverse-map offset temporarily in rows, preserving route order.
    uint32_t used = 0;
    static_assert(RAPIDTT_EP_TILE <= 8);
    uint32_t sources = 0;
    for (uint32_t r = 0; r < batch; ++r) {
        const auto* src = routes+32*r;
        if (src[12]) continue;
        for (uint32_t s = 0; s < 6; ++s) {
            const uint32_t eid = src[s];
            if (eid >= experts) continue;
            auto& entry = bank[eid];
            if (!entry.mode) continue;
#ifdef EP_MISSES
            if (entry.mode & 8u) {
                if (((move[eid/32] >> (eid%32)) & 1u) != (EP_HELPER == EP_RANK)) continue;
                entry.mode &= ~8u;
            }
#endif
#ifdef EP_MIRROR_CARD
            if ((entry.mode&15u)==3 || ((entry.mode&8u) && ((picks[eid/32]>>(eid%32))&1u)!=EP_MIRROR_CARD)) continue;
#endif
            if (!entry.index()) {
                auto& job = jobs[++used];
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
#ifdef RAPIDTT_PANEL_CACHE
                if (ram) job.fill_down = eid;  // Temporary until the index is complete.
#else
                count_job(stats, ram, job);
#endif
                job.x = graph_arg(2);
                job.mid = graph_arg(3);
                job.y = graph_arg(4);
                entry.bind(used);
            }
            auto* jptr = &jobs[entry.index()];
            // Invalid duplicate slots must not grow a job beyond the batch.
            if (jptr->n && jptr->rows[jptr->n-1]/16 == r) continue;
            // For B=12/16 (batch > 8), split any expert exceeding M=8 rows into a continuation job
            // and store job-local coeffs (info[5+hi]) matching stage_x_job / info[37+hi].
            if (batch > 8u && jptr->n == RAPIDTT_EP_TILE) {
                const uint32_t head_idx = entry.index();
                const auto& prev_job = *jptr;
                auto& next_job = jobs[++used];
                clear_job(next_job);
                next_job.gate = prev_job.gate;
                next_job.up = prev_job.up;
                next_job.down = prev_job.down;
                next_job.gate_kind = prev_job.gate_kind;
                next_job.down_kind = prev_job.down_kind;
                next_job.fill[0] = prev_job.fill[0];
                next_job.x = prev_job.x;
                next_job.mid = prev_job.mid;
                next_job.y = prev_job.y;
#ifdef RAPIDTT_PANEL_CACHE
                next_job.coeff[31] = head_idx;  // Link to head job so PanelCache resolves once per expert.
#else
                if (next_job.fill[0]) count_job(stats, true, next_job);
#endif
                entry.mode = (entry.mode & 0xffu) | (used << 8);
                jptr = &next_job;
            }
            auto& job = *jptr;
            // X stays in source lanes for every expert at B<=8; at B>8 coeffs are job-local [0..n-1].
            sources |= 1u << r;
            if (batch > 8u) job.coeff[job.n] = src[6+s];
            else job.coeff[r] = src[6+s];
            job.rows[job.n++] = 16*r+s;
        }
    }

#ifdef RAPIDTT_PANEL_CACHE
    PanelCache::Dirty dirty;
    if (failed[0]) {
        cache->discard(dirty);
        failed[0] = 0;
        noc_async_write(reinterpret_cast<uintptr_t>(failed), failed_addr, 64);
    }
    ++cache->clock;
    const bool enabled = cache->capacity <= 64 && cache->capacity == graph_arg(homes_arg);
    uint32_t candidates = cache->capacity, transient = 64;
#ifdef RAPIDTT_ASIDE
    const uint32_t there = bring.there();
    const bool soon = bring.soon();
#ifdef RAPIDTT_TRANSIENT
    if (soon) transient = cache->capacity;
#endif
#endif
#ifdef RAPIDTT_FORESEE
    if (enabled) cache->look(there, dirty);
#endif
    for (uint32_t j = 1; j <= used; ++j) {
        auto& job = jobs[j];
        if (job.coeff[31]) {
            const auto& head_job = jobs[job.coeff[31]];
            job.coeff[31] = 0;
            if (!head_job.fill[0]) {
                // Head job HIT PanelCache: reuse native GDDR slot pointers and kinds.
                job.gate = head_job.gate;
                job.up = head_job.up;
                job.down = head_job.down;
                job.gate_kind = head_job.gate_kind;
                job.down_kind = head_job.down_kind;
                job.fill[0] = 0;
            }
            // If head job missed/filled, continuation job keeps its own RAM pointers and
            // fill[1..2]=fill_down=0 so two jobs never concurrently write the same GDDR slot.
            count_job(stats, job.fill[0] != 0, job);
            continue;
        }
        const uint32_t eid = job.fill_down;
        bool coming = false;
        job.fill_down = 0;
        if (job.fill[0]) {
            // TFMT: resolve() only fills slots whose capacity bits fit the job's formats.
#ifdef RAPIDTT_FORESEE
            if (enabled && cache->expected(eid, job, there, dirty)) {
                count_job(stats, true, job, true);
                continue;
            }
#endif
            if (enabled && job.fill[0] <= 128) cache->resolve(bank, eid, job, candidates, transient, dirty);
            else ++cache->bypasses;
#ifdef RAPIDTT_ASIDE
            coming = soon && job.fill[1] && job.gate_kind == 1 && job.down_kind == 1;
            if (coming) bring.who[bring.n++] = j;
#endif
        }
        count_job(stats, job.fill[0] != 0, job, coming);
    }
#ifdef RAPIDTT_ASIDE
    bring.post(jobs);
#endif
    cache->write(cache_addr, dirty);
#endif
    noc_async_write(reinterpret_cast<uintptr_t>(stats), stats_addr, 64);
    // Build stable format queues while assigning outputs in encounter order. (Since both kinds are always set, only the last
    // queue has jobs.)
    uint32_t heads[4] = {}, tails[4] = {};
    uint32_t first = 0;
    for (uint32_t j = 1; j <= used; ++j) {
        auto& job = jobs[j];
        job.first = first;
        // Word 13 is outside the eight coefficient lanes. Publish the union
        // on every job so workers may start on different pages.
        job.coeff[8] = sources;
        for (uint32_t i = 0; i < job.n; ++i) {
            inverse[job.rows[i]] = first++;
            job.coeff[12+i] = job.rows[i] % 16;  // preserve original slot for early peer reply
            job.rows[i] /= 16;
        }
        const uint32_t format = (job.gate_kind ? 2u : 0u) + (job.down_kind ? 1u : 0u);
        if (tails[format]) jobs[tails[format]].next = j;
        else heads[format] = j;
        tails[format] = j;
    }

    // Group consecutive whole jobs into Down windows of at most M compact rows; no rounding or padding.
    // For B>8 (pages > 48), coeff[9] (info[14]) holds compact win_id in [0..47] inside 20 KiB MID_SHARD
    // and rows[8] (info[45]) holds win_first_row (base), matching v41_expert_products_io.cpp (#if RAPIDTT_JOB_SLOTS > 48).
    uint32_t win_id = 0;
    for (uint32_t j = 1; j <= used; ) {
        const uint32_t base = jobs[j].first;
        uint32_t end = j+1, rows = jobs[j].n;
        while (end <= used && rows+jobs[end].n <= RAPIDTT_EP_TILE) rows += jobs[end++].n;
        for (; j < end; ++j) {
            if (batch > 8u) {
                jobs[j].coeff[9] = win_id;
                jobs[j].rows[8] = base;
            } else {
                jobs[j].coeff[9] = base;
            }
            jobs[j].coeff[10] = rows;
        }
        ++win_id;
    }

    // The jobs go into the table in this order. Output indices stay fixed.
    uint32_t headers[tables] = {}, counts[tables] = {};
    for (uint32_t group = 0; group < 4; ++group) {
        const uint32_t format = group ^ (group >> 1);
        for (uint32_t j = heads[format]; j; ) {
            auto& job = jobs[j];
            const uint32_t next = job.next;
            job.next = 0;
#ifdef RAPIDTT_PANEL_CACHE
            // Publish the failure address only after consuming the L1 link.
            if (job.fill_down) job.next = graph_arg(cache_arg+1);
#endif
            const uint32_t page = counts[0]++;
            if (!page) headers[0] = j;
            else noc_async_write(reinterpret_cast<uintptr_t>(&job), graph_mem(6, sizeof(Job)).get_noc_addr(page), sizeof(Job));
            j = next;
        }
    }
    // Delay the first page until the count is final. Without a job it is jobs[0].
    for (uint32_t k = 0; k < tables; ++k) {
        auto& header = jobs[headers[k]];
        if (counts[k]) header.count = counts[k];
        noc_async_write(reinterpret_cast<uintptr_t>(&header), graph_mem(6+k, sizeof(Job)).get_noc_addr(0), sizeof(Job));
    }
    for (uint32_t r = 0; r < batch; ++r)
        noc_async_write(reinterpret_cast<uintptr_t>(inverse+16*r), rowmap.get_noc_addr(r), 64);
    noc_async_write_barrier();
#if defined(EP_MIRROR_CARD) && EP_MIRROR_CARD == 0
    noc_async_atomic_barrier();
#endif
}
#endif  // EP_GAPS
