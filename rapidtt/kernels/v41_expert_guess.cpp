// Experts for a layer before anybody knows which ones its rows need. The router has looked at the input of the attention (expert_guess.py), and most of the
// experts that it chooses there will be wanted. Those that are in the RAM of the host and have no home on this card get one: FORESEE of them at most, the
// ones that the rows would take most from first. The borrowed cores bring them while the attention is computed (v41_expert_fetch.hpp), and v41_expert_jobs.cpp finds
// them there. One core.
#include "v41_line_buffer.hpp"

namespace {
constexpr uint32_t homes_arg = 4;                       // behind the routes, the table of the experts, the homes and the number of rows
}  // namespace
#include "v41_expert_replacement.hpp"

void kernel_main() {
    if (graph_first() != 0) return;
    const uint32_t batch = graph_arg(3);
    auto* buf = route_buf();
    const auto place = [&](uint32_t bytes) { auto* at = buf; buf += (bytes+63)/64*16; return at; };
    auto& cache = *reinterpret_cast<PanelCache*>(place(sizeof(PanelCache)));
    auto& queue = *reinterpret_cast<Queue*>(place(sizeof(Queue)));
    auto* const bank = reinterpret_cast<Expert*>(place(experts*sizeof(Expert)));
    const auto* const routes = place(128*batch);
    const auto cache_addr = graph_mem(2, sizeof(PanelCache)).get_noc_addr(0);
    noc_async_read(cache_addr, reinterpret_cast<uintptr_t>(&cache), sizeof(PanelCache));
    queue.begin();
    noc_async_read(graph_mem(1, experts*sizeof(Expert)).get_noc_addr(0), reinterpret_cast<uintptr_t>(bank), experts*sizeof(Expert));
    for (uint32_t r = 0; r < batch; ++r)
        noc_async_read(graph_mem(0, 128).get_noc_addr(r), reinterpret_cast<uintptr_t>(routes+32*r), 128);
    noc_async_read_barrier();
    if (cache.capacity > 64 || cache.capacity != graph_arg(homes_arg)) return;          // a chunk of the prefill has these homes
    if (!queue.soon()) return;                          // or its experts come first: those of this layer would not be there in time

    PanelCache::Dirty dirty;
    cache.look(queue.there(), dirty);
    // Whoever is likely and has a home keeps it. The others are guessed in the order of the sum of their coefficients over the rows: how much the layer
    // is expected to take from them. So the expert that several rows want comes before one that a single row wants a little more.
    constexpr uint32_t KEPT = 0xff;                     // as bind() of an expert that needs no home
    uint32_t wanted[6*8], n = 0;
    float score[6*8];
    for (uint32_t s = 0; s < 6; ++s) {
        for (uint32_t r = 0; r < batch; ++r) {
            const uint32_t eid = routes[32*r+s];
            if (routes[32*r+12] || eid >= experts) continue;
            if (!bank[eid].index()) {
                constexpr uint32_t ternary = 0xf0;      // the format of all three matrices: only these have compact homes
                const uint32_t mode = bank[eid].mode;
                const bool absent = (mode & 15) == 5 && (mode & 0xf0) == ternary && !cache.has(eid);
                bank[eid].bind(absent ? n+1 : KEPT);
                if (absent) {
                    wanted[n] = eid;
                    score[n++] = 0;
                }
            }
            const uint32_t at = bank[eid].index();
            if (at == KEPT) continue;
            float coeff;
            __builtin_memcpy(&coeff, routes+32*r+6+s, 4);
            score[at-1] += coeff;
        }
    }
    uint32_t count = 0;
    for (uint32_t i = 0; i < n && count < FORESEE; ++i) {
        uint32_t best = i;                              // of equals the one with the better rank, then that of the earlier row
        for (uint32_t k = i+1; k < n; ++k)
            if (score[k] > score[best]) best = k;
        const uint32_t eid = wanted[best];
        for (uint32_t k = best; k > i; --k) {
            wanted[k] = wanted[k-1];
            score[k] = score[k-1];
        }
        const uint32_t target = cache.leaves(bank, 0, cache.capacity), record = queue.line[0]+3*count;
        if (target == cache.capacity || !cache.valid(target) || record+1 == 0 || record+1 == Guess::THERE) break;
        const auto& expert = bank[eid];
        const auto& home = cache.slots[target];
        const uint32_t segment = expert.gate >> 24;
        queue.records[3*count] = {segment, (expert.gate & 0xffffffu) << 6, home.gate, 20};
        queue.records[3*count+1] = {segment, expert.up, home.up, 20};
        queue.records[3*count+2] = {segment, expert.down, home.down, 9};
        cache.expect(target, eid, record, dirty);
        ++count;
    }
    if (count) queue.send(3*count);
    cache.write(cache_addr, dirty);
    noc_async_write_barrier();
}
