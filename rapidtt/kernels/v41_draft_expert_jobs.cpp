#include "v41_line_buffer.hpp"

// The routes of the rows become jobs, one for each expert that some row asks for (draft_experts.py).
// Four words of the bank for each expert: the addresses of Gate, Up and Down, and their formats, Gate and Up in the bits
// 0-7 and Down in the bits 8-15 (2 = BFP2_B, 4 = BFP4_B). They go to the words 69 and 70 of a job. Word 71, the segment
// in host RAM, stays 0: every expert of the draft is in GDDR.
// Bit 16 of the format says that the other card computes the expert. Its slots have the same numbers on both cards, there
// is no job for it here, and the inverse map holds DRAFT_SPLIT + slot: a row of the other card in the sum (v41_draft_fold_io.cpp).
constexpr uint32_t remote_bit = 1u << 16;

namespace {
constexpr uint32_t batch = DRAFT_ROWS, experts = 128, top = 3, bank_words = DRAFT_BANK;
static_assert(batch >= 2 && batch <= 8 && bank_words == 4 && DRAFT_SPLIT == batch*top);

struct Route {
    uint32_t ids[top], coeff[top], bad, pad[25];
};
static_assert(sizeof(Route) == 128);

struct Job {
    uint32_t gate, up, down, first, n;
    uint32_t coeff[32], rows[32], formats[2], unused[3];
    uint32_t x, mid, y, count, pad[2];
};
static_assert(sizeof(Job) == 80*4);

inline void zero_job(Job* job) {
    auto* p = reinterpret_cast<uint32_t*>(job);
    for (uint32_t i = 0; i < 80; ++i) p[i] = 0;
}
}

void kernel_main() {
    if (graph_first()) return;
    auto* bank = route_buf();
    auto* routes = reinterpret_cast<Route*>(bank+experts*bank_words);
    auto* inverse = reinterpret_cast<uint32_t*>(routes+batch);
    auto* jobs = reinterpret_cast<Job*>(inverse+batch*16);
    noc_async_read(graph_mem(1, experts*4*bank_words).get_noc_addr(0), (uintptr_t)bank, experts*4*bank_words);
    for (uint32_t r = 0; r < batch; ++r)
        noc_async_read(graph_mem(0, sizeof(Route)).get_noc_addr(r), (uintptr_t)&routes[r], sizeof(Route));
    for (uint32_t i = 0; i < batch*16; ++i) inverse[i] = 0xffffffffu;
    // Zero only jobs[0] ahead of the barrier (covers count == 0 too); extra jobs zero on demand.
    zero_job(&jobs[0]);
    noc_async_read_barrier();

    const uint32_t arg_x = graph_arg(2);
    const uint32_t arg_mid = graph_arg(3);
    const uint32_t arg_y = graph_arg(4);

    // expert_router returns ascending IDs and coefficient bits. Merge only active
    // experts (<= 24 iterations instead of 128) in exact ascending ID order.
    uint32_t count = 0, next = 0, slots[batch] = {};
    uint32_t min_e = 0;
    while (true) {
        uint32_t e = experts;
        for (uint32_t r = 0; r < batch; ++r) {
            const uint32_t s = slots[r];
            if (routes[r].bad || s == top) continue;
            const uint32_t id = routes[r].ids[s];
            if (id >= min_e && id < e) e = id;
        }
        if (e == experts) break;
        min_e = e + 1;
        Job* job = nullptr;
        const bool remote = (bank[4*e+3] & remote_bit) != 0;
        for (uint32_t r = 0; r < batch; ++r) {
            const auto& route = routes[r];
            const uint32_t s = slots[r];
            if (route.bad || s == top || route.ids[s] != e) continue;
            if (remote) {
                inverse[16*r+slots[r]++] = DRAFT_SPLIT + next++;
                continue;
            }
            if (!job) {
                if (count) zero_job(&jobs[count]);
                job = &jobs[count++];
                job->gate = bank[bank_words*e];
                job->up = bank[bank_words*e+1];
                job->down = bank[bank_words*e+2];
                job->formats[0] = bank[4*e+3] & 0xffu;
                job->formats[1] = (bank[4*e+3] >> 8) & 0xffu;
                job->first = next;
                job->x = arg_x;
                job->mid = arg_mid;
                job->y = arg_y;
            }
            // Native EP holds the source rows in fixed lanes (up to 8 before word 13). Each
            // expert owns one independent compact window in the L1 middle.
            job->coeff[r] = route.coeff[s];
            job->coeff[8] |= 1u<<r;       // word 13: live X mask
            job->coeff[9] = job->first;   // 14: this window's first dense slot
            job->coeff[10] = job->n+1;    // 15: span
            jobs[0].coeff[8] |= 1u<<r;
            job->rows[job->n++] = r;
            inverse[16*r+slots[r]++] = next++;
        }
    }
    // Word 77 is live even when every route failed. Never replay an old count.
    jobs[0].count = count;
    const uint32_t write_jobs = count ? count : 1;
    const auto jobs_mem = graph_mem(5, sizeof(Job));
    for (uint32_t j = 0; j < write_jobs; ++j)
        noc_async_write((uintptr_t)&jobs[j], jobs_mem.get_noc_addr(j), sizeof(Job));
    const auto inv_mem = graph_mem(6, 64);
    for (uint32_t r = 0; r < batch; ++r)
        noc_async_write((uintptr_t)(inverse+16*r), inv_mem.get_noc_addr(r), 64);
    noc_async_write_barrier();
}
