// The reduction of the expert results (v41_chunk_expert_partial) on the host: both halves of the real v41_chunk_expert_partial_io.cpp as fibers over one L1, a stand-in for
// the compute kernel that folds the operands in the order in which it finds them, and an expectation that is built from the tensors alone.
// Built by tests/test_v41_dram_endpoints.py with the defines of the program and -DKERNEL='"/path/v41_chunk_expert_partial_io.cpp"'.
#define ARG_PAGE_OF(n) 0
#include "stream_mock.hpp"

#define GRAPH_SIDE 0
#include "v41_chunk_io_fence.hpp"
#include "v41_chunk_expert_partial.hpp"
#include "v41_expert_fold.hpp"
#undef GRAPH_SIDE

namespace s0 {
constexpr uint8_t noc_index = 0;
#define GRAPH_SIDE 0
#include KERNEL
#undef GRAPH_SIDE
}
namespace s1 {
constexpr uint8_t noc_index = 1;
#define GRAPH_SIDE 1
#include KERNEL
#undef GRAPH_SIDE
}

namespace {
using namespace expert_fold;
constexpr uint32_t rows = 64, workers = 25, tasks = rows * strips, rank = 1;
constexpr uint32_t frame_pages = 1 + 320 * slots, y_pages = rows * slots, row_bytes = width * 4, tile = 4096;
enum Tensor { route, map0, packet, y0, reply, out, tensors };
constexpr uint32_t size_of[tensors] = {rows * 128, rows * 64, rows / 32 * frame_pages * pitch, y_pages * row_bytes,
                                       rows * row_bytes, rows * row_bytes};
uint32_t at[tensors];

struct Row { bool bad; std::vector<uint32_t> terms; } plan[rows];       // terms: DRAM addresses in the order of the sum

uint32_t* words(uint32_t address) { return reinterpret_cast<uint32_t*>(&mock::dram[address]); }

// Every row has its own mix of experts of the other host, computed here and received. Some rows are invalid or not used.
void fill() {
    uint32_t end = 64;
    for (uint32_t t = 0; t < tensors; ++t) { at[t] = end; end = (end + size_of[t] + 63) & ~63u; }
    mock::dram.assign(end, 0);
    for (uint32_t i = at[packet] / 4; i < end / 4; ++i) words(0)[i] = (i * 2654435761u) ^ (i >> 9);
    for (uint32_t r = 0; r < rows; ++r) {
        uint32_t* id = words(at[route] + r * 128), * own = words(at[map0] + r * 64);
        const uint32_t frame = at[packet] + (r >> 5) * frame_pages * pitch;
        uint32_t* received = words(frame + (r & 31) * 64);
        std::fill_n(own, 16, missing);
        std::fill_n(received, 16, missing);
        const bool unused = r % 16 == 5;
        plan[r] = {r % 16 == 9, {}};
        for (uint32_t s = 0; s < slots; ++s) {
            const uint32_t kind = mock::rng() % 3;
            id[s] = (mock::rng() % 192) * 2 + (kind ? rank : 1 - rank);
            if (kind == 1) {
                own[s] = mock::rng() % 192;
                own[6 + s] = mock::rng() % y_pages;
                plan[r].terms.push_back(at[y0] + own[6 + s] * row_bytes);
            } else if (kind == 2) {
                received[s] = mock::rng() % 192;
                plan[r].terms.push_back(frame + pitch + ((r & 31) * slots + s) * row_bytes);
            }
        }
        id[12] = plan[r].bad;
        id[13] = unused;
        if (unused) plan[r].terms.clear();
        if (owner && plan[r].terms.size() < slots) plan[r].terms.push_back(at[reply] + r * row_bytes);
    }
}

template <class Term>
uint32_t fold(uint32_t count, Term term) {
    uint32_t acc = count;
    for (uint32_t j = 0; count != missing && j < count; ++j) acc = (acc ^ term(j)) * 2654435761u + (acc >> 7);
    return acc;
}

void compute() {
    for (uint32_t t = get_arg_val<uint32_t>(0); t; --t) {
        cb_wait_front(0, tiles);
        const auto* in = reinterpret_cast<const uint32_t*>(uintptr_t(get_read_ptr(0)));
        const uint32_t count = in[meta_at];
        assert(count == missing || count <= slots + 1);
        uint32_t sum[lanes];
        for (uint32_t i = 0; i < lanes; ++i) sum[i] = fold(count, [&](uint32_t j) { return in[j * lanes + i]; });
        mock::poison(get_read_ptr(0), slots * bytes);
        cb_pop_front(0, tiles);
        cb_reserve_back(16, 1);
        std::memcpy(reinterpret_cast<void*>(uintptr_t(get_write_ptr(16))), sum, bytes);
        cb_push_back(16, 1);
        mock::maybe_yield();
    }
}

bool run(uint64_t seed) {
    mock::rng.seed(seed);
    constexpr uint32_t slowness[] = {2, 5, 16, 40};
    mock::complete_den = slowness[seed % 4];
    fill();
    uint64_t reads[2] = {};
    for (uint32_t w = 0; w < workers; ++w) {
        for (auto& s : mock::sides) s = {};
        for (auto& c : mock::cbs) c = {};
        mock::l1_init();
        mock::define_cb(0, mock::l1_alloc(tile * 8), tile * 8, tile);
        mock::define_cb(16, mock::l1_alloc(tile * 2), tile * 2, tile);
        std::vector<uint32_t> args = {w, workers, tasks, at[route], at[map0], at[packet], at[y0]};
        if (owner) args.push_back(at[reply]);
        args.insert(args.end(), {at[out], rank});
        for (int i = 0; i < 3; ++i) {
            mock::fibers[i].side = i;
            mock::fibers[i].done = false;
            std::copy(args.begin(), args.end(), mock::fibers[i].args);
        }
        mock::fibers[2].args[0] = (tasks + workers - 1 - w) / workers;
        mock::fibers[0].body = [] { s0::kernel_main(); };
        mock::fibers[1].body = [] { s1::kernel_main(); };
        mock::fibers[2].body = compute;
        const bool ended = mock::run_all();
        munmap(mock::l1, 1 << 20);
        for (int i = 0; i < 2; ++i) {
            const auto& s = mock::sides[i];
            if (!ended || !s.reads.empty() || !s.writes.empty()) return std::printf("worker %u hangs or leaves transfers open\n", w), false;
            reads[i] += s.issued;
        }
    }
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t i = 0; i < width; ++i) {
            const auto& p = plan[r];
            const uint32_t want = fold(p.bad ? missing : p.terms.size(), [&](uint32_t j) { return words(p.terms[j])[i]; });
            if (words(at[out] + r * row_bytes)[i] != want) return std::printf("row %u, lane %u: wrong operands\n", r, i), false;
        }
    std::printf("seed %u: %u reads on NoC 0, %u on NoC 1\n", unsigned(seed), unsigned(reads[0]), unsigned(reads[1]));
    return reads[1] > 0;
}
}  // namespace

int main() {
    for (uint64_t seed = 0; seed < 8; ++seed) if (!run(seed)) return 1;
}
