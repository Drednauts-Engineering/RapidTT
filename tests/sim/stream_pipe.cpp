// One worker of the shared expert (Gate and Up, or Down) on the host: the real v41_weight_stream_io.cpp for both movers, a mock compute
// that consumes CB0/CB1/CB4 like v41_weight_stream_compute.cpp and folds every tile it sees, and an independent expectation of the DRAM
// outputs, built from the source rows and weight pages. With a multicast (v41_input_cast.hpp) the worker is the root or one of the
// peers, and a fiber stands for the others. Built per case with a generated header of defines and constants
// (test_v41_step_draft_rank.SharedPipe): -DCASE='"case.hpp"' -DKSTREAM='"/path/v41_weight_stream_io.cpp"' -I<kernels>.
#include CASE
#include "stream_mock.hpp"

#include "v41_stripes.hpp"
#include "v41_weight_stream_pages.hpp"
#include "v41_weight_stream_pipeline.hpp"
#include "v41_input_cast.hpp"

namespace s0 {
constexpr uint8_t noc_index = 0;
constexpr uint32_t CT[] = {0, BLOCKS, MODE, GROUPS};
#include KSTREAM
}
namespace s1 {
constexpr uint8_t noc_index = 1;
constexpr uint32_t CT[] = {1, BLOCKS, MODE, GROUPS};
#include KSTREAM
}

namespace {
constexpr uint32_t QUERY_MODE = 5, GROUPED_MODE = 1, SECOND_MODE = 2;
constexpr uint32_t XT = BLOCKS * 8;
constexpr uint32_t STRIDE = BLOCKS | 1u;
constexpr uint32_t TILE0 = M * 64;           // CB0 tile bytes
constexpr uint32_t TILEW = PITCH / 8;        // weight tile bytes
constexpr uint32_t FACE = M < 16 ? M : 16;
constexpr uint32_t PER_PAGE = MIDTILES_PER_PAGE;   // 0 without midtile
constexpr uint32_t TAKE = BURST;

uint32_t word(uint64_t i, uint64_t salt) { return uint32_t((i + salt) * 2654435761ull >> 3) ^ uint32_t(i * 40503ull); }

struct Layout { uint32_t w, up, x, y, joined, jobs; uint64_t total; } lay;

uint64_t fold(uint64_t acc, const uint8_t* act, const uint8_t* wt, uint32_t tile) {
    for (uint32_t i = 0; i < TILE0 / 4; ++i) {
        uint32_t v; std::memcpy(&v, act + 4 * i, 4);
        acc = acc * 0x9E3779B97F4A7C15ull + v + tile;
    }
    for (uint32_t i = 0; i < TILEW / 4; ++i) {
        uint32_t v; std::memcpy(&v, wt + 4 * i, 4);
        acc = acc * 0x9E3779B97F4A7C15ull + (v ^ 0x5bd1e995u) + 3 * tile;
    }
    return acc;
}
uint32_t v32(uint64_t acc, uint32_t r, uint32_t c) { return uint32_t(acc >> 11) ^ ((r * 977 + c * 131 + 17) * 2654435761u); }
uint16_t v16(uint64_t acc, uint32_t r, uint32_t c) { return uint16_t(v32(acc, r, c) >> 9) | 1; }  // never zero

// FP32 DST page offset of (r, c) as the writer reads it; BF16 tile offsets of (r, c).
uint32_t off32(uint32_t r, uint32_t c) { return ((r / 16) * 32 + r % 16) * 64 + (c >= 16 ? FACE * 64 : 0) + (c % 16) * 4; }
uint32_t off16(uint32_t r, uint32_t c) { return (c >= 16 ? M * 32 : 0) + r * 32 + (c % 16) * 2; }

// The CB0 image the compute must find: built from the source rows / pages, not from the kernel.
std::vector<uint8_t> expected_cb0() {
    std::vector<uint8_t> img(XT * TILE0, 0);
    for (uint32_t t = 0; t < XT; ++t) {
#if defined(MIDTILE_INPUT)
        const uint32_t p = t / PER_PAGE, at = (t % PER_PAGE) * TILE0;
        std::memcpy(&img[t * TILE0], &mock::dram[lay.x + p * XPAGE + at], TILE0);
#else
        for (uint32_t r = 0; r < ROWS; ++r) {
            const uint8_t* row = &mock::dram[lay.x + (r * GROUPS + GROUP) * XPAGE];
            if (M == 1) {
                std::memcpy(&img[t * TILE0], row + t * 64, 64);
            } else {
                for (uint32_t f = 0; f < 2; ++f)
                    std::memcpy(&img[t * TILE0 + f * (M * 32) + r * 32], row + t * 64 + f * 32, 32);
            }
        }
#endif
    }
    return img;
}

uint64_t expected_acc(uint32_t stripe, const std::vector<uint8_t>& cb0) {
    uint64_t acc = 0x1234;
    for (U which=0; which<1+(MODE==GROUPED_MODE);++which) for (uint32_t t = 0; t < XT; ++t) {
        const uint32_t page = stripe * STRIDE + t / 8;
        acc = fold(acc, &cb0[t * TILE0], &mock::dram[(which?lay.up:lay.w) + page * PITCH + (t % 8) * TILEW], t);
    }
    return acc;
}

void compute_body() {
    const uint32_t length = get_arg_val<uint32_t>(1);
    const uint32_t first = BF16_CB == 17 ? get_arg_val<uint32_t>(2) : 0;
    cb_wait_front(0, XT); if (MODE==GROUPED_MODE) {cb_wait_front(10,1); cb_pop_front(10,1);}
    const uint8_t* cb0 = reinterpret_cast<const uint8_t*>(uintptr_t(get_read_ptr(0)));
    for (uint32_t stripe = first; stripe < first + length; ++stripe) {
        uint64_t acc = 0x1234;
        for (U which=0; which<1+(MODE==GROUPED_MODE);++which) for (uint32_t b = 0; b < BLOCKS; b += TAKE) {
            cb_wait_front(1, TAKE * 8);
            cb_wait_front(4, TAKE * 8);
            const uint32_t at = get_read_ptr(1);
            assert(at == get_read_ptr(4));
            for (uint32_t k = 0; k < TAKE * 8; ++k)
                acc = fold(acc, cb0 + (b * 8 + k) * TILE0, reinterpret_cast<const uint8_t*>(uintptr_t(at)) + k * TILEW, b * 8 + k);
            cb_pop_front(1, TAKE * 8);
            cb_pop_front(4, TAKE * 8);
            mock::poison(at, TAKE * 8 * TILEW);
            mock::maybe_yield();
        }
        // Pack: FP32 DST page in CB16 (QUERY, SECOND) or a BF16 tile (GROUPED); QUERY also a BF16 copy in CB17.
        cb_reserve_back(16, 1);
        uint8_t* p16 = reinterpret_cast<uint8_t*>(uintptr_t(get_write_ptr(16)));
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t c = 0; c < 32; ++c) {
                if (MODE == GROUPED_MODE) { uint16_t v = v16(acc, r, c); std::memcpy(p16 + off16(r, c), &v, 2); }
                else { uint32_t v = v32(acc, r, c); std::memcpy(p16 + off32(r, c), &v, 4); }
            }
        if (BF16_CB == 17 && stripe < 40) {
            cb_reserve_back(17, 1);
            uint8_t* p17 = reinterpret_cast<uint8_t*>(uintptr_t(get_write_ptr(17)));
            for (uint32_t r = 0; r < M; ++r)
                for (uint32_t c = 0; c < 32; ++c) { uint16_t v = v16(acc, r, c); std::memcpy(p17 + off16(r, c), &v, 2); }
            cb_push_back(17, 1);
        }
        cb_push_back(16, 1);
        mock::maybe_yield();
    }
    cb_pop_front(0, XT);
}

const char* fault = nullptr;                 // the first thing that went wrong between the cores
void expect(bool cond, const char* what) { if (!cond && !fault) fault = what; }

#if RAPIDTT_CAST
// The others follow the protocol at random times and check what this worker sends them.
constexpr uint32_t CORES = RAPIDTT_CAST_W * RAPIDTT_CAST_H;
constexpr bool BY_ROWS = MODE == GROUPED_MODE;       // each core turns its slices of the rows into tiles
struct NoSlices {
    static constexpr uint32_t slice = 0;
    static uint32_t first(uint32_t) { return 0; }
    static uint32_t count(uint32_t) { return 0; }
};
using Tile = std::conditional_t<BY_ROWS, pcast::Slices<BLOCKS, M, CORES>, NoSlices>;
constexpr uint32_t LINES[] = {pcast::COUNT, pcast::GO, pcast::ONE, pcast::ARRIVE, pcast::READY};
uint32_t mailbox;
struct There { uint32_t announced, arrived; bool go, ready; std::vector<uint8_t> image; } there;

volatile uint32_t& flag(uint32_t line) {
    return *reinterpret_cast<volatile uint32_t*>(uintptr_t(mailbox + pcast::BASE + RAPIDTT_CAST_KIND*pcast::BLOCK + line));
}
uint32_t line_of(uint32_t address) { return address - uint32_t(uintptr_t(&flag(0))); }
void put(uint32_t line, uint32_t value) { flag(line) = value; ++mock::progress; mock::maybe_yield(); }
bool has_run(const std::vector<uint8_t>& cb0, uint32_t core) {
    const uint32_t lo = Tile::first(core)*Tile::slice, hi = lo + Tile::count(core)*Tile::slice;
    return std::equal(cb0.begin()+lo, cb0.begin()+hi, there.image.begin()+lo);
}
void write_here(const std::vector<uint8_t>& cb0, uint32_t at, uint32_t bytes) {
    std::memcpy(reinterpret_cast<void*>(uintptr_t(mock::cbs[0].base + at)), &cb0[at], bytes);
    ++mock::progress;
    mock::maybe_yield();
}

void meet(const std::vector<uint8_t>& cb0) {
    mailbox = mock::l1_alloc(512);
    std::memset(reinterpret_cast<void*>(uintptr_t(mailbox)), 0, 512);
    there = There{0, 0, false, false, std::vector<uint8_t>(cb0.size(), 0xee)};
    mock::arrive = [](uint32_t address, const std::vector<uint8_t>& data) {
        const uint32_t at = address - mock::cbs[0].base;
        if (at < there.image.size()) {
            expect(FIRST || there.go || !BY_ROWS, "the root sends before the peers may");
            std::copy(data.begin(), data.end(), there.image.begin()+at);
        } else {
            expect(!FIRST && data.size() == 4 && data[0] == 1, "a flag that is not 1, or not from the root");
            if (line_of(address) == pcast::GO) there.go = true;
            else if (line_of(address) == pcast::READY) there.ready = true;
            else expect(false, "a write to an unknown place");
        }
    };
    mock::increment = [](uint32_t address, uint32_t n) {
        expect(FIRST && n == 1, "only a peer counts at the root");
        if (line_of(address) == pcast::COUNT) there.announced += n;
        else if (line_of(address) == pcast::ARRIVE) there.arrived += n;
        else expect(false, "an increment of an unknown word");
    };
    mock::fibers[3].side = 3;
    mock::fibers[3].done = false;
    mock::fibers[3].body = [&cb0] {
        if (!FIRST) {                                               // this worker is the root
            if (mock::rng() % 2) put(pcast::COUNT, CORES-1);        // all peers wait already,
            else for (uint32_t core = 1; core < CORES; ++core) put(pcast::COUNT, core);         // or they come one by one
            if (BY_ROWS) {
                mock::wait([] { return there.go; });
                for (uint32_t core = 1; core < CORES; ++core) {
                    write_here(cb0, Tile::first(core)*Tile::slice, Tile::count(core)*Tile::slice);
                    put(pcast::ARRIVE, flag(pcast::ARRIVE) + 1);
                }
            }
            mock::wait([] { return there.ready; });
            expect(there.image == cb0, "READY before the whole image is at the peers");
        } else {
            mock::wait([] { return there.announced == 1; });
            if (BY_ROWS) {
                put(pcast::GO, 1);
                mock::wait([] { return there.arrived == 1; });
                expect(has_run(cb0, FIRST), "ARRIVE before the slices of this core are at the root");
            }
            for (uint32_t at = 0; at < cb0.size(); at += 8192) write_here(cb0, at, std::min<uint32_t>(8192, cb0.size()-at));
            put(pcast::READY, 1);
        }
    };
}
void part() {
    for (const uint32_t line : LINES) expect(flag(line) == 0, "a flag is left for the next program");
    expect(!FIRST || (there.announced == 1 && there.arrived == BY_ROWS), "a peer reports once");
}
#else
constexpr uint32_t mailbox = 0;
void meet(const std::vector<uint8_t>&) {}
void part() {}
#endif

void define_cbs() {
    for (const auto& c : CBS) {
        const uint32_t base = c.share == 0xff ? mock::l1_alloc(c.size) : mock::cbs[c.share].base;
        mock::define_cb(c.id, base, c.size, c.page);
    }
    // Weight and scratch regions start poisoned like any stale L1.
    for (const auto& c : CBS) if (c.share == 0xff) mock::poison(mock::cbs[c.id].base, c.size);
}

bool run(uint64_t seed, bool verbose) {
    mock::rng.seed(seed);
    static const uint32_t dens[] = {2, 3, 5, 9, 16, 30};
    mock::complete_den = dens[seed % 6];
    mock::progress = 0;
    for (auto& s : mock::sides) s = mock::Side{};
    for (auto& c : mock::cbs) c = mock::CB{};
    mock::l1_init();
    define_cbs();

    // ---- DRAM contents ------------------------------------------------------------------------
    const uint32_t wpages = (FIRST + LENGTH * RAPIDTT_WORKERS + 1) * STRIDE + 1;
    const uint32_t xbytes = X_PAGES * XPAGE;
    lay.w = 0x1000;
    lay.up = lay.w + wpages*PITCH; lay.x = (lay.up + wpages * PITCH + 63) & ~63u;
    lay.y = (lay.x + xbytes + 63) & ~63u;
    lay.joined = (lay.y + Y_BYTES + 63) & ~63u;
    lay.jobs = (lay.joined + JOINED_BYTES + 63) & ~63u;
    lay.total = lay.jobs + 4096;
    mock::dram.assign(lay.total, 0);
    for (uint64_t i = 0; i < 2*wpages * PITCH / 4; ++i) { uint32_t v = word(i, 11); std::memcpy(&mock::dram[lay.w + 4 * i], &v, 4); }
    for (uint64_t i = 0; i < xbytes / 4; ++i) { uint32_t v = word(i, 977); std::memcpy(&mock::dram[lay.x + 4 * i], &v, 4); }
    for (uint32_t i = 0; i < Y_BYTES; ++i) mock::dram[lay.y + i] = 0xa5;
    for (uint32_t i = 0; i < JOINED_BYTES; ++i) mock::dram[lay.joined + i] = 0x5a;
    uint32_t info[80] = {};
    info[0] = info[2] = lay.w; info[1]=lay.up; info[74]=info[75]=lay.x; info[MODE==1 ? 75 : 76]=lay.y;
    info[3] = 0;
    info[4] = ROWS;
    for (uint32_t r = 0; r < ROWS; ++r) info[37 + r] = r;
    std::memcpy(&mock::dram[lay.jobs], info, sizeof info);

    // ---- expected outputs -----------------------------------------------------------------------
    const auto cb0 = expected_cb0();
    std::vector<uint8_t> want_y(mock::dram.begin() + lay.y, mock::dram.begin() + lay.y + Y_BYTES);
    std::vector<uint8_t> want_j(mock::dram.begin() + lay.joined, mock::dram.begin() + lay.joined + JOINED_BYTES);
    for (uint32_t stripe = FIRST; stripe < RAPIDTT_STRIPES; stripe+=RAPIDTT_WORKERS) {
        const uint64_t acc = expected_acc(stripe, cb0);
        if (MODE == SECOND_MODE) {
            for (uint32_t r = 0; r < ROWS; ++r)
                for (uint32_t c = 0; c < 32; ++c) {
                    uint32_t v = v32(acc, r, c);
                    std::memcpy(&want_y[uint64_t(r) * YROW_BYTES + stripe * 128 + c * 4], &v, 4);
                }
        } else {
            if (MODE == QUERY_MODE)
                for (uint32_t r = 0; r < ROWS; ++r)
                    for (uint32_t c = 0; c < 32; ++c) {
                        uint32_t v = v32(acc, r, c);
                        std::memcpy(&want_j[uint64_t(r) * 34560 * 4 + (1024 + stripe) * 128 + c * 4], &v, 4);
                    }
            if (MODE == GROUPED_MODE || stripe < 40) {
#ifdef MIDTILE_OUT
                const uint32_t at = (stripe / PER_PAGE) * XPAGE_Y + (stripe % PER_PAGE) * TILE0;
                for (uint32_t r = 0; r < M; ++r)
                    for (uint32_t c = 0; c < 32; ++c) {
                        uint16_t v = r < ROWS ? v16(acc, r, c) : 0;
                        std::memcpy(&want_y[at + off16(r, c)], &v, 2);
                    }
#else
                for (uint32_t r = 0; r < ROWS; ++r)
                    for (uint32_t c = 0; c < 32; ++c) {
                        uint16_t v = v16(acc, r, c);
                        std::memcpy(&want_y[uint64_t(r) * YROW_Y + stripe * 64 + c * 2], &v, 2);
                    }
#endif
            }
        }
    }

    // ---- fibers ---------------------------------------------------------------------------------
    fault = nullptr;
    meet(cb0);
    uint32_t args[16] = {lay.x, lay.y, lay.jobs, FIRST, LENGTH, GROUP, 1, lay.joined, 0, mailbox, 0, FIRST};
    for (int i = 0; i < 2; ++i) {
        std::memcpy(mock::fibers[i].args, args, sizeof args);
        mock::fibers[i].side = i;
        mock::fibers[i].done = false;
    }
    mock::fibers[0].body = [] { s0::kernel_main(); };
    mock::fibers[1].body = [] { s1::kernel_main(); };
    mock::fibers[2].side = 2;
    mock::fibers[2].done = false;
    mock::fibers[2].args[0] = 1; mock::fibers[2].args[1] = LENGTH; mock::fibers[2].args[2] = FIRST;
    mock::fibers[2].body = compute_body;
    if (!mock::run_all()) {
        std::printf("  seed %llu: DEADLOCK/stall (cb received/acked: ", (unsigned long long)seed);
        for (uint32_t id : {0u, 1u, 4u, 16u, 17u}) std::printf("%u:%u/%u ", id, mock::cbs[id].received, mock::cbs[id].acked);
        std::printf(")\n");
        return false;
    }
    bool ok = true;
    auto check = [&](bool cond, const char* what) { if (!cond) { std::printf("  seed %llu: %s\n", (unsigned long long)seed, what); ok = false; } };
    for (auto& s : mock::sides) {
        check(s.reads.empty() && s.writes.empty(), "pending NoC operations at exit");
        check(s.sw_issued == s.hw_done, "software read counter != completed reads");
    }
    part();
    check(!fault, fault);
    check(std::equal(want_y.begin(), want_y.end(), mock::dram.begin() + lay.y), "output/middle buffer differs");
    check(std::equal(want_j.begin(), want_j.end(), mock::dram.begin() + lay.joined), "joined buffer differs");
    for (uint32_t id : {0u, 1u, 4u, 16u}) check(mock::cbs[id].received == mock::cbs[id].acked || id == 16, "CB not drained");
    if (verbose) std::printf("  seed %llu ok=%d reads %llu/%llu\n", (unsigned long long)seed, ok,
                             (unsigned long long)mock::sides[0].issued, (unsigned long long)mock::sides[1].issued);
    munmap(mock::l1, 1 << 20);
    return ok;
}
}  // namespace

int main(int argc, char** argv) {
    const int seeds = argc > 1 ? std::atoi(argv[1]) : 8;
    int bad = 0;
    for (int s = 0; s < seeds; ++s) if (!run(1000 + s, false)) ++bad;
    std::printf("%s: %d seeds, %d failed\n", CASE_NAME, seeds, bad);
    return bad ? 1 : 0;
}
