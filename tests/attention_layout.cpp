// Who computes what in nn/attention.py, asked of the headers that its kernels share, for all cores and many steps and chunks: is everything done, and
// nothing twice? For tests/test_nn_layout.py, which compiles this with the constants of a kernel. With NN_TALL it is about chunks.
#define tt_l1_ptr
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <utility>
#ifdef NN_TALL
#include <sys/mman.h>
#include "nn_attn_long.hpp"
#else
#include "nn_attn.hpp"
#endif

static uint32_t rows, runs = 1, start, reach, cases;
#define CHECK(...) do { if (!(__VA_ARGS__)) { printf("line %d: %s: %u runs of %u rows at %u, window %u\n", __LINE__, #__VA_ARGS__, runs, rows, start, reach); \
                                              exit(1); } } while (0)
using Pair = std::pair<uint32_t, uint32_t>;

#ifdef NN_TALL
using namespace long_run;

static void check(const Chunk& c) {
    std::map<Pair, std::set<uint32_t>> seen;                // of every unit: the batches that somebody has scored
    uint32_t busy = 0, guests = 0, shares = 0;
    for (uint32_t worker = 0; worker < workers; ++worker) {
        const Units units(worker, c);
        busy += units.count > 0;
        CHECK(units.count <= Units::most);
        for (uint32_t u = 0; u < units.count; ++u) {
            const uint32_t t = units.row(u), first = c.first(t)/batch, last = c.own(t)/batch;
            CHECK(t < c.tiles && units.head(u) < share && (!u || t >= units.row(u-1)));
            for (uint32_t j = first; j <= last; ++j)
                if (units.sees(u, j-first)) CHECK(seen[{t, units.head(u)}].insert(j).second);
        }
        if (units.count && units.guest()) {
            const Units owner(units.owner(), c);
            CHECK(!owner.guest() && owner.ways == units.ways && owner.row(0) == units.row(0) && owner.head(0) == units.head(0));
            ++guests;
        } else if (units.count) shares += units.ways-1;
    }
    CHECK(busy == Last(c).busy() && guests == shares && seen.size() == share*c.tiles);
    for (auto& [unit, batches] : seen) CHECK(batches.size() == c.own(unit.first)/batch-c.first(unit.first)/batch+1);
    ++cases;
}

int main() {
    const auto words = static_cast<uint32_t*>(mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0));
    reach = NN_WINDOW;
    for (uint32_t tiles = 1; tiles <= tall; ++tiles)
        for (uint32_t s : {0, 32, 480, 512, 1024, 2016, 2048, 2080, 5760, 128000}) {
            words[0] = rows = 32*tiles-tiles%32, words[3] = start = s;
            check(Chunk(uint32_t(reinterpret_cast<uintptr_t>(words))));
        }
    printf("%u\n", cases);
}
#else
using namespace attn;

// Each piece is on one core and in one place of it.
static void check(const Deal& deal, uint32_t cores) {
    std::set<Pair> places;
    for (uint32_t i = 0; i < deal.all; ++i) {
        const uint32_t core = deal.core(i), place = deal.place(i);
        CHECK(core && core < cores && place < deal.of(core) && deal.piece(core, place) == i && places.insert({core, place}).second);
    }
}

static void check() {
    const uint32_t wide = across/runs, cores = wide*down;
    const Homes homes(rows, cores);
    const Ends ends(homes, cores);
    const Plan p(Run{0, rows, start, 0}, runs, reach, ends);
    check(homes, cores);
    check(ends, cores);
    CHECK(homes.of(1) <= home_most && ends.of(1)*p.first*(ends.columns+1) <= parts_most && ends.of(1)*ends.columns <= gates_most);
    CHECK(p.each*p.strip == p.tall && p.every*p.sets == kv && p.numbers() <= numbers_most);
    CHECK(p.groups()*(p.strip > 1 ? p.rows() : 1) < down);
    for (uint32_t core = 1; core < cores; ++core) {
        uint32_t gives = 0;                                 // of the first mover
        for (uint32_t i = 0; i < ends.of(core); ++i) gives += up(homes.stack.heads(ends.stacked(ends.piece(core, i))%homes.tall), 2)*ends.columns;
        CHECK(gives <= gives_most);
    }
    // Every stacked row of tiles meets each row of tiles that it sees, and the new rows
    std::map<Pair, uint32_t> met;
    uint32_t members = 0;
    for (uint32_t core = 0; core < cores; ++core) {
        const Part me(p, core);
        if (!me.works) continue;
        ++members;
        CHECK(core && p.core(me.group, me.member) == core && me.upper%wide == core%wide && me.lower-me.upper == (p.strip-1)*wide);
        const Part reader(p, me.lower);
        CHECK(reader.works && reader.head == me.head && reader.from == me.from && reader.to == me.to && reader.newest == me.newest);
        for (uint32_t i = 0; i < p.numbers(); ++i) {
            const uint32_t v = me.head+i/p.each, s = me.row+i%p.each;
            CHECK(p.group(v, s) == me.group && p.number(v, s) == i);
            for (uint32_t t = me.from; t < me.to; ++t) ++met[{v*p.tall+s, t}];
            if (me.newest) ++met[{v*p.tall+s, ~0u}];
        }
        // What the members behind the first ones have goes on, and into places of its own.
        uint32_t come = 0;
        for (uint32_t other = p.first; other < p.members; ++other)
            if (const uint32_t row = other/p.first-1; row/me.fan*p.first+other%p.first == me.member) CHECK(row%me.fan == come++);
        CHECK(come == me.more);
    }
    CHECK(members == p.groups()*p.members && met.size() == homes.all*(p.to-p.from+1));
    for (auto& [at, times] : met) CHECK(times == 1);
    for (uint32_t i = 0; i < homes.all && p.straight(); ++i) CHECK(homes.core(i) == p.caster(p.group(i/p.tall, i%p.tall)));
    ++cases;
}

int main() {
    for (runs = 1; runs <= 8 && runs <= most; ++runs)
        for (uint32_t n : {1, 2, 3, 4, 5, 8, 16, 17, 25, 32})
            for (uint32_t s : {0, 1, 31, 640, 2047, 2048, 2049, 4000, 32000, 1048000})
                for (uint32_t w : {0, 2048})
                    if (n+runs-1 <= most) {
                        rows = n, start = s, reach = w;
                        check();
                    }
    printf("%u\n", cases);
}
#endif
