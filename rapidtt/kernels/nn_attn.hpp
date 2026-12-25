#pragma once
#include "nn_past.hpp"
// Plain attention of a step (nn/attention.py): which core computes what. All kernels on all cores derive it from the table of the
// rows (nn/rows.py), so nothing changes from step to step but that table.
//
// Every run of the step (rows of one sequence that follow each other) has a slab of the columns of cores. Its first core is the lead.
//
// Stacked: a tile has 32 pairs (head, row) one below the other, the rows of a head together, for the heads that share a KV head. So a single row
// fills half a tile with its 16 heads, and one product serves them all. A head has room for 1, 4, 8... rows: they stand in one tile, and there in
// their order, so that few packets bring them.
//
// Queries. Every stacked row of tiles has a home, a core that norms and turns it. A group of cores scores some of them against all positions that the
// run sees, and has a caster, which gets them from their homes and multicasts them. A run that is alone in its step has a caster for each group, in the
// first row of cores: its members are whole rows of cores. If there are more runs, the lead is the caster of all groups, as only its multicasts stay
// within the slab.
//
// Keys and values. The members of a group share the positions. The groups with the same KV heads are a set. Their members with the same positions
// stand below each other: a strip. The lowest one reads this part of the cache and multicasts it to the others, so that nothing is read twice. The
// lead norms and turns the keys of the new rows, gives them and their values to the last member of every group, and writes them to the cache.
//
// Results. An end adds up what all members of a group have found for a stacked row of tiles, divides by the weights, multiplies by the gates, and
// sends it to the line: all four tile columns of a head, or two, or one, if there are cores enough. Of a large group only the first members send
// something to the ends. Each of the others gives what it has to one before it, which adds its own.
//
// Homes and ends are the first cores behind the lead. They can be members, too.
//
// A run can be a block of drafts (NN_BLOCK): its rows see each other, whatever their order, and leave nothing in the cache.
namespace attn {
constexpr bool block = NN_BLOCK, gated = NN_GATED;
constexpr uint32_t heads = NN_HEADS, kv = NN_KV;            // on this card: of the queries, of keys and values
constexpr uint32_t share = heads/kv;                        // queries that read the same keys: 4, 8 or 16
constexpr uint32_t most = NN_MOST;                          // rows of the table
constexpr uint32_t across = NN_WIDE, down = NN_DOWN;        // the cores
constexpr uint32_t batch = 4;                               // rows of tiles of keys that are read and scored together
constexpr uint32_t room = 4;                                // batches that a member has room for
constexpr uint32_t numbers_most = NN_NUMBERS;               // stacked rows of tiles of a group
// Stacked rows of tiles that have the same home, at most: a run with nearly all rows can have a single column of cores.
constexpr uint32_t home_most = (kv*((share*most+31)/32)+down-2)/(down-1);
constexpr uint32_t part_tiles = 5;                          // what a member finds for a stacked row of tiles: four of values, one of weights
constexpr uint32_t parts_most = 80;                         // tiles that an end gets
constexpr uint32_t first_most = 22;                         // members of a group that send something to the ends
constexpr uint32_t gates_most = 4*home_most;                // tiles of gates and of results that an end has
constexpr uint32_t gives_most = 32;                         // tile columns of heads that a mover of an end sends to the line
static_assert(heads % kv == 0 && share % 4 == 0 && share <= 32);

constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_gate = 3;       // from the projections, in BF16
constexpr uint32_t cb_turn = 4;                             // cos and sin of the rows
constexpr uint32_t cb_turned = 5;                           // queries on their way to the caster
constexpr uint32_t cb_query = 6, cb_new = 7;                // normed and turned: the queries of a group; keys and values of the new rows in BFP8
constexpr uint32_t cb_old = 8;                              // keys and values from the cache
constexpr uint32_t cb_weight = 9, cb_sum = 10, cb_part = 11, cb_parts = 12;     // of the scan; a part to send, the parts that came
constexpr uint32_t cb_line = 13;                            // room for the movers
constexpr uint32_t cb_open = 14;                            // gates, after the sigmoid
constexpr uint32_t cb_factors = 15;                         // of a block: of the numbers of a query, for the lead of a key. All rows are the same
constexpr uint32_t cb_out = 16;                             // results. Both movers send them
constexpr uint32_t cb_normed = 17;                          // queries and keys of a block that have not turned yet
constexpr uint32_t cb_more = 20;                            // parts from another member

constexpr uint32_t sem_come = 0, sem_q = 1, sem_gate = 2, sem_turned = 3, sem_query = 4, sem_new = 5, sem_parts = 6, sem_more = 7;
constexpr uint32_t sem_there = 8;                           // batches that a strip has got from its reader
constexpr uint32_t sem_read = 9;                            // of a reader: batches that have come over NoC 0
constexpr uint32_t sem_free = 10;                           // of a reader, one for each place: how often a member was through with what was there

using past::Run, past::Table, past::Cache;

constexpr uint32_t up(uint32_t a, uint32_t b) { return (a+b-1)/b; }

// The run to whose slab core i belongs, if there is one with this number, and which of its cores it is
struct Seat {
    uint32_t run, core;
    Seat(uint32_t i, uint32_t runs) {
        const uint32_t wide = across/runs, x = i%across;
        run = x/wide;
        core = x%wide+wide*(i/across);
    }
};
// The number of core i of the slab of a run whose slab has `wide` columns
inline uint32_t core_of(uint32_t run, uint32_t wide, uint32_t i) { return across*(i/wide)+run*wide+i%wide; }

struct Stack {
    uint32_t log;                                           // a head has 1 << log places
    explicit Stack(uint32_t rows) : log(past::places(rows)) {}
    uint32_t tall() const { return ((share << log)+31) >> 5; }          // rows of tiles
    // Head h of those that share a KV head: its row of tiles, and its first place there
    uint32_t tile(uint32_t h) const { return h << log >> 5; }
    uint32_t place(uint32_t h) const { return h << log & 31; }
    // Row of tiles s: its first head, how many it has, and how many groups of four rows they take
    uint32_t head(uint32_t s) const { return s << (5-log); }
    uint32_t heads(uint32_t s) const {
        const uint32_t rest = share-head(s);
        return rest < 32u >> log ? rest : 32 >> log;
    }
    uint32_t groups(uint32_t s) const { return up(heads(s) << log, 4); }
};

// Something is dealt out to the cores 1.. of a slab, one piece after the other, and from core 1 on again.
struct Deal {
    uint32_t all, count;                                    // pieces, and cores that get any
    Deal(uint32_t all, uint32_t cores) : all(all), count(all < cores ? all : cores-1) {}
    uint32_t core(uint32_t i) const { return 1+(i < count ? i : i%count); }
    uint32_t place(uint32_t i) const { return i < count ? 0 : i/count; }                   // of piece i, among those that its core has
    uint32_t of(uint32_t core) const { return core && core <= count ? (all-core)/count+1 : 0; }           // how many a core has
    uint32_t piece(uint32_t core, uint32_t place) const { return core-1+place*count; }                    // and which
};

// Stacked row of tiles s of KV head v is number v*tall+s.
struct Homes : Deal {
    Stack stack;
    uint32_t tall;                                          // stacked rows of tiles of a KV head
    Homes(uint32_t rows, uint32_t cores) : Deal(kv*Stack(rows).tall(), cores), stack(rows), tall(stack.tall()) {}
};

// A piece is the result for one, two or four tile columns of a stacked row of tiles.
struct Ends : Deal {
    uint32_t log, columns;                                  // 1 << log. A division takes a processor 35 clocks
    static uint32_t wide(uint32_t stacked, uint32_t cores) { return 4*stacked < cores ? 0 : 2*stacked < cores ? 1 : 2; }
    explicit Ends(const Homes& homes, uint32_t cores) : Deal(homes.all << (2-wide(homes.all, cores)), cores), log(wide(homes.all, cores)), columns(1 << log) {}
    uint32_t result(uint32_t n, uint32_t column) const { return (4*n+column) >> log; }
    uint32_t stacked(uint32_t r) const { return r << log >> 2; }
    uint32_t column(uint32_t r) const { return r << log & 3; }
};

struct Plan {
    Stack stack;
    uint32_t tall;                                          // stacked rows of tiles of a KV head
    uint32_t wide;                                          // columns of the slab
    uint32_t from, to;                                      // rows of tiles in the cache that the run sees
    uint32_t every, each;                                   // KV heads of a group, stacked rows of tiles of each
    uint32_t sets, strip, span;                             // sets of groups; groups of a set, so members of a strip; strips of a set below each other
    uint32_t members, first;                                // of a group; those of them that send something to the ends
    bool alone;                                             // every group has a caster of its own

    // The last member scores the new rows, too. They count as a batch: so in a short text it has nothing else.
    static constexpr uint32_t extra = batch;

    Plan(const Run& run, uint32_t runs, uint32_t window, const Ends& ends) : stack(run.rows), tall(stack.tall()), wide(across/runs) {
        to = (run.start+31)/32;
        from = window && run.start >= window ? (run.start+1-window)/32 : 0;
        const uint32_t seen = to-from, below = down-1, limit_ = parts_most/((ends.columns+1)*ends.of(1));
        const uint32_t limit = limit_ < first_most ? limit_ : first_most;
        for (every = 1, sets = kv; sets > below; every *= 2) sets = up(sets, 2);
        // In 20 ns: what it takes to begin with a batch, and then for each of its rows of tiles; until the queries are there; to pass on what a member
        // has found; what it takes all cards' runs to read all that they see.
        const uint32_t begin = 12, tile = stack.groups(0) > 4 ? 11 : 8, queries = 200, pass = 90, read = 40+runs*kv*seen;
        uint32_t least = ~0u;
        for (uint32_t e = 1; e <= tall && every*e <= numbers_most; e *= 2) {
            const uint32_t numbers = every*e, s = tall/e, above = below/(s*sets);
            uint32_t m = up(seen+extra, batch);
            if (m > above*wide) m = above*wide;
            while (m) {
                const uint32_t mine = up(seen+extra, m), rest = mine%batch;
                const uint32_t scan = numbers*(mine/batch*(begin+batch*tile)+(rest ? begin+rest*tile : 0));
                uint32_t cost = (queries+scan > read ? queries+scan : read)+scan/8;
                for (uint32_t row = (m-1)/limit; row; row = (row-1)/(numbers_most/numbers)) cost += pass+10*numbers;
                if (cost < least) least = cost, each = e, strip = s, span = above, members = m;
                if (m <= limit) break;
                m = limit;                                  // or only as many as the ends can take
            }
        }
        first = members < limit ? members : limit;
        alone = runs == 1 && sets*strip < wide;
    }
    uint32_t numbers() const { return every*each; }
    uint32_t groups() const { return sets*strip; }
    // Of stacked row of tiles s of KV head v: its group, and its number there
    uint32_t group(uint32_t v, uint32_t s) const { return v/every*strip+s/each; }
    uint32_t number(uint32_t v, uint32_t s) const { return v%every*each+s%each; }
    uint32_t core(uint32_t group, uint32_t member) const {
        return (1+(group/strip*span+member/wide)*strip+group%strip)*wide+member%wide;
    }
    uint32_t caster(uint32_t group) const { return alone ? 1+group : 0; }
    // The caster of a group is the only home of its queries.
    bool straight() const { return alone && numbers() == 1; }
    uint32_t rows() const { return up(members, wide); }     // of strips of a set that have members
};

// What a core of a slab does, if it is a member.
struct Part {
    bool works = false;
    uint32_t group = 0, member = 0;
    uint32_t head = 0, row = 0;                             // the first KV head, the first stacked row of tiles
    uint32_t from = 0, to = 0;                              // rows of tiles in the cache
    uint32_t upper = 0, lower = 0;                          // the ends of its strip: cores of the slab
    // The members stand in rows of p.first. What those of row n > 0 have goes to the member above them in row (n-1)/fan, to its place (n-1)%fan.
    uint32_t fan = 0, more = 0;                             // places for others, and how many of them give it something
    bool newest = false;                                    // also scores the rows of the step
    Part(const Plan& p, uint32_t core) {
        const uint32_t x = core%p.wide, y = core/p.wide;
        if (!y) return;
        const uint32_t above = (y-1)/p.strip, s = (y-1)%p.strip, set = above/p.span;
        member = above%p.span*p.wide+x;
        if (set >= p.sets || member >= p.members) return;
        works = true;
        group = set*p.strip+s;
        head = set*p.every, row = s*p.each;
        const uint32_t seen = p.to-p.from, all = seen+(p.members > 1)*p.extra;
        from = all*member/p.members, to = all*(member+1)/p.members;
        from = p.from+(from < seen ? from : seen), to = p.from+(to < seen ? to : seen);
        upper = core-s*p.wide, lower = upper+(p.strip-1)*p.wide;
        fan = numbers_most/p.numbers();
        more = 0;
        for (uint32_t row = member/p.first*fan+1; more < fan && row*p.first+member%p.first < p.members; ++row) ++more;
        newest = member+1 == p.members;
    }
};
}  // namespace attn
