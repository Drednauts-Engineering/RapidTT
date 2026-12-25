#pragma once
#include "nn_past.hpp"
// Plain attention of a chunk (nn/attention.py): one long run of rows against all positions that they see. Which core computes what. All kernels on
// all cores derive it from the table of the chunk (nn/rows.py), so nothing changes from chunk to chunk but that table.
//
// A KV head has a part of the cores, some whole rows of them. The first one, in the upper left corner, is the source: it reads keys and values from
// the cache, a batch of 512 positions at a time, and sends them to all cores of the part. There a batch has one of three places until all of them
// are through with it.
//
// The other cores share the units. A unit is 32 rows of one head, from the projections to what the next matrix gets. Its queries get their norm,
// and in some layers they turn by their positions. Then for every batch it adds weights x values and the weights to its sums. At the end the one is
// divided by the other, and multiplied with the sigmoid of the gates. Nobody looks for the largest score before: queries and keys have a norm, so the
// weights are powers of 2 between 2^-63 and 2^63, and sums in FP32 can hold them all.
//
// The units are dealt out like cards, those with the last rows first, because these see most: one round from left to right, the next one back. If queries
// turn, the first rounds deal out hands of four or two heads of the same rows: 16 KB of angles do for all of them, and more would fill the NoC. So
// each core has rows from the whole chunk and about the same work, also where a text begins or a window ends. If only a few are left for the last
// round, several workers share each of these: they take turns with the batches, and the first of them, the owner, adds up what all have found.
namespace long_run {
constexpr uint32_t heads = NN_HEADS, kv = NN_KV, share = heads/kv;      // on this card: of queries, of keys and values
constexpr uint32_t tall = NN_TALL;                          // rows of tiles of the tensors
constexpr uint32_t part = NN_WIDE*(NN_DOWN/kv);             // cores of a KV head
constexpr uint32_t workers = part-1;
constexpr uint32_t batch = 16;                              // rows of tiles of keys and values that go together
constexpr uint32_t places = 3;                              // for batches, on every core
constexpr uint32_t together = 4;                            // rows of tiles of keys that are scored at a time
constexpr uint32_t window = NN_WINDOW/32;                   // 0: none. Else a row sees this row of tiles and so many before it
constexpr uint32_t sums = 5;                                // tiles of a unit: four of values, one of weights
constexpr uint32_t ways_most = 4;                           // workers that share a unit
constexpr bool turns = NN_TURNED;                           // queries turn
constexpr uint32_t ahead = 8, turns_ahead = 2;              // units whose queries have room before they are normed; rows of tiles whose angles have
constexpr uint32_t bfp8 = 1088, fp32 = 4096, of_x = NN_BYTES_X;         // bytes of a tile, and of one of the projections
static_assert(kv && kv <= NN_DOWN && heads%kv == 0 && NN_WINDOW%32 == 0);

constexpr uint32_t cb_query = 0;                            // of the units of this core, in BFP8
constexpr uint32_t cb_old = 1;                              // batches in BFP8: keys column by column, 16 tiles in each, then values row by row
constexpr uint32_t cb_weight = 2, cb_sum = 3;               // weights of two units for a batch in BFP8; the sums of all units in FP32
constexpr uint32_t cb_ready = 4;                            // the packer has written all sums of a unit
constexpr uint32_t cb_x = 5, cb_gate = 6;                   // of the projections: queries and gates of the next units, as they come
constexpr uint32_t cb_turn = 7, cb_normed = 8;              // in FP32: cos and sin of the rows of a unit, two tiles of each; queries before they turn
constexpr uint32_t cb_share = 9;                            // the packer has written what this worker has found for a unit of another one
constexpr uint32_t cb_shares = 10;                          // of an owner: what the others have found, in FP32
constexpr uint32_t cb_out = 16;                             // what a unit gives, four tiles in BFP8: that takes half of the current of the FPU in the
                                                            // next product, and BF16 wins nothing

constexpr uint32_t sem_there = 0;                           // of the workers: batches that have come
constexpr uint32_t sem_free = 1;                            // of the source, one for each place: how often a worker was through with what was there
constexpr uint32_t sem_shares = 4;                          // of an owner: so many others have sent what they have found

constexpr uint32_t up(uint32_t a, uint32_t b) { return (a+b-1)/b; }

// All in rows of tiles
struct Chunk {
    uint32_t slot, start, tiles;                            // its first one in the text, and how many it has
    uint32_t from, seen, batches;                           // the first one in the cache that it sees, and how many
    explicit Chunk(uint32_t table) {
        const auto w = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(table);
        slot = w[2], start = w[3]/32, tiles = up(w[0], 32);
        from = window && start > window ? start-window : 0;
        seen = start+tiles-from;
        batches = up(seen, batch);
    }
    // What row t of the chunk sees, counted from `from` on: from the first one to its own. Is the first one cut, as it is a window away?
    bool cut(uint32_t t) const { return window && start+t >= window; }
    uint32_t first(uint32_t t) const { return cut(t) ? start+t-window-from : 0; }
    uint32_t own(uint32_t t) const { return start+t-from; }
};

// The last round: so many units are left for it, each for so many workers. A unit has batches for all of them: the first row of the chunk sees least.
struct Last {
    uint32_t round, units, ways;
    explicit Last(const Chunk& c) : round(up(share*c.tiles, workers)-1), units(share*c.tiles-round*workers), ways(workers/units) {
        const uint32_t batches = (c.own(0)-c.first(0))/batch+1;
        if (ways > ways_most) ways = ways_most;
        if (ways > batches) ways = batches;
    }
    uint32_t busy() const { return round ? workers : units*ways; }          // workers that have any unit
    // The worker at a place of this round, and the place of a worker
    uint32_t place(uint32_t worker) const { return round%2 ? workers-1-worker : worker; }
};

// The units of a worker of a part, number 0.. of them: first those that see least.
struct Units {
    uint32_t worker, tiles;
    Last last;
    uint32_t count, turn = 0, ways = 1;                     // of number 0: this one is number `turn` of so many workers that share it
    uint32_t hand = 0, dealt = 0;                           // of the units that it got first `dealt` came in hands of 1 << hand
    Units(uint32_t worker, const Chunk& c) : worker(worker), tiles(c.tiles), last(c), count(last.round) {
        if (const uint32_t place = last.place(worker); place < last.units*last.ways) ++count, turn = place/last.units, ways = last.ways;
        // An even number of rounds: the second one makes up for it that some workers have later rows than others in the first
        if (turns)
            for (hand = 2; hand; --hand)
                if (dealt = (last.round >> hand & ~1u) << hand; dealt) break;
    }
    // The i-th unit that it got
    uint32_t number(uint32_t i) const {
        if (i < dealt) {
            const uint32_t round = i >> hand;
            return ((round*workers+(round%2 ? workers-1-worker : worker)) << hand)+(i & ((1 << hand)-1));
        }
        return i*workers+(i == last.round ? last.place(worker)%last.units : i%2 ? workers-1-worker : worker);
    }
    bool guest() const { return turn; }                     // number 0 belongs to another worker
    uint32_t owner() const { return last.place(last.place(worker)%last.units); }
    bool sees(uint32_t u, uint32_t batches) const { return u || batches%ways == turn; }          // batch so many from the first one of the unit on
    uint32_t head(uint32_t u) const { return number(count-1-u)%share; }
    uint32_t row(uint32_t u) const { return tiles-1-number(count-1-u)/share; }
    bool again(uint32_t u) const { return u && u < count && row(u) == row(u-1); }                // the same rows as before, with the same angles
    static constexpr uint32_t most = up(share*tall, workers);
};
}  // namespace long_run
