#pragma once
// Attention to some positions of a long sequence (nn/lookup.py): what all of its kernels have to know. Every processor finds out by itself
// what it has to do in a step, from the table of the rows (nn/rows.py).
//
// The first program (nn_lookup_write_*): the cores of the line have the projections, and send each row to where it is needed. A core for
// every block of rows and KV head norms and turns the queries. Core 0 gets them and sends them all to all cores. A core for every quad of
// the step and KV head norms and turns K, and writes K and V to GDDR. Another one for every quad makes the keys of the index. If a row sees
// more than the budget, a few more make the queries for the index, which go to all cores, too.
//
// Then the index chooses (nn_lookup_choose_*): all cores score the keys, find out together which scores are the best of each row, and write
// the numbers of their groups to core r for row r.
//
// The last one (nn_lookup_look_*): all cores share the pieces of the lists that the rows attend to, then the sums over the parts that come
// out of them. The cores of the line that comes out put the gates on it.
//
// A chunk has programs of its own: nn_lookup_chunk.hpp.
//
//   quad    the positions 4i..4i+3 of a sequence, or four entries of a list. K and V of a quad and a KV head are a page in GDDR if `every`
//           is 4. If it is 1, those of every position are
namespace lookup {
constexpr uint32_t most = NN_MOST, line_rows = NN_LINE_ROWS;    // rows of a step, and of a tile of its lines
constexpr uint32_t kv = NN_KV, fans = NN_FANS, tiles = 8;       // KV heads that have queries here, and how many. 256 numbers are 8 tiles
constexpr uint32_t stored = NN_STORED;                          // KV heads: K and V of all of them are on every card
constexpr uint32_t heads = kv*fans, wide = 1+NN_GATE;           // wide: a query, or a query and its gate
constexpr uint32_t every = NN_EVERY, budget = NN_BUDGET, page = 4096;       // positions
constexpr uint32_t cores = NN_ALL;

// A tile of queries has `tall` rows, `span` for each of `share` rows of the step: one for every head, and none less than a vector has.
constexpr uint32_t tall = NN_TALL, span = fans < 4 ? 4 : fans, share = tall/span;
constexpr uint32_t blocks = (most+share-1)/share;

constexpr uint32_t record = every == 4 ? 1088 : 320;            // bytes
// A key of the index stands for a group of `every` positions. It has 128 numbers, 4 tiles. A page has the keys of 32 groups in BFP8.
constexpr uint32_t key_tiles = 4, key_page = key_tiles*1088, groups_in_page = page/every;
// Every row asks for groups with `asks` heads: as many rows of a tile with `iq_tall` rows, as in a tile of queries. If each row of the step
// weighs these heads in its own way, a tile with the weights is in front of the others: 32 bytes for a row, in BF16.
constexpr uint32_t asks = NN_ASKS, iq_tall = NN_IQ_TALL, iq_rows = iq_tall/asks, iq_blocks = (most+iq_rows-1)/iq_rows, shares = NN_SHARES;
static_assert(every == 4 || every == 1);
static_assert(budget%4 == 0);

// Where 16 numbers begin, the left or right half of a row, in a tile of so many rows. bytes: of the 16 numbers.
constexpr uint32_t half(uint32_t height, uint32_t row, uint32_t right, uint32_t bytes) {
    return ((row/16*2+right)*(height < 16 ? height : 16)+row%16)*bytes;
}

template <typename T> constexpr T least(T a, T b) { return a < b ? a : b; }
template <typename T> constexpr T greatest(T a, T b) { return a < b ? b : a; }

// Whether an index chooses what a row attends to, and how many positions that are, those since the last whole group included.
constexpr bool chosen(uint32_t position) { return (position+1)/every > budget/every; }
constexpr uint32_t sees(uint32_t position) { return chosen(position) ? budget+(position+1)%every : position+1; }

// The rows of the step: the first n of the table, whose address is the first argument that all cores get.
class Rows {
    volatile tt_l1_ptr uint32_t* const words;
    uint32_t field(uint32_t f, uint32_t r) const { return words[4+f*most+r]; }

public:
    const uint32_t n;
    Rows() : words((invalidate_l1_cache(), reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(0)))), n(words[0]) {}
    uint32_t position(uint32_t r) const { return field(1, r); }
    uint32_t turn(uint32_t r) const { return NN_TURNS ? field(4, r) : position(r); }        // the number that the rotation goes by
    uint32_t slot(uint32_t r) const { return field(2, r); }
    uint32_t first(uint32_t r) const { return field(3, r); }

    bool any_chosen() const {
        for (uint32_t r = 0; r < n; ++r)
            if (chosen(position(r))) return true;
        return false;
    }

    // f(q, begin, end) for every quad of the step: the rows begin..end-1 are in it. A row that stands before the start of its sequence
    // (nn/next.py: follow) is in none.
    template <typename F> void quads(F f) const {
        for (uint32_t r = 0, q = 0; r < n; ++q) {
            while (position(r) == 0xffffffff)
                if (++r == n) return;
            uint32_t end = r+1;
            while (end < n && first(end) != end && position(end)%4) ++end;
            f(q, r, end);
            r = end;
        }
    }
};
}  // namespace lookup
