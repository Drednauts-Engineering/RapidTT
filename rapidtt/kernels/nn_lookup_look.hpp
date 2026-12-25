#pragma once
#include "nn_lookup_records.hpp"

// The last program of a step of nn/lookup.py: what its kernels have in common.
//
//   list    the positions that a row attends to. The rows of a run that see all positions have one in common, as long as that of the last
//   piece   some quads of a list, for one KV head. A core attends to a piece at a time, for all rows of the list
//   part    what a row gets from a piece. For every head: the largest logit, the sum of the weights relative to it, and that of V
//
// The sums over parts are rounded. So how a list is cut, and in which order its parts are added up, must not depend on who else is in the step, or on
// how many rows somebody has there: nobody would get the same answer twice. It depends on nothing but what a row sees.
namespace lookup {
// A piece has up to `chunks` times 32 positions, tiles of K and V below each other. A list has up to `parts` pieces. For a core that adds up parts each
// one is a tenth of the time that a core needs to read 32 positions.
constexpr uint32_t chunks = NN_CHUNKS, parts = NN_PARTS;
constexpr uint32_t size_of(uint32_t quads) { return 8*greatest<uint32_t>(1, (quads+8*parts-1)/(8*parts)); }        // quads of a piece: whole tiles
static_assert(size_of(budget/4+1) <= 8*chunks);
// The parts of a row, KV head and tile of columns wait in `room` tiles: first the sums of V, `stack` parts in a tile, then the logits and
// weights, twice as many in a tile, those of the second half on the right.
constexpr uint32_t stack = 32/span, deep = (parts+stack-1)/stack, room = deep+(deep+1)/2;

constexpr uint32_t each = NN_OUT_EACH, columns = heads*tiles;       // tiles on a core of the line that comes out, and in all
constexpr uint32_t pairs = (most*kv*tiles+cores-1)/cores;           // sums that a core makes over parts

constexpr uint32_t cb_queries = 0;                          // of all rows: tile (block*kv + v)*8 + t
constexpr uint32_t cb_keys = 1, cb_values = 2;              // tile chunk*8 + t of a piece
constexpr uint32_t cb_weights = 3;                          // a tile for 32 positions
constexpr uint32_t cb_parts = 4, cb_rows = 5;               // from other cores
constexpr uint32_t cb_gates = 6;
constexpr uint32_t cb_scratch = 7;                          // and 8, one for each data movement kernel
constexpr uint32_t cb_tops = 16, cb_sums = 17;              // parts for a tile of queries: logits and weights, sums of V
constexpr uint32_t cb_total = 18, cb_out = 19;
constexpr uint32_t sem_parts = 0, sem_rows = 1, sem_records = 2;  // one per mover for records another core reads

struct List {
    uint8_t first, count;           // rows
    uint16_t size, quads, pieces, before;       // size: of a piece. before: pieces of the lists in front of it. All for one KV head
};

struct Piece {
    uint32_t list, v, part, from, to;       // KV head, number among the pieces of the list, quads
    uint32_t records(uint32_t position) const {
        return least(to*(4/every), (sees(position)+every-1)/every)-from*(4/every);
    }
    uint32_t chunks() const { return (to-from+7)/8; }
};

struct Plan {
    uint32_t lists = 0, pieces = 0, copies = 1;
    List list[most];
    uint8_t of[most];               // the list of a row

    Plan(const Rows& rows, uint32_t me) {
        for (uint32_t r = 0; r < rows.n; ++r) {
            const uint32_t position = rows.position(r), quads = (sees(position)+3)/4, size = size_of(quads);
            if (rows.first(r) == r || chosen(position) || list[lists-1].size != size) list[lists++] = {uint8_t(r), 0, uint16_t(size), 0, 0, 0};
            List& l = list[lists-1];
            ++l.count, l.quads = quads, of[r] = lists-1;
        }
        for (uint32_t i = 0; i < lists; ++i) {
            list[i].before = pieces;
            pieces += list[i].pieces = (list[i].quads+list[i].size-1)/list[i].size;
        }
        // A short draft: the same pieces for all rows. Spare cores can take some blocks of queries, without reading K,V again.
        // Cores of a set work on the same piece, each with its own rows. All keep the length of the LAST row for the records.
        if constexpr (every == 4 && most >= 4 && blocks > 1) {
            if (lists == 1 && rows.n >= 4 && rows.n <= 8 && rows.n > share && list[0].size == 8 && 2*kv*pieces <= cores) {
                const uint32_t n = (rows.n+share-1)/share;
                copies = least(n, cores/(kv*pieces));
                const uint32_t i = me%copies, first = i*n/copies*share;
                list[0].first = first, list[0].count = least(rows.n, (i+1)*n/copies*share)-first;
            }
        }
    }

    // Core i has the pieces (including copies) begin(i)..begin(i+1)-1.
    uint32_t begin(uint32_t core) const { return copies == 1 ? core*kv*pieces/cores : least(core, copies*kv*pieces); }
    Piece piece(uint32_t i) const {
        if (copies > 1) i /= copies;
        uint32_t l = 0;
        while (i >= kv*(list[l].before+list[l].pieces)) ++l;
        i -= kv*list[l].before;
        const uint32_t n = list[l].pieces, p = i%n, size = list[l].size;
        return {l, i/n, p, p*size, least<uint32_t>((p+1)*size, list[l].quads)};
    }

    // The parts of row r, KV head v and tile t are added up at place i/cores of core i%cores, i = (r*kv+v)*tiles+t.
    uint32_t parts_of(uint32_t i) const { return list[of[i/(kv*tiles)]].pieces; }
};
}  // namespace lookup
