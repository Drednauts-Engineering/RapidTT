#pragma once
// What the kernels of the experts (nn/moe.py) have to know: the table of the chosen experts, and which units of theirs a core computes.
//
// The table is in the L1 of all cores: the number of experts, the rows of the step, the number of the table, how many of its experts live in RAM,
// and for each expert [address, number, units, 0, the weight of every row]. Those that live in RAM are the last ones. Their addresses come later
// (nn_carry.hpp). A unit is `columns` columns of the inner values of an expert: their rows of up, then their rows of down, the first eighth of each of
// these, the second one...: that is what the cores of a chunk read (nn_experts_chunk.hpp). The
// units of all experts are counted through in the order of the table, and go to the cores there and back: number i (nn_experts_spread.hpp) computes the units i, 2*cores-1-i, 2*cores+i... So those
// that come first and take longer, of the shared expert or of one that several rows take, do not get a second one first. What is left over behind the second round goes to the cores that get their
// weights first: rank().
//
// An expert stands at the same place in all eight banks of the GDDR, and a unit is the same number of pages of 8 tiles in each: page p of unit u of an
// expert is in bank (p+u)%8. So cores that begin with their units at the same time ask different banks. Units that follow each other also do so in the
// banks.
#include "nn_experts_spread.hpp"
namespace experts {
constexpr uint32_t most = NN_MOST, tall = NN_TALL;                      // rows of the step, and of a tile
constexpr uint32_t width = NN_WIDTH, columns = NN_COLUMNS, outs = columns*(1+NN_GATED);     // tiles of z, of a unit, and of up for a unit
constexpr uint32_t up_tiles = width*outs, tiles = up_tiles+columns*width;               // of a unit
constexpr uint32_t piece = width/8;                                     // of a row of down
constexpr uint32_t deep = tiles/64;                                     // pages of a unit in every bank
constexpr uint32_t group = 16, groups = tiles/group;                    // tiles that the compute kernel gets at a time
constexpr uint32_t shared = NN_EXPERTS;                                 // number of the expert that all rows take, if there is one
constexpr uint32_t cores = NN_ALL;                                      // of the card
constexpr uint32_t each = NN_EACH, lines = width/each;                  // tiles of the output line on a core, and its cores
static_assert(tiles % 64 == 0 && width % each == 0);
static_assert(width % 8 == 0 && outs <= 8);

// The sums of a core: a part for each tile of the output line, with one row if the step has only one. On the core of that tile the parts
// of all cores make a heap, one behind the other: 32, 4, 2 or one of them in each of its tiles.
constexpr uint32_t part_rows = most == 1 ? 1 : tall, part_bytes = part_rows*32*4;
constexpr uint32_t tiles_for(uint32_t parts) { return (parts*part_bytes+4095)/4096; }
// It takes a core longer to add up 110 parts than all else that comes behind the last unit. So with NN_WAYS there are so many heaps for each tile of the line: on its core, on the one that
// stands `lines` behind it, and so on. The parts of core number n go to heap n%ways. Those behind the first one give their sums to the core of the line, which has room for these behind its own
// heap. All sums are exact, so it does not matter who adds up what.
constexpr uint32_t ways = NN_WAYS, holders = lines*ways;                // cores that have a heap
constexpr uint32_t of_way(uint32_t workers, uint32_t way) { return (workers+ways-1-way)/ways; }                 // parts of a heap
constexpr uint32_t heap = tiles_for(of_way(cores, 0)), others = ways > 1 ? tiles_for(ways-1) : 0;
static_assert(ways == 1 || (each == 1 && holders <= cores && part_rows > 1));

#if defined(NN_FUSED) && !NN_OVERLAY
constexpr bool early = true;                            // the last unit gives the movers its pieces as soon as it packs them
#else
constexpr bool early = false;
#endif
// 32 rows: with room() giving us space for a heap beside the ring of weights, let only cores which need no heap read the shared units.
// Exchange their numbers with those of four groups of four cores in rows 6..9 (their numbers end in 6..9).
constexpr uint32_t swap(uint32_t n) {
    if (early && tall == 32) {
        if (n < 16) return 26+n/4*10+n%4;
        if (n >= 26 && n < 60 && n%10 >= 6) return (n/10-2)*4+n%10-6;
    }
    return n;
}
inline uint32_t number() { return swap(spread::number()); }
// Where this core stands among those that get what is left over. While all of them read, the weights come to some columns of the grid later than to others, always to the same ones: for a unit those
// of columns 3 to 5 take 7 to 12 % longer than the one in the middle, and those of column 0 15 % less (12/25, six runs with 550 units that begin at different banks). The rows at the bottom are a
// little faster, too.
inline uint32_t rank() {
    constexpr uint32_t rows = cores/NN_WIDE;
    constexpr uint8_t order[] = {0, 2, 7, 8, 9, 10, 1, 4, 5, 6, 3};
    const uint32_t x = get_absolute_logical_x();
    return rows*(NN_WIDE == sizeof order ? order[x] : x)+rows-1-get_absolute_logical_y();
}
constexpr uint32_t cb_z = 0, cb_routed = 1, cb_shared = 2, cb_hidden = 3, cb_parts = 6, cb_sum = 16, cb_y = 17;
constexpr uint32_t cb_added = 21;                                       // no data: the sum of a heap stands where it began
constexpr uint32_t twin(uint32_t cb) { return cb+3; }                   // the same memory: each mover hands over its halves of the pages

inline uint32_t this_core() { return NN_WIDE*get_absolute_logical_y()+get_absolute_logical_x(); }

#ifdef NN_SPARSE
// Each unit: 96 ordinary tiles of up, one exponent per 16 inner values and output, and a row of down per inner value. In a row every
// byte holds two consecutive outputs, the first in the low nibble. For each group of 16 inner values, SFPU vector k of the
// exponents holds in each lane the exponents of that lane of the sum vectors 4*k through 4*k+3, low byte first.
// In L1 the exponents and rows keep their place even with a smaller up: down uses that room as well.
constexpr uint32_t up_at = up_tiles*(576-NN_UP_TILE);
constexpr uint32_t upper = 7680, lower = 6144, row_bytes = 16*width, unit_bytes = 8*(upper+lower), cb_down = 2;
// When h is there nobody needs up any more, and before the rows of down come the movers leave there which of them are needed: each its half of the bits, 32 inner values in a word,
// for every row of the step
constexpr uint32_t bits_at = 9216, bits_bytes = 512;
static_assert(most*columns*4 <= bits_bytes);
static_assert(width*columns == 96 && !NN_GATED && !NN_SHARED_RING);

// In cb_hidden the 16 values with a common exponent are a face row, in FP32.
inline const volatile uint32_t* values(uint32_t base, uint32_t r, uint32_t g) {
    constexpr uint32_t height = part_rows < 16 ? part_rows : 16;
    return reinterpret_cast<const volatile uint32_t*>(base)+32*part_rows*(g/2)+16*((2*(r/16)+g%2)*height+r%16);
}
#endif

struct Unit {
    uint32_t address;                                   // in every bank
    bool shared;
    const volatile uint32_t* share;                     // the weight of every row
    uint32_t bank;                                      // where it begins
#ifdef NN_SPARSE
    uint32_t index;                                     // of the unit in this expert
#endif
};

// The units of a core, in their order. With the router in this program (NN_FUSED) the movers get a shorter table: just the count
// and the address of each expert, all with the same number of units. The compute kernel always gets the full table, with the shares.
class Units {
    const volatile uint32_t* const table;
    uint32_t i = 0, first = 0, at;                       // the expert that unit `at` belongs to, and its first unit

    const volatile uint32_t* entry(uint32_t i) const { return table+4+i*(4+most); }

public:
    uint32_t total = 0;                                 // of all cores

    Units(uint32_t address, uint32_t number) : table(reinterpret_cast<const volatile uint32_t*>(address)), at(number) {
#ifdef NN_FUSED
        total = table[0]*NN_UNITS;
#else
        for (uint32_t k = 0, n = table[0]; k < n; ++k) total += entry(k)[2];
#endif
    }

    bool more() const { return at < total; }

    // Whether the weights of the next one are in the GDDR. late: where the addresses of the experts from RAM come to
    bool there(const volatile uint32_t* late) {
        while (first+entry(i)[2] <= at) first += entry(i++)[2];
        const uint32_t here = table[0]-table[3];
        if (i < here) return true;
        late += 4*(i-here);
        if (late[0] != table[2]) return false;
        const_cast<volatile uint32_t*>(entry(i))[0] = late[1];
        return true;
    }

    // Its page p is at address+p/8*page of bank (bank+p)%8. page: bytes of 8 tiles in the format of the expert.
    Unit next(uint32_t page, uint32_t shared_page) {
#ifdef NN_FUSED
        const uint32_t in = at % NN_UNITS;
        const bool is_shared = at < NN_UNITS;
#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
        const Unit unit = {table[1+at/NN_UNITS]+in*deep*(is_shared ? shared_page : page), is_shared, nullptr, in%8};
#else
        const Unit unit = {0, is_shared, entry(at/NN_UNITS)+4, in%8};
#endif
#else
        while (first+entry(i)[2] <= at) first += entry(i++)[2];
        const auto e = entry(i);
#ifdef NN_SPARSE
        const uint32_t u = at-first;
        const Unit unit = {e[0]+u*(12*NN_UP_TILE+768), false, e+4, u%8, u};
#else
        const bool is_shared = e[1] == experts::shared;
        const Unit unit = {e[0]+(at-first)*deep*(is_shared ? shared_page : page), is_shared, e+4, (at-first)%8};
#endif
#endif
        const uint32_t pass = at/cores+1;
        at = pass > 1 && (pass+1)*cores > total ? pass*cores+rank() : 2*pass*cores-1-at;
        return unit;
    }
};
}  // namespace experts
