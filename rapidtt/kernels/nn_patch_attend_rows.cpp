// Queries, keys and values of a core for nn_patch_attend.cpp, from GDDR, on NoC 0.
//
// What the core has to do stands in its page: native/patches.cpp, rapid_attention(). In one pass or more, some pieces: rows of a head, and the tiles
// of keys that they see. The keys come in blocks: in every round the next one for each piece, and with NN_CAREFUL all of them twice. The first core
// with a head and a window reads their blocks from GDDR. Every other one takes them from the L1 of one that has them, and gives them to two more at
// most. It looks there how many halves of blocks have arrived, and says when it has a block, for only then may that core use its place again.
#include "nn_io.hpp"

namespace {
constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_job = 7, cb_page = 8, cb_told = 9;
constexpr uint32_t head = NN_HEAD, keys = NN_KEYS, wide = NN_WIDE_V, most = NN_MOST, together = NN_TOGETHER;
constexpr uint32_t times = 1+NN_CAREFUL, deep = head+NN_CAREFUL;        // how often the keys come, tiles of queries and keys with c (nn_patch_attend.cpp)
constexpr uint32_t small = NN_SMALL, line = head*small;                 // bytes of a tile of all of them, and of a page: a row of a head
constexpr uint32_t aside = 3;                                           // a virtual channel that does not wait behind what is asked of GDDR
constexpr uint32_t none = 0xffffffff;
enum : uint32_t { QUERIES = 1, KEYS, VALUES, LOOK };                    // numbers of what is on its way: each can be waited for by itself
inline uint32_t common(uint32_t i) { return get_common_arg_val<uint32_t>(i); }

template <class... T>
inline void tell(uint32_t cb, T... values) {
    cb_reserve_back(cb, 1);
    nn::word* w = nn::words(get_write_ptr(cb));
    ((*w++ = values), ...);
    nn::settle(w-1);
    cb_push_back(cb, 1);
}

// The same tile in BFP8 at all of these places: the exponents of the rows of its faces, then the numbers. first: its first column is 1 and the others 0.
// Otherwise all are 1. This processor needs five clocks for a word, so the NoC makes the others.
template <class F>
inline void ones(uint32_t count, bool first, F place) {
    nn::word* const w = nn::words(place(0));
    for (uint32_t i = 0; i < 16; ++i) w[i] = 0x7f7f7f7f;
    for (uint32_t i = 0; i < 256; ++i) w[16+i] = !first ? 0x40404040 : i%4 || i/64%2 ? 0 : 0x40;
    nn::settle(w+16+255);
    const uint64_t from = nn::at(nn::me(), place(0));
    for (uint32_t i = 1; i < count; ++i) noc_async_read(from, place(i), small);
    noc_async_read_barrier();
}

struct Piece {
    enum : uint32_t { HEAD, ROW, ROWS, KEYS, ZERO, SOURCE, START, STRIDE, AGAIN, TAKERS, RANGES, WORDS };   // words of the page
    const nn::word* is;
    uint32_t at;                                                        // its first row in the buffer
    uint32_t range, block, i;                                           // of the next tile of keys

    void begin(const nn::word* w, uint32_t row) { is = w, at = row, begin(); }
    void begin() { range = block = i = 0; }
    uint32_t size() const { return WORDS+3*is[RANGES]; }
    // The next tile of keys: first all of the first range, then a block of each other one in turn, for so they come from the other cards.
    uint32_t next() {
        for (;;) {
            const nn::word* const r = is+WORDS+3*range;                 // the first tile, the one behind the last, and 0 or 1+the card that sends them
            const uint32_t length = r[1]-r[0], end = range && block+keys < length ? block+keys : length;
            if (i < end) {
                if (r[2] && common(11) && i%keys == 0) nn::until(nn::words(get_semaphore(NN_HERE+r[2]-1)), i/keys+1);        // while this runs
                return r[0]+i++;
            }
            if (++range == is[RANGES]) range = 1, block += keys;
            i = block;
        }
    }
};
}  // namespace

void kernel_main() {
    // q has `rows` tiles of patches for a head, k and v have `all`.
    const uint32_t q = common(0), k = common(1), v = common(2), rows = common(5), all = common(6), bytes = common(10);
    const uint32_t page = get_write_ptr(cb_page), look = page+NN_PAGE;                          // the last words of the buffer: from other cores
    noc_async_read_set_trid(0);
    noc_async_read(nn::page(common(4), bytes, common(9)+nn::me()), page, bytes);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const nn::word* next = nn::words(page);
    const uint32_t passes = next[0], hidden = next[1];
    next += 2;

    // The ones, if they are not in the values, keep their places: what comes by is always a whole block.
    const uint32_t base_k = get_write_ptr(cb_k), base_v = get_write_ptr(cb_v);
    constexpr uint32_t bytes_k = keys*deep*small, bytes_v = keys*wide*small;
    if constexpr (wide > head) ones(2*keys, false, [&](uint32_t i) { return base_v+(i*wide+head)*small; });
    if constexpr (deep > head) ones(2*keys, true, [&](uint32_t i) { return base_k+(i*deep+head)*small; });

    // A buffer has two places. Of the blocks that were in each: how many times others were to take them, and have taken them
    uint32_t wanted[2] = {}, number = 0;                                // number: blocks so far
    nn::word* const taken[2] = {nn::words(get_semaphore(NN_TAKEN)), nn::words(get_semaphore(NN_TAKEN+1))};
    const uint32_t there = get_semaphore(NN_THERE);                     // halves of blocks that have arrived here
    const auto halves = [&](uint32_t core) {                            // and in another core
        noc_async_read_set_trid(LOOK);
        noc_async_read(nn::at(core, there), look+there%64, 4, noc_index, aside);
        noc_async_read_barrier_with_trid(LOOK);
        return *nn::words(look+there%64);
    };
    const auto arrived = [&](uint32_t halves) {
        *nn::words(there) = halves;
        nn::settle(there);
    };

    uint32_t room = 0;                                                  // rows of the buffer of queries that are behind its end already
    for (uint32_t pass = 0; pass < passes; ++pass) {
        Piece pieces[most];
        const uint32_t count = *next++;
        uint32_t tall = 0, left = 0, rounds = 0;                        // rows, blocks, and those of the piece with the most
        for (uint32_t i = 0; i < count; ++i) {
            pieces[i].begin(next, tall);
            next += pieces[i].size();
            tall += pieces[i].is[Piece::ROWS];
            const uint32_t blocks = (pieces[i].is[Piece::KEYS]+keys-1)/keys;
            left += blocks;
            if (blocks > rounds) rounds = blocks;
        }
        if (!tall) continue;
        uint32_t unused = room+tall > most ? most-room : 0;             // the rows of a pass stand in one piece
        if (unused) {
            cb_reserve_back(cb_q, unused*deep);
            cb_push_back(cb_q, unused*deep);
            room = 0;
        }
        room = room+tall == most ? 0 : room+tall;
        uint32_t asked = 0, of = 0;                                     // rows of queries, and the piece of the next one
        const auto queries = [&] {                                      // the next few of them
            const uint32_t to = tall-asked < together ? tall : asked+together, begun = asked;
            cb_reserve_back(cb_q, (to-asked)*deep);
            noc_async_read_set_trid(QUERIES);
            for (uint32_t at = get_write_ptr(cb_q); asked < to; ++asked, at += deep*small) {
                while (asked >= pieces[of].at+pieces[of].is[Piece::ROWS]) ++of;
                const Piece& p = pieces[of];
                noc_async_read(nn::page(q, line, p.is[Piece::HEAD]*rows+p.is[Piece::ROW]+asked-p.at), at, line);
            }
            return (to-begun)*deep;
        };
        uint32_t some = queries();                                      // the first keys can be used with the first rows
        left *= times;
        for (uint32_t turn = 0; turn < times*rounds; ++turn) {
            const uint32_t time = turn/rounds, round = turn%rounds;
            for (uint32_t i = 0; i < count; ++i) {
                Piece& p = pieces[i];
                if (round == 0) p.begin();
                const uint32_t before = round*keys, tiles = p.is[Piece::KEYS];
                if (before >= tiles) continue;
                const uint32_t here = tiles-before < keys ? tiles-before : keys, zero = p.is[Piece::ZERO];
                const bool last = before+here == tiles, veiled = hidden && zero != none && zero-before < keys;
                const uint32_t done = --left ? 0 : tall;                // the rows that need nothing more behind this block
                tell(cb_job, p.at | p.is[Piece::ROWS] << 8 | here << 16 | ((round == 0)+2*last+4*(time+1 < times)) << 24,
                     (veiled ? zero-before : 0xff) | hidden << 8 | unused << 16 | done << 24);
                if (last && time+1 == times) tell(cb_told, p.is[Piece::HEAD], p.is[Piece::ROW], p.is[Piece::ROWS]);
                unused = 0;

                const uint32_t place = number%2, source = p.is[Piece::SOURCE];
                // The number of this block in the core that it comes from
                const uint32_t theirs = p.is[Piece::START]+time*p.is[Piece::AGAIN]+round*p.is[Piece::STRIDE];
                cb_reserve_back(cb_k, keys*deep);
                cb_reserve_back(cb_v, keys*wide);
                nn::until(taken[place], wanted[place]);                 // the last block here
                const uint32_t at_k = base_k+place*bytes_k, at_v = base_v+place*bytes_v;
                if (source) {
                    while (halves(source-1) < 2*theirs+1);
                    noc_async_read_set_trid(KEYS);
                    noc_async_read(nn::at(source-1, base_k+theirs%2*bytes_k), at_k, bytes_k, noc_index, aside);
                } else {
                    uint32_t from[keys];
                    noc_async_read_set_trid(KEYS);
                    for (uint32_t j = 0; j < here; ++j) {
                        from[j] = p.is[Piece::HEAD]*all+p.next();
                        noc_async_read(nn::page(k, line, from[j]), at_k+j*deep*small, line);
                    }
                    noc_async_read_set_trid(VALUES);
                    for (uint32_t j = 0; j < here; ++j) noc_async_read(nn::page(v, line, from[j]), at_v+j*wide*small, line);
                }
                if (some) noc_async_read_barrier_with_trid(QUERIES);
                noc_async_read_barrier_with_trid(KEYS);
                arrived(2*number+1);
                if (some) cb_push_back(cb_q, some);
                some = 0;
                cb_push_back(cb_k, keys*deep);
                if (source) {
                    while (halves(source-1) < 2*theirs+2);
                    noc_async_read_set_trid(VALUES);
                    noc_async_read(nn::at(source-1, base_v+theirs%2*bytes_v), at_v, bytes_v, noc_index, aside);
                }
                noc_async_read_barrier_with_trid(VALUES);
                arrived(2*number+2);
                if (source) nn::raise(source-1, get_semaphore(NN_TAKEN+theirs%2));
                wanted[place] += p.is[Piece::TAKERS];
                ++number;
                cb_push_back(cb_v, keys*wide);
                while (asked < tall) {                                  // the other rows, as they are needed for the first keys
                    const uint32_t more = queries();
                    noc_async_read_barrier_with_trid(QUERIES);
                    cb_push_back(cb_q, more);
                }
            }
        }
    }
    tell(cb_job, 0, 0);
    tell(cb_told, 0, 0, 0);
    for (uint32_t place = 0; place < 2; ++place) nn::until(taken[place], wanted[place]);         // others may still want what is here
    noc_async_read_set_trid(0);                                         // it outlives the kernel
    noc_async_atomic_barrier();
}
