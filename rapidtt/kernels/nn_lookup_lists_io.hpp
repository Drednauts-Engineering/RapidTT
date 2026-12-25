#pragma once
#include "nn_io.hpp"
#include "nn_lookup_lists.hpp"

// How the lists are written (nn_lookup_lists.hpp).
namespace lookup {
// Bits for the groups 32p.. that are less than `own`
inline uint32_t in_front(uint32_t own, uint32_t p) {
    return own >= 32*p+32 ? 0xffffffff : own <= 32*p ? 0 : (1u << (own-32*p))-1;
}

// The bits `these` of b and the bits that stand `by` places higher in a change their places.
inline void exchange(uint32_t& a, uint32_t& b, uint32_t by, uint32_t these) {
    const uint32_t t = ((a >> by) ^ b) & these;
    b ^= t, a ^= t << by;
}
// Bit c of word r becomes bit r of word c.
inline void transpose(uint32_t* a) {
    for (uint32_t by = 16, these = 0xffff; by; by >>= 1, these ^= these << by)
        for (uint32_t i = 0; i < 32; i = (i+by+1) & ~by) exchange(a[i], a[i+by], by, these);
}

// Some tiles of a list, one behind the other. Other cores write those in front of them and behind them, also in the same page.
class ListPart {
    const uint32_t lists, block, room, first;               // room: for `ring` pages, first: tile of the list
    static constexpr uint32_t ring = 4;
    uint32_t n;                                             // groups, counted from the beginning of the list
    uint32_t sent;                                          // tiles that have gone to GDDR
    uint32_t cleared;                                       // pages that have room
    uint32_t last = 0;                                      // where this core has written last
    uint32_t looks[in_tile];                                // every == 1: a word per row. Otherwise a word per group.

    uint32_t page(uint32_t tile) const { return room+tile/chunks%ring*list_page; }
    void make_room(uint32_t tile) {                         // up to this one
        for (; cleared <= tile/chunks; ++cleared) {
            send(cleared < ring ? 0 : (cleared-ring+1)*chunks);
            noc_async_writes_flushed();
            if constexpr (every != 1) {
                for (uint32_t i = 0; i < list_page/4; ++i) nn::words(page(cleared*chunks))[i] = 0;
                last = page(cleared*chunks)+list_page-4;
            }
        }
    }
    void send(uint32_t end) {                               // the tiles in front of `end`
        if (sent < end && last) nn::settle(last);
        while (sent < end) {
            const uint32_t t = sent%chunks, some = least(chunks-t, end-sent), from = page(sent);
            const auto put = [&](uint32_t word, uint32_t words) {
                noc_async_write(from+4*word, nn::page(lists, list_page, block*NN_BATCHES+sent/chunks, 4*word), 4*words);
            };
            if (some == chunks) {
                put(0, list_page/4);
            } else {
                put(t*in_tile, some*in_tile);
                for (uint32_t i = t; i < t+some; ++i)
                    for (uint32_t w = 0; w < in_tile; ++w) put(in_batch+(every == 4 ? 16 : 64)*(i/2)+i%2+2*w, 1);
            }
            sent += some;
        }
    }

public:
    ListPart(uint32_t lists, uint32_t block, uint32_t tile, uint32_t room)
        : lists(lists), block(block), room(room), first(tile), n(tile*in_tile), sent(tile), cleared(tile/chunks) {}

    // The next group of the list. rows: a bit for each that looks at it
    void append(uint32_t group, uint32_t rows) {
        const uint32_t tile = n/in_tile, i = n%in_tile;
        if (!i) make_room(tile);
        nn::words(page(tile))[tile%chunks*in_tile+i] = group;
        if constexpr (every != 1) looks[i] = rows;
        ++n;
        if (i+1 == in_tile) end_tile(tile);
    }
    // The bits of a tile, as nn_lookup_lists.hpp has them
    void end_tile(uint32_t tile) {
        const auto to = nn::words(page(tile))+in_batch;
        if constexpr (every == 1) {
#pragma GCC unroll 32
            for (uint32_t r = 0; r < 32; ++r) to[word_of(tile%chunks, r)] = looks[r];
            last = uint32_t(to+word_of(tile%chunks, 31));
        } else {
            // Four matrices of 8 x 8 bits beside each other: byte b has the rows 8b.. of the block. Then the bytes of every four rows go
            // together.
            uint32_t a = looks[7], b = looks[6], c = looks[5], d = looks[4], e = looks[3], f = looks[2], g = looks[1], h = looks[0];
            exchange(a, e, 4, 0x0f0f0f0f), exchange(b, f, 4, 0x0f0f0f0f), exchange(c, g, 4, 0x0f0f0f0f), exchange(d, h, 4, 0x0f0f0f0f);
            exchange(a, c, 2, 0x33333333), exchange(b, d, 2, 0x33333333), exchange(e, g, 2, 0x33333333), exchange(f, h, 2, 0x33333333);
            exchange(a, b, 1, 0x55555555), exchange(c, d, 1, 0x55555555), exchange(e, f, 1, 0x55555555), exchange(g, h, 1, 0x55555555);
            exchange(a, c, 16, 0x0000ffff), exchange(b, d, 16, 0x0000ffff), exchange(e, g, 16, 0x0000ffff), exchange(f, h, 16, 0x0000ffff);
            exchange(a, b, 8, 0x00ff00ff), exchange(c, d, 8, 0x00ff00ff), exchange(e, f, 8, 0x00ff00ff), exchange(g, h, 8, 0x00ff00ff);
            const auto there = to+word_of(tile%chunks, 0);
            there[0] = a, there[2] = e, there[4] = b, there[6] = f, there[8] = c, there[10] = g, there[12] = d, there[14] = h;
            last = uint32_t(there+14);
        }
    }

    // One bit per position: pack each row in place instead of transposing to the columns and back. Its first bit goes to the top.
    static uint32_t pack(uint32_t word, uint32_t all) {
        if (all == 0xffffffff) {
            word = (word & 0x55555555) << 1 | (word >> 1 & 0x55555555);
            word = (word & 0x33333333) << 2 | (word >> 2 & 0x33333333);
            word = (word & 0x0f0f0f0f) << 4 | (word >> 4 & 0x0f0f0f0f);
            return __builtin_bswap32(word);
        }
        uint32_t packed = 0;
        for (uint32_t bits = word & all; bits; bits &= bits-1) {
            const uint32_t below = (bits & -bits)-1;
            packed |= 0x80000000u >> __builtin_popcount(all & below);
        }
        return packed;
    }
    void compact(uint32_t number, uint32_t all, uint32_t* words) {
        const uint32_t tile = n/32, first = n%32, count = __builtin_popcount(all);
        make_room((n+count-1)/32);
        const auto to = nn::words(page(tile));
        for (uint32_t bits = all; bits; bits &= bits-1, ++n) {
            const auto out = n/in_batch == tile/chunks ? to : nn::words(page(tile+1));
            out[n%in_batch] = number+__builtin_ctz(bits);
        }
        for (uint32_t r = 0; r < 32; ++r) {
            words[r] = pack(words[r], all);
            looks[r] = (first ? looks[r] : 0) | (words[r] >> first);
        }
        if (first+count >= 32) end_tile(tile);
        if (first+count > 32)
            for (uint32_t r = 0; r < 32; ++r) looks[r] = words[r] << (32-first);
    }

    // The groups number+i for every bit i of `all`. words: which of these each of the rows looks at. They are not the same behind this. few: they have
    // few bits. Then it takes less time to go from one to the next than to turn all of them.
    void add(uint32_t number, uint32_t all, uint32_t* words, bool few = false) {
        if constexpr (every == 1) {
            if (all) compact(number, all, words);
        } else if (few) {
            uint32_t rows[32];
            for (uint32_t some = all; some; some &= some-1) rows[__builtin_ctz(some)] = 0;
            for (uint32_t r = 0; r < 32; ++r)
                for (uint32_t some = words[r] & all; some; some &= some-1) rows[__builtin_ctz(some)] |= 1u << r;
            for (; all; all &= all-1) append(number+__builtin_ctz(all), rows[__builtin_ctz(all)]);
        } else {
            transpose(words);
            for (; all; all &= all-1) append(number+__builtin_ctz(all), words[__builtin_ctz(all)]);
        }
    }
    // The rest of the tile, with a group that is there. Nobody looks at it.
    void fill(uint32_t group) {
        while (n%in_tile) append(group, 0);
    }
    // The last tile. words: the groups that the rows have chosen, of the page of keys with those of the block. Each also looks at its own.
    void add_own(const Chunk& chunk, uint32_t b, uint32_t* words) {
        const uint32_t start = chunk.start+32*b, own = start/every;
        for (uint32_t r = 0; r < chunk.rows(b); ++r)
            if ((start+r+1)%every) words[r] |= 1u << (start+r+1)/every%32;
        add(own/32*32, 0xffffffff >> (32-in_tile) << own%32, words);
    }
    void flush() { send(n/in_tile); }
    // Core b%cores has how many tiles there are in the list of block b.
    void finish(uint32_t lengths) {
        flush();
        noc_async_writes_flushed();
        nn::words(room)[0] = n/in_tile;
        nn::settle(room);
        noc_async_write(room, nn::at(block%cores, lengths+block/cores*16), 4);
        noc_async_writes_flushed();
    }
};
}  // namespace lookup
