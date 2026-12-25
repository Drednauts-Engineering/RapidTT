#pragma once
// For rows_apart() in nn/moe.py. Make tiles of down from its rows in L1. The same cores that read a unit's up read its down, then send
// its tiles to those that multiply with them, in the order of Weights. With one page h can come first: omit rows that it never uses.
#include "mcast.hpp"  // ring: each core of a block tells the others of room and of its tiles, on both NoCs
#include "nn_experts_rows.hpp"
namespace experts {
namespace tiles {
constexpr uint32_t tile = 576, up = 12*NN_UP_TILE, exps = 768, lower = rows::first+rows::rest;  // bytes of one bank
constexpr uint32_t words = tile/4;
static_assert(up_tiles == 96 && columns*piece == 12 && with_down && !NN_SHARED && raw_bytes == 8*(lower+exps));

// Exchange the high half of a and the low half of b.
inline void exchange(uint32_t& a, uint32_t& b, uint32_t by, uint32_t mask) {
    const uint32_t t = ((a >> by) ^ b) & mask;
    a ^= t << by;
    b ^= t;
}
// Four words hold four consecutive outputs of each of four tiles. Low halves for tile j, high for j+2;
// the odd words do the same for tiles j+4 and j+6.
inline void scales(const nn::word* from, nn::word* to) {
    uint32_t a = from[0], b = from[1], c = from[2], d = from[3];
    exchange(a, c, 16, 0xffff);
    exchange(b, d, 16, 0xffff);
    to[0] = a, to[2*words] = c, to[4*words] = b, to[6*words] = d;
}
}  // namespace tiles

struct Rows {
    static constexpr uint32_t cb = side ? cb_twin : cb_weights, id = 10;
    static constexpr uint32_t result = cb_turned+side, stride = 64;
    const List& list;
    const uint32_t i, block = seat().block, base = get_write_ptr(cb), temp = get_write_ptr(cb_raw);
    // Both movers of a core share the rows in eight banks and the exponents, but each has its own tiles and flags.
    const uint32_t exponents = temp+8*tiles::lower, flags = temp+raw_bytes+side*stride, out = get_read_ptr(result);
    const nn::word* const peer = nn::words(temp+raw_bytes+(1-side)*stride)+size;
    const uint32_t away = temp+raw_bytes+2*stride+side*(64+NN_MARK_BYTES), marks = away+64;
    enum { IDLE, TABLES, UP, DOWN, SENT } phase = IDLE;
    uint32_t asked = 0, n = 0, unit = 0, end = 0, first = 0, turn = 0, to = 0, made = 0;
    bool single = false;
    bool short_page() const { return selective && single; }
    rows::Expert expert{};
    nn::Span making;
#ifdef NN_MARKS
    uint32_t trimmed = 0, requested = 0;                // units with one page in the ring, and rows asked for from RAM for them
    nn::Span choosing;
#endif

    // Exchange has seen this core's part of h. It cannot be reused before down is done with it. These words are in the free end of side 1's flags.
    enum : uint32_t { PAGE = 0, H, COLD, READY };
    static_assert((size+2+READY)*4 <= stride);
    static nn::word* note() { return nn::words(get_write_ptr(cb_raw)+raw_bytes+stride)+size+1; }
    static void here(uint32_t q, uint32_t h) {
        note()[H] = h;
        nn::settle(note()+H);
        note()[PAGE] = q+1;
    }
    static void clear() {
        // On side 0 before HEARING: no core can take its first expert until all have done this.
        if constexpr (selective) note()[PAGE] = 0, note()[READY] = 0;
        for (uint32_t a = 0; a < 2; ++a) {
            const auto flag = nn::words(get_write_ptr(cb_raw)+raw_bytes+a*stride);
            for (uint32_t k = 0; k <= size; ++k) flag[k] = 0;
            nn::settle(flag+size);
        }
    }
    bool done() const { return list.ends(asked); }
    bool room() const { return cb_pages_reservable_at_back(cb, slot); }
    // Once for room for a new slice, then for all its tiles. A mover on the other NoC makes other columns. The flag of a faster core may
    // already tell of the next round. It cannot start writing its tiles until we have told of room, even with only one slot of weights.
    void tell(uint32_t step) const {
        const uint32_t at = flags+4*i;
        noc_async_write_barrier();
        *nn::words(at) = 2*asked+step;
        nn::settle(at);
        mcast::flag(at, nn::over(core_of(block, 0), core_of(block, size-1), at), size-1);
    }
    bool all(uint32_t step) const {
        for (uint32_t k = 0; k < size; ++k) if (nn::words(flags)[k] < 2*asked+step) return false;
        return true;
    }
    // The low bit set by take_chunk(): he is in the ring and not in a seat. This holds even if a previous chunk brought him already.
    void tables(uint32_t e) const {
        constexpr uint32_t end = NN_COMMONS;
        const uint32_t table = get_common_arg_val<uint32_t>(end-3);
        noc_async_read_set_trid(id);
        noc_async_read_one_packet(nn::bank(e%8, table+e/8*NN_MARK_BYTES), marks, NN_MARK_BYTES);
        if (expert.address & 1) {
            const uint32_t from = get_common_arg_val<uint32_t>(end-2), bank = get_common_arg_val<uint32_t>(end-1);
            noc_async_read_one_packet(nn::bank(bank, from+e/8*64), away, 64);
        }
    }
    // Each side reads four banks. The number in the expert, not in the slice, says with which bank a unit begins.
    void read(uint32_t x) const {
        const uint32_t u = turn+unit, bank = (u+x)%8, at = expert.address+u*rows::UPPER;
        noc_async_read_set_trid(id);
        if (!short_page()) noc_async_read_one_packet(nn::bank(bank, at), to+((unit-first)*8+x)*tiles::up, tiles::up);
        noc_async_read_one_packet(nn::bank(bank, at+tiles::up), exponents+x*tiles::exps, tiles::exps);
        const uint32_t target = temp+x*tiles::lower;
        rows::ask(expert, u, x, target, rows::first);
        if constexpr (rows::rest) if (!short_page()) rows::ask(expert, u, rows::kept+x, target+rows::first, rows::rest);
    }
    // A bit for each unmarked slot, in its order in the RAM (rows::place). Only the valid rows count, and neither sign of zero does.
    uint32_t needed(uint32_t h, uint32_t count) const {
        const auto order = nn::words(marks)+(turn+unit)*columns;
        uint32_t need = 0, at = 0;
        for (uint32_t c = 0; c < columns; ++c) {
            uint32_t some = 0;
            for (uint32_t half = 0; half < 2; ++half) {
                uint32_t v[8] = {};
                const auto face = nn::words(h+c*2048+half*512);
                for (uint32_t r = 0; r < count; ++r) {
                    const auto x = face+(r/16*32+r%16)*8;
#pragma GCC unroll 8
                    for (uint32_t j = 0; j < 8; ++j) v[j] |= x[j];
                }
#pragma GCC unroll 8
                for (uint32_t j = 0; j < 8; ++j) {
                    // Carry into each cleared sign bit exactly if the magnitude is nonzero.
                    const uint32_t bits = (v[j] & 0x7fff7fff)+0x7fff7fff;
                    some |= ((bits >> 15 & 1) | (bits >> 30 & 2)) << (16*half+2*j);
                }
            }
            for (uint32_t rest = ~order[c]; rest; rest &= rest-1) need |= (some >> __builtin_ctz(rest) & 1) << at++;
        }
        return need;
    }
    void zero(uint32_t to, uint32_t bytes) const {
        for (uint32_t n; bytes; to += n, bytes -= n) {
            n = bytes < MEM_ZEROS_SIZE ? bytes : MEM_ZEROS_SIZE;
            noc_async_read_one_packet(get_noc_addr(MEM_ZEROS_BASE), to, n);
        }
    }
    // A single read of each bank, from its first to its last slot with a nonzero h. The rows between those come as well.
    bool rest() {
        const auto words = note();
        uint32_t bits;
        if constexpr (side) {
            if (words[PAGE] != asked+1) return false;
            invalidate_l1_cache();
#ifdef NN_MARKS
            choosing.begin();
            ++trimmed;
#endif
            bits = needed(words[H]+(unit-first)*columns*2048, list[asked].count);
#ifdef NN_MARKS
            choosing.end();
#endif
            words[COLD] = bits;
            nn::settle(words+COLD);
            words[READY] = made+1;
        } else {
            if (words[READY] != made+1) return false;
            invalidate_l1_cache();
            bits = words[COLD];
        }
        noc_async_read_set_trid(id);
        for (uint32_t x = side; x < 8; x += 2) {
            const uint32_t wanted = (bits >> x) & 0x01010101, target = temp+x*tiles::lower+rows::first;
            const uint32_t begin = wanted ? __builtin_ctz(wanted)/8 : 0, limit = wanted ? 4-__builtin_clz(wanted)/8 : 0;
#ifdef NN_MARKS
            requested += limit-begin;
#endif
            if (wanted) rows::ask(expert, turn+unit, rows::kept+8*begin+x, target+begin*rows::row, (limit-begin)*rows::row);
            zero(target, begin*rows::row);
            zero(target+limit*rows::row, rows::rest-limit*rows::row);
        }
        return true;
    }
    // The packer leaves each tile's first 64 bytes to the mover. Even groups of eight on NoC 0, odd on NoC 1.
    void make(uint32_t c, uint32_t g) const {
        using namespace tiles;
        const auto dest = nn::words(out);
        for (uint32_t half = 0; half < 2; ++half) {
            const auto exp = nn::words(exponents+(2*c+half)*width*32+g*256);
            for (uint32_t r = 0; r < 4; ++r) {
                const uint32_t face = 2*(r%2)+half;
                for (uint32_t j = 0; j < 4; ++j) scales(exp+16*r+4*j, dest+r/2*words+4*face+j);
            }
        }
        nn::settle(dest+7*words+15);
    }
    void send(uint32_t c, uint32_t g) const {
        using namespace tiles;
        const uint32_t start = to+(down_at+(unit*columns+c)*piece)*tile;
        for (uint32_t t = 8*g; t < 8*g+8;) {
            const uint32_t k = t/piece, rest = 8*g+8-t, count = piece-t%piece < rest ? piece-t%piece : rest;
            noc_async_write_one_packet(out+t%8*tile, nn::at(core_of(block, k), start+t%piece*tile), count*tile);
            t += count;
        }
        noc_async_writes_flushed();
    }
    void poll() {
        if (phase == IDLE) {
            if (!list.has(asked) || !room() || !list.there(asked)) return;
            const Expert e = list[asked];
            const auto from = list.entry(asked);
            expert = {from[3], from[4] & 0xffff, 0, 0};
            turn = e.turn;
            single = trim(e.address, e.pages);
            first = unit = first_unit(i, e.units);
            end = first_unit(i+1, e.units);
            to = base+(asked % NN_SLOTS)*slot*tiles::tile;
            if constexpr (rows::rest) if (unit < end) tables(from[7]);
            tell(1);
            phase = TABLES;
        }
        if (phase == TABLES) {
            if (!all(1)) return;
            if constexpr (rows::rest) if (unit < end) {
                if (!have_read(id)) return;
                invalidate_l1_cache();
                if (expert.address & 1) {
                    const auto place = nn::words(away)+2*(list.entry(asked)[7]%8);
                    expert.address &= ~1u;
                    expert.ram_low = place[0], expert.ram_high = place[1];
                }
            }
            phase = short_page() ? UP : DOWN;
        }
        if (selective && phase == UP) {
            const uint32_t reads = 4*(end-first);
            while (n < reads && can_read()) {
                const uint32_t k = n/4, u = turn+first+k, x = 2*(n%4)+side;
                noc_async_read_set_trid(id);
                noc_async_read_one_packet(nn::bank((u+x)%8, expert.address+u*rows::UPPER), to+(k*8+x)*tiles::up, tiles::up);
                ++n;
            }
            if (n < reads || !have_read(id)) return;
            cb_push_back(cb, down_at);
            phase = DOWN;
            n = 0;
        }
        if (unit < end) {
            if (!n && *peer < 2*made) return;             // it still uses the rows of the previous unit
            while (n < 4 && can_read()) read(2*n++ + side);
            if (n < 4) return;
            if (n == 4) {
                if (short_page() && !rest()) return;
                ++n;
            }
            if (n == 5) {
                if (!have_read(id)) return;
                if constexpr (!side && NN_MARK_BYTES) {
                    const auto order = nn::words(marks)+(turn+unit)*columns;
                    for (uint32_t c = 0; c < columns; ++c) nn::words(flags)[size+1+c] = order[c];
                    nn::settle(flags+4*(size+columns));
                }
                nn::words(flags)[size] = 2*made+1;
                ++n;
            }
            if (*peer <= 2*made) return;                  // all eight banks must be there
            // The unpacker gets a unit with its marks. Both movers can start on the exponents while the packer writes the nibbles.
            if (n == 6) {
                if constexpr (!side) {
                    if (!cb_pages_reservable_at_back(cb_raw, 1)) return;
                    cb_push_back(cb_raw, 1);
                }
                ++n;
            }
            const uint32_t b = ((n-7) & ~1u)+side, c = b/piece, g = b%piece;
            if (n & 1) {
                invalidate_l1_cache();
                making.begin();
                make(c, g);
                making.end();
                ++n;
            }
            if (!cb_pages_available_at_front(result, 1)) return;
            making.begin();
            send(c, g);
            making.end();
            cb_pop_front(result, 1);
            if (++n < 7+columns*piece) return;
            ++unit, ++made;
            nn::words(flags)[size] = 2*made;
            n = 0;
            return;
        }
        if (phase != SENT) {
            tell(2);
            phase = SENT;
        }
        if (all(2)) {
            cb_push_back(cb, short_page() ? slot-down_at : slot);
            ++asked;
            phase = IDLE;
        }
    }
};
}  // namespace experts
