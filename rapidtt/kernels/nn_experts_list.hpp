#pragma once
// What the movers of a chunk of the experts share: the list of what there is to do (nn_experts_blocks.hpp), and the weights of its experts. Include
// behind the header of the program, nn_experts_chunk.hpp or nn_experts_sum.hpp, which says what part of a unit a core multiplies with. Nothing
// here waits: each part of the work goes one step further whenever it can.
#include "nn_experts_pages.hpp"
#if NN_CARRY
#include "nn_carry.hpp"
#endif
namespace experts {
constexpr uint32_t side = NN_SIDE;                                      // of the two movers. Each reads half of the weights, on its own NoC

// The list, and what these cores have taken of it: for each its place there, counted from 1 on, slice after slice. 0: not known yet, `end`: there is no
// more. Of a slice `address` is that of its first unit, which has the number `turn` in the expert. Its results have the numbers from first_pair on.
struct Expert { uint32_t first_page, count, first_pair, address, units, pages, shared, late, turn; };
struct List {
    static constexpr uint32_t end = 0xffffffff;
    nn::word* const at = nn::words(get_write_ptr(cb_plan));
    nn::word* const taken = at+list_bytes/4;
    bool ends(uint32_t q) const { return taken[q] == end; }
    bool has(uint32_t q) const { return taken[q] && !ends(q); }
    uint32_t all() const { return sharers+(at[0]-sharers)*slices; }     // that there are to take
    nn::word* entry(uint32_t q) const { return at+8*((taken[q]-1)/slices+1); }
    Expert operator[](uint32_t q) const {
        const uint32_t slice = (taken[q]-1) % slices;
        const auto from = entry(q);
        const uint32_t count = from[4] & 0xffff, begin = slice*count/slices, units = (slice+1)*count/slices-begin, shared = from[6];
#if NN_SPARSE
        const uint32_t unit = 12*NN_UP_TILE+768;                     // up and the exponents of down. Its rows stand behind all units.
#else
        const uint32_t unit = unit_tiles/page/nn::banks*(shared ? NN_SHARED_PAGE : NN_PAGE);                   // bytes in a bank
#endif
        return {from[0], from[1], from[2]+slice*NN_COUNT, from[3]+begin*unit, units, from[5], shared, from[4] >> 16, begin};
    }
    // Are the weights of this one on the card? Those that live in RAM come one after the other (nn_carry.hpp).
    bool there(uint32_t q) const {
#if NN_CARRY
        const uint32_t late = at[8*((taken[q]-1)/slices+1)+4] >> 16;
        const auto news = nn::words(get_common_arg_val<uint32_t>(0)+carry::news);
        return !late || (news[0] == at[1] && late <= news[1]);
#else
        return true;
#endif
    }
};

// With marks (nn_mark.hpp): a bit for each entry that was taken, in the 11 words behind the marks 0 to 3 of this processor, and then how many there were.
// tests/test_nn_moe.py counts that each entry of the list is there exactly once.
inline void note_taken(const List& list) {
#ifdef NN_MARKS
    uint32_t bits[12] = {};
    for (uint32_t q = 0; list.has(q); ++q, ++bits[11])
        if (const uint32_t n = list.taken[q]-1; n < 11*32) bits[n/32] |= 1u << n % 32;
    for (uint32_t k = 0; k < 12; ++k) nn::words(NN_MARKS)[16*nn::processor+4+k] = bits[k];
    nn::settle(nn::words(NN_MARKS)+16*nn::processor+15);
#endif
}

// A place in what was taken, page by page
struct Cursor {
    const List& list;
    uint32_t q = 0, p = 0;
    void next() { if (++p == list[q].pages) p = 0, ++q; }
};

inline bool can_read() {
    return noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
        noc_reads_num_issued[noc_index]-NOC_STATUS_READ_REG(noc_index, NIU_MST_RD_RESP_RECEIVED) < NN_WINDOW;
}
inline bool have_read(uint32_t id) {
    return noc_cmd_buf_ready(noc_index, read_cmd_buf) && ncrisc_noc_read_with_transaction_id_flushed(noc_index, id);
}

// h of page i of pairs, for a second program
inline uint64_t page_of_h(uint32_t i, uint32_t offset) {
    return i < NN_NEAR ? near::page(get_common_arg_val<uint32_t>(3), inner_bytes, i, offset)
                       : nn::page(get_common_arg_val<uint32_t>(4), inner_bytes, i-NN_NEAR, offset);
}

// The weights of the experts that were taken, for the next ones while the FPU works with those before: of up those of its own units, and of
// down the i-th part of the columns of every row, which stand together in a unit (units() in nn/moe.py). The compute kernel gets them in parts, for it can
// begin with the first unit: the units one by one, and what there is of down.
struct Weights {
    static constexpr uint32_t routed = side ? cb_twin : cb_weights, shared = side ? cb_shared_twin : cb_shared, slots = NN_SLOTS;
    static constexpr uint32_t parts = (with_up ? mine : 0)+with_down, id = 10, ids = 6, unit_pages = up_tiles/page;
    const List& list;
    const uint32_t i, base = get_write_ptr(routed);
    uint32_t asked = 0, r = 0;                          // experts, and reads of the next one
    uint32_t sent = 0, come = 0, waiting = 0;           // parts of them that have been asked for, that have come, and tiles on their way
    bool begun = false;                                 // with the next one

    bool done() const { return list.ends(come/parts); }
    bool before() const { return NN_SHARED && list.has(0) && list.at[8*list.taken[0]+6]; }     // the shared expert comes first, or not at all
    static constexpr uint32_t tiles_of(uint32_t part) { return part+1 < parts ? up_tiles : slot-(parts-1)*up_tiles; }
    // Is there room for the weights of the next expert? Those of the shared one take that of all others, so nothing of them may be left: in the format of the
    // others this memory has room for them twice, and one free slot does not say that they are gone.
    bool room() const {
        if (!asked) return true;
        const uint32_t got = come/parts;
        if (before() && (!got || !cb_pages_reservable_at_back(shared, get_local_cb_interface(shared).fifo_num_pages))) return false;
        return asked-got < slots && cb_pages_reservable_at_back(routed, waiting+slot);
    }
    void poll() {
        while (come < sent && have_read(id+come % ids)) {
            const uint32_t n = tiles_of(come % parts);
            cb_push_back(come < parts && before() ? shared : routed, n);
            waiting -= n;
            ++come;
        }
        while (list.has(asked) && can_read() && sent-come < ids && (begun || (room() && list.there(asked)))) ask();
    }
    // Every second page of up, and what this core has of down in every second unit
    void ask() {
        static_assert(unit_pages % 2 == 0);
        const Expert e = list[asked];
        const uint32_t bytes = e.shared ? NN_SHARED_PAGE : NN_PAGE, tile = bytes/page;                  // of 8 tiles, and of one
        const uint32_t first = first_unit(i, e.units), ups = with_up ? (first_unit(i+1, e.units)-first)*(unit_pages/2) : 0;
        const uint32_t to = base+(e.shared ? 0 : (asked-before()) % slots)*slot*tile;
        const uint32_t unit = unit_tiles/page/nn::banks*bytes;              // of a unit in a bank
        if (!begun) begun = true, waiting += slot;
        if (r < ups) {                                  // of four pages one mover has the even ones, of the next four the other one: both read from all banks
            const uint32_t n = 2*r+((r/4+side) & 1), u = first+n/unit_pages, p = n % unit_pages;
            noc_async_read_set_trid(id+sent % ids);
            noc_async_read_one_packet(nn::bank((e.turn+u+p) % nn::banks, e.address+u*unit+p/nn::banks*bytes), to+n*bytes, bytes);
            ++r;
            if (r % (unit_pages/2) == 0) ++sent;
            if (with_down || r < ups) return;
        } else if constexpr (with_down) {
            const uint32_t u = 2*(r-ups)+side;
            sent = (asked+1)*parts-1;                   // this core can have fewer units
            if (sent-come >= ids) return;
            if (u < e.units) {
                const uint32_t t = up_tiles+i*columns*piece, end = t+columns*piece, at = to+(down_at+u*columns*piece-t)*tile;
                noc_async_read_set_trid(id+sent % ids);
                for (uint32_t a = t; a < end;) {        // page by page
                    const uint32_t p = a/page, b = end < (p+1)*page ? end : (p+1)*page;
                    const uint32_t from = e.address+u*unit+p/nn::banks*bytes+a % page*tile;
                    noc_async_read_one_packet(nn::bank((e.turn+u+p) % nn::banks, from), at+a*tile, (b-a)*tile);
                    a = b;
                }
            }
            ++r;
            if (u+2 < e.units) return;
        }
        r = 0;
        begun = false;
        ++asked;
        sent = asked*parts;
    }
};
}  // namespace experts
