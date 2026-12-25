#include "nn_experts_pages.hpp"
#include "nn_experts_table.hpp"

// Both movers of a core count its rows, send the counts to half of the others each, and add up a part of those that come. Then each writes the
// pairs of its rows.
using namespace table;

namespace {
constexpr uint32_t side = NN_SIDE;

inline uint32_t id_of(const nn::word* choice, uint32_t k) { return choice[ids_at/4+k/2] >> k % 2*16 & 0xffff; }
inline nn::word* flag(uint32_t which) { return nn::words(get_semaphore(which)); }

inline uint32_t arg(uint32_t i) { return get_common_arg_val<uint32_t>(i); }

struct Core {
    const uint32_t t = spread::number(), row = mine*t, live = NN_ROWS-part+nn::words(arg(ROWS))[0];
    const uint32_t choices = get_write_ptr(cb_choices), counts = get_write_ptr(cb_counts), next = get_write_ptr(cb_next);
    const uint32_t places = (get_write_ptr(cb_places)+63) & ~63u;       // [address, units] of every expert, and [card, cards]
    bool there(uint32_t r) const { return row+r < live; }
    const nn::word* choice(uint32_t r) const { return nn::words(choices+r*choice_bytes); }
};

// How many rows of this mover take each expert
inline void count(const Core& core) {
    alignas(4) uint8_t of[experts] = {};
    for (uint32_t r = side*half; r < (side+1)*half && core.there(r); ++r)
        for (uint32_t k = 0; k < chosen; ++k) ++of[id_of(core.choice(r), k)];
    const auto to = nn::words(core.counts+halves_at+side*experts);
    for (uint32_t w = 0; w < words; ++w) to[w] = reinterpret_cast<const uint32_t*>(of)[w];
    nn::settle(to+words-1);
}

void exchange(const Core& core) {
    const uint32_t ours = core.counts+core.t*experts, arrived = get_semaphore(ARRIVED);
    if constexpr (side == 0) {
        for (uint32_t r = 0, n; r < mine; r += n) {
            const uint32_t row = core.row+r, card = row % part/own, in = row % own, at = in % together;         // row `in` of those of a card
            n = together-at < mine-r ? together-at : mine-r;
            if (n > own-in) n = own-in;
            noc_async_read_one_packet(nn::page(arg(CHOICES+row/part), 4096, card*own_pages+in/together, at*choice_bytes), core.choices+r*choice_bytes, n*choice_bytes);
        }
        noc_async_read_one_packet(nn::bank(0, arg(PLACES)), core.places, 8*(experts+NN_SHARED+1));
        noc_async_read_barrier();
        *flag(HERE) = 1;
        invalidate_l1_cache();
        count(core);
        nn::until(flag(COUNTED), 1);
        invalidate_l1_cache();
        const auto a = nn::words(core.counts+halves_at), to = nn::words(ours);
        for (uint32_t w = 0; w < words; ++w) to[w] = a[w]+a[words+w];
        for (uint32_t p = 0; p < processors; ++p) nn::words(core.counts+said_at)[4*p] = 0, nn::words(core.counts+said_at)[4*p+3] = 0;
        nn::settle(to+words-1);
        nn::settle(nn::words(core.counts+said_at)+4*(processors-1)+3);
        *flag(READY) = 1;
    } else {
        nn::until(flag(HERE), 1);
        invalidate_l1_cache();
        count(core);
        *flag(COUNTED) = 1;
        nn::until(flag(READY), 1);
        noc_async_write_one_packet(ours, nn::at(planner, ours), experts);
    }
    for (uint32_t u = side; u < workers; u += 2) if (u != core.t) noc_async_write_one_packet(ours, nn::at(spread::core(u), ours), experts);
    nn::mark(1);
    noc_async_write_barrier();
    for (uint32_t u = side; u < workers; u += 2) if (u != core.t) nn::raise(spread::core(u), arrived);
    if constexpr (side == 0) {
        nn::until(nn::words(arrived), workers-1);
        cb_push_back(cb_counts, 1);
    } else {
        nn::raise(planner, arrived);
        cb_wait_front(cb_counts, 1);
    }
    nn::mark(2);
    invalidate_l1_cache();
    number(core.counts, core.places, core.next, core.t, side);
    for (uint32_t p = 0; p < processors; ++p) nn::until(nn::words(core.counts+said_at)+4*p, 1);
    invalidate_l1_cache();
    nn::mark(3);
}

void write(const Core& core) {
    const uint32_t pairs = arg(PAIRS), lines = arg(LINES);
    const uint32_t out = get_write_ptr(cb_out)+side*half*(16*chosen+line_page), line = out+half*16*chosen;
    const uint32_t spare = get_write_ptr(cb_out)+mine*(16*chosen+line_page);
    // What the experts of each processor begin with
    uint32_t pages_before[processors], pairs_before[processors], all_pages = 0, all_pairs = 0;
    uint8_t part_of[words];
    for (uint32_t p = 0; p < processors; ++p) {
        const auto said = nn::words(core.counts+said_at)+4*p;
        pages_before[p] = rows*all_pages;
        pairs_before[p] = all_pairs;
        all_pages += said[1];
        all_pairs += said[2];
        for (uint32_t w = first_word(p); w < first_word(p+1); ++w) part_of[w] = p;
    }
    // The rows for which this card computes the shared expert
    const auto card = nn::words(core.places)+2*(experts+NN_SHARED);
    const uint32_t from_row = card[0]*(NN_ROWS/rows)/card[1]*rows, to_row = (card[0]+1)*(NN_ROWS/rows)/card[1]*rows;

    uint64_t to[half*chosen < 256 ? half*chosen : 256];                 // so many at a time
    uint32_t n = 0;
    const auto send = [&] {
        for (uint32_t i = 0; i < n; ++i) noc_async_write_one_packet(out+16*i+uint32_t(to[i]) % 16, to[i], 8);
        n = 0;
    };
    const auto next = nn::words(core.next)+2*side;
    for (uint32_t r = side*half; r < (side+1)*half; ++r) {
        const auto of = nn::words(line+r % half*line_page);
        const uint32_t row = core.row+r;
        uint32_t j = 0;
        if (core.there(r)) {
            const auto choice = core.choice(r);
            for (uint32_t k = 0; k < chosen; ++k) {
                const uint32_t e = id_of(choice, k), p = part_of[e/4];
                const auto its = next+4*e;
                const uint32_t at = its[0], number = its[1];
                if (at == none) continue;               // another card has this expert
                its[0] = at+1;
                its[1] = number+1;
                of[j++] = number+pairs_before[p];
                const uint32_t slot = at+pages_before[p];
                const auto pair = nn::words(out+16*n+8*(slot % 2));     // L1 wants the same place in 16 bytes there
                pair[0] = row;
                pair[1] = choice[k];
                to[n++] = near::page(pairs, pair_page, slot/rows, 8*(slot % rows));
            }
            if (NN_SHARED && row >= from_row && row < to_row) of[j++] = all_pairs+row-from_row;
        }
        while (j < line_page/4) of[j++] = none;
        if (n+chosen > sizeof(to)/8 || r+1 == (side+1)*half) {
            nn::settle(of+line_page/4-1);
            send();
            if (r+1 < (side+1)*half) noc_async_writes_flushed();        // their places are used again
        }
    }
    nn::mark(4);
    for (uint32_t r = side*half; r < (side+1)*half; ++r)
        noc_async_write_one_packet(line+r % half*line_page, near::page(lines, line_page, core.row+r), line_page);

    if constexpr (NN_SHARED && side == 1) {             // whole pages of pairs
        for (uint32_t r = 0; r < mine; r += rows) {
            const uint32_t row = core.row+r;
            if (row < from_row || row >= to_row) continue;
            const auto own = nn::words(spare+8*r);
            for (uint32_t i = 0; i < rows; ++i) {
                own[2*i] = row+i;
                own[2*i+1] = core.there(r+i) ? core.choice(r+i)[gate_at/4] : 0;
            }
            nn::settle(own+2*rows-1);
            noc_async_write_one_packet(spare+8*r, near::page(pairs, pair_page, all_pages+(row-from_row)/rows), pair_page);
        }
    }
}
}  // namespace

void kernel_main() {
    nn::mark(0);
    invalidate_l1_cache();
    const Core core;
    exchange(core);
    write(core);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    nn::mark(5);
}
