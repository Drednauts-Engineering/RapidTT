#include "nn_experts_pages.hpp"
#include "nn_experts_blocks.hpp"
#include "nn_experts_table.hpp"
#if NN_CARRY
#include "nn_carry.hpp"
#endif

// One core gets the counts of all rows as well, and makes the list of what there is to do (nn_experts_blocks.hpp), while the others write pairs.
using namespace table;
using ::experts::blocks, ::experts::sharers, ::experts::list_bytes;

namespace {
inline uint32_t arg(uint32_t i) { return get_common_arg_val<uint32_t>(i); }

#if NN_CARRY
// Calls the experts that live in RAM, and gets the page that says where all of them are, or will be (nn_carry.hpp). It takes the place of `places`.
// post: a free page of 64 bytes. Returns the number of the post.
inline uint32_t summon(uint32_t places, uint32_t post) {
    const uint32_t box = arg(BOX);
    noc_async_read_one_packet(nn::aside(0, box+carry::posted), post, 16);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t n = nn::words(post)[0], x[4] = {arg(LAYER) | carry::CHUNK, arg(PLACES), NN_ROWS-part+nn::words(arg(ROWS))[0], arg(COUNTS)};
    for (uint32_t i = 0; i < 4; ++i) nn::words(post)[i] = x[i];
    nn::settle(post+12);
    for (uint32_t k = 0; k < carry::USED; ++k) noc_async_write_one_packet(post, nn::aside(k, box+n%carry::SLOTS*carry::post_bytes), 64);
    noc_async_write_barrier();                          // for the counts, too
    for (uint32_t k = 0; k < carry::USED; ++k) noc_semaphore_inc(nn::aside(k, box+carry::posted), 1);
    const auto news = nn::words(arg(LATE)+carry::news);
    do invalidate_l1_cache(); while (news[0] != n+1);
    noc_async_read(nn::bank(nn::me() % carry::USED, arg(STAGE)), places, 8*table::experts);
    noc_async_read_barrier();
    noc_async_atomic_barrier();
    invalidate_l1_cache();
    return n+1;
}
#endif
}  // namespace

void kernel_main() {
    nn::mark(0);
    invalidate_l1_cache();
    constexpr uint32_t side = NN_SIDE;
    const uint32_t counts = get_write_ptr(cb_counts), places = (get_write_ptr(cb_places)+63) & ~63u, next = get_write_ptr(cb_next);
    if constexpr (side == 0) {
        noc_async_read_one_packet(nn::bank(0, arg(PLACES)), places, 8*(table::experts+NN_SHARED+1));
        noc_async_read_barrier();
        for (uint32_t p = 0; p < processors; ++p) nn::words(counts+said_at)[4*p] = 0, nn::words(counts+said_at)[4*p+3] = 0;
        nn::settle(nn::words(counts+said_at)+4*(processors-1)+3);
        nn::until(nn::words(get_semaphore(ARRIVED)), workers);
        cb_push_back(cb_counts, 1);
    } else {
        cb_wait_front(cb_counts, 1);
    }
    nn::mark(1);
    invalidate_l1_cache();
    collect(counts, places, next, side);
    if constexpr (side == 1) return;
    for (uint32_t p = 0; p < processors; ++p) nn::until(nn::words(counts+said_at)+4*p, 1);
    invalidate_l1_cache();
    nn::mark(2);

    constexpr uint32_t longest = NN_ROWS/rows;          // pages of an expert at most
    uint32_t pages_before[processors], pairs_before[processors], all_pages = 0, all_pairs = 0;
    for (uint32_t p = 0; p < processors; ++p) {
        const auto said = nn::words(counts+said_at)+4*p;
        pages_before[p] = all_pages;
        pairs_before[p] = all_pairs;
        all_pages += said[1];
        all_pairs += said[2];
    }
    const nn::word *const of = nn::words(next), *const place = nn::words(places);
    constexpr uint32_t count_bytes = (16*(table::experts+NN_SHARED)+63) & ~63u;
    const uint32_t list = get_write_ptr(cb_out), counted = list+list_bytes;
    const auto say = [&](uint32_t e, uint32_t page, uint32_t count, uint32_t pair, uint32_t all) __attribute__((always_inline)) {
        const auto to = nn::words(counted)+4*e;
        to[0] = page;
        to[1] = count;
        to[2] = pair;
        to[3] = all;
    };
    const auto publish = [&] {
        nn::settle(nn::words(counted)+4*(table::experts+NN_SHARED)-1);
        noc_async_write(counted, nn::bank(0, arg(COUNTS)), count_bytes);
    };
    const auto entry = [&](uint32_t i, uint32_t e, uint32_t page, uint32_t pages, uint32_t pair, uint32_t count) __attribute__((always_inline)) {
        const auto to = nn::words(list)+8+8*i;
        const uint32_t x[8] = {page, count, pair, place[2*e], place[2*e+1], pages, e == table::experts, e};
#pragma GCC unroll 8
        for (uint32_t j = 0; j < 8; ++j) to[j] = x[j];
    };
    uint32_t whole = all_pages;
    if constexpr (NN_SHARED) {
        const auto card = place+2*(table::experts+1);
        const uint32_t pages = (card[0]+1)*longest/card[1]-card[0]*longest/card[1];      // of this card
        whole += pages;
        say(table::experts, all_pages, rows*pages, all_pairs, NN_ROWS);
        for (uint32_t i = 0; i < sharers; ++i) {        // some can be empty
            const uint32_t first = i*pages/sharers, last = (i+1)*pages/sharers;
            entry(i, table::experts, all_pages+first, last-first, all_pairs+rows*first, rows*(last-first));
        }
    }
    uint32_t post = 0;
#if NN_CARRY
    for (uint32_t p = 0; p < processors; ++p)
        for (uint32_t e = 4*first_word(p); e < 4*first_word(p+1); ++e) say(e, of[4*e]+pages_before[p], of[4*e+1], of[4*e+2]+pairs_before[p], of[4*e+3]);
    publish();
    post = summon(places, counted+count_bytes);
#endif
    // The parts of an expert: f(first page, the one behind the last)
    const uint32_t most = 3*whole/(4*blocks)+1;
    const auto parts_of = [&](uint32_t pages, auto f) __attribute__((always_inline)) {
        if (pages <= most) return f(0, pages);
        const uint32_t n = (pages+most-1)/most;
        for (uint32_t i = 0; i < n; ++i) f(i*pages/n, (i+1)*pages/n);
    };
    // Which of the kinds that follow each other in the list: those with the most pages first, and all that have to come from RAM behind the others
    constexpr uint32_t kinds = (1+NN_CARRY)*(longest+1);
    const auto kind_of = [&](uint32_t e, uint32_t pages) __attribute__((always_inline)) {
        return longest-pages+(NN_CARRY && place[2*e+1] >> 16 ? longest+1 : 0);
    };
    uint32_t some = 0;                                                  // parts that have pages
    uint16_t begin[kinds+1] = {}, pages_of[table::experts];             // begin: for each kind, how many parts are of those before
    for (uint32_t e = 0; e < table::experts; e += 4) {
        const uint32_t x[4] = {of[4*e+1], of[4*e+5], of[4*e+9], of[4*e+13]};             // L1 answers late, but to many at a time
#pragma GCC unroll 4
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t n = (x[i]+rows-1)/rows;
            pages_of[e+i] = n;
            if (n) parts_of(n, [&](uint32_t a, uint32_t b) { ++begin[kind_of(e+i, b-a)+1], ++some; });
        }
    }
    for (uint32_t k = 1; k <= kinds; ++k) begin[k] += begin[k-1];
    for (uint32_t p = 0; p < processors; ++p) {
        for (uint32_t e = 4*first_word(p); e < 4*first_word(p+1); ++e) {
            const uint32_t pages = pages_of[e], x[4] = {of[4*e], of[4*e+1], of[4*e+2], of[4*e+3]};
            const uint32_t page = x[0]+pages_before[p], pair = x[2]+pairs_before[p];
            if constexpr (!NN_CARRY) say(e, page, x[1], pair, x[3]);
            if (pages) parts_of(pages, [&](uint32_t a, uint32_t b) {
                entry(sharers+begin[kind_of(e, b-a)]++, e, page+a, b-a, pair+rows*a, (b == pages ? x[1] : rows*b)-rows*a);
            });
        }
    }
    nn::words(list)[0] = sharers+some;
    nn::words(list)[1] = post;
    nn::settle(nn::words(list)+1);
    nn::settle(nn::words(list)+8*(sharers+some)+7);
    nn::mark(3);
    for (uint32_t b = 0; b < blocks; ++b) noc_async_write(list, near::page(arg(LIST), list_bytes, b), 32*(1+sharers+some));
    if constexpr (!NN_CARRY) publish();
    noc_async_write_barrier();
    nn::mark(4);
}
