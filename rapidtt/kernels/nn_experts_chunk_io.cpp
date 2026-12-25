#include "mcast.hpp"  // ring: the cores of a block, each to all others of it, on NoC 1 and with separate rows on both
#include "nn_experts_chunk.hpp"
#include "nn_experts_list.hpp"
#if NN_SPARSE
#include "nn_experts_chunk_tiles.hpp"
#endif

// Both movers of a core read its weights, each half of them on its own NoC. The first one also reads the pages of pairs and the rows of x
// that they name, and writes what the block has computed. The second one exchanges x and h with the other cores of the block.
using namespace experts;

namespace {
#if NN_SPARSE
using Load = Rows;
#else
using Load = Weights;
#endif
inline uint32_t arg(uint32_t i) { return get_common_arg_val<uint32_t>(i); }

// The rows of x stand in the L1 of all cores: every row is read for each of its experts, in eight parts. The GDDR would take much longer. r: of the whole
// chunk, whose parts have NN_ROWS rows
inline uint64_t row_of_x(uint32_t r, uint32_t offset) { return near::page(arg(XS+r/NN_ROWS), 64*width, r % NN_ROWS, offset); }

// The results, in rows, to the places of their pairs, or this core's part of h to its place in the page of the pairs. All requests to read go
// through the virtual channel that writes have by default, and these would stand in line behind those for the weights.
struct Results {
    static constexpr uint32_t cb = with_down ? cb_y : cb_own_h, tiles = with_down ? piece : given;
    static constexpr uint8_t other_way = 3;
    const List& list;
    const uint32_t i, to = arg(TO);
    Cursor now{list};
    uint32_t pages = 0;                                 // that have been computed

    bool done() const { return list.ends(now.q); }
    void poll() {
        if (!cb_pages_available_at_front(cb, tiles)) return;
        ++pages;
        const Expert e = list[now.q];
        const uint32_t from = get_read_ptr(cb);
        if constexpr (with_down) {
            const uint32_t left = e.count-32*now.p;
            for (uint32_t r = 0; r < (left < 32 ? left : 32); ++r)
                noc_async_write_one_packet(from+r*line, nn::page(to, 64*width, e.first_pair+32*now.p+r, i*line), line, noc_index, other_way);
        } else {
            const uint32_t first = first_unit(i, e.units), end = first_unit(i+1, e.units), at = first*columns*2048;
            if (first < end) noc_async_write_one_packet(from, page_of_h(e.first_page+now.p, at), (end-first)*columns*2048, noc_index, other_way);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb, tiles);
        now.next();
    }
};

// The pages of pairs, and the part of the rows of x that this core makes tiles of. The compute kernel gets a job for each.
struct Pages {
    static constexpr uint32_t ahead = 2, id = NN_SLOTS+2, id_x = id+ahead;
    const List& list;
    const Results& results;
    const uint32_t i, pairs = arg(PAIRS);
    const uint32_t room = get_write_ptr(cb_pairs), base = get_write_ptr(cb_rows), job = get_write_ptr(cb_jobs);
    Cursor next{list}, now{list};                       // whose pairs, and whose rows are asked for next
    uint32_t asked = 0, begun = 0, got = 0;             // pages of pairs, pages of rows, and those that have come
    bool stopped = false;

    bool done() const { return stopped; }
    void poll() {
        if (got < begun && have_read(id_x+got % ahead)) {
            cb_push_back(cb_rows, piece);
            cb_push_back(cb_jobs, 1);
            ++got;
        }
        if (got == begun && list.ends(now.q)) {
            if (stopped || got-results.pages == jobs) return;
            nn::words(job+got % jobs*job_bytes)[0] = STOP;
            nn::settle(job+got % jobs*job_bytes);       // the compute kernel must not find an old job there
            cb_push_back(cb_jobs, 1);
            stopped = true;
            return;
        }
        if (!can_read()) return;
        if (asked-begun < ahead && list.has(next.q)) {
            noc_async_read_set_trid(id+asked % ahead);
            noc_async_read_one_packet(near::page(pairs, 8*most, list[next.q].first_page+next.p), room+asked % ahead*8*most, 8*most);
            next.next();
            ++asked;
            return;
        }
        if (begun == asked || begun-got == ahead || !have_read(id+begun % ahead)) return;
        if (!cb_pages_reservable_at_back(cb_rows, (begun-got+1)*piece) || begun-results.pages == jobs) return;
        invalidate_l1_cache();
        const Expert e = list[now.q];
        const auto from = nn::words(room+begun % ahead*8*most), to = nn::words(job+begun % jobs*job_bytes);
        const uint32_t left = e.count-32*now.p, n = left < 32 ? left : 32;     // behind them are pairs of nobody
        uint32_t what = (now.p ? 0 : NEW) | (now.p+1 == e.pages ? LAST : 0) | (e.shared ? SHARED : 0);
#if NN_SPARSE
        if (trim(e.address, e.pages)) what |= TRIM;
#endif
        to[0] = what;
        to[1] = e.units;
        to[2] = n;
        noc_async_read_set_trid(id_x+begun % ahead);
        for (uint32_t r = 0, at = base+begun % NN_ROOMS*32*line; r < n; ++r, at += line) {
            const uint32_t weight = from[2*r+1];
            to[32+2*r] = bring(r, false, weight & 0xffff);
            to[33+2*r] = bring(r, true, weight >> 16);
            noc_async_read_one_packet(row_of_x(from[2*r], i*line), at, line);
        }
        for (uint32_t r = n; r % 4; ++r) to[32+2*r] = to[33+2*r] = bring(r, true, 0);
        nn::settle(to+31+(n+3)/4*8);                    // the last word: the compute kernel is told later that they are there
        ++begun;
        now.next();
    }
};

// x and h, from every core of the block to all others. Each has a word there with three numbers of pages: of how many it has sent its part of x, of how
// many that of h, and with how many h it is done. Of each there are the last ten bits. The next x takes the place of the one `depth` pages before when h of
// that page has come from all cores: then nobody reads it any more. The next h does when all cores are done with the one before. If h stays where it is,
// the second number says of how many pages the core needs x no more.
struct Exchange {
    enum : uint32_t { X = 0, H = 10, DONE = 20 };       // where they are in the word
    const List& list;
    const uint32_t block, i, x = get_write_ptr(cb_x), h = with_down ? get_write_ptr(cb_h) : 0;
    Cursor now{list};                                   // whose h is sent next, or whose x this core has done with next
    uint32_t x_sent = 0, h_sent = 0, x_got = 0, h_got = 0, x_free = 0, h_free = 0;     // pages. free: our parts whose place is free again
    uint32_t told = 0, over = 0;                        // the last number as the others know it, and the pages with whose h, or x, all are done

    bool done() const { return list.ends(now.q) && (with_down ? h_got == h_sent : told == x_free); }
    uint64_t all(uint32_t address) const { return nn::over(core_of(block, 0), core_of(block, size-1), address); }
    void send(uint32_t from, uint32_t bytes) {
        const uint32_t flag = get_semaphore(i);
        if (bytes) mcast::write(from, all(from), bytes, size-1);
        noc_async_write_barrier();                      // also for the flag before: its word may change now
        *nn::words(flag) = x_sent % 1024 << X | (with_down ? h_sent : x_free) % 1024 << H | h_free % 1024 << DONE;
        nn::settle(flag);
        mcast::flag(flag, all(flag), size-1);
        told = with_down ? h_free : x_free;
    }
    // Whether a number of all cores is more than n. It is never less, and never by 1024 more.
    bool more(uint32_t which, uint32_t n) const {
        for (uint32_t k = 0; k < size; ++k)
            if ((*nn::words(get_semaphore(k)) >> which & 1023) == n % 1024) return false;
        return true;
    }
    void poll() {
        if (more(X, x_got) && cb_pages_reservable_at_back(cb_x, width)) cb_push_back(cb_x, width), ++x_got;
        if (x_free < x_got && cb_pages_reservable_at_back(cb_x, (depth-(x_got-x_free-1))*width)) {
            cb_pop_front(cb_own_x, width);
            ++x_free;
            if constexpr (!with_down) now.next();
        }
        if constexpr (with_down) {
            if (more(H, h_got) && cb_pages_reservable_at_back(cb_h, inner)) cb_push_back(cb_h, inner), ++h_got;
            if (h_free < h_got && cb_pages_reservable_at_back(cb_h, (depth-(h_got-h_free-1))*inner)) cb_pop_front(cb_own_h, inner), ++h_free;
            if (over < h_sent && more(DONE, over)) ++over;
        } else if (over < x_free && more(H, over)) {
            ++over;
        }
        if (x_sent < (with_down ? h_got : over)+depth && cb_pages_available_at_front(cb_own_x, (x_sent-x_free+1)*width)) {
            const uint32_t from = x+(x_sent++ % depth*width+i*piece)*2048;
            send(from, piece*2048);
        }
        if (with_down && h_sent < over+depth && cb_pages_available_at_front(cb_own_h, (h_sent-h_free+1)*inner)) {
            const Expert e = list[now.q];
            const uint32_t n = e.units, first = first_unit(i, n), end = first_unit(i+1, n);
            const uint32_t from = h+(h_sent++ % depth*inner+first*columns)*2048;
#if NN_SPARSE
            if (trim(e.address, e.pages)) Rows::here(now.q, from);
#endif
            send(from, (end-first)*columns*2048);
            now.next();
        }
        if (told != (with_down ? h_free : x_free)) send(0, 0);
    }
};

// The first core of a block takes the next expert for it when there is room for the weights, and tells the others: a number that whoever asks
// gets, and that is one more for the next one who does. If the compute kernel goes ahead (`ahead`), it has to know what comes behind the experts whose weights
// are here: then the next one is taken as soon as the last one has been asked for.
struct Taker {
    const List& list;
    const Load& weights;
    const uint32_t block;
    uint32_t known;                                     // that the block has taken so far
    bool asked = false, ended = false;

    // If all blocks begin with the longest products, the GDDR runs out of work while they compute. For each of those take three
    // short ones from the other end. Leave the last eighth in place: no block should have a long product at the very end.
    uint32_t entry(uint32_t n) const {
        if constexpr (!NN_CARRY && !NN_SPARSE && !NN_SHARED && NN_KIND == 1 && width == 24 && units == 8 && slices == 1) {
            const uint32_t end = list.all()*7/8 & ~3u;
            if (n < end) return n%4 ? end-3*(n/4)-n%4 : n/4;
        }
        return sharers+n;
    }

    void poll() {
        const auto answer = nn::words(MEM_NOC_ATOMIC_RET_VAL_ADDR);     // of any atomic, and there are no others on this core
        if (ended || *nn::words(get_semaphore(HEARING)) != size-1) return;
        if (!asked) {
            if (weights.asked < known || !(ahead || weights.room())) return;
            *answer = List::end;
            nn::settle(answer);
            noc_semaphore_inc(nn::at(counter, get_semaphore(TICKET)), 1);
            asked = true;
        } else if (const uint32_t n = *answer; n != List::end) {
            asked = false;
            ended = sharers+n >= list.all();
            const auto to = list.taken+known++;
            *to = ended ? List::end : entry(n)+1;
            nn::settle(to);
            const uint32_t at = reinterpret_cast<uint32_t>(to);
            mcast::flag(at, nn::over(core_of(block, 0), core_of(block, size-1), at), size-1);
        }
    }
};
}  // namespace

void kernel_main() {
    nn::mark(0);
    invalidate_l1_cache();
    const Seat me = seat();
    if (me.block == blocks) return;
    List list;
    // The last blocks begin with a part of the shared expert, if there is one for them: of a few pages some parts have none.
    const auto shares = [&]() -> uint32_t { return me.block+sharers >= blocks && list.at[8*(me.block+sharers-blocks+1)+5]; };
    if constexpr (side == 0) {
        noc_async_read(near::page(arg(LIST), list_bytes, me.block), get_write_ptr(cb_plan), list_bytes);
        for (uint32_t q = 0; q < entries*slices+1; ++q) list.taken[q] = 0;
#if NN_SPARSE
        Rows::clear();
#endif
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (shares()) list.taken[0] = me.block+sharers-blocks+1;
        nn::settle(list.taken+entries*slices);
        nn::settle(list.taken);
        cb_reserve_back(cb_plan, 1);
        cb_push_back(cb_plan, 1);
    } else {
        cb_wait_front(cb_plan, 1);
        if (me.i) nn::raise(core_of(me.block, 0), get_semaphore(HEARING));
    }
    invalidate_l1_cache();
    nn::mark(1);
    Load weights{list, me.i};
    if constexpr (side == 0) {
        Results results{list, me.i};
        Pages pages{list, results, me.i};
        while (!(weights.done() && pages.done() && results.done())) {
            invalidate_l1_cache();
            pages.poll();
            weights.poll();
            results.poll();
        }
    } else {
        Exchange exchange{list, me.block, me.i};
        Taker taker{list, weights, me.block, shares()};
        while (!(weights.done() && exchange.done())) {
            invalidate_l1_cache();
            weights.poll();
            exchange.poll();
            if (!me.i) taker.poll();
        }
    }
    noc_async_read_set_trid(0);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    if (side == 1 && !me.i) note_taken(list);
#if NN_SPARSE && defined(NN_MARKS)
    nn::mark(3, weights.making);
    if (!side) nn::words(NN_MARKS)[4] = weights.made;
    if constexpr (selective) {                         // side 1's own marks are for note_taken
        const auto at = nn::words(NN_MARKS);
        if (side) at[5] = weights.trimmed, at[6] = weights.choosing.clocks;
        at[7+side] = weights.requested;
    }
#endif
    nn::mark(2);
}
