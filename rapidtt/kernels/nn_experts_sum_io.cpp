#include "nn_experts_sum.hpp"
#include "nn_experts_list.hpp"

// The first mover takes the experts, reads half of their weights and the pages of h, and in the end it writes the tiles of y. The second one
// reads the other half of the weights, and moves the runs, as a worker and as a home.
using namespace experts;

namespace {
// In the large chunks of Qwen4, split the traffic of h and y between the NoCs. All workers of a part use the same NoC for their counter.
constexpr bool spread = NN_SHARED && NN_ROWS >= 8192 && piece == nn::banks;

// The next expert is the one whose number the counter had. For the next core that asks it is one more. The answer comes to a word of its own: all
// other counts of this core give theirs to the same one.
struct Taker {
    const List& list;
    const Weights& weights;
    const uint32_t i;
    nn::word* const answer = nn::words(get_semaphore(ANSWER));
    uint32_t known = 0;
    bool asked = false, ended = false;

    void poll() {
        if (ended) return;
        if (!asked) {
            if (weights.asked < known || !weights.room()) return;
            *answer = List::end;
            nn::settle(answer);
            noc_fast_atomic_increment<noc_mode, true>(noc_index, write_at_cmd_buf, nn::at(counter, get_semaphore(TICKET+i)),
                                                      NOC_UNICAST_WRITE_VC, 1, 31, false, false, reinterpret_cast<uint32_t>(answer));
            asked = true;
        } else if (const uint32_t n = *answer; n != List::end) {
            asked = false;
            ended = n >= list.at[0];
            if (!ended && !list.at[8*(n+1)+5]) return;  // a part of the shared expert without pages
            list.taken[known++] = ended ? List::end : n+1;
            nn::settle(list.taken+known-1);
        }
    }
};

// h of the pages of the experts that were taken. The workers of a part begin with the first experts at the same time, each at another place, and
// what one of them does next is for another home: the homes should all have something to do.
struct Pages {
    static constexpr uint32_t id = NN_SLOTS+2, starts = spread ? homes*size : homes;
    const List& list;
    const uint32_t start, room = get_write_ptr(cb_pairs), base = get_write_ptr(cb_h), what = get_write_ptr(cb_pages), notes_at = get_write_ptr(cb_notes);
    uint32_t q = 0, k = 0, p = 0, stride = 1;           // the expert, how many of its pages have been asked for, and the next one
    uint32_t asked = 0, got = 0, made = 0;              // made: with notes
    uint32_t flags[pages_in], pairs_of[pages_in];
    bool stopped = false;

    static uint32_t stride_of(uint32_t n) {             // a step through all of n pages
        uint32_t s = n > 3 ? 3*n/8 : 1;
        const auto shared = [n](uint32_t a) { uint32_t b = n; while (b) { const uint32_t c = a % b; a = b; b = c; } return a; };
        while (shared(s) != 1) ++s;
        return s;
    }
    void write_notes(uint32_t place) {
        const auto pair = nn::words(room+place*8*rows), to = nn::words(notes_at+made % (pages_in+pages_out)*page_of_notes);
        const uint32_t n = pairs_of[place];
        uint32_t count = 0;
        for (uint32_t j = 0; j < n;) {
            uint32_t r = pair[2*j];
            const uint32_t home = home_of(r/rows), from = rows*first_of(home), end = rows*first_of(home+1), first = j;
            const auto note = to+note_words*++count;
            uint32_t some = 0, bits = 0, k = 1;
            do {
                some |= (r-from) << bits;
                bits += a_row;
                if (bits == 3*a_row) note[word_of(k++)] = some, some = bits = 0;
                ++j;
            } while (j < n && (r = pair[2*j]) < end);
            if (bits) note[word_of(k)] = some;
            note[word_of(0)] = first | (j-first) << 8;
            note[0] = home;
        }
        to[0] = count;
        to[1] = n;
        nn::settle(to+1);
        ++made;
    }
    void poll() {
        if (stopped) return;
        if (got < asked && have_read(id+got % pages_in)) {
            const uint32_t place = got % pages_in;
            invalidate_l1_cache();
            write_notes(place);
            nn::words(what+16*(got % pages_in))[0] = flags[place];
            nn::settle(nn::words(what+16*(got % pages_in)));
            cb_push_back(cb_notes, 1);
            cb_push_back(cb_h, inner);
            cb_push_back(cb_pages, 1);
            ++got;
            return;
        }
        if (got == asked && list.ends(q)) {
            if (!cb_pages_reservable_at_back(cb_pages, 1)) return;
            nn::words(what+16*(got % pages_in))[0] = STOP;
            nn::settle(nn::words(what+16*(got % pages_in)));
            cb_push_back(cb_pages, 1);
            stopped = true;
            return;
        }
        const uint32_t ahead = asked-got+1;
        if (!list.has(q) || ahead > pages_in || !can_read() || !cb_pages_reservable_at_back(cb_h, ahead*inner) ||
            !cb_pages_reservable_at_back(cb_pages, ahead) || !cb_pages_reservable_at_back(cb_notes, ahead)) return;
        const Expert e = list[q];
        if (!k) stride = stride_of(e.pages), p = start*e.pages/starts;
        const uint32_t place = asked % pages_in, left = e.count-rows*p, to = base+place*inner_bytes;
        noc_async_read_set_trid(id+place);
        for (uint32_t a = 0; a < inner_bytes; a += NOC_MAX_BURST_SIZE)
            noc_async_read_one_packet(page_of_h(e.first_page+p, a), to+a, inner_bytes-a < NOC_MAX_BURST_SIZE ? inner_bytes-a : NOC_MAX_BURST_SIZE);
        noc_async_read_one_packet(near::page(get_common_arg_val<uint32_t>(1), 8*rows, e.first_page+p), room+place*8*rows, 8*rows);
        flags[place] = (k+1 == e.pages ? LAST : 0) | (e.shared ? SHARED : 0);
        pairs_of[place] = left < rows ? left : rows;
        p += stride;
        while (p >= e.pages) p -= e.pages;
        if (++k == e.pages) k = 0, ++q;
        ++asked;
    }
};

// What a worker has computed: it tells the homes, and gives a place free when all pairs of its page have been fetched.
struct Worker {
    const List& list;
    const uint32_t block, i, mail = get_write_ptr(cb_mail);
    Cursor now{list};                                   // the page that the homes hear of next
    uint32_t told = 0, freed = 0, sent[homes] = {}, pairs_of[pages_out];
    bool over = false;

    bool done() const { return over && freed == told; }
    // A note, ready but for its number
    void send(uint32_t home, uint32_t note) {
        const uint32_t n = ++sent[home];
        const auto to = nn::words(note);
#pragma GCC unroll 4
        for (uint32_t k = 0; k < note_words; k += 4) to[k] = n;
        nn::settle(to+note_words-4);
        noc_async_write_one_packet(note, nn::at(core_of(home, i), mail+(block*notes+(n-1) % notes)*note_bytes), note_bytes);
    }
    void poll() {
        if (freed < told) {
            const auto fetched = nn::words(get_semaphore(FETCHED+freed % pages_out));
            if (*fetched == pairs_of[freed % pages_out]) {
                *fetched = 0;
                nn::settle(fetched);
                cb_pop_front(cb_y, piece);
                ++freed;
            }
        }
        if (over || *nn::words(get_semaphore(READY)) != homes) return;
        if (list.ends(now.q)) {
            const uint32_t note = get_read_ptr(cb_notes);                   // there are no others
            nn::words(note)[word_of(0)] = 0;            // no pairs
            for (uint32_t home = 0; home < homes; ++home) {
                send(home, note);
                noc_async_writes_flushed();             // the next one has another number
            }
            over = true;
        } else if (told-freed < pages_out && cb_pages_available_at_front(cb_y, (told-freed+1)*piece)) {
            const uint32_t notes_of = get_read_ptr(cb_notes), count = nn::words(notes_of)[0];
            pairs_of[told % pages_out] = nn::words(notes_of)[1];
            for (uint32_t k = 1; k <= count; ++k) {
                const auto note = nn::words(notes_of+k*note_bytes);
                note[word_of(0)] = note[word_of(0)] | told % pages_out << 16;
                send(note[0], notes_of+k*note_bytes);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_notes, 1);
            now.next();
            ++told;
        }
    }
};

// The runs for the rows of this home. Those that it fetches stand behind each other in a ring of tiles, each run from a tile on. One that does not fit
// in before the end of the ring comes in two parts.
struct Home {
    static constexpr uint32_t id = NN_SLOTS+2, fetches = 6;
    const uint32_t i, mail = get_write_ptr(cb_mail), ring = get_write_ptr(cb_in), said = get_write_ptr(cb_runs), y = get_write_ptr(cb_y);
    struct Fetch { uint32_t worker, place, pairs, tiles; } fetch[fetches];
    uint32_t asked = 0, got = 0, added = 0, at = 0, waiting = 0;            // runs, the next tile of the ring, and tiles that are on their way
    uint32_t heard[homes] = {}, ended = 0, who = 0;     // notes of each worker, the workers that are done, and which one is asked next
    uint32_t left = 0, place = 0, first = 0, before = 0;                    // of the note in work: pairs to fetch, and those that have been fetched
    bool over = false;

    bool done() const { return over; }
    // Notes that have come completely
    bool here(uint32_t w) const {
        const auto note = nn::words(mail+(w*notes+heard[w] % notes)*note_bytes);
        const uint32_t n = heard[w]+1;
        return note[0] == n && note[4] == n && note[8] == n && note[12] == n;
    }
    nn::word* note() const { return nn::words(mail+(who*notes+heard[who] % notes)*note_bytes); }
    void poll() {
        if (got < asked && have_read(id+got % fetches)) {
            const Fetch& f = fetch[got % fetches];
            cb_push_back(cb_in, f.tiles);
            cb_push_back(cb_runs, 1);
            nn::raise(core_of(f.worker, i), get_semaphore(FETCHED+f.place), f.pairs);
            waiting -= f.tiles;
            ++got;
        }
        while (cb_pages_available_at_front(cb_added, 1)) cb_pop_front(cb_added, 1), ++added;
        if (over) return;
        if (ended == homes) {
            if (got < asked || asked-added == runs || !cb_pages_reservable_at_back(cb_runs, 1)) return;
            nn::words(said+asked % runs*run_bytes)[0] = 0;
            nn::settle(nn::words(said+asked % runs*run_bytes));
            cb_push_back(cb_runs, 1);
            over = true;
            return;
        }
        if (!left) {
            for (uint32_t k = 0; k < homes && !here(who); ++k) who = who+1 == homes ? 0 : who+1;
            if (!here(who)) return;
            const uint32_t what = note()[word_of(0)];
            left = what >> 8 & 0xff;
            if (!left) {
                ++heard[who];
                ++ended;
                return;
            }
            first = what & 0xff;
            place = what >> 16;
            before = 0;
        }
        if (asked-got == fetches || asked-added == runs || !can_read()) return;
        const uint32_t fits = (run_tiles-at)*in_tile, n = left < fits ? left : fits, tiles = (n+in_tile-1)/in_tile;
        if (!cb_pages_reservable_at_back(cb_in, waiting+tiles) || !cb_pages_reservable_at_back(cb_runs, asked-got+1)) return;
        const auto from = note();
        const auto to = nn::words(said+asked % runs*run_bytes);
        const auto row = [&](uint32_t k) { return from[word_of(1+k/3)] >> k % 3*a_row & ((1 << a_row)-1); };
        to[0] = n;
        for (uint32_t k = 0; k < n; k += 2) to[1+k/2] = row(before+k) | (k+1 < n ? row(before+k+1) << 16 : 0);
        nn::settle(to+1+(n-1)/2);
        noc_async_read_set_trid(id+asked % fetches);
        noc_async_read_one_packet(nn::at(core_of(who, i), y+(place*rows+first+before)*line), ring+at*2048, n*line);
        fetch[asked % fetches] = {who, place, n, tiles};
        waiting += tiles;
        at = at+tiles == run_tiles ? 0 : at+tiles;
        before += n;
        left -= n;
        ++asked;
        if (!left) {
            ++heard[who];
            who = who+1 == homes ? 0 : who+1;           // the others next
        }
    }
};

// The sums become 0 while the first weights are on their way. A little of that is done by the processor, and then the NoC copies what is 0 already. Behind
// that come the tiles that the FPU takes for the grid, and the homes tell the workers that they are ready.
struct Start {
    static constexpr uint32_t bytes = most_high*rows*piece*128, begin = 256;
    static_assert(bytes >= 2*go_down*1088);             // enough zeros for the tiles
    const uint32_t i, sums = get_write_ptr(cb_sums);
    uint32_t have = begin;                              // bytes that are 0, or will be when what was sent has landed
    bool copied = false, done = false;

    static bool free() { return noc_cmd_buf_ready(noc_index, write_cmd_buf); }
    static bool landed() { return free() && ncrisc_noc_nonposted_writes_flushed(noc_index); }
    void zeros(uint32_t to, uint32_t n) const { noc_async_write_one_packet(sums, nn::at(nn::me(), to), n); }
    // one: 1 in the first column of the left faces
    static void one() {
        const auto to = nn::words(get_write_ptr(cb_one));
        for (uint32_t r = 0; r < 16; ++r) to[8*r] = to[256+8*r] = 0x3f80;
    }
    // Tiles in BFP: a number in the first row, for each column of DST, and its negative. y+anchor-anchor is y in whole steps of 2^-NN_GRID, for next to
    // the anchor FP32 has just these. A tile has an exponent for each row of a face, 16 bytes for a face, and then the mantissas with their signs.
    static uint32_t anchors(uint32_t cb, uint32_t bits) {
        constexpr uint32_t exponent = 127+23-NN_GRID;   // 1.75 x 2^(23-NN_GRID)
        const uint32_t tile = 16+32*bits;               // words
        const auto to = nn::words(get_write_ptr(cb));
        for (uint32_t t = 0; t < 2*go_down; ++t) {
            const uint32_t value = bits == 4 ? (t < go_down ? 0x77777777 : 0xffffffff) : t < go_down ? 0x70707070 : 0xf0f0f0f0;
            for (uint32_t face = 0; face < 2; ++face) {
                to[t*tile+4*face] = exponent;
                for (uint32_t k = 0; k < bits/2; ++k) to[t*tile+16+8*bits*face+k] = value;
            }
        }
        return reinterpret_cast<uint32_t>(to+(2*go_down-1)*tile+16+8*bits+bits/2-1);       // what is written last
    }
    void run() {
        for (uint32_t k = 0; k < begin/4; ++k) nn::words(sums)[k] = 0;
        nn::settle(nn::words(sums)+begin/4-1);
    }
    void poll() {
        if (done || !free()) return;
        if (have < bytes) {
            if (have <= NOC_MAX_BURST_SIZE && !landed()) return;            // this copies what the ones before it have written
            const uint32_t most = have < NOC_MAX_BURST_SIZE ? have : NOC_MAX_BURST_SIZE, left = bytes-have, n = left < most ? left : most;
            zeros(sums+have, n);
            have += n;
        } else if (!copied) {
            if (!landed()) return;
            zeros(get_write_ptr(cb_one), 2048);
            zeros(get_write_ptr(cb_anchor), 2*go_down*(64+128*NN_BITS));
            if constexpr (NN_SHARED) zeros(get_write_ptr(cb_shared_anchor), 2*go_down*(64+128*NN_SHARED_BITS));
            copied = true;
        } else if (landed()) {
            one();
            uint32_t last = anchors(cb_anchor, NN_BITS);
            if constexpr (NN_SHARED) last = anchors(cb_shared_anchor, NN_SHARED_BITS);
            nn::settle(last);
            cb_push_back(cb_one, 1);
            for (uint32_t b = 0; b < homes; ++b) nn::raise(core_of(b, i), get_semaphore(READY));
            done = true;
            nn::mark(1);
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
    if (side == (spread && me.i < size/2)) {
        noc_async_read(near::page(get_common_arg_val<uint32_t>(2), list_bytes, me.block), get_write_ptr(cb_plan), list_bytes);
        for (uint32_t q = 0; q < entries+1; ++q) list.taken[q] = 0;
        nn::settle(list.taken+entries);
        noc_async_read_barrier();
        invalidate_l1_cache();
        cb_reserve_back(cb_plan, 1);
        cb_push_back(cb_plan, 1);
        nn::mark(1);
        Weights weights{list, me.i};
        Taker taker{list, weights, me.i};
        // Start the eight parts an eighth of an expert apart rather than all at the same page of h in one L1.
        Pages pages{list, spread ? (me.block*size+me.i*homes) % Pages::starts : me.block};
        while (!(weights.done() && pages.stopped)) {
            invalidate_l1_cache();
            taker.poll();
            weights.poll();
            pages.poll();
        }
        noc_async_read_set_trid(0);
        noc_async_atomic_barrier();
        // Where the answers go. Nobody would set it again for the programs that come.
        NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_RET_ADDR_LO, MEM_NOC_ATOMIC_RET_VAL_ADDR);
        nn::mark(2);
        note_taken(list);
        const uint32_t y = get_common_arg_val<uint32_t>(0);
        for (uint32_t t = first_of(me.block); t < first_of(me.block+1); ++t) {
            cb_wait_front(cb_tiles, piece);
            const uint32_t from = get_read_ptr(cb_tiles);
            // With a tile for every bank, only the last row needs replies (same NoC and VC, docs/engine.md, 5).
            const bool posted = spread && t+1 < first_of(me.block+1);
            for (uint32_t c = 0; c < piece; ++c) {
                const uint64_t to = nn::page(y, NN_TILE, t*width+me.i*piece+c);
                if (posted) noc_async_write_one_packet<true, true>(from+NN_TILE*c, to, NN_TILE);
                else noc_async_write_one_packet(from+NN_TILE*c, to, NN_TILE);
            }
            if (posted) noc_async_posted_writes_flushed();
            else noc_async_writes_flushed();
            cb_pop_front(cb_tiles, piece);
        }
    } else {
        for (uint32_t k = 0; k < homes*notes*note_words; k += 4) nn::words(get_write_ptr(cb_mail))[k] = 0;
        Start start{me.i};
        start.run();
        cb_wait_front(cb_plan, 1);
        invalidate_l1_cache();
        Weights weights{list, me.i};
        Worker worker{list, me.block, me.i};
        Home home{me.i};
        while (!(weights.done() && worker.done() && home.done())) {
            invalidate_l1_cache();
            weights.poll();
            start.poll();
            worker.poll();
            home.poll();
        }
        noc_async_read_set_trid(0);
        nn::mark(2);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    nn::mark(3);
}
