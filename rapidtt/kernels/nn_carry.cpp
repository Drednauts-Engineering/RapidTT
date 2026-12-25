#include "nn_io.hpp"
#include "nn_carry.hpp"
#include "nn_carry_copy.hpp"
#include "nn_carry_state.hpp"
#include "nn_experts_order.hpp"
#include "host_read.hpp"

// A core that carries (nn_carry.hpp). Each copies a part of every expert, and finds out by itself where it goes, for all of them see the same
// posts and keep the same state (nn_carry_state.hpp). An expert that came from RAM keeps its place on the card until another one needs it. While a chunk
// waits for its experts, or for its turn, others can go on with their steps: so there is one post of a chunk and one of a step that somebody still works
// with. All on NoC 0, the only one that reads RAM.
//
// Two cards of a host can divide this. One READS the RAM fast: whoever comes to the ring comes to it. The other one brings those that come to its seats. Its
// slot is slow, and what the programs want from the host waits behind the copies: so few pieces are under way.
//
// An expert has as many units (nn_experts.hpp) as it takes for the inner values that do something, and so many bytes come. nn_carry_state.hpp finds him a place that is
// large enough. With NN_BYTES < NN_WHOLE only the first part of him comes to the ring (moe.rows_apart()): the cores of a step read the rest in the RAM, and learn here where that is.
//
// Where an expert goes must follow from the posts alone. How far the copies are is another matter on each of these cores.
using namespace carry;
using nn::words;

namespace {
constexpr uint32_t unit_bytes = NN_BYTES, whole_bytes = NN_WHOLE, experts = NN_EXPERTS;          // of a unit in one bank: what comes to this card, and what the RAM has
constexpr bool parted = unit_bytes != whole_bytes;
constexpr bool reads = NN_READS;
constexpr uint32_t often = 32;                          // an expert that one of so many rows of a chunk takes is one for the steps, too
constexpr uint32_t table_bytes = 16*experts, places_bytes = 8*experts+64;       // of a chunk; behind the places can be that of a shared expert
using half = volatile uint16_t;                         // without tt_l1_ptr: see docs/engine.md, 5
using Places = State<nn::word, half, volatile uint8_t, NN_LAYERS, experts, NN_RING-NN_SPARE, NN_SPARE, NN_SEATS, NN_KINDS>;
constexpr uint32_t all = Places::ALL, ring = Places::RING, seats = NN_SEATS;
static_assert(ring-NN_SPARE > NN_POST && 8*all%64 == 0 && 8*experts%64 == 0);

// What a core knows, one behind the other in words: the NoC reads and writes the first five, which begin at multiples of 64 bytes.
constexpr uint32_t notes = 16;
constexpr uint32_t stage_at = 2*all, table_at = stage_at+(4*NN_POST+15)/16*16, places_at = table_at+table_bytes/4, note_at = places_at+places_bytes/4;
constexpr uint32_t spot_at = note_at+16*notes, due_at = spot_at+ring+seats, job_at = due_at+ring+seats, wait_at = job_at+4*ring, page_at = wait_at+NN_POST;
constexpr uint32_t state_at = page_at+NN_LAYERS, order_at = state_at+Places::bytes/4, units_at = order_at+experts/2, all_of_it = units_at+all/4;
static_assert(4*all_of_it <= NN_KNOWN);

// The copies of the experts, for nn_carry_copy.hpp. In RAM a bank stands behind the other. Pieces that follow each other here are in different ones.
struct Jobs {
    nn::word* const list;                               // [ring][4] the last ones: place, the address in RAM, and units

    static constexpr uint32_t banks = nn::banks, burst = 16384, least = banks;
    struct Piece { uint32_t bank, offset, size; };
    static uint32_t bytes_of(const nn::word* j) { return j[3]*unit_bytes; }             // of an expert in one bank
    uint32_t pieces(uint32_t job) const { return banks*((bytes_of(list+4*(job%ring))+burst-1)/burst); }
    static Piece piece(uint32_t r, uint32_t bytes) {
        const uint32_t offset = r/banks*burst;
        return {r%banks, offset, bytes-offset < burst ? bytes-offset : burst};
    }
    void read(uint32_t job, uint32_t r, uint32_t to) const {
        const auto j = list+4*(job%ring);
        if (j[0] == NONE) return;                       // nobody wants him any more
        const uint32_t bytes = bytes_of(j);
        const Piece p = piece(r, bytes);
        const uint32_t whole = j[3]*whole_bytes, offset = p.bank*whole+p.offset;
#if NN_SIMULATED                                        // it has no RAM of a host: tests/test_nn_tiers.py has put it into pages of the GDDR
        constexpr uint32_t page = 4096;
        for (uint32_t at = j[1]+offset, left = p.size, n; left; at += n, to += n, left -= n) {
            n = left < page-at%page ? left : page-at%page;
            noc_async_read_one_packet(nn::bank(at/page%banks, j[2]+at/page/banks*page+at%page), to, n);
        }
#else
        const uint32_t row[4] = {j[1], j[2], NOC_XY_ENCODING(PCIE_NOC_X, PCIE_NOC_Y), banks*whole};
        weight_read<Channel>(row, offset, to, p.size);
#endif
    }
    uint32_t bank(uint32_t job, uint32_t r) const { return list[4*(job%ring)] == NONE ? NONE : r%banks; }
    template <bool answer>
    void write(uint32_t job, uint32_t r, uint32_t from, uint32_t id) const {
        const auto j = list+4*(job%ring);
        const Piece p = piece(r, bytes_of(j));
        send<answer>(from, nn::bank(p.bank, j[0]+p.offset), p.size, id);
    }
};

inline nn::word* known(uint32_t at) { return words(get_common_arg_val<uint32_t>(6))+at; }

struct Carrier : Places {
    const uint32_t me = get_arg_val<uint32_t>(0);
    const uint32_t box = get_common_arg_val<uint32_t>(1), late = get_common_arg_val<uint32_t>(2), counts = get_common_arg_val<uint32_t>(3);
    const uint32_t marks = get_common_arg_val<uint32_t>(4), buffer = get_common_arg_val<uint32_t>(5);        // marks: 16 bytes of each carrier
    nn::word* const away = known(0);                    // [all][2] the address of every expert in RAM
    nn::word* const stage = known(stage_at);            // [NN_POST][4] what goes to `late`
    nn::word* const table = known(table_at);            // [experts][4] of a chunk
    nn::word* const places = known(places_at);          // [experts+][2] and where they are
    nn::word* const note = known(note_at);              // [notes][16] what goes to the page of a layer
    nn::word* const spot = known(spot_at);              // [ring+seats] the address of a place in every bank
    nn::word* const due = known(due_at);                // [ring+seats] so many jobs have to be done until the expert is there who has the place
    nn::word* const job = known(job_at);                // [ring][4] the last jobs: place, the address in RAM, and units
    nn::word* const wait = known(wait_at);              // [NN_POST] who is not there yet: number among the late ones | place << 16, by their jobs
    nn::word* const page = known(page_at);              // [layers] in the GDDR: where the routers read the address and the units of each expert
    half* const order = reinterpret_cast<half*>(known(order_at));          // [experts] of a chunk
    volatile uint8_t* const units = reinterpret_cast<volatile uint8_t*>(known(units_at));                  // [all] of every expert

    uint32_t taken = 0, jobs = 0, done = 0;             // posts; all jobs of this card until now, and those that are done
    uint32_t copied = 0;                                // units of all these jobs
    uint32_t told = 0;                                  // notes for the routers
    struct { uint32_t waits, told; } step = {};
    struct { uint32_t post, before, waits, told; } chunk = {};          // its post is the one with this number+1; before: jobs that were done then
    static constexpr uint32_t issues = 32;
    nn::word* const issue = reinterpret_cast<nn::word*>(get_common_arg_val<uint32_t>(10));     // [issues][4] the last `news`

    const Jobs list{job};
    Copies<Jobs, USED, reads ? 8 : 1, reads ? 4 : 2, /*fenced=*/true, /*window=*/reads ? 8 : 2> copies{list, me, buffer};
    uint32_t marked = 0;                                // jobs that the others know this core has done its part of

    Carrier() : Places(known(state_at)) {}

    // ---- posts -----------------------------------------------------------------------------------------------------------------
    void begin() {
        const uint32_t far = get_common_arg_val<uint32_t>(7), spots = get_common_arg_val<uint32_t>(8);
        for (uint32_t l = 0; l < NN_LAYERS; ++l) noc_async_read(nn::page(far, 8*experts, l), reinterpret_cast<uint32_t>(away+2*l*experts), 8*experts);
        noc_async_read(nn::page(spots, NN_PLACES, 0), buffer, NN_PLACES);
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t i = 0; i < all; ++i) where[i] = away[2*i] == NONE && away[2*i+1] == NONE ? HERE : FAR;
        for (uint32_t p = 0; p < ring+seats; ++p) due[p] = 0;
        // One behind the other: where all places are, who has the seats, the page of each layer, where the places of each kind begin in the ring and among the
        // seats, and where the last ones end, how many units they have room for, the units of all experts, and `till` of all places
        const auto from = words(buffer), sizes = from+ring+2*seats+NN_LAYERS, room = sizes+2*(NN_KINDS+1);
        const auto theirs = reinterpret_cast<const volatile uint8_t*>(room+NN_KINDS), tills = theirs+all;
        for (uint32_t p = 0; p < ring+seats; ++p) spot[p] = from[p];
        for (uint32_t l = 0; l < NN_LAYERS; ++l) page[l] = from[ring+2*seats+l];
        for (uint32_t k = 0; k <= NN_KINDS; ++k) Places::begin(k, sizes[k], sizes[NN_KINDS+1+k]);
        for (uint32_t i = 0, k; i < all; ++i) {
            units[i] = theirs[i];
            for (k = 0; k+1 < NN_KINDS && room[k] < theirs[i]; ++k) {}
            kind[i] = k;
        }
        for (uint32_t p = 0; p < ring+seats; ++p) till[p] = tills[p];
        for (uint32_t q = 0; q < seats; ++q) if (from[ring+seats+q] != NOBODY) put(from[ring+seats+q], ring+q);
    }

    void take(nn::word* post) {
        const uint32_t what = post[0], count = post[1];
        const auto name = reinterpret_cast<half*>(post+2);
        count_done();
        if ((what & (CHUNK | GUESS)) == GUESS) {
            foresee(count, [&](uint32_t i) { return (what & ~GUESS)*experts+name[i]; }, [this](uint32_t id, uint32_t place) {
                bring(id, place);
                copy();
                tell_done();
            });
            return routers_know();
        }
        clear(of_step);                                 // the step before is over
        noc_async_writes_flushed();                     // of the stage
        forget_unless([&](uint32_t id) {
            for (uint32_t i = 0; !(what & CHUNK) && i < count; ++i) if (what*experts+name[i] == id) return true;
            return false;
        }, [this](uint32_t place, uint32_t id) { give_up(place, id); });
        if (what == OVER) release([this](uint32_t place, uint32_t id) { give_up(place, id); });
        else if (what == LEND) take_back(count);
        else if (what & CHUNK) take_chunk(what & ~CHUNK, count, post[2], post[3]);
        else take_step(what, count, name);
        routers_know();
    }

    // The KV has so many pages now. What was on its way to them has arrived when this is over, or does not come any more.
    void take_back(uint32_t count) {
        lend(count, [this](uint32_t place, uint32_t id) { give_up(place, id); });
        for (uint32_t p = 0; p < ring+seats; ++p) if (!open(p)) finish(p);
    }

    static bool mine(uint32_t place) { return (place < ring) == reads; }       // Is it on this card?

    // Nobody wants what comes to this place any more, if it does not come from somewhere else.
    void give_up(uint32_t place, uint32_t id) {
        if (mine(place) && jobs-due[place] < ring) job[4*((due[place]-1)%ring)] = NONE;          // the job is still in the list
        if (id != NOBODY) tell_routers(id);
    }

    // The jobs that all cores that carry have done their parts of
    void count_done() {
        uint32_t least = words(marks)[0];
        for (uint32_t k = 1; k < USED; ++k) {
            const uint32_t his = words(marks+16*k)[0];
            if (static_cast<int32_t>(his-least) < 0) least = his;
        }
        done = least;
    }
    bool comes(uint32_t place) const { return static_cast<int32_t>(due[place]-done) > 0; }     // is its copy not complete yet?

    // An expert that is in RAM gets this place, as soon as its copy is there.
    void bring(uint32_t id, uint32_t place) {
        const uint32_t gone = owner[place];
        put(id, place);
        if (gone != id) {                               // otherwise he is on his way there already
            if (mine(place)) {
                finish(place);
                copy_to(id, place), due[place] = jobs;
            }
            if (gone != NOBODY) tell_routers(gone);
        }
        tell_routers(id);
    }
    // Until nothing comes to this place any more, on whatever core: somebody was on his way there, and nobody wants him
    void finish(uint32_t place) {
        while (comes(place)) {
            invalidate_l1_cache();
            copy();
            count_done();
        }
    }
    void copy_to(uint32_t id, uint32_t place) {
        while (jobs-copies.done >= ring) copy();        // the list is full
        const auto to = job+4*(jobs%ring);
        to[0] = spot[place], to[1] = away[2*id], to[2] = away[2*id+1], to[3] = units[id];
        ++jobs, copied += units[id];
    }

    // Where an expert is now, if two cards exchange them. The routers that come next find it in the page of his layer: they wait until this post is done.
    static constexpr uint32_t number = 15;              // of these writes. No load has it
    __attribute__((noinline)) void tell_routers(uint32_t id) {
        if (!seats || me) return;                       // one of the cores does this
        if (told && told%notes == 0) routers_know();    // before it writes over a note
        const uint32_t place = where[id], to = page[id/experts]+8*(id%experts);
        const auto x = note+16*(told++%notes)+to%64/4;
        x[0] = place == FAR ? carry::away(units[id], !reads) : !mine(place) ? 0 : reads ? NONE : spot[place];
        x[1] = (place == FAR ? reads : mine(place)) ? units[id] : 0;
        nn::settle(x+1);
        send(reinterpret_cast<uint32_t>(x), nn::bank(0, to), 8, number);
        noc_async_write_set_trid(0);
    }
    void routers_know() {
        while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, number)) {}
    }
    // A part of what the last post of a step has left to do: nn_carry_state.hpp
    __attribute__((noinline)) void go_on(uint32_t places) {
        look(places, [this](uint32_t id) __attribute__((noinline)) {
            while (!me && mine(seat) && comes(seat)) {  // when all cores of this card have done their parts of the copy
                invalidate_l1_cache();
                copy();
                count_done();
            }
            tell_routers(id);
        }, [this](uint32_t id) __attribute__((noinline)) {
            if (mine(seat)) finish(seat), copy_to(coming, seat), due[seat] = jobs;
            if (id != NOBODY) tell_routers(id);
        });
        if (!owed) routers_know();
    }
    // All of it, for the next post is there
    void finish_turn() {
        while (owed) {
            invalidate_l1_cache();
            copy();
            tell_done();
            go_on(16);
        }
    }

    void take_step(uint32_t layer, uint32_t count, half* name) {
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t id = layer*experts+name[i], place = where[id];
            if (!me) words(counts)[id] = words(counts)[id]+1;
            if (place < HERE) use(of_step, place);
        }
        uint32_t index = 0, here = 0, waits = 0, missing = 0, on_way[(NN_POST+31)/32] = {};           // on_way: a bit for each whose copy is still on its way
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t id = layer*experts+name[i];
            uint32_t place = where[id];
            const bool new_here = place == FAR;
            if (new_here) {
                place = NN_SLOW && layer < TURNS && slowly(missing++) ? find_seat(id) : find(id);
                bring(id, place);
                use(of_step, place);
                copy();                                 // it takes a while to find a place for each of them
            }
            // The router has said itself where the others are who have a seat on this card, or never leave it
            if (!mine(place) || (place >= ring && !new_here)) continue;
            const bool moves = comes(place);
            if (moves) {                                // by their jobs: some may have been asked for before the others
                uint32_t w = waits++;
                for (; w && static_cast<int32_t>(due[wait[w-1] >> 16]-due[place]) > 0; --w) wait[w] = wait[w-1];
                wait[w] = index | place << 16;
                on_way[index/32] |= 1u << index%32;
            } else {
                ++here;
            }
            const auto x = stage+4*index++;
            x[0] = taken+1, x[1] = spot[place];
            x[2] = parted ? away[2*id] : 0, x[3] = parted ? away[2*id+1] : 0;
        }
        step.waits = waits, step.told = 0;
        if (index) nn::settle(reinterpret_cast<uint32_t>(stage+4*index-1));
        if (here) {                                     // those that are here are told at once, the others one by one
            for (uint32_t i = 0; i < index;) {
                uint32_t end = i;
                while (end < index && !(on_way[end/32] >> end%32 & 1)) ++end;
                if (end > i) tell(i, end-i);
                i = end+1;
            }
        }
        uint32_t on_seats = 0;
        for (uint32_t i = 0; i < count; ++i) touch(layer*experts+name[i]), on_seats += beside(layer*experts+name[i]);
        weigh(layer, count-on_seats, on_seats);
        over(layer, count);
    }

    void take_chunk(uint32_t layer, uint32_t theirs, uint32_t rows, uint32_t from) {
        const uint32_t here = reinterpret_cast<uint32_t>(places);
        uint32_t last = here;                           // where it has written last
        const auto answer = [&](uint32_t e, uint32_t place) {
            const uint32_t n = units[layer*experts+e];
            places[2*e] = spot[place] | (parted && place < ring);
            places[2*e+1] = !mine(place) ? 0 : comes(place) ? n | (due[place]-done) << 16 : n;
            last = reinterpret_cast<uint32_t>(places+2*e+1);
        };
        noc_async_read(nn::bank(0, theirs), here, places_bytes);
        noc_async_read(nn::bank(0, from), reinterpret_cast<uint32_t>(table), table_bytes);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const auto pairs = [this](uint32_t e) { return table[4*e+3]; };          // on whatever card: all of them have to do the same
        uint32_t unseats[(experts+31)/32] = {};
        for (uint32_t e = 0; seats && e < experts; ++e) if (pairs(e) && unseated(layer*experts+e)) unseats[e/32] |= 1u << e%32;
        clear(of_chunk);
        next_chunk([&](uint32_t id) { return id/experts == layer && pairs(id%experts); }, [this](uint32_t place, uint32_t id) { give_up(place, id); });
        // Whoever is still on his way is wanted. One of the cores that carry says for all cores how many have to come until an expert is there, but
        // each of them tells its own cores how many have come. So all have to count from the same number: when all of these are there. A layer takes .7 %
        // longer than if they counted from a number that follows from the posts (computed).
        while (done != jobs) {
            invalidate_l1_cache();
            copy();
            count_done();
        }
        chunk.before = done;
        for (uint32_t e = 0; e < experts; ++e) {
            const uint32_t id = layer*experts+e, many = pairs(e), place = where[id];
            lately[id] = many < 255 ? many : 255;
            if (!many) continue;
            if (!me) words(counts)[id] = words(counts)[id]+many;
            if (place < HERE) use(of_chunk, place), answer(e, place);
            touch(id, as_steps(many, rows));
        }
        chunks::in_order<experts, 128>(pairs, order);
        for (uint32_t k = 0; k < experts; ++k) {
            const uint32_t e = order[k], id = layer*experts+e, n = pairs(e);
            if (!n) break;
            if (where[id] != FAR) continue;
            const uint32_t place = unseats[e/32] >> e%32 & 1 ? find_seat(id) : find_for_chunk(n*often >= rows, id);
            bring(id, place);
            use(of_chunk, place);
            answer(e, place);
            if (k%8 == 7) copy();
        }
        nn::settle(last);
        noc_async_write(here, nn::bank(me, get_common_arg_val<uint32_t>(9)), places_bytes);
        noc_async_write_barrier();
        chunk.post = taken, chunk.waits = jobs-chunk.before, chunk.told = 0;
        tell_news();
        for (uint32_t k = 0; k < 4; ++k) copy();        // what follows takes 20 us
        if (layer+1 < NN_LAYERS) look_ahead(layer+1, order, [this](uint32_t id, uint32_t place) {
            bring(id, place);
            copy();
            tell_done();
        });
    }

    // Each of the cores that carry tells some of the others. Not a multicast: it would cross those of the programs that run.
    void tell(uint32_t first, uint32_t count) {
        for (uint32_t c = me; c < NN_ALL; c += USED)
            noc_async_write_one_packet(reinterpret_cast<uint32_t>(stage+4*first), nn::at(c, late+16*first), 16*count, noc_index, CHANNEL);
    }

    // The words stay as they are until the NoC has taken them.
    void tell_news() {
        const auto x = issue+4*(chunk.told%issues);
        x[0] = chunk.post+1, x[1] = chunk.told;
        nn::settle(reinterpret_cast<uint32_t>(x+1));
        for (uint32_t c = me; c < NN_ALL; c += USED) noc_async_write_one_packet(reinterpret_cast<uint32_t>(x), nn::at(c, late+news), 16, noc_index, CHANNEL);
    }

    void tell_done() {
        if (step.told == step.waits && chunk.told == chunk.waits) return;
        count_done();
        while (step.told < step.waits && !comes(wait[step.told] >> 16)) tell(wait[step.told++] & 0xffff, 1);
        const uint32_t n = done-chunk.before;
        if (chunk.told == chunk.waits || n == chunk.told) return;
        chunk.told = n < chunk.waits ? n : chunk.waits;
        tell_news();
    }

    void copy() {
        if (!copies.step(jobs)) return;
        for (uint32_t k = 0; k < USED; ++k) noc_semaphore_inc(nn::aside(k, marks+16*me), copies.done-marked);
        marked = copies.done;
    }
};
}  // namespace

void kernel_main() {
    Carrier c;
    c.begin();
    const auto stop = words(get_common_arg_val<uint32_t>(0)), posted = words(c.box+carry::posted);
    const auto say = [&] {                              // this core is done with all posts that it has taken
        posted[1] = c.jobs, posted[2] = c.exchanges;    // for the host
        posted[4] = c.guesses, posted[5] = c.copied;
        posted[3] = c.taken;                            // for the routers
    };
    for (;;) {
        invalidate_l1_cache();
        if (posted[0] != c.taken) {
            c.finish_turn();
            c.take(words(c.box+c.taken%SLOTS*post_bytes));
            ++c.taken;
            if (!c.owed) say();
        }
        c.copy();
        c.tell_done();
        if (c.owed && c.copies.rests) {
            c.go_on(16);
            if (!c.owed) say();
        }
        if (stop[0]) break;                             // nobody posts any more
    }
    c.copies.finish();
    noc_async_read_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    stop[1] = 1;
}
