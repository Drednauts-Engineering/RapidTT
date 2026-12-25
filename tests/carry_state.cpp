// The state of the cores that carry (rapidtt/kernels/nn_carry_state.hpp) on a host, for tests/test_nn_carry.py. SIZES are LAYERS, EXPERTS, KEPT, SPARE, SEATS,
// KINDS and SLOW.
#include <algorithm>
#include <cstdlib>
#include <vector>
#include "nn_carry_state.hpp"
using word = volatile uint32_t;
using half = volatile uint16_t;
template <uint32_t LAYERS, uint32_t EXPERTS, uint32_t KEPT, uint32_t SPARE, uint32_t SEATS, uint32_t KINDS, uint32_t>
using Of = carry::State<word, half, volatile uint8_t, LAYERS, EXPERTS, KEPT, SPARE, SEATS, KINDS>;
using Base = Of<SIZES>;
struct State : Base {
    std::vector<uint32_t> told;                         // whose place the routers have to read again, since somebody asked the last time

    explicit State(word* memory) : Base(memory) {}
    void bring(uint32_t id, uint32_t place) {           // as in nn_carry.cpp
        const uint32_t gone = owner[place];
        put(id, place);
        if (gone != id && gone != carry::NOBODY) told.push_back(gone);
        told.push_back(id);
    }
    void drop(uint32_t id) { if (id != carry::NOBODY) told.push_back(id); }
};

namespace {
constexpr uint32_t words = State::bytes/4, sizes[] = {SIZES}, layers = sizes[0], experts = sizes[1], kinds = sizes[5];
constexpr bool slow = sizes[6];

template <class Wants>
void forget(State& s, Wants wants, uint32_t*& dropped) {
    s.forget_unless(wants, [&](uint32_t place, uint32_t id) { *dropped++ = place, s.drop(id); });
    *dropped = carry::NOBODY;
}

// Behind a step at the layer before: ahead gets who comes, and to which place, and in the end NOBODY
void guess(State& s, const uint32_t* who, uint32_t count, uint32_t* ahead) {
    s.foresee(count, [&](uint32_t i) { return who[i]; }, [&](uint32_t id, uint32_t place) { s.bring(id, place), *ahead++ = id, *ahead++ = place; });
    *ahead = carry::NOBODY;
}

// What a core does with a post, as nn_carry.cpp does it. come[i]: whether the i-th expert had to come from RAM. at: which places they have for this post.
// exchanged: who has arrived at which seat, and who has left which one for whom, or NOBODY. dropped: from which places somebody whom guess() has brought has been
// thrown out again, and behind them NOBODY
uint32_t step(State& s, uint32_t layer, const uint32_t* who, uint32_t count, uint8_t* come, uint32_t* at, uint32_t* exchanged, uint32_t* dropped) {
    uint32_t some = 0, missing = 0;
    s.clear(s.of_step);
    forget(s, [&](uint32_t id) { return std::find(who, who+count, id) != who+count; }, dropped);
    for (uint32_t i = 0; i < count; ++i) if (s.where[who[i]] < carry::HERE) s.use(s.of_step, s.where[who[i]]);
    for (uint32_t i = 0; i < count; ++i) {
        if (!(come[i] = s.where[who[i]] == carry::FAR)) continue;
        const bool aside = slow && layer < State::TURNS && carry::slowly(missing++);
        const uint32_t place = aside ? s.find_seat(who[i]) : s.find(who[i]);
        if (place == (aside ? State::PLACES : State::RING)) return carry::NOBODY;
        s.bring(who[i], place), s.use(s.of_step, place), ++some;
    }
    uint32_t seats = 0;
    for (uint32_t i = 0; i < count; ++i) s.touch(who[i]), at[i] = s.where[who[i]], seats += s.beside(who[i]);
    s.weigh(layer, count-seats, seats);
    for (uint32_t i = 0; i < 5; ++i) exchanged[i] = carry::NOBODY;
    s.over(layer, count);
    for (uint32_t some = 1; s.owed; some = some%7+3)    // in parts, like the cores between two copies
        s.look(some, [&](uint32_t id) { exchanged[0] = id, exchanged[1] = s.where[id], s.told.push_back(id); },
               [&](uint32_t id) { exchanged[2] = id, exchanged[3] = s.seat, exchanged[4] = s.coming, s.drop(id); });
    return some;
}

// dropped: from which places somebody who came ahead has been thrown out again. ahead: who comes now for the next layer, and to which place. Both end with NOBODY
uint32_t chunk(State& s, uint32_t layer, const uint32_t* who, const uint32_t* takes, uint32_t rows, uint32_t count, uint8_t* come, uint32_t* at, uint32_t* dropped,
               uint32_t* ahead) {
    uint32_t some = 0, many[experts] = {};
    uint16_t order[experts];
    std::vector<bool> unseats(count);
    for (uint32_t i = 0; i < count; ++i) many[who[i]%experts] = takes[i], unseats[i] = s.unseated(who[i]);
    s.clear(s.of_step), forget(s, [](uint32_t) { return false; }, dropped), s.clear(s.of_chunk);
    s.next_chunk([&](uint32_t id) { return id/experts == layer && many[id%experts]; }, [&](uint32_t place, uint32_t id) { *dropped++ = place, s.drop(id); });
    for (uint32_t e = 0; e < experts; ++e) s.lately[layer*experts+e] = many[e] < 255 ? many[e] : 255;
    for (uint32_t i = 0; i < count; ++i) {
        if (s.where[who[i]] < carry::HERE) s.use(s.of_chunk, s.where[who[i]]);
        s.touch(who[i], s.as_steps(takes[i], rows));
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (!(come[i] = s.where[who[i]] == carry::FAR)) continue;
        const uint32_t place = unseats[i] ? s.find_seat(who[i]) : s.find_for_chunk(takes[i]*32 >= rows, who[i]);
        if (place == (unseats[i] ? State::PLACES : State::RING)) return carry::NOBODY;
        s.bring(who[i], place), s.use(s.of_chunk, place), ++some;
    }
    for (uint32_t i = 0; i < count; ++i) at[i] = s.where[who[i]];
    if (layer+1 < layers) s.look_ahead(layer+1, order, [&](uint32_t id, uint32_t place) { s.bring(id, place), *ahead++ = id, *ahead++ = place; });
    *dropped = *ahead = carry::NOBODY;
    return some;
}
}  // namespace

extern "C" {
// here: [ALL] the experts that never leave a card. seats: [SEATS] who has them at the beginning, or NOBODY. kind: [ALL], and where the places of each kind begin,
// [KINDS+1] in the ring and as many among the seats. till: [PLACES] how many pages the KV can have while somebody is there, or ALWAYS, or CALM
void* make(const uint8_t* here, const uint32_t* seats, const uint8_t* kind, const uint32_t* begin, const uint8_t* till) {
    auto* const s = new State(static_cast<uint32_t*>(calloc(State::bytes, 1)));       // as on the cards
    if (kinds > 1) {
        for (uint32_t i = 0; i < State::ALL; ++i) s->kind[i] = kind[i];
        for (uint32_t k = 0; k <= kinds; ++k) s->begin(k, begin[k], begin[kinds+1+k]);
    }
    for (uint32_t i = 0; i < State::ALL; ++i) s->where[i] = here[i] ? carry::HERE : carry::FAR;
    for (uint32_t p = 0; p < State::PLACES; ++p) s->till[p] = till[p];
    for (uint32_t p = State::RING; p < State::PLACES; ++p) if (seats[p-State::RING] != carry::NOBODY) s->put(seats[p-State::RING], p);
    return s;
}
void drop(void* s) { free(const_cast<uint32_t*>(static_cast<State*>(s)->key)), delete static_cast<State*>(s); }
// Posts: how many experts came, or NOBODY if there was no place for one
uint32_t post_step(void* s, uint32_t layer, const uint32_t* who, uint32_t count, uint8_t* come, uint32_t* at, uint32_t* exchanged, uint32_t* dropped) {
    return step(*static_cast<State*>(s), layer, who, count, come, at, exchanged, dropped);
}
void post_guess(void* s, const uint32_t* who, uint32_t count, uint32_t* ahead) { guess(*static_cast<State*>(s), who, count, ahead); }
uint32_t post_chunk(void* s, uint32_t layer, const uint32_t* who, const uint32_t* takes, uint32_t rows, uint32_t count, uint8_t* come, uint32_t* at,
                    uint32_t* dropped, uint32_t* ahead) {
    return chunk(*static_cast<State*>(s), layer, who, takes, rows, count, come, at, dropped, ahead);
}
void post_over(void* s, uint32_t* dropped) {
    auto& all = *static_cast<State*>(s);
    all.clear(all.of_step), forget(all, [](uint32_t) { return false; }, dropped);
    all.release([&](uint32_t place, uint32_t id) { *dropped++ = place, all.drop(id); });
    *dropped = carry::NOBODY;
}
// The KV has so many pages now
void post_lend(void* s, uint32_t count, uint32_t* dropped) {
    auto& all = *static_cast<State*>(s);
    all.clear(all.of_step), forget(all, [](uint32_t) { return false; }, dropped);
    all.lend(count, [&](uint32_t place, uint32_t id) { *dropped++ = place, all.drop(id); });
    *dropped = carry::NOBODY;
}
// Whose place has changed since the last call: writes who, and returns how many
uint32_t told(void* s, uint32_t* to) {
    auto& all = static_cast<State*>(s)->told;
    const uint32_t n = all.size();
    for (uint32_t id : all) *to++ = id;
    all.clear();
    return n;
}
// All that it knows
constexpr uint32_t fields = sizeof(State::of)/4;
uint32_t size() { return words+12+carry::SOON+fields; }
void look(const void* s_, uint32_t* to) {
    const State& s = *static_cast<const State*>(s_);
    const word* const from = s.key;
    for (uint32_t i = 0; i < words; ++i) to[i] = from[i];
    const uint32_t rest[] = {s.time, s.posts, s.next, s.sweep, s.coming, s.seat, s.exchanges, s.ahead, s.guesses, s.quiet};
    for (uint32_t i = 0; i < 10; ++i) to[words+i] = rest[i];
    to[words+10] = s.foreseen, to[words+11] = s.pages;
    for (uint32_t k = 0; k < carry::SOON; ++k) to[words+12+k] = s.soon[k];
    for (uint32_t i = 0; i < fields; ++i) to[words+12+carry::SOON+i] = reinterpret_cast<const uint32_t*>(s.of)[i];
}
}
