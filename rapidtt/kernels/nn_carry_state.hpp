#pragma once
// Which experts have a place on the cards, and who goes when another one comes. Every core that carries (nn_carry.cpp), on every card, keeps this by itself
// and from nothing but the posts: so all of them know the same, and nobody has to tell the others. Nothing here knows of a NoC. tests/carry_state.cpp plays
// the same code on a host.
//
// The ring. Whoever a step needs and who is in RAM gets a place of it, on the card that reads the RAM fast, and stays until somebody else gets the place:
// of the LOOK places that the hand comes to next, the expert goes whose key is the smallest. A key is the logarithm of how many steps have used him, where
// a use counts half as much HALF steps later. If the ring only knew whether he was used since the hand came by the last time, 12 % more experts would have
// to come (eight texts, with what Mistral 5 Nano chose).
//
// The seats. Other experts are on the card beside it, whose slot is slow. Those that all texts use most are there at the beginning, but every text uses
// others. So a few of them are exchanged all the time: one in the ring that has been used often gets the seat of the one that has been used least. The
// slow card brings him from the RAM, beside the programs, and the next turn comes when it has certainly done so: from then on he counts as there. By then
// all have had the same posts, however long the copy took. If it takes longer, that card lets the others wait. In the first 256 steps of eight texts the
// copies become 20 % fewer, and then they are as few as if both cards were one ring.
//
// The two cards compute their experts at the same time, and wait for each other. If the ones that are used most always got the seats, one text would have four of five of
// its experts there, and a layer would take a quarter longer (Mistral 5 Flash). Somebody gets a seat because the ring throws out others who are used more than the one who has
// it. Which one of the ring that is matters little for the copies: so if the ring has less to do at a layer than the seats, it is the one who would be thrown out next. And
// if the seats have far too much to do, the one there who is used most loses his, and comes to the ring when he is wanted next.
//
// And every eighth of those who are missing in a step comes to a seat at once (slowly() of nn_carry.hpp). The cores of the slow card wait for him, as those of
// the other one do for theirs. Both have done their copies at about the same time then. Steps of eight texts take a tenth less (computed).
//
// What a chunk needs keeps its place until its next post, or until it is over. Between the experts of two layers it has other things to compute, and the RAM would have
// nothing to do. So it goes on with those of the next layer that most rows of the last chunk took there: of a text that goes on, 19 of the first 20 that are
// not on the cards are wanted again, and 55 of the first 60. Whoever is not wanted then loses his place, wherever his copy is. When no chunk has come for
// two steps they get its places, too: eight texts need 6 % fewer copies then, if the places are for 18 % of the experts.
//
// The RAM would have nothing to do from the last expert of a layer until the router of the next one. So that one also reads the streams before they are complete
// (nn_route_soon.cpp): three of four experts that it chooses then are those that it will take. The first SOON who are missing come behind the others. Whoever is not
// wanted then loses his place again. Steps of eight texts with two or four rows each take a twentieth less (measured, Mistral 5 Flash). For few rows it takes longer than
// it brings: a router more for every layer. With 6 or 8 of them it is the same (computed). And not if the cores of a step read rows of `down` in the RAM themselves: as long as copies come
// they get hardly any of these, half of the copies are for nobody, and a step takes longer (nets/mistral5.py).
//
// Some places are in pages of the KV that nobody uses. The KV takes its pages from the first one on, so experts have the last ones. When it needs more of them, all
// whose places are there have to go (lend()). Such a place is worth the same as any other, but at the beginning nobody is there: also not on a seat. Others are where
// a chunk puts what its experts give. They are open when no chunk has come for two steps, and the next post of one closes them. By then its tables say already which
// card computes whom (nn_experts_table_plan.cpp): whoever loses a seat, and the chunk wants him, gets another one at once.
//
// Other places belong to the image encoder while its weights are there. Bit 8 of the number of pages in every LEND post says so. A step between
// two pieces of an image can give the KV pages back, but not the encoder's places.
//
// Some experts take fewer units than others, for some of their inner values do nothing (tools/convert/live.py). So there are places of KINDS sizes, the smallest ones
// first, and each kind has a ring and seats of its own. How many it has of them nn/tiers.py decides, by what a workload uses. If a step needs all places of a kind,
// which are few, one that is larger will do. Those of chunks are as large as any expert needs.
#include <cstdint>
#include "nn_carry.hpp"
#include "nn_experts_order.hpp"

namespace carry {
constexpr uint32_t NOBODY = 0xffffffff;
constexpr uint16_t FAR = 0xffff, HERE = 0xfffe;         // where an expert is, if he has no place: in RAM only, or always on a card
constexpr uint32_t OCTAVE = 256, HALF = 16, LOOK = 32;  // of a key: a factor of two. HALF: with 8 or 32 it is the same
constexpr uint32_t PARTS = 8;                           // of all places. When each has been looked at there can be an exchange: after four posts, nine times in a step of Mistral 5 Flash. A copy
                                                        // takes .9 ms, two of its posts
constexpr uint32_t FEW = 16;                            // Steps that take fewer experts, those of one row, look at one part behind every post, and the others at two. The cores need 220 us for two
                                                        // (measured, 16,676 places), and a layer of such a step takes 240: the next router waited for them in a third of the layers
constexpr uint32_t SOON = 4;                            // experts that come for the next layer of a step
constexpr int32_t NEVER = -(1 << 29);                   // the count of a seat without anybody
constexpr int32_t WORTH = 3*OCTAVE;                     // an exchange is a copy, too: the ring throws out who has been used 8 times as much as the one with the seat
constexpr int32_t STEADY = 1167;                        // the logarithm of 1/(1-2^(-1/HALF)), the count of whoever is used in every step
static_assert(HALF == 16);
constexpr int32_t OFTEN = STEADY-2*OCTAVE;              // the count of whoever is used in a quarter of the steps
constexpr int32_t EVEN = 32, TIP = 8, ONE = 256;        // of what a step takes at a layer one card has a 32nd more than the other one, and an eighth: far too much. An expert

// log2(2^a+2^b)-max(a, b): what two of these counts are together
struct Together {
    static constexpr uint32_t each = 16, size = 160;    // so far apart are the entries, and so many are not 0
    uint16_t more[size] = {};
    constexpr Together() {
        for (uint32_t i = 0; i < size; ++i) more[i] = uint16_t(OCTAVE*__builtin_log2(1+__builtin_exp2(-double(each)*i/OCTAVE))+.5);
    }
    constexpr uint32_t operator()(uint32_t apart) const { return apart < each*size-each/2 ? more[(apart+each/2)/each] : 0; }
};
inline constexpr Together together;

// The logarithm of a number that is not 0, as keys count, up to .09 of an octave
inline int32_t logarithm(uint32_t x) {
    const uint32_t zeros = __builtin_clz(x);
    return OCTAVE*(31-zeros)+(x << zeros << 1 >> 24);
}
static_assert(OCTAVE == 256);

// Places 0 to KEPT-1 are those of the ring for steps, the next SPARE those that only chunks take, and the next SEATS the seats. word, half: how the memory
// is read. An expert is layer*EXPERTS+number.
template <class word, class half, class byte, uint32_t LAYERS, uint32_t EXPERTS, uint32_t KEPT, uint32_t SPARE, uint32_t SEATS, uint32_t KINDS = 1>
struct State {
    static constexpr uint32_t ALL = LAYERS*EXPERTS, RING = KEPT+SPARE, PLACES = RING+SEATS, BLOCKS = (PLACES+31)/32;
    // Whoever gets a seat or loses it changes what the routers read. In a step there comes another router behind these layers, and it waits until that is done
    // (nn_route_root.cpp). So whatever else begins behind a step finds it done, too. The last layer of all can be that of a draft block.
    static constexpr uint32_t TURNS = LAYERS > 2 ? LAYERS-2 : 0;
    static_assert(PLACES < HERE && (!SEATS || TURNS));
    static constexpr uint32_t bytes = 4*(ALL+PLACES+2*BLOCKS+2*LAYERS)+2*(ALL+SPARE+SPARE%2)+2*ALL+(PLACES+3)/4*4;

    word* const key;                                    // [ALL]
    word* const owner;                                  // [PLACES] who is there, or NOBODY
    word* const of_step;                                // [BLOCKS] a bit for each place: whoever works now needs what is there
    word* const of_chunk;
    word* const lean;                                   // [LAYERS] how many more of those whom a step takes are in the ring than on seats, lately, times ONE
    word* const load;                                   // [LAYERS] and how many these are
    half* const where;                                  // [ALL] a place, FAR or HERE
    half* const early;                                  // [SPARE] the places of those that came for the next layer of a chunk
    byte* const lately;                                 // [ALL] how many rows of the last chunk took him, up to 255
    byte* const kind;                                   // [ALL] which places are large enough for him: these, and those of the kinds behind
    byte* const till;                                   // [PLACES] so many pages the KV can have while somebody is there, or ALWAYS, CALM, PICTURES

    // What changes, of every kind
    struct Kind {
        uint32_t ring, seats;                           // its first places. The next kind begins where they end
        uint32_t hand, fresh, chair;                    // the next place for a step, the first one that nobody has had, the next seat for one who is missing
        uint32_t best, worst;                           // what this turn has found so far: an expert in the ring, a seat,
        int32_t most, least;                            // and by what they were chosen
        int32_t level;                                  // about the count of those who lose their places in the ring now. NEVER: some are free
    } of[KINDS+1];
    uint32_t time = 64*OCTAVE, posts = 0;               // of this step, as a key counts it: whoever nobody has used has 0. Posts since it began
    uint32_t next = KEPT;                               // the next place for a chunk
    uint32_t quiet = 0;                                 // posts of steps since the last one of a chunk, up to two steps
    uint32_t sweep = 0, until = 0;                      // so many parts of all places have been looked at in this turn, and with the last post
    bool owed = false;                                  // the last post has left some places to look at:
    uint32_t sight = 0, sort = 0, last = 0;             // the next one, the kind of the seat there, and the layer where this turn ends: whoever leaves a seat may not be of it
    uint32_t coming = NOBODY, seat = 0, exchanges = 0;  // who is on his way to which seat, and how many there have been
    uint32_t ahead = 0, guesses = 0;                    // how many `early` has, and how many have come before their layer, for a step or a chunk
    uint32_t foreseen = 0, soon[SOON] = {};             // the places of those that came for the next layer of a step
    static constexpr uint32_t ALWAYS = 0xff, CALM = 0xfe, PICTURES = 0xfd;
    uint32_t pages = ALWAYS;                            // that the KV has. At the beginning it is all of them

    bool pictures = false;

    explicit State(word* memory) : key(memory), owner(key+ALL), of_step(owner+PLACES), of_chunk(of_step+BLOCKS), lean(of_chunk+BLOCKS),
            load(lean+LAYERS), where(reinterpret_cast<half*>(load+LAYERS)),
            early(where+ALL), lately(reinterpret_cast<byte*>(early+SPARE+SPARE%2)), kind(lately+ALL), till(kind+ALL) {
        for (uint32_t i = 0; i < ALL; ++i) key[i] = 0, lately[i] = 0, kind[i] = 0;
        for (uint32_t p = 0; p < PLACES; ++p) owner[p] = NOBODY, till[p] = ALWAYS;
        for (uint32_t k = 0; k < SPARE; ++k) early[k] = 0;
        for (uint32_t l = 0; l < LAYERS; ++l) lean[l] = load[l] = 0;
        clear(of_step), clear(of_chunk);
        for (uint32_t k = 0; k <= KINDS; ++k) begin(k, k ? KEPT : 0, k ? SEATS : 0);
    }
    // Where the places of a kind begin, among those of the ring and among the seats. For the one behind the last kind, where they end
    void begin(uint32_t k, uint32_t ring, uint32_t seats) { of[k] = {ring, RING+seats, ring, ring, RING+seats, NOBODY, NOBODY, 0, 0, NEVER}; }

    static void clear(word* used) { for (uint32_t b = 0; b < BLOCKS; ++b) used[b] = 0; }
    static void use(word* used, uint32_t place) { used[place/32] = used[place/32] | 1u << place%32; }
    bool calm() const { return quiet == 2*LAYERS; }
    bool open(uint32_t place) const {                   // Has nobody else a use for it?
        const uint32_t until = till[place];
        return until == CALM ? calm() : until == PICTURES ? !pictures : until >= pages;
    }
    bool free(uint32_t place) const { return !((of_step[place/32] | of_chunk[place/32]) >> place%32 & 1) && open(place); }
    bool beside(uint32_t id) const { return where[id] >= RING && where[id] != FAR; }        // Is he on the slow card?
    int32_t count(uint32_t id) const { return static_cast<int32_t>(key[id]-time); }

    // He is used now, as if 2^(more/OCTAVE) steps did it.
    void touch(uint32_t id, int32_t more = 0) {
        const uint32_t now = time+more, was = key[id];
        const int32_t apart = static_cast<int32_t>(now-was);
        key[id] = apart < 0 ? was+together(-apart) : now+together(apart);
    }
    // So many rows of a text take him, which are read at once: it counts as if they had been steps, the last ones most.
    static int32_t as_steps(uint32_t takes, uint32_t rows) { return logarithm(takes)-logarithm(rows)+STEADY; }

    // A step takes so many experts of this layer that are in the ring, and so many on seats.
    void weigh(uint32_t layer, int32_t ring, int32_t seats) {
        const auto blend = [](word& x, int32_t now) { const int32_t was = x; x = was+(ONE*now-was)/16; };
        blend(lean[layer], ring-seats), blend(load[layer], ring+seats);
    }
    // 1: the ring of his layer has more to do than its seats, by more than one of so many parts of both, and `some`. -1: the seats have.
    int32_t leans(uint32_t id, int32_t part, int32_t some = 0) const {
        const int32_t more = lean[id/EXPERTS], most = static_cast<int32_t>(load[id/EXPERTS])/part+some;
        return more > most ? 1 : more < -most ? -1 : 0;
    }
    // He goes to the other card: so much less, or more, there is in the ring then.
    void shift(uint32_t id, int32_t sign) {
        const int32_t rare = (STEADY-count(id))/OCTAVE;
        if (rare < 9) lean[id/EXPERTS] = lean[id/EXPERTS]+sign*(2*ONE >> (rare > 0 ? rare : 0));
    }

    // Whoever was there goes back to the RAM.
    void put(uint32_t id, uint32_t place) {
        if (owner[place] != NOBODY) where[owner[place]] = FAR;
        owner[place] = id, where[id] = place;
    }

    // Of the next places of a kind that nobody needs, from `at` on, that of the least used one. Only `first` to `end`-1 are of this kind. NOBODY: there is none
    uint32_t least_used(uint32_t& at, uint32_t first, uint32_t end) {
        uint32_t best = NOBODY;
        int32_t least = 0;
        for (uint32_t i = first, looked = 0; i < end && looked < LOOK; ++i) {
            const uint32_t place = at < end ? at : first;
            at = place+1;
            if (!free(place)) continue;
            const uint32_t id = owner[place];
            if (id == NOBODY) return place;
            if (place >= RING && id == coming) continue;
            const int32_t c = count(id);
            if (!looked++ || c < least) best = place, least = c;
        }
        return best;
    }
    uint32_t find_of(uint32_t k) {
        const uint32_t place = least_used(of[k].hand, of[k].ring, k+1 == KINDS && calm() ? RING : of[k+1].ring);
        if (place == NOBODY) return place;
        int32_t& level = of[k].level;
        if (owner[place] == NOBODY) level = NEVER;
        else if (const int32_t c = count(owner[place]); level == NEVER) level = c;
        else level += (c-level)/4;
        return place;
    }

    // A place that a step can take, or RING if somebody needs each of them. That happens to chunks only: nn/tiers.py has more of these places than a chunk can
    // have and a step needs.
    uint32_t find(uint32_t id) {
        for (uint32_t k = kind[id]; k < KINDS; ++k)
            if (const uint32_t place = find_of(k); place != NOBODY) return place;
        return RING;
    }

    // The seat for one who is missing. There are more of them than a chunk and a step can need (nn/tiers.py). If he is on his way to one already, he gets that one, and
    // is there as soon as his copy.
    uint32_t find_seat(uint32_t id) {
        if (id == coming) return seat;
        for (uint32_t k = kind[id]; k < KINDS; ++k)
            if (const uint32_t place = least_used(of[k].chair, of[k].seats, of[k+1].seats); place != NOBODY) return place;
        return PLACES;
    }

    // often: the steps will need him, too. There are more places than experts in a layer (nn/tiers.py), so one of the ways leads to one.
    uint32_t find_for_chunk(bool often, uint32_t id) {
        const uint32_t k = kind[id], end = of[k+1].ring;
        uint32_t& fresh = of[k].fresh;
        while (fresh < end && !(owner[fresh] == NOBODY && open(fresh))) ++fresh;
        if (fresh < end) return fresh;
        uint32_t place = often ? find_of(k) : NOBODY;
        if (place == NOBODY) place = spare();
        return place == RING ? find(id) : place;
    }

    // A place of the chunks that nobody needs, or RING
    uint32_t spare() {
        for (uint32_t i = 0; i < SPARE; ++i) {
            const uint32_t place = next;
            next = next+1 == RING ? KEPT : next+1;
            if (free(place)) return place;
        }
        return RING;
    }

    // Behind a chunk at the layer before. bring(id, place) gives him the place, which nobody else gets until the next post of a chunk. order: [EXPERTS]
    template <class Order, class Bring>
    void look_ahead(uint32_t layer, Order* order, Bring bring) {
        const auto wanted = [&](uint32_t e) -> uint32_t { return where[layer*EXPERTS+e] == FAR ? 32*lately[layer*EXPERTS+e] : 0; };
        chunks::in_order<EXPERTS, 256>(wanted, order);
        for (uint32_t k = 0; k < EXPERTS && ahead < SPARE && wanted(order[k]); ++k) {
            const uint32_t place = spare();
            if (place == RING) return;
            use(of_chunk, place);
            early[ahead++] = place, ++guesses;
            bring(layer*EXPERTS+order[k], place);
        }
    }

    // Will he lose his seat to the post of a chunk that is there?
    bool unseated(uint32_t id) const { return calm() && beside(id) && till[where[id]] == CALM; }

    // The next post of a chunk is there, and of_chunk is empty again. wants(id): do its rows take him? drop(place, id): no copy has to go there any more. id: who has
    // lost it, or NOBODY.
    template <class Wants, class Drop>
    void next_chunk(Wants wants, Drop drop) {
        const bool closes = calm();
        quiet = 0;
        if (closes) close(drop);
        drop_unless(wants, drop);
    }
    template <class Wants, class Drop>
    void drop_unless(Wants wants, Drop drop) {
        for (uint32_t k = 0; k < ahead; ++k) {
            const uint32_t place = early[k], id = owner[place];
            if (id != NOBODY) {                         // he can have got a seat since then
                if (wants(id)) continue;
                where[id] = FAR, owner[place] = NOBODY;
            }
            drop(place, id);
        }
        ahead = 0;
    }

    // Between two posts of steps: name(0) to name(count-1) are those whom the next layer will probably want. bring(id, place) gives one who is missing the place, which
    // nobody else gets until the next post, like those of whoever is there already.
    template <class Name, class Bring>
    void foresee(uint32_t count, Name name, Bring bring) {
        for (uint32_t i = 0; i < count; ++i)
            if (const uint32_t place = where[name(i)]; place < HERE) use(of_step, place);
        for (uint32_t i = 0; i < count && foreseen < SOON; ++i) {
            const uint32_t id = name(i);
            if (where[id] != FAR) continue;
            const uint32_t place = find(id);
            if (place == RING) return;
            use(of_step, place);
            soon[foreseen++] = place, ++guesses;
            bring(id, place);
        }
    }

    // At the next post, when of_step is empty again. As drop_unless()
    template <class Wants, class Drop>
    void forget_unless(Wants wants, Drop drop) {
        for (uint32_t k = 0; k < foreseen; ++k) {
            const uint32_t place = soon[k], id = owner[place];
            if (id == NOBODY || wants(id)) continue;
            where[id] = FAR, owner[place] = NOBODY;
            drop(place, id);
        }
        foreseen = 0;
    }

    // Between two programs, and not while somebody works with a chunk: from now on the KV has so many pages.
    template <class Drop>
    void lend(uint32_t count, Drop drop) { pages = count & 255, pictures = count & 256, close(drop); }

    // Whoever is in a place that is not open any more goes. drop(place, id): he has lost it
    template <class Drop>
    void close(Drop drop) {
        for (uint32_t p = 0; p < PLACES; ++p) {
            const uint32_t id = owner[p];
            if (id == NOBODY || open(p)) continue;
            owner[p] = NOBODY;
            if (id == coming && p == seat) coming = NOBODY;             // he stays where he is
            else where[id] = FAR;
            drop(p, id);
        }
    }

    // Nobody works with the chunk any more.
    template <class Drop>
    void release(Drop drop) {
        clear(of_chunk);
        drop_unless([](uint32_t) { return false; }, drop);
    }

    // At the end of every post of a step, which takes `count` experts. Each has some of the ring and of the seats to look at, and when all of them have been seen there can be an exchange. That takes as long as
    // two or three copies, and nobody waits for it, but for the copies the experts of a layer do: so it is `owed`, and look() does it, some places at a time, whenever the
    // copies leave time. It has to be done before anything else changes here: before the next post.
    void over(uint32_t layer, uint32_t count) {
        if (++posts == LAYERS) posts = 0, time += OCTAVE/HALF;
        if (quiet < 2*LAYERS) ++quiet;
        if (!SEATS || layer >= TURNS) return;
        if (!sweep) for (uint32_t k = 0; k < KINDS; ++k) of[k].best = of[k].worst = NOBODY;
        const uint32_t some = count < FEW ? 1 : 2, left = PARTS-sweep;
        owed = true, sight = sweep*RING/PARTS, sort = 0;
        until = sweep+(some < left ? some : left);
        last = (layer+(left-1)/some)%(TURNS ? TURNS : 1);
    }

    // The next `some` places. arrive(id): from now on he counts as on his seat. leave(id): he has to leave `seat`, which is for `coming`, or NOBODY has been there. The routers have to
    // know both.
    template <class Arrive, class Leave>
    void look(uint32_t some, Arrive arrive, Leave leave) {
        if constexpr (SEATS != 0) {
            uint32_t p = sight;
            if (p < RING) {
                const uint32_t end = until*RING/PARTS;
                for (; p < end && some; ++p, --some) {
                    const uint32_t id = owner[p];
                    if (id == NOBODY || id == coming) continue;
                    const int32_t c = count(id);
                    Kind& k = of[KINDS > 1 ? kind[id] : 0];
                    if (c < k.level) continue;                                  // he will lose his place soon himself
                    constexpr int32_t first = 1 << 24;                          // more than any count
                    const int32_t to = leans(id, EVEN), by = to > 0 ? first+c : to < 0 ? -first-c : c;
                    if (k.best == NOBODY || by > k.most) k.best = id, k.most = by;
                }
                sight = p;
                if (p < end) return;
                p = RING+sweep*SEATS/PARTS;
            }
            const uint32_t end = RING+until*SEATS/PARTS;
            for (; p < end && some; ++p, --some) {
                while (p >= of[sort+1].seats) ++sort;
                Kind& k = of[sort];
                if (!open(p) || (coming != NOBODY && p == seat)) continue;
                int32_t c = owner[p] == NOBODY ? NEVER : count(owner[p]);
                if (c > OFTEN && leans(owner[p], TIP, 2*ONE) < 0 && owner[p]/EXPERTS != last) c = NEVER-1-c;
                if (k.worst == NOBODY || c < k.least) k.worst = p, k.least = c;
            }
            sight = p;
            if (p < end) return;
            owed = false;
            sweep = until;
            if (sweep < PARTS) return;
            sweep = 0;
            if (coming != NOBODY) {
                if (where[coming] < RING) owner[where[coming]] = NOBODY;        // a step or a chunk that needs him there still has the place
                where[coming] = seat;
                arrive(coming);
                coming = NOBODY;
            }
            uint32_t which = KINDS;
            int32_t gain = 0;
            for (uint32_t k = 0; k < KINDS; ++k) {
                const uint32_t best = of[k].best, worst = of[k].worst;
                if (best == NOBODY || worst == NOBODY || where[best] >= RING || !free(worst)) continue;
                const bool tips = of[k].least < NEVER;
                const int32_t more = tips ? -of[k].least : of[k].level-(owner[worst] == NOBODY ? NEVER : count(owner[worst]));
                if ((tips || more >= WORTH) && (which == KINDS || more > gain)) which = k, gain = more;
            }
            if (which == KINDS) return;
            coming = of[which].best, seat = of[which].worst, ++exchanges;
            const uint32_t gone = owner[seat];
            owner[seat] = coming;
            shift(coming, -1);
            if (gone != NOBODY) where[gone] = FAR, shift(gone, 1);
            leave(gone);
        }
    }
};
}  // namespace carry
