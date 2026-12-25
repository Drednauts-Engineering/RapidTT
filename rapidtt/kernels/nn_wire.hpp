#pragma once
// Tiles of a chunk, from the GDDR of a card to that of the others (nn/wire.py).
//
//   a sender      stands at the router of one lane of a link to another card (nn_sum_ways.cpp), in the first row. Its first processor brings tiles
//                 from GDDR, as many as a packet has room for, to seats with all of a header that stays the same. The second one says there which
//                 core gets them, and hands them over
//   a receiver    is every core of the other rows. The router of the other card writes a packet to the L1 of one of them, and from there it goes to
//                 GDDR. They also have what stays on this card. Of a sum they add up what has come from all cards, and only the sum goes to GDDR
//
// The routers never write to GDDR themselves. They would do it over NoC 1, with an answer for every packet, beside all that the cores of the card
// read and write there. With chunks of a real size both hosts came to a stop.
//
// Every packet of a transfer has a place of its own in the L1 of the receivers. So nobody has to say that a place is free again. It ends with a
// stamp, whose four words come into L1 behind all the rest of the packet (nn_sum.hpp). They differ from transfer to transfer and from card to card,
// also after another start of the cards, for what stood there before is anything, and can be an old packet.
//
// The other card can be behind, and still need its L1 for something else. So every lane first tells those at its other end that its card has come to
// this transfer, and what its stamps are, and waits until they have said so, too. Between two cards without a link a third one passes the packets on,
// from router to router. But what is for every card takes each link only once: there the senders of the third one pass on what its receivers have got.
#include "nn_io.hpp"

namespace wire {
constexpr uint32_t cards = NN_CARDS, others = cards-1, links = NN_LINKS, lanes = NN_LANES;
constexpr uint32_t bytes = NN_BYTES, stamp = 64, together = (NN_PACKET-stamp)/bytes;    // of a tile, of a stamp. Tiles of a packet at most
constexpr uint32_t whole = together*bytes+stamp;                                        // a packet with all of them
constexpr uint32_t receivers = NN_ALL-NN_WIDE;
constexpr uint32_t memory = 3;                                                          // the channel of the NoC for GDDR: all reads go over 1
constexpr uint32_t header = NN_HEADER, head = header/4;                                 // of a packet, in bytes and in words
constexpr uint32_t cb_room = 0, cb_own = 1, cb_there = 2, cb_sum = 16;                  // room: at the same address on senders and receivers
enum : uint32_t { SOURCE, TARGET, AREA, SENDERS };                                      // common arguments
// Of the area, words that stay in L1: this card, and a number that no other card has and no other start. That of each card that gets packets of this lane,
// once it is known. The transfers so far of a sender, of a receiver and of the other processor of a sender. For the connection to a router, the ways,
// for each card its last transfer and its number, headers, and where the receivers are
enum : uint32_t { ME = 0, BASE = 1, KNOWN = 2, TURN = 4, CLOSED = 8, CURSOR = 12, WAYS = 16, READY = 48, HEADERS = 64, CORES = 128 };

inline nn::word* area(uint32_t i) { return nn::words(get_common_arg_val<uint32_t>(AREA))+i; }

// ---- which tiles ---------------------------------------------------------------------------------------------------------------------
// A chunk has `cards` times `of_card` rows of tiles, and card i has part i of them as its own. What goes from card a to card b:
//   COLUMNS      its rows of the columns of b. The source has the rows of a, the target all rows
//   ROWS         back: the rows of b of its columns. The source has all rows, the target the rows of b and the columns of all cards
//   EVERYWHERE   its rows, the same to every card. The source has the rows of a, the target all rows
//   PARTS        the rows of b of its part of a sum. The source has all rows, the target the sums of those of b
// Where both sides have whole rows, nn/wire.py says that all of them are a single one. A transfer has `rows` of the rows of a card, from `start` on.
enum : uint32_t { COLUMNS, ROWS, EVERYWHERE, PARTS };
constexpr uint32_t kind = NN_KIND, of_card = NN_OF_CARD, start = NN_START, rows = NN_ROWS, wide_from = NN_WIDE_FROM, wide_to = NN_WIDE_TO;

// Of the columns of the source these ranges, which stand in the target from `to` on. With COLUMNS each is cut into `parts`, and card i gets part
// i*parts/cards.
struct Range {
    uint32_t from, width, parts, to;
    // Tiles that are `banks` columns apart stand behind each other in GDDR. As many of them as a packet takes are a single read, and a single write.
    // What is left behind the last group of columns with such packets for all banks are tiles that have to be read one by one
    constexpr uint32_t packets() const { return width/(nn::banks*together)*nn::banks; }
    constexpr uint32_t left() const { return width%(nn::banks*together); }
};
constexpr Range ranges[] = {{NN_FROM0, NN_WIDTH0, NN_PARTS0, NN_TO0}, {NN_FROM1, NN_WIDTH1, NN_PARTS1, NN_TO1},
                            {NN_FROM2, NN_WIDTH2, NN_PARTS2, NN_TO2}, {NN_FROM3, NN_WIDTH3, NN_PARTS3, NN_TO3}};
constexpr uint32_t whole_of[] = {ranges[0].packets(), ranges[1].packets(), ranges[2].packets(), ranges[3].packets()};
constexpr uint32_t left_of[] = {ranges[0].left(), ranges[1].left(), ranges[2].left(), ranges[3].left()};
constexpr uint32_t dense = whole_of[0]+whole_of[1]+whole_of[2]+whole_of[3];             // packets of a row, then its other tiles
constexpr uint32_t single = left_of[0]+left_of[1]+left_of[2]+left_of[3];
constexpr uint32_t of_row = dense+(single+together-1)/together;
constexpr uint32_t packets = rows*of_row;                   // from a card to another one

struct Way {                                                // from card a to card b
    uint32_t from[4], to[4];                                // the first page of every range in the first row
    Way() = default;
    Way(uint32_t a, uint32_t b) {
        for (uint32_t r = 0; r < 4; ++r) {
            const Range& x = ranges[r];
            from[r] = ((kind == ROWS || kind == PARTS ? b*of_card : 0)+start)*wide_from+x.from+(kind == COLUMNS ? b*x.parts/cards*x.width : 0);
            to[r] = ((kind == ROWS || kind == PARTS ? 0 : a*of_card)+start)*wide_to+x.to+(kind == ROWS ? a*x.width : 0);
        }
    }
};

struct Packet {                                             // number n
    uint32_t row, i;                                        // number i of a row
    explicit Packet(uint32_t n = 0) : row(n/of_row), i(n%of_row) {}
    void skip(uint32_t n) { for (i += n; i >= of_row; i -= of_row) ++row; }
    uint32_t tiles() const {
        const uint32_t left = i < dense ? together : single-(i-dense)*together;
        return left < together ? left : together;
    }
    // do_(r, column, t, n): tiles t, t+1... of the packet are the n of range r from this column on, `banks` columns apart
    template <class F> inline __attribute__((always_inline)) void each(F do_) const {
        if (i < dense) {
            uint32_t k = i, r = 0;
            for (; k >= whole_of[r]; ++r) k -= whole_of[r];
            do_(r, k/nn::banks*(nn::banks*together)+k%nn::banks, 0, together);
            return;
        }
        for (uint32_t t = 0, n = tiles(); t < n; ++t) {
            uint32_t k = (i-dense)*together+t, r = 0;
            for (; k >= left_of[r]; ++r) k -= left_of[r];
            do_(r, ranges[r].width-left_of[r]+k, t, 1);
        }
    }
};

// ---- who gets them -------------------------------------------------------------------------------------------------------------------
// Packet n of every card goes to receiver n%receivers. There the packets of all other cards with the same number stand behind each other.
constexpr uint32_t of(uint32_t receiver) { return packets > receiver ? (packets-receiver+receivers-1)/receivers : 0; }         // from each card
constexpr uint32_t place(uint32_t turn, uint32_t a, uint32_t me) { return (turn*others+a-(a > me))*whole; }     // of packet n = receiver+turn*receivers

// The words of a stamp, 16 bytes apart: the transfer and the number of the card that gets the packet
inline void put_stamp(uint32_t at, uint32_t transfer, uint32_t base) {
    const auto w = nn::words(at);
    w[0] = transfer, w[4] = base, w[8] = ~transfer, w[12] = ~base;
}
inline bool has_stamp(uint32_t at, uint32_t transfer, uint32_t base) {
    const auto w = nn::words(at);
    return w[0] == transfer && w[4] == base && w[8] == ~transfer && w[12] == ~base;
}

// ---- who sends -----------------------------------------------------------------------------------------------------------------------
// The room of a sender: how large the packet on each seat is, and the seats. A header ends where the tiles begin.
constexpr uint32_t seats = NN_SEATS, front = 128, sizes = 128, seat = front+whole;
static_assert(header <= front && header%16 == 0);
static_assert(seats%2 == 0 && seats/2 < 16 && 4*seats <= sizes);        // a seat always has a packet for the same card, and two have a transaction id

// What goes EVERYWHERE on four cards: a lane has the packets of its card for the one at the other end, and behind them every fourth of those that its
// card gets over the other link. So between two cards without a link each of the other two passes on a half.
// The receivers count for the lane what has come: `window` packets in each of its flags, for they do not come in order.
constexpr bool passing = kind == EVERYWHERE && links == 2;
constexpr uint32_t fourth = 2*lanes, window = packets/fourth/NN_WINDOWS+1;
static_assert(fourth <= receivers);
enum : uint32_t { FILLED, GONE, ARRIVED };                  // flags of a sender: seats that it has filled, those that are free again, and these

struct Lane {                                               // of this core, if it sends: one of a link, and of its way the cards that get tiles over it
    uint32_t number = 0, lane;
    nn::word* way;
    Lane() {
        const auto senders = nn::words(get_common_arg_val<uint32_t>(SENDERS));
        while (number < links*lanes && senders[number] != nn::me()) ++number;
        lane = number%lanes, way = area(WAYS+16*(number/lanes));
    }
    bool here() const { return number < links*lanes; }
    uint32_t count() const { return passing ? 1 : way[0]; }
    uint32_t channel() const { return way[1+lane]; }
    nn::word* to(uint32_t j) const { return way+4+4*j; }    // the number of the card, its chip and mesh
    uint32_t share() const { return packets > lane ? (packets-lane+lanes-1)/lanes : 0; }        // packets for each of them
    // Those that it passes on: from which card, the number of the first one, and how many
    uint32_t origin() const { return *area(WAYS+16*(1-number/lanes)+4); }
    uint32_t first() const { return lane+lanes*(1-number/lanes); }
    uint32_t passed() const { return passing && packets > first() ? (packets-first()+fourth-1)/fourth : 0; }
};
}  // namespace wire
