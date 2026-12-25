// Keys and values of this card to the others (nn/patches.py, Wire). A tensor of them has room for those of all cards, and a tile is at the same place on
// each card: all that this one has goes there as it is. There is a core for each lane of a link. NoC 0 reads, NoC 1 sends.
// The way over the first link ends at the card beside this one, that over the second one at both cards of the other row.
//
// They go in blocks of NN_BLOCK tiles of patches, as the attention takes them. Behind each block a lane tells the gate of the others, one more core, that
// it is there. When both lanes have said so, the gate tells it to all cores: the attention goes on with these keys, and the next ones come meanwhile.
//
// The others may still read what they have got for the last layer. So each card says first that its places are free. The counts go on from program to
// program: a card that is ahead can say that it is free before another one asks.
#include "nn_router.hpp"
#include "nn_tell.hpp"
#include "mcast.hpp"  // one: the gate, to all

using namespace nn;
using namespace nn::sum;

namespace {
constexpr uint32_t heads = NN_HEADS, block = NN_BLOCK, line = NN_HEAD*1088, cb = 0;              // line: bytes of a page, the tiles of a row of a head in BFP8
static_assert(line <= packet);
// Common arguments. Of the TALL tiles of patches that each card has it sends the first ROOM ones
enum : uint32_t { MINE = 3, GATE = MINE+links*lanes, KEYS, VALUES, WORDS, TALL, ROOM };
// In WORDS: programs so far; the others are ready; blocks that the gate has seen in all programs; and for each card what each of its lanes has sent
enum : uint32_t { TIMES = 0, FREE = 4, SEEN = 8, THERE = 16 };

// The packets of a lane, each with a page, and what comes behind those of a block.
template <class F, class G>
inline void packets(uint32_t lane, F take, G end) {
    const uint32_t tall = argument(TALL), rows = argument(ROOM), mine = *area(ME)*tall;
    uint32_t n = 0;
    for (uint32_t row = 0; row < rows; row += block) {
        const uint32_t some = rows-row < block ? rows-row : block;
        for (uint32_t of = KEYS; of <= VALUES; ++of) {
            for (uint32_t h = 0; h < heads; ++h)
                for (uint32_t r = 0; r < some; ++r)
                    if (n++%lanes == lane) take(of-KEYS, h*cards*tall+mine+row+r);
        }
        end();
    }
}

// Packet i in the buffer that starts at `base`. The data behind its head stand at a multiple of 64, as they do in GDDR.
inline uint32_t place(uint32_t base, uint32_t i) { return ((base+header+63) & ~63u)-header+i%seats*NN_PAGE; }

// The way in the head of a packet
inline word* begin(uint32_t at, uint32_t link) {
    const auto from = area(HEADERS+32*link), to = words(at);
    for (uint32_t i = 0; i < header/4; ++i) to[i] = from[i];
    return to;
}

void read(uint32_t number) {
    constexpr uint32_t ahead = 14;                                              // packets that are on their way from GDDR
    const uint32_t room = get_write_ptr(cb), buffer[2] = {argument(KEYS), argument(VALUES)};
    for (uint32_t i = 0; i < seats; ++i) begin(place(room, i), number/lanes);
    uint64_t here[banks], there[banks];                                         // the doors of each bank, for this core and for the routers
    for (uint32_t b = 0; b < banks; ++b) {
        here[b] = bank(b, 0);
        there[b] = get_noc_addr_from_bank_id<true>(b, 0, tt::tt_fabric::edm_to_local_chip_noc);
    }
    uint32_t n = 0;
    const auto arrived = [](uint32_t i) {
        noc_async_read_barrier_with_trid(1+i%ahead);
        cb_push_back(cb, 1);
    };
    packets(number%lanes, [&](uint32_t of, uint32_t page) {
        if (n >= ahead) arrived(n-ahead);
        cb_reserve_back(cb, n < ahead ? n+1 : ahead);
        const uint32_t at = place(room, n), b = page%banks, address = buffer[of]+page/banks*line;
        const uint64_t to = there[b]+address;
        word* const w = words(at);
        w[0] = to, w[1] = to >> 32, w[10] = line;
        settle(w+10);
        noc_async_read_set_trid(1+n%ahead);
        noc_async_read_one_packet(here[b]+address, at+header, line);
        ++n;
    }, [] {});
    for (uint32_t i = n < ahead ? 0 : n-ahead; i < n; ++i) arrived(i);
    noc_async_read_set_trid(0);
}

inline uint32_t gone() { return NOC_STATUS_READ_REG(noc_index, NIU_MST_NONPOSTED_WR_REQ_SENT); }        // writes that have left this core

void send(uint32_t number) {
    Router router(number);
    word* const own = words(argument(WORDS));
    const uint32_t link = number/lanes, lane = number%lanes, times = own[TIMES]+1;
    own[TIMES] = times;
    const uint32_t free = (get_write_ptr(1)+15) & ~15u, there = free+((header+15) & ~15u), room = get_read_ptr(cb);
    const auto flag = [&](uint32_t at, uint32_t core, uint32_t what, bool behind) {                     // behind: all that has gone the same way is there
        begin(at, link);
        const auto h = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(at);
        h->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{nn::at(core, reinterpret_cast<uint32_t>(own+what)), 1, behind});
        settle(words(at+header-4));
    };
    flag(free, nn::me(), FREE, false);
    flag(there, argument(GATE), THERE+lanes**area(ME)+lane, true);
    router.setup_stateful_send_cmd_bufs();
    const auto hand = [&](uint32_t at, uint32_t bytes) {
        router.wait_for_empty_write_slot();
        router.send_current_slot_stateful_non_blocking_from_address(at, bytes);
    };
    hand(free, header);
    until(own+FREE, times*(link+1));                                            // as many cards are at the end of the way
    uint32_t n = 0, popped = 0, left[seats];                                    // left: how many writes there were up to the packet in each seat
    packets(lane, [&](uint32_t, uint32_t) {
        cb_wait_front(cb, n-popped+1);
        hand(place(room, n), header+line);
        left[n%seats] = noc_nonposted_writes_num_issued[noc_index];
        ++n;
        do {                                                                    // its place is free when the packet has left it
            for (const uint32_t now = gone(); popped < n && static_cast<int32_t>(now-left[popped%seats]) >= 0; ++popped) cb_pop_front(cb, 1);
        } while (n-popped == seats);
    }, [&] { hand(there, header); });
    noc_async_writes_flushed();
    cb_pop_front(cb, n-popped);
    router.close();
    noc_async_write_barrier();
}

void gate() {
    word* const own = words(argument(WORDS));
    const uint32_t blocks = (argument(ROOM)+block-1)/block, seen = own[SEEN], last = NN_ALL-1, me = *area(ME);
    own[TIMES] = own[TIMES]+1, own[SEEN] = seen+blocks;
    uint32_t told[cards] = {};
    for (uint32_t open = blocks ? cards-1 : 0; open;) {
        for (uint32_t card = 0; card < cards; ++card) {
            if (card == me || told[card] == blocks) continue;
            invalidate_l1_cache();
            uint32_t there = blocks;
            for (uint32_t lane = 0; lane < lanes; ++lane) {
                const uint32_t sent = own[THERE+lanes*card+lane]-seen;
                if (sent < there) there = sent;
            }
            if (there == told[card]) continue;
            tell_all(0, last, get_semaphore(NN_HERE+card), there, last);
            told[card] = there;
            if (there == blocks) --open;
        }
    }
    noc_async_write_barrier();
}
}  // namespace

void kernel_main() {
    if (nn::me() == argument(GATE)) {
        gate();
    } else {
        uint32_t number = 0;                                                    // of its lane
        while (argument(MINE+number) != nn::me()) ++number;
        if (noc_index == 0) read(number);
        else send(number);
    }
}
