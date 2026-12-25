#include "nn_wire.hpp"

// On NoC 0 of a sender: the tiles of the packets of its lane, one after the other. The cards that get something over its link take turns. In the first
// round every seat also gets what stays the same there: a header with the way, and the stamp of a whole packet. Behind the packets of this card come
// those that it passes on, from the L1 of its receivers.
using namespace wire;

void kernel_main() {
    nn::mark(0);
    const Lane mine;
    if (!mine.here()) return;
    const uint32_t source = get_common_arg_val<uint32_t>(SOURCE), transfer = ++*area(TURN+2);
    const uint32_t many = mine.count(), own = mine.share()*many, all = own+mine.passed();
    const uint32_t begin = get_write_ptr(cb_room), round = all < seats ? all : seats;
    const auto filled = nn::words(get_semaphore(FILLED)), gone = nn::words(get_semaphore(GONE)), size = nn::words(begin), table = area(CORES);
    Way ways[2];
    for (uint32_t j = 0; j < many; ++j) ways[j] = Way(*area(ME), *mine.to(j));
    uint64_t door[nn::banks];
    for (uint32_t b = 0; b < nn::banks; ++b) door[b] = nn::bank(b, source);
    uint32_t same[2][head], base[2], dressed = 0;           // the header for each card, and its number. Seats that have got theirs
    Packet packet(mine.lane);
    uint32_t ready = own, flag = ARRIVED, core = mine.first(), room = begin+place(0, mine.origin(), *area(ME));     // of what it passes on
    for (uint32_t there = 0, asked = 0, j = 0, at = 0; there < all;) {
        invalidate_l1_cache();
        if (passing && dressed && ready < all) {            // with the headers the other processor has left the table, too
            const uint32_t more = all-ready < window ? all-ready : window;
            if (*nn::words(get_semaphore(flag)) == more) ready += more, ++flag;
        }
        if (asked < ready && asked+2 <= *gone+seats) {      // two seats are free, or the second one of two
            noc_async_read_set_trid(1+at/2);
            do {
                if (passing && asked == own) packet = Packet(mine.first());
                const uint32_t to = begin+sizes+at*seat+front, first = packet.row*wide_from, now = packet.tiles()*bytes;
                if (passing && asked >= own) {
                    noc_async_read_one_packet(static_cast<uint64_t>(table[core]) << 32 | (room+whole-stamp-now), to, now);
                    packet.skip(fourth);
                    if ((core += fourth) >= receivers) core -= receivers, room += others*whole;
                } else {
                    packet.each([&](uint32_t r, uint32_t column, uint32_t t, uint32_t n) {
                        const uint32_t page = ways[j].from[r]+first+column;
                        noc_async_read_one_packet(door[page%nn::banks]+page/nn::banks*bytes, to+t*bytes, n*bytes, noc_index, memory);
                    });
                    if (++j == many) j = 0, packet.skip(lanes);
                }
                size[at] = now+stamp;
                ++asked;
                if (++at == seats) at = 0;
            } while (at%2 && asked < ready);
        }
        if (dressed < round && *area(KNOWN) && *area(KNOWN+many-1)) {       // from the first transfer on the other processor has left them there
            for (uint32_t k = 0; !dressed && k < many; ++k) {
                base[k] = *area(KNOWN+k);
                for (uint32_t i = 0; i < head; ++i) same[k][i] = area(HEADERS+32*k)[i];
            }
            for (uint32_t k = 0; k < 2 && dressed < round; ++k, ++dressed) {
                const uint32_t tiles = begin+sizes+dressed*seat+front, card = dressed%many;
                const auto h = nn::words(tiles-header);
#pragma GCC unroll 32
                for (uint32_t i = 0; i < head; ++i) h[i] = same[card][i];
                put_stamp(tiles+whole-stamp, transfer, base[card]);
                nn::settle(tiles+whole-stamp+48);
            }
            if (dressed == round) nn::mark(3);
        }
        // A read counts only when it has left the command buffer
        if (there < asked && (there+2 <= dressed || dressed == round) && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
            ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1+there/2%(seats/2))) {
            if (!there) nn::mark(1);                        // the first tiles
            there = (there | 1) < asked ? (there | 1)+1 : asked;                // one of the two can have been asked for alone
            *filled = there;
        }
    }
    noc_async_read_set_trid(0);
    nn::mark(2);
}
