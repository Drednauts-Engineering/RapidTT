#include "v41_expert_fetch.hpp"
#include "nn_carry_copy.hpp"
#include "nn_io.hpp"
#include "host_read.hpp"

// On the borrowed cores, for as long as the card is open (rapidtt/v41/expert_fetch.py): copies the matrices of the queue (v41_expert_fetch.hpp) from the RAM of the
// host to compact homes.
//
// In the RAM a matrix is 1,440 packets, those of one stripe of K behind each other (expert_packets.py: wire_matrices), and the dictionary. It goes in
// pieces of eight packets, one for each bank, and the last piece has the dictionary, too: a request of 1 KB for itself would cost 4 % of the time.
namespace {
constexpr uint32_t PACKET = 1792, PAGE = 1920, LUT = 1024, PACKETS = 1440, EACH = 8;

struct Queue {
    static constexpr uint32_t least = PACKETS/EACH, burst = EACH*PACKET+LUT;
    static constexpr uint32_t pieces(uint32_t) { return least; }
    const volatile tt_l1_ptr aside::Box* const box;
    const uint32_t table;                               // the rows of the segments, in L1

    const volatile tt_l1_ptr aside::Record& at(uint32_t n) const { return box->ring[n%aside::RECORDS]; }
    const volatile uint32_t* row(uint32_t n) const { return reinterpret_cast<const volatile uint32_t*>(table+64*(at(n).segment-1)); }

    // Whether there is such a matrix in the RAM, and such a home.
    bool possible(uint32_t n) const {
        constexpr uint32_t bytes = PACKETS*PACKET+LUT;
        const auto& r = at(n);
        const uint32_t offset = r.offset, home = r.home, blocks = r.blocks;
        if (r.segment-1 >= NN_SEGMENTS || !home || (offset | home) & 63 || (blocks != 20 && blocks != 9)) return false;
        const uint32_t length = row(n)[3];
        return length >= bytes && offset <= length-bytes;
    }

    void read(uint32_t n, uint32_t piece, uint32_t to) const {
        if (possible(n)) weight_read<carry::Channel>(row(n), at(n).offset+piece*EACH*PACKET, to, EACH*PACKET+(piece+1 == pieces(n) ? LUT : 0));
    }

    void write(uint32_t n, uint32_t piece, uint32_t from, uint32_t id) const {
        if (!possible(n)) return;
        const uint32_t home = at(n).home;
        at(n).blocks == 20 ? put<20>(home, piece, from, id) : put<9>(home, piece, from, id);
        if (piece+1 < pieces(n)) return;
        for (uint32_t b = 0; b < nn::banks; ++b) carry::send(from+EACH*PACKET, nn::page(home, PAGE, PACKETS+b), LUT, id);
    }

    // Packet k of stripe s goes to page physical(s, k) of v41_packet_io.hpp.
    template <uint32_t blocks>
    static void put(uint32_t home, uint32_t piece, uint32_t from, uint32_t id) {
        uint32_t s = piece*EACH/blocks, k = piece*EACH%blocks;
        for (uint32_t i = 0; i < EACH; ++i) {
            const uint32_t page = k*(PACKETS/blocks)+(s & ~7u)+((s+3*k+5) & 7);
            carry::send(from+i*PACKET, nn::page(home, PAGE, page), PACKET, id);
            if (++k == blocks) k = 0, ++s;
        }
    }
};
}  // namespace

void kernel_main() {
    const uint32_t me = get_arg_val<uint32_t>(0), first = get_common_arg_val<uint32_t>(4);
    const auto stop = nn::words(get_common_arg_val<uint32_t>(0));
    const auto box = reinterpret_cast<volatile tt_l1_ptr aside::Box*>(get_common_arg_val<uint32_t>(1));
    const uint32_t table = get_common_arg_val<uint32_t>(2), segments = get_common_arg_val<uint32_t>(3), buffer = get_common_arg_val<uint32_t>(5);
    for (uint32_t i = 0; i < NN_SEGMENTS; ++i) noc_async_read(nn::page(segments, 64, i), table+64*i, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const Queue queue{box, table};
    uint32_t said = box->done[me], seen = said;         // where the numbers begin
    carry::Copies<Queue, NN_USED, NN_TOGETHER, NN_LOADS> copies(queue, me, buffer, said);

    // The others look into the box of the first core. A word goes there from the same place in this one, and one at a time: two writes to one place
    // could overtake each other, and whoever sees that this core is behind a record that was not possible must see `refused`, too.
    constexpr uint32_t SAY = 15;                        // the number of these writes in the NoC
    static_assert(NN_LOADS < SAY && NN_USED <= aside::CORES);
    const auto quiet = [] { return ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, SAY); };
    const auto say = [&](volatile tt_l1_ptr uint32_t& word, uint32_t value) {
        const auto at = reinterpret_cast<uint32_t>(&word);
        word = value;
        nn::settle(nn::words(at));
        if (me) carry::send(at, get_noc_addr(first & 0xffff, first >> 16, at), 4, SAY);
        noc_async_write_set_trid(0);
    };
    while (invalidate_l1_cache(), !*stop) {
        const uint32_t posted = box->posted;
        if (seen != posted && quiet()) {                // each record is looked at before it is copied. One that is not possible counts, too
            if (!queue.possible(seen)) say(box->refused, seen+1 ? seen+1 : 1);
            ++seen;
        }
        copies.step(seen);
        if (said != copies.done && quiet()) say(box->done[me], said = copies.done);
    }
    copies.finish();
    noc_async_write_barrier();
    stop[1+noc_index] = 1;
}
