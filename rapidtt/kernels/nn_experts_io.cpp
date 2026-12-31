#include "nn_ring.hpp"
#include "mcast.hpp"  // one: the last core, with z
#include "nn_experts.hpp"
#ifdef NN_SPARSE
#include "nn_experts_rows.hpp"
#endif
#ifdef NN_FUSED
#include "nn_tell.hpp"
#include "nn_experts_choose.hpp"
#endif

// Both movers of a core read its weights, each its part of every page, on its own NoC. The last core collects z from the cores of its line,
// and sends it to the same place on all cores. In the end each mover sends the sums of this core to every other core of the output line.
// There the second one waits for the parts of all cores.
//
// With NN_PUSHED the memory brings the first unit of a core after the router has chosen (nn_push.hpp: Letter). It takes one of its ways
// to the cores for that, which the reads on NoC 1 need, too: so it does not bring more than there is time for before this program.
//
// With NN_TOLD the memory that fills so many rings with other weights (nn/ahead.py) stands still, and goes on in the ring of a core when this has its own
// ones: nn_ring.hpp.
using namespace experts;

namespace {
constexpr uint32_t side = NN_SIDE, source = cores-1;
constexpr uint32_t z_bytes = tall*32*2;                 // of a tile, in BF16

// While reading the weights: the line has arrived (the table of shares in the single program). The reader lets the compute threads know.
inline void readied() {
#ifdef NN_FUSED
    cb_push_back(route::cb_offers, 1);
#else
    cb_push_back(cb_z, width);
#endif
}

#ifdef NN_SPARSE
// No step of stream() waits for anything: while the rows of down come, some of them from the RAM of the host, which takes many times as long as the GDDR, more of up does, too. What is under way
// is told apart by the IDs of the transactions: so many reads of up that follow each other, the rows of two units, and the marks of so many units.
constexpr uint32_t ring = NN_RING/deep, of_up = 1, ups = 8, of_rows = of_up+ups, of_ram = of_rows+2, of_marks = of_ram+2, marks_kept = 3;     // AHEAD in nn/moe.py
static_assert(of_marks+marks_kept <= 16);

// Only when the NoC has the last one that was sent: noc_cmd_buf_ready()
inline bool there(uint32_t id) { return ncrisc_noc_read_with_transaction_id_flushed(noc_index, id); }

// Whether the units of a mover have marks: of the rows that come first (rows::place()), so the others can be in the RAM
constexpr bool marked = rows::kept != rows::slots;
constexpr uint32_t marks_at = 2+NN_CARRY+NN_AREA;       // the argument: the pages of the experts of this layer (Homes.marks), of NN_OFTEN bytes

// Each mover has at most as much of the GDDR under way as three reads of up. With more the queues before it get longer: with six the steps of eight people take 1 to 2 % longer. With two the
// memory is not always busy (measured on parts, Nano and Flash). Those of the RAM do not count.
// Count bytes: the memory gives a core as much as it has asked for. When a row of down, a ninth of such a read, had the place of one, a core whose units need many rows had to wait up to 30 us
// for those of one unit, and was the last one of the step (12/25).
constexpr uint32_t of_bank = 6*NN_UP_TILE;                      // bytes of up that a mover reads at once
inline bool room(uint32_t bytes) {
    const auto under_way = [](uint32_t id) { return NOC_STATUS_READ_REG(noc_index, NIU_MST_REQS_OUTSTANDING_ID(id)); };
    uint32_t n = noc_reads_num_issued[noc_index]-NOC_STATUS_READ_REG(noc_index, NIU_MST_RD_RESP_RECEIVED);
    if constexpr (marked) n -= under_way(of_ram)+under_way(of_ram+1);
    const uint32_t few = under_way(of_rows)+under_way(of_rows+1);
    return (n-few)*of_bank+few*row_bytes+bytes <= 3*of_bank;
}

inline uint32_t marks_of(uint32_t number) { return get_write_ptr(20)+64*(2*(number%marks_kept)+side); }

// The rows of down that a mover brings of a unit: of its half of the inner values those that are not 0 in some row of the step
class Down {
    rows::Expert expert;
    const volatile uint32_t* marks;
    uint32_t index, to, need[columns], c = columns;

public:
    bool more() {
        while (c < columns && !need[c]) ++c;
        return c < columns;
    }

    // h of this unit, the number-th one of the core, is there. at: where it stands in the L1
    void begin(const Unit& unit, uint32_t at, uint32_t number) {
        if (!number) nn::mark(9);
        const auto entry = unit.share-4;
        expert = {entry[0], entry[2], 0, 0};
        marks = nullptr;
        if constexpr (marked) {
            // Of those who came to the ring the other rows are in the RAM, and `late` says where: nn_carry.hpp
            const auto table = reinterpret_cast<const volatile uint32_t*>(get_common_arg_val<uint32_t>(0));
            const uint32_t i = (entry-(table+4))/(4+most), here = table[0]-table[3];
            if (i >= here) {
                const auto late = reinterpret_cast<const volatile uint32_t*>(get_common_arg_val<uint32_t>(2))+4*(i-here);
                expert.ram_low = late[2], expert.ram_high = late[3];
            }
            marks = reinterpret_cast<const volatile uint32_t*>(marks_of(number)+unit.index*rows::slots/8%64);
        }
        index = unit.index, to = at+8*upper;
        const uint32_t h = get_read_ptr(cb_hidden)+number%2*columns*part_bytes;
        const auto bits = nn::words(at+bits_at+side*bits_bytes);
        for (c = 0; c < columns; ++c) need[c] = 0;
        uint32_t last = 0;
        for (uint32_t r = 0; r < most; ++r) if (unit.share[r]) {
            for (c = 0; c < columns; ++c) {
                uint32_t found = 0;
#pragma GCC unroll 2
                for (uint32_t half = 0; half < 2; ++half) {
                    // L1 answers late, but to many at a time
                    const auto x = values(h, r, 2*c+half)+side;
                    const uint32_t v[] = {x[0], x[2], x[4], x[6], x[8], x[10], x[12], x[14]};
#pragma GCC unroll 8
                    for (uint32_t j = 0; j < 8; ++j) found |= uint32_t((v[j] << 1) != 0) << (16*half+2*j+side);
                }
                bits[r*columns+c] = found;
                need[c] |= found;
            }
            last = r;
        }
        nn::settle(bits+last*columns+columns-1);        // the compute kernel gets them with the rows
        c = 0;
    }

    // One of them, if there is room for it
    void ask(uint32_t number) {
        const uint32_t s = 32*c+__builtin_ctz(need[c]), i = rows::place(marks, s);
        const bool far = marked && i >= rows::kept && expert.parted();
        if (!far && !room(row_bytes)) return;
        noc_async_read_set_trid((far ? of_ram : of_rows)+number%2);
        rows::ask(expert, index, i, to+s*row_bytes);
        need[c] &= need[c]-1;
        if (!number && !more()) nn::mark(10);
    }
};

// Let the memory make one visit (nn_push.hpp) when the last up and exponents have arrived. More would keep the rows of down waiting.
// Give the rest of the room at the end, as before. A core without work gives all of it at once in kernel_main.
inline void resume(bool first) {
    constexpr uint32_t visit = 2*8704/16;
    for (uint32_t i = NN_COMMONS-3*NN_TOLD; i < NN_COMMONS; i += 3) if (this_core() < get_common_arg_val<uint32_t>(i)) {
        const uint32_t all = get_common_arg_val<uint32_t>(i+2), now = all < visit ? all : visit;
        nn::ring::tell(get_common_arg_val<uint32_t>(i+1), first ? now : all-now);
    }
}

// The compute kernel gets the tiles of up as soon as they are there, twelve at a time, for it has something to do with each before it multiplies (nn_mxfp4.hpp).
void stream(Units& units, nn::word* z, uint32_t) {
    constexpr uint32_t cb = cb_routed+3*side, some = up_tiles/8, reads = 12;      // reads of a unit: eight of up, some tiles each, and four of the exponents of down
    // Behind the pushed first unit of Nano, up on NoC 1 comes later. Leave a little more of each bank to NoC 0.
#if defined(NN_PUSHED) && !NN_CARRY
    constexpr uint32_t split = of_bank+(width == 24 ? NN_SPLIT : 0);
#else
    constexpr uint32_t split = of_bank;
#endif
    const auto late = reinterpret_cast<const volatile uint32_t*>(NN_CARRY ? get_common_arg_val<uint32_t>(2) : 0);
    const uint32_t base = get_write_ptr(cb);
    Unit pending[ring];
    Down down;
    // Units that have been asked for, or are being, and those that are there: up, and then the rows of down. Of all reads of up those that have been sent, and those that are there, in this
    // order. left: reads of the last unit that have not been sent. part: of the next unit those that are there
    uint32_t asked = 0, given = 0, wanted = 0, used = 0, sent = 0, come = 0, left = 0, part = 0;
    nn::mark(1);
    // The packer will add only the rows that take each expert. Start the other ones at zero, too.
    if constexpr (most > 1) {
        const uint32_t bytes = width*part_bytes/2, from = get_read_ptr(cb_sum)+side*bytes;
        for (uint32_t at = 0; at < bytes; at += MEM_ZEROS_SIZE) {
            const uint32_t n = bytes-at < MEM_ZEROS_SIZE ? bytes-at : MEM_ZEROS_SIZE;
            noc_async_read_one_packet(get_noc_addr(MEM_ZEROS_BASE), from+at, n);
        }
        noc_async_read_barrier();
    }
#ifdef NN_PUSHED
    // The memory brings up of the first unit
    const auto flag = nn::words(get_common_arg_val<uint32_t>(2+NN_CARRY));
    bool pushed = !NN_CARRY || ((flag[4+number()/32] >> (number()%32)) & 1);
#else
    constexpr bool pushed = false;
#endif
    while (units.more() || used < asked) {
        invalidate_l1_cache();
        if (z && *z) {
            readied();
            z = nullptr;
            nn::mark(2);
        }
        if (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) continue;
        // What is there
#ifdef NN_PUSHED
        if (pushed && asked && *flag == nn::banks) {
            cb_push_back(cb, tiles);
            pushed = false, ++given;
            if constexpr (!side && NN_TOLD && !NN_CARRY) if (given == asked && !units.more()) resume(true);
            nn::mark(3);
        }
#endif
        // The second unit can arrive first. Its tiles must not make those of the first unit available before the flag.
        while (!pushed && come < sent && there(of_up+come%ups)) {
            ++come, ++part;
            if (part <= 8) cb_push_back(cb, some);
            if (part == 8 && !given) nn::mark(3);
            if (part == reads) {
                cb_push_back(cb, tiles-up_tiles);
                part = 0, ++given;
                if constexpr (!side && NN_TOLD && !NN_CARRY) if (given == asked && !units.more()) resume(true);
            }
        }
        if (used < wanted && used < given && (used+1 < wanted || !down.more()) && there(of_rows+used%2) && (!marked || there(of_ram+used%2))) {
            cb_push_back(cb_down+3*side, 1);
            if (!used++) nn::mark(11);
        }
        // One more read: the rows of a unit as soon as its h is there, for the others can wait, then up. Two h can be ready. Neither slot is used again until both movers have supplied its rows.
        if (down.more()) down.ask(wanted-1);
        else if (wanted < asked && wanted < used+2 && uint16_t(reg_read((uintptr_t)get_cb_tiles_received_ptr(cb_hidden))) >= (wanted+1)*columns &&
                 (!marked || there(of_marks+wanted%marks_kept))) {
            invalidate_l1_cache();
            down.begin(pending[wanted%ring], base+wanted%ring*unit_bytes, wanted);
            ++wanted;
        } else if (left) {
            if (sent-come == ups || !room(of_bank)) continue;
            const uint32_t n = asked-1, to = base+n%ring*unit_bytes, k = reads-left, x = k < 8 ? k : 2*(k-8)+side;
            const Unit& unit = pending[n%ring];
            const uint32_t bank = (unit.bank+x)%8;
            noc_async_read_set_trid(of_up+sent%ups);
            if (k < 8) noc_async_read_one_packet(nn::bank(bank, unit.address+side*split), to+up_at+x*2*of_bank+side*split, side ? 2*of_bank-split : split);
            else noc_async_read_one_packet(nn::bank(bank, unit.address+2*of_bank), to+55296+x*768, 768);
            ++sent, --left;
        } else if (units.more() && asked < given+2 && (!marked || asked < wanted+marks_kept) && cb_pages_reservable_at_back(cb, (asked-given+1)*tiles-(part < 8 ? part : 8)*some) && (!NN_CARRY || units.there(late))) {
            const Unit unit = pending[asked%ring] = units.next(0, 0);
            if constexpr (marked) {
                const uint32_t at = unit.index*rows::slots/8;
                noc_async_read_set_trid(of_marks+asked%marks_kept);
                noc_async_read_one_packet(nn::page(get_common_arg_val<uint32_t>(marks_at), NN_OFTEN, (unit.share-3)[0], at/64*64), marks_of(asked), 64);
            }
            left = reads;
#ifdef NN_PUSHED
            if (pushed && !asked) left = 0;
#endif
            ++asked;
        }
    }
    nn::mark(4);
    noc_async_read_set_trid(0);
}
#else
// Reads the weights of this core's units ahead of the FPU. A group, two pages, has a transaction id of its own. No step of the loop waits for
// anything: what is there is handed over at once, even while other reads cannot be sent yet. Every core has only a few reads
// under way. More of them make the queues before the GDDR longer, and then some cores wait for their weights much longer than others: with 8
// of them 32 rows took 1,109 us, with 2 1,005. When not all cores work it takes more to keep the GDDR busy. A unit of the shared expert, which
// has larger tiles and takes the FPU longer, gets its weights twice as fast.
void stream(Units& units, nn::word* z, uint32_t workers) {
    const auto late = reinterpret_cast<const volatile uint32_t*>(NN_CARRY ? get_common_arg_val<uint32_t>(2) : 0);
    constexpr uint32_t ids = 12, half[] = {NN_PAGE/2, NN_SHARED_PAGE/2}, pages = group/8, times = nn::banks/pages;
    struct Ring { uint32_t cb, base, groups, slot, under_way; };
    Ring rings[2] = {{cb_routed+3*side, 0, times*NN_RING, 0, 0}, {cb_shared+3*side, 0, times*NN_SHARED_RING, 0, 0}};
    for (Ring& r : rings) if (r.groups) r.base = get_write_ptr(r.cb);
#ifdef NN_SPLIT
    constexpr uint32_t extra = NN_SPLIT;
#else
    constexpr uint32_t extra = 0;
#endif
    const uint32_t window = workers < cores ? 4 : 2;
    uint8_t ring_of[ids];
    uint32_t started = 0, handed = 0, j = pages, g = groups, first = 0, to = 0, page = 0;     // j: the next read of the last group. first: its first page
    Unit unit = {};
#ifdef NN_PUSHED
    const auto flag = nn::words(get_common_arg_val<uint32_t>(2+NN_CARRY));
    // When some of them come from RAM, only the cores named in nn_push_post.cpp get their first unit. Others wait in there() as before.
    bool coming = !NN_CARRY || ((flag[4+number()/32] >> (number()%32)) & 1);
    if (coming) {
        units.next(NN_PAGE, NN_SHARED_PAGE);
        rings[0].under_way = rings[0].slot = groups;
    }
#else
    constexpr bool coming = false;
#endif
    nn::mark(1);
    while (g < groups || units.more() || handed != started || coming) {
        const bool free = noc_cmd_buf_ready(noc_index, read_cmd_buf);
        if (z || coming || NN_CARRY) invalidate_l1_cache();
        if (z && *z) {
            readied();
            z = nullptr;
#ifndef NN_FUSED
            nn::mark(2);
#endif
        }
#ifdef NN_PUSHED
        if (coming && *flag == nn::banks) {
            cb_push_back(cb_routed+3*side, tiles);
            rings[0].under_way -= groups;
            coming = false;
            nn::mark(3);
        }
#endif
        if (free && !coming && handed != started && (handed+1 != started || j == pages) &&
            ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1+handed % ids)) {
            Ring& r = rings[ring_of[handed++ % ids]];
            cb_push_back(r.cb, group);
            --r.under_way;
#ifndef NN_PUSHED
            if (handed == 1) nn::mark(3);
#endif
#ifndef NN_FUSED
            if (handed < 7) nn::mark(8+handed);         // each of the first ones
#endif
        }
        if (j == pages && started-handed < ids && (g < groups || (units.more() && (!NN_CARRY || units.there(late))))) {
            if (g == groups) unit = units.next(NN_PAGE, NN_SHARED_PAGE), g = 0;
            Ring& r = rings[unit.shared];
            if (cb_pages_reservable_at_back(r.cb, (r.under_way+1)*group)) {
                page = 2*half[unit.shared];
                first = pages*g++;
                to = r.base+r.slot*pages*page+side*(page/2+extra);
                if (++r.slot == r.groups) r.slot = 0;
                ring_of[started % ids] = unit.shared;
                noc_async_read_set_trid(1+started++ % ids);
                ++r.under_way;
                j = 0;
            }
        }
        const uint32_t under_way = noc_reads_num_issued[noc_index]-NOC_STATUS_READ_REG(noc_index, NIU_MST_RD_RESP_RECEIVED);
        if (j < pages && free && under_way < window << unit.shared) {
            const uint32_t p = first+j;
            const uint32_t from = unit.address+p/nn::banks*page+side*(page/2+extra);
            noc_async_read_one_packet(nn::bank((unit.bank+p) % nn::banks, from), to+j++*page, side ? page/2-extra : page/2+extra);
        }
    }
    nn::mark(4);
    while (z && !*z) invalidate_l1_cache();
    if (z) readied();
    noc_async_read_set_trid(0);
}
#endif
}  // namespace

void kernel_main() {
    nn::mark(0);
    invalidate_l1_cache();
    [[maybe_unused]] uint32_t start = nn::clock();
    const uint32_t me = this_core(), z = get_common_arg_val<uint32_t>(1), arrived = get_semaphore(0), z_here = get_semaphore(1);
    const uint32_t ready = get_semaphore(2), go = get_semaphore(3);
    const uint32_t table = get_common_arg_val<uint32_t>(0), number = experts::number();
#ifdef NN_FUSED
    const uint32_t to = get_write_ptr(cb_z), assembled = get_semaphore(5), sent = get_semaphore(6), planned = get_semaphore(4);
    constexpr uint32_t first = route::direct ? 0 : route::first;  // only if the columns need x early
    const uint32_t head = get_semaphore(3);
    if (me%2 == side && me < lines) {
        noc_async_write_one_packet(z, nn::at(source, to+me*z_bytes), z_bytes);
        nn::tell(source, me < first ? head : assembled);
    }
    if (me == source && side == 0) {
        if constexpr (first) {
            nn::until(nn::words(head), first);
            mcast::write(to, nn::over(0, cores-1, to), first*z_bytes, cores-1);
            nn::tell_all(0, cores-1, z_here, 1, cores-1);
        }
        nn::until(nn::words(assembled), lines-first);
        const uint32_t rest = to+first*z_bytes;
        mcast::write(rest, nn::over(0, cores-1, rest), (width-first)*z_bytes, cores-1);
        nn::tell_all(0, cores-1, z_here, 2, cores-1);
        nn::mark(8);
        *nn::words(head) = 0;
        nn::settle(head);
    }
    if constexpr (side == 0) cb_reserve_back(cb_z, width);
    const bool column = number >= route::first && number < route::after;
    if (column) route::weights(number-route::first, z_here);
    if constexpr (side == 0) {
        nn::until(nn::words(z_here), 2);
        cb_push_back(cb_z, column ? width-first : width);
        nn::mark(2);
    }
    if (number < route::first) {
        if (side) nn::until(nn::words(z_here), 2);
        route::shared(number);
    }
    const uint32_t order = get_write_ptr(route::cb_offers);
    if (me != source) route::select(number);
    else {
        const uint32_t live = *nn::words(get_common_arg_val<uint32_t>(3)), arrived = get_semaphore(7);
        if (side) route::make_table(table, live, arrived, sent);
        else {
            if (most == 1) nn::until(nn::words(sent), 1);
            else nn::until(nn::words(arrived), live+1);
            const uint32_t count = route::addresses(live);
            mcast::write(order, nn::over(0, cores-1, order), 4*(1+count), cores-1);
            nn::tell_all(0, cores-1, assembled, lines+1, cores-1);
            nn::until(nn::words(sent), 2);
            mcast::write(table, nn::over(0, cores-1, table), (4+count*route::wide)*4, cores-1);
            nn::tell_all(0, cores-1, planned, 1, cores-1);
        }
    }
    nn::until(nn::words(assembled), lines+1);
    nn::mark(13);
    start = nn::clock();
    if constexpr (!side) cb_reserve_back(route::cb_offers, 1);
    Units units(order, number);
#else
    Units units(table, number);
#endif
    const uint32_t workers = units.total < cores ? units.total : cores;
    const bool works = units.more();
    const uint32_t heaps = get_write_ptr(cb_parts), way = me/lines, mine = way < ways ? of_way(workers, way) : 0;          // where they stand on all cores, and the parts of this one
    const auto blank = [&] {                            // the last tile of a heap can have room for more parts than there are
        const auto clear = [](uint32_t from, uint32_t to) {
            for (uint32_t at = from; at < to; at += 4) *nn::words(at) = 0;
            nn::settle(to-4);
        };
        for (uint32_t e = 0; e < each; ++e) clear(heaps+(e*heap)*4096+mine*part_bytes, heaps+(e*heap+tiles_for(mine))*4096);
        if (ways > 1 && !way) clear(heaps+heap*4096+(ways-1)*part_bytes, heaps+(heap+others)*4096);
    };
    if constexpr (side == 1) if (me < holders) {
        get_local_cb_interface(cb_parts).fifo_num_pages = each*heap+others;     // of 32 rows it goes on where the next buffer is: room() in nn/moe.py
        cb_reserve_back(cb_parts, each*heap+others);
        if (!NN_OVERLAY) blank();
    }
#ifdef NN_FUSED
    if (number < NN_UNITS) units.next(NN_PAGE, NN_SHARED_PAGE);  // its weights have come before the table
    if (side == 0 && !works) {
        nn::until(nn::words(planned), 1);
        readied();
    }
#else
    if constexpr (side == 0) {
        cb_reserve_back(cb_z, width);
        if (me == source) {
            const uint32_t to = get_write_ptr(cb_z);
            constexpr uint32_t whole = (tall == 16 ? 2 : 1)*z_bytes;
            for (uint32_t k = 0; k < width; ++k) {
#ifdef NN_PARTS_OWN                                         // each card has made so many of the tiles: Parts in nn/moe.py
                const uint32_t i = k%NN_PARTS_OWN, core = NN_PARTS_FIRST+i/NN_PARTS_EACH, at = k/NN_PARTS_OWN*NN_PARTS_EACH+i%NN_PARTS_EACH;
#else
                const uint32_t core = k/each, at = k%each;
#endif
                noc_async_read_one_packet(nn::at(core, z+at*whole), to+k*z_bytes, z_bytes);
            }
            noc_async_read_barrier();
            mcast::write(to, nn::over(0, cores-1, to), width*z_bytes, cores-1);
            noc_async_write_barrier();                  // nothing says that the flag does not overtake the last bytes of z
            *nn::words(z_here) = 1;
            nn::settle(z_here);
            mcast::flag(z_here, nn::over(0, cores-1, z_here), cores-1);
            nn::mark(8);
        }
    }
#endif
    if constexpr (side == 0 && NN_TOLD) if (!works) {
        constexpr uint32_t rate = 355;                  // bytes in a clock that the memory gives all cores
#ifndef NN_PUSHED                                       // otherwise they are there: a unit for each core that has some
        while (nn::clock()-start < units.total*(tiles*NN_PAGE/8/rate)) {}
#endif
        nn::ring::resume(me, NN_TOLD, NN_COMMONS-3*NN_TOLD);
    }
    if (works) {
#ifdef NN_FUSED
        stream(units, side == 0 ? nn::words(planned) : nullptr, workers);
#else
        stream(units, side == 0 ? nn::words(z_here) : nullptr, workers);
#endif
        if constexpr (side == 0 && NN_TOLD) {
#if defined(NN_SPARSE) && !NN_CARRY
            resume(false);
#else
            nn::ring::resume(me, NN_TOLD, NN_COMMONS-3*NN_TOLD);
#endif
        }
        if (!early) cb_wait_front(cb_sum, width);
#ifdef NN_PUSHED
        // Both movers have seen the flag, for the weights are used up. The next ones come behind the next router.
        if constexpr (side == 0) {
            const auto flag = nn::words(get_common_arg_val<uint32_t>(2+NN_CARRY));
            *flag = 0;
            nn::settle(flag);
        }
#endif
        nn::mark(5);
    }
    if constexpr (NN_OVERLAY) {                          // the heaps come where the weights stood, when no core of the line needs them
        if (side == 1 && me < holders) {
            blank();                                    // down may have overwritten the unused half of a 16-row pair
            nn::raise(source, ready);
        }
        if (side == 0 && me == source) {
            nn::until(nn::words(ready), holders);
            *nn::words(go) = 1;
            nn::settle(go);
            mcast::flag(go, nn::over(0, cores-1, go), cores-1);
        }
        if (works) nn::until(nn::words(go), 1);
    }
    if (works) {
        const uint32_t nth = experts::number(), from = get_read_ptr(cb_sum), to = heaps+nth/ways*part_bytes, there = nth%ways*lines;
        // When many cores end together, let them begin at different columns, and use both NoCs for every column.
        const uint32_t shift = tall >= 16 ? me : 0;
        const auto target = [&](uint32_t j) { return early ? j/piece*piece+(j+me)%piece : (j+shift)%lines; };
        if constexpr (early) {
            static_assert(!early || (each == 1 && piece == 8));
            for (uint32_t k = 0; k < lines; k += piece) {
                cb_wait_front(cb_sum, k+piece);
                if (!k) nn::mark(14);
                if (k+piece == lines) nn::mark(5);
#pragma GCC unroll 4
                for (uint32_t j = side; j < piece; j += 2) {
                    const uint32_t i = target(k+j);
                    noc_async_write_one_packet(from+i*part_bytes, nn::at(i, to), part_bytes);
                }
            }
        } else {
            for (uint32_t j = side; j < lines; j += 2) {
                const uint32_t i = target(j);
                for (uint32_t e = 0; e < each; ++e)
                    noc_async_write_one_packet(from+(i*each+e)*part_bytes, nn::at(there+i, to+e*heap*4096), part_bytes);
            }
        }
        noc_async_write_barrier();
        nn::mark(15);
        if (early) nn::raise(source, ready);
        else for (uint32_t j = side; j < lines; j += 2) nn::raise(there+target(j), arrived);
        nn::mark(6);
    }
    if constexpr (side == 0 && early) if (me == source) {
        nn::until(nn::words(ready), 2*workers);
        *nn::words(arrived) = 1;
        nn::settle(arrived);
        mcast::flag(arrived, nn::over(0, cores-1, arrived), cores-1);
    }
    if constexpr (side == 1) if (me < holders) {
        nn::until(nn::words(arrived), early ? 1 : mine);
        nn::mark(7);
        cb_push_back(cb_parts, each*heap);
        if constexpr (ways > 1) {
            const uint32_t given = get_semaphore(4);
            if (way) {
                cb_wait_front(cb_added, 1);
                noc_async_write_one_packet(heaps, nn::at(me%lines, heaps+heap*4096+(way-1)*part_bytes), part_bytes);
                nn::tell(me%lines, given);
            } else {
                nn::until(nn::words(given), ways-1);
                cb_push_back(cb_parts, others);
            }
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
