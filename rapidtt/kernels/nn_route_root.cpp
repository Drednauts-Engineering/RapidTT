#include "nn_io.hpp"
#include "mcast.hpp"  // one: the root
#include "nn_route.hpp"
#include "nn_route_pick.hpp"
#if NN_CARRY
#include "nn_carry.hpp"
#endif
#if NN_TOLD
#include "nn_ring.hpp"
#endif
#ifdef NN_PUSH
#include "nn_letter.hpp"
#endif

// The root: the weights of the rows' choices, and the table of the experts that are in any of them. Those that live in RAM, NONE in `places`,
// are the last ones of it, and the root tells the cores that carry them which experts are in the table.
using namespace route;

void kernel_main() {
    nn::mark(0);
    invalidate_l1_cache();
    const uint32_t places = get_common_arg_val<uint32_t>(4), table = get_common_arg_val<uint32_t>(5), arrived = get_semaphore(0);
    const uint32_t offers = get_write_ptr(cb_offers), choices = get_write_ptr(cb_choices), place = get_write_ptr(cb_places);
    const auto position = nn::words(get_common_arg_val<uint32_t>(1))+4+most, out = nn::words(table);
    constexpr uint32_t wide = 4+most, longest = (most*chosen < experts ? most*chosen : experts)+NN_SHARED;     // words, and entries
    uint32_t live = 0;
    for (uint32_t r = 0; r < most; ++r) live += position[r] != none;
    // While the others compute: where the experts are, and zeros for the whole table.
#if NN_CARRY
    // Those that carry may still change where an expert is, after the post before this one.
    const uint32_t box = get_common_arg_val<uint32_t>(7), post = get_write_ptr(cb_post);
    const auto said = nn::words(post+carry::post_bytes);
    do {
        noc_async_read_one_packet(nn::aside(0, box+carry::posted), post+carry::post_bytes, 16);
        noc_async_read_barrier();
        invalidate_l1_cache();
    } while (said[0] != said[3]);
#endif
    noc_async_read(nn::page(places, NN_PLACES, 0), place, NN_PLACES);
    for (uint32_t at = 0; at < (4+longest*wide)*4; at += MEM_ZEROS_SIZE) {
        const uint32_t rest = (4+longest*wide)*4-at;
        noc_async_read_one_packet(get_noc_addr(MEM_ZEROS_BASE), table+at, rest < MEM_ZEROS_SIZE ? rest : MEM_ZEROS_SIZE);
    }
    // The values of the choices, a row of the tile for each. The rest of its 16 columns gets values that weigh nothing.
    cb_reserve_back(cb_values, 1);
    const auto values = nn::words(get_write_ptr(cb_values));
    constexpr uint32_t nothing = NN_SIGMOID ? 0 : 0xf149f2ca;       // 0, or -1e30 for the softmax
    auto value_of = [](uint32_t r, uint32_t k) { return 2*(r/16)*256+(r % 16)*16+k; };
    for (uint32_t r = 0; r < most; ++r)
        for (uint32_t k = 0; k < 16; ++k) values[value_of(r, k)] = nothing;
    noc_async_read_barrier();
    nn::mark(8);

    if constexpr (most == 1) {
        nn::until(nn::words(arrived), live*columns+NN_SHARED);
        if (live) choose(nn::words(offers), nn::words(choices));
    } else {
        nn::until(nn::words(arrived), live+NN_SHARED);
    }
    nn::mark(9);
#if NN_TOLD
    nn::ring::resume(nn::me(), NN_TOLD, NN_COMMONS-3*NN_TOLD);                 // the others have read the matrix
#endif
    // Of every row all numbers are loaded together: L1 answers late, but to many at a time.
    auto choice_of = [&](uint32_t r) { return nn::words(choices+r*choice*4); };
    constexpr uint32_t blocks = (experts+31)/32;
    uint32_t used[blocks] = {}, several[blocks] = {}, count = NN_SHARED;        // a bit for each expert that is in the table, and for those that more than one row takes
    for (uint32_t r = 0; r < most; ++r) {
        if (position[r] == none) continue;
        const auto from = choice_of(r), to = values+value_of(r, 0);
        uint32_t value[chosen], e[chosen];
#pragma GCC unroll 16
        for (uint32_t k = 0; k < chosen; ++k) value[k] = from[2*k], e[k] = from[2*k+1];
#pragma GCC unroll 16
        for (uint32_t k = 0; k < chosen; ++k) {
            const uint32_t bit = 1u << e[k] % 32;
            uint32_t& here = used[e[k]/32];
            to[k] = value[k];
            if constexpr (most > 1) several[e[k]/32] |= here & bit;
            here |= bit;
        }
    }
    nn::settle(values+value_of(most-1, 15));            // both what was there from the beginning, and the choices of the last row
    for (uint32_t r = most; r-- > 0;)
        if (position[r] != none) {
            nn::settle(values+value_of(r, chosen-1));
            break;
        }
    cb_push_back(cb_values, 1);

#if NN_CARRY
    // The names for the post, in the order of the numbers. So the cores that carry find those who are missing in the same order on both cards.
    uint32_t names = 0, away = 0;
    const auto name = reinterpret_cast<volatile uint16_t*>(post+carry::head);
    for (uint32_t b = 0; b < blocks; ++b)
        for (uint32_t bits = used[b]; bits; bits &= bits-1) {
            const uint32_t e = 32*b+__builtin_ctz(bits), address = nn::words(place)[2*e];
            name[names++] = e;
            if (!carry::is_away(address)) continue;
            const uint32_t units = address >> 2;
            const bool here = (get_common_arg_val<uint32_t>(9) && carry::slowly(away++)) == (address == carry::away(units, true));
            nn::words(place)[2*e] = here ? none : 0;    // or the other card computes him
            nn::words(place)[2*e+1] = here ? units : 0;
        }
#endif
    // The entries of the table, and where that of an expert is. First those that several rows take: they take the cores longer (nn_experts.hpp). Among these, and
    // among the others, they stand in the order of their numbers, and so do all that live in RAM, as the cores that carry them count them.
    const auto entry_of = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_entries));
    auto put = [&](uint32_t i, uint32_t e) {
        const auto to = out+4+i*wide, from = nn::words(place)+2*e;
        const uint32_t address = from[0], units = from[1];
        to[0] = address;
        to[1] = e;
        to[2] = units;
    };
    uint32_t late = 0;                                  // so many live in RAM
    for (uint32_t pass = most == 1; pass < 2+NN_CARRY; ++pass)
        for (uint32_t b = 0; b < blocks; ++b)
            for (uint32_t bits = pass == 0 ? several[b] : pass == 1 ? used[b] & ~several[b] : used[b]; bits; bits &= bits-1) {
                const uint32_t e = 32*b+__builtin_ctz(bits);
                if (NN_CARRY && (nn::words(place)[2*e] == none) != (pass == 2)) continue;
                late += pass == 2;
                entry_of[e] = count;
                put(count++, e);
            }
    out[0] = count;
    out[1] = most;
    out[3] = late;
#ifdef NN_PUSH
    // The memory brings a unit to every core while the programs before the experts run
    if (count) {
        nn::letter::Experts letter = {nn::words(get_write_ptr(cb_post))};
        for (uint32_t i = 0, core = 0; i < count && core < cores; ++i) {
            const uint32_t units = out[6+i*wide], n = units < cores-core ? units : cores-core;
            letter.add(out[4+i*wide], core, n);
            core += n;
        }
        letter.send(get_common_arg_val<uint32_t>(NN_PUSH+2), get_common_arg_val<uint32_t>(NN_PUSH), get_common_arg_val<uint32_t>(NN_PUSH+1), NN_PUSH+3);
    }
#endif
#if NN_CARRY
    {
        const uint32_t n = nn::words(post+carry::post_bytes)[0];
        out[2] = n+1;
        nn::words(post)[0] = get_common_arg_val<uint32_t>(8);           // the layer
        nn::words(post)[1] = names;
        nn::settle(post+4);                             // behind the names
        for (uint32_t k = 0; k < carry::USED; ++k)
            noc_async_write_one_packet(post, nn::aside(k, box+n%carry::SLOTS*carry::post_bytes), (carry::head+2*names+15)/16*16);
        noc_async_write_barrier();
        for (uint32_t k = 0; k < carry::USED; ++k) noc_semaphore_inc(nn::aside(k, box+carry::posted), 1);
    }
#endif
    if constexpr (NN_SHARED) {
        put(0, experts);
        for (uint32_t r = 0; r < most; ++r)
            if (position[r] != none) out[8+r] = nn::words(choices+most*choice*4)[r];
    }
    nn::mark(10);
    cb_wait_front(cb_shares, 1);
    nn::mark(11);
    invalidate_l1_cache();
    const auto shares = nn::words(get_read_ptr(cb_shares));
    uint32_t end = table+4*(NN_SHARED ? 6 : 3);         // what is written last. This is it if no row is there
    for (uint32_t r = 0; r < most; ++r) {
        if (position[r] == none) continue;
        const auto from = choice_of(r), share = shares+value_of(r, 0), to = out+8+r;
        uint32_t e[chosen], entry[chosen], x[chosen];
#pragma GCC unroll 16
        for (uint32_t k = 0; k < chosen; ++k) e[k] = from[2*k+1];
#pragma GCC unroll 16
        for (uint32_t k = 0; k < chosen; ++k) entry[k] = entry_of[e[k]];
#pragma GCC unroll 16
        for (uint32_t k = 0; k < chosen; ++k) x[k] = share[k];
#pragma GCC unroll 16
        for (uint32_t k = 0; k < chosen; ++k) to[entry[k]*wide] = x[k];
        end = reinterpret_cast<uint32_t>(&to[entry[chosen-1]*wide]);
    }
    cb_pop_front(cb_shares, 1);
    nn::mark(12);
    nn::settle(end);
    mcast::write(table, nn::over(0, cores-1, table), (4+count*wide)*4, cores-1);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    nn::mark(13);
}
