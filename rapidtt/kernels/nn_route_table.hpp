#pragma once
// What the root of a router makes before sending the table to the other cores: the choices of all live rows, and their weights.
namespace route {
constexpr uint32_t wide = 4+most, blocks = experts/32;

// The first mover makes just the list of addresses. On all cores, including this one, the offers have been used up at that point.
// The other mover makes the table with the shares for the computation (nn_experts.hpp). The movers can read weights meanwhile.
inline uint32_t addresses(uint32_t live) {
    const uint32_t choices = get_write_ptr(cb_choices);
    const auto order = nn::words(get_write_ptr(cb_offers));
    uint32_t used[blocks] = {};
    for (uint32_t r = 0; r < live; ++r) {
        const auto from = nn::words(choices)+r*choice;
        uint32_t e[chosen];
#pragma GCC unroll 8
        for (uint32_t k = 0; k < chosen; ++k) e[k] = from[2*k+1];
#pragma GCC unroll 8
        for (uint32_t k = 0; k < chosen; ++k) used[e[k]/32] |= 1u << (e[k]%32);
    }
    const uint32_t base = get_common_arg_val<uint32_t>(5);
    uint32_t count = 1;
    order[1] = get_common_arg_val<uint32_t>(6);
    for (uint32_t b = 0; b < blocks; ++b)
        for (uint32_t bits = used[b]; bits; bits &= bits-1) {
            const uint32_t e = 32*b+__builtin_ctz(bits);
            order[1+count++] = base+e*NN_UNITS*::experts::deep*NN_PAGE;
        }
    order[0] = count;
    nn::settle(order+count);
    nn::settle(order);
    return count;
}

inline void make_table(uint32_t table, uint32_t live, uint32_t arrived, uint32_t sent) {
    const uint32_t offers = get_write_ptr(cb_offers), choices = get_write_ptr(cb_choices);
    const auto out = nn::words(table);
    constexpr uint32_t longest = (most*chosen < experts ? most*chosen : experts)+1;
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
        if (live) {
            choose(nn::words(offers), nn::words(choices));
            nn::settle(choices+4*(choice-1));
        }
        *nn::words(sent) = 1;
        nn::settle(sent);
    } else {
        nn::until(nn::words(arrived), live+NN_SHARED);
    }
    nn::mark(9);
    // Of every row all numbers are loaded together: L1 answers late, but to many at a time.
    auto choice_of = [&](uint32_t r) { return nn::words(choices+r*choice*4); };
    uint32_t used[blocks] = {}, count = NN_SHARED;      // a bit for each expert that is in the table
    for (uint32_t r = 0; r < live; ++r) {
        const auto from = choice_of(r), to = values+value_of(r, 0);
        uint32_t value[chosen], e[chosen];
#pragma GCC unroll 16
        for (uint32_t k = 0; k < chosen; ++k) value[k] = from[2*k], e[k] = from[2*k+1];
#pragma GCC unroll 16
        for (uint32_t k = 0; k < chosen; ++k) to[k] = value[k], used[e[k]/32] |= 1u << e[k] % 32;
    }
    nn::settle(values+value_of(most-1, 15));            // both what was there from the beginning, and the choices of the last row
    if (live) nn::settle(values+value_of(live-1, chosen-1));
    cb_push_back(cb_values, 1);

    // The entries of the table, in the order of the numbers, and where that of an expert is
    const auto entry_of = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_entries));
    auto put = [&](uint32_t i, uint32_t e) {
        const auto to = out+4+i*wide;
        to[0] = i ? get_common_arg_val<uint32_t>(5)+e*NN_UNITS*::experts::deep*NN_PAGE : get_common_arg_val<uint32_t>(6);
        to[1] = e;
        to[2] = NN_UNITS;
    };
    for (uint32_t b = 0; b < blocks; ++b)
        for (uint32_t bits = used[b]; bits; bits &= bits-1) {
            const uint32_t e = 32*b+__builtin_ctz(bits);
            entry_of[e] = count;
            put(count++, e);
        }
    out[0] = count;
    out[1] = most;
    if constexpr (NN_SHARED) {
        put(0, experts);
        for (uint32_t r = 0; r < live; ++r) out[8+r] = nn::words(choices+most*choice*4)[r];
    }
    nn::mark(10);
    cb_wait_front(cb_shares, 1);
    nn::mark(11);
    invalidate_l1_cache();
    const auto shares = nn::words(get_read_ptr(cb_shares));
    uint32_t end = table+4*(NN_SHARED ? 6 : 3);         // what is written last. This is it if no row is there
    for (uint32_t r = 0; r < live; ++r) {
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
    *nn::words(sent) = 2;
    nn::settle(sent);
}
}  // namespace route
