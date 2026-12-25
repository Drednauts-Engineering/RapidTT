#pragma once
// Experts that live in the RAM of the host (nn/tiers.py). Some borrowed cores (rapidtt/aside.py) carry them into the GDDR. Their program goes on
// for as long as the engine does, beside all others, and nobody waits for it but the experts that need what it brings. Two places in L1 are all
// that is between them:
//
//   posts   on the cores that carry. The root of a router tells them which experts its table has. Post n, counted from the start, is in place
//           n % SLOTS, and `posted`, the word behind the places, counts them. The next post comes when the program of the experts is over. In
//           the words behind that one the first of these cores says how many experts they have copied for those who need them, how many it has
//           exchanged between two cards (nn_carry_state.hpp), and how many posts it is done with. With a post experts can go to another card. So the
//           next router waits until it is done with all of them before it reads where the experts are.
//   late    on all others: {number of the post+1, address, where it is in the RAM}, in 16 bytes, for each expert of the table that lives in RAM, in the order of the
//           table, as soon as its weights are complete. Such experts are the last ones of a table, which has NONE for their address. The place in the RAM has 64 bits,
//           and is 0 if the whole expert has come. Otherwise some rows of `down` have stayed there (moe.rows_apart()): the cores of a step read those that they need.
//
// If two cards of a host exchange experts, both can bring those who are missing in a step. The slot of one of them is slow, a seventh of the other. So every
// EACH-th of them, in the order of their numbers, comes to that card. The router of each card finds out by itself whom its own cores compute, for the page
// `places` of the layer (below) says who is missing: {away(units, false), units} on the fast card and {away(units, true), 0} on the other one. The cores that
// carry do the same, and they write there whenever somebody comes or goes.
//
// A post {layer | GUESS, count, their numbers} is no table, and nobody waits for it: these are the ones that the rows of a step will probably take at the next layer, the
// likeliest first (nn_route_soon.cpp). The step itself goes on.
//
// The rows of a chunk can take most experts of a layer. Its post is {layer | CHUNK, places, rows, table}. The page `places` in the GDDR says {address,
// units} of each expert (nn/moe.py), and the table how many rows take it: `counts` of nn_experts_table.hpp. All who are missing come to the fast card. No
// expert goes to another card behind the last router of a step (State::TURNS), so whoever reads the units there for a chunk finds what is right. The answer
// is a page like `places`, but with an address for whoever some row takes, and in the upper half of his units how many have to come until he is there, 0 if
// he is. Bit 0 of the address says that some of his rows of `down` have stayed in the RAM: where that is stands in Homes.table.
// Every core that carries writes it to its own bank (`stage`) for the cores that it tells, those with its number modulo USED. Then it says there,
// behind `late`:
//
//   news    {number of the post+1, so many have come}
//
// What a chunk brings goes to places of its own, the last ones. It is still there when the next chunk is at the same layer. Only experts that many of
// the rows take go to the places of the steps. So a long text, which needs more experts than there are places, does not drive out what it needs all
// the time. Whatever the last post of a chunk needs keeps its place until the next one, or until the post OVER, which comes behind all its programs
// (nn_carry_over.cpp).
//
// Pages of the KV that nobody uses have places for experts, too. A post {LEND, count} between two programs says how many pages the KV has from now on
// (nn_lend.cpp). When all of the cores are done with it nobody is in these any more, and nothing is on its way there.
#include <cstdint>

namespace carry {
constexpr uint32_t USED = 4, SLOTS = 4;                 // cores that carry: two of them fill the link of a Gen5 x16 slot already; places of posts
constexpr uint32_t NONE = 0xffffffff, CHUNK = 1u << 31, OVER = CHUNK | 0xffff, LEND = CHUNK | 0xfffe, GUESS = 1u << 30;
// In place of the address of one who is missing, which would be a multiple of 64: his units, and whether this is the slow card
constexpr uint32_t away(uint32_t units, bool slow) { return units << 2 | (slow ? 2 : 1); }
constexpr bool is_away(uint32_t address) { return (address & 3) == 1 || (address & 3) == 2; }
constexpr uint32_t EACH = 8;                            // with 7 or 10 a step takes 2 % longer (computed)
constexpr bool slowly(uint32_t nth) { return nth%EACH == EACH-1; }     // nth: of those who are missing, from 0 on
constexpr uint32_t news = 16*NN_POST;                  // bytes behind `late`
constexpr uint32_t head = 8;                            // bytes of a post before its experts, 16 bits for each: the layer, and how many
constexpr uint32_t post_bytes = (head+2*NN_POST+63)/64*64;      // NN_POST: experts of a table at most
constexpr uint32_t posted = SLOTS*post_bytes, box_bytes = posted+64;
}  // namespace carry
