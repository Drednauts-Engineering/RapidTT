#include "nn_io.hpp"
#include "nn_best.hpp"
#if NN_CARDS > 1
#include "nn_sum.hpp"
#endif

// The best words of all cards (nn/best.py), from the list of each: nn_pick_io.hpp. The first cores have NN_SHARED rows each. They bring the lists of
// their card to the others by the way of the sums (nn_sum.hpp), where nothing is added up, and each merges those that it gets. Behind the arguments of a sum:
// the lists, the words of the best ones, and their numbers or 0. With NN_BARS: lists of one word, a page for all rows, and how far behind the first one of all cards a word can be.
namespace {
constexpr uint32_t page = (4*pick::list+63)&~63u, half = (4*pick::many+63)&~63u;            // bytes of a list, of words or numbers
enum : uint32_t { LISTS = NN_BEHIND, WORDS, NUMBERS };
inline uint32_t argument(uint32_t i) { return get_common_arg_val<uint32_t>(i); }

// The lists of this core's rows from every card, the first one behind the other
struct Lists {
    const uint32_t room = get_write_ptr(NN_LINE_IN);
#if NN_CARDS > 1
    uint32_t sum = 0, before = 0, size = 0;
    void exchange() {
        using namespace nn::sum;
        static_assert(NN_SHARED*page <= 512*each);
        move();
        if (nn::me() >= cores) return;
        const Cut cut;
        sum = *area(nn::sum::COUNT), before = nn::me()%NN_WIDE%cut.wide*cut.bytes, size = cut.size;
        for (uint32_t p = 0; p < places; ++p)
            do invalidate_l1_cache();
            while (!here(sum, p));
    }
    uint32_t of(uint32_t card) const {
        using namespace nn::sum;
        return card == *area(ME) ? room : landing(sum, *area(PLACE+card), size)+before;
    }
#else
    void exchange() {}
    uint32_t of(uint32_t) const { return room; }
#endif
};
}  // namespace

void kernel_main() {
    const uint32_t first = nn::me()*NN_SHARED, mine = first >= NN_ROWS ? 0 : first+NN_SHARED < NN_ROWS ? NN_SHARED : NN_ROWS-first;
    Lists lists;
    for (uint32_t i = 0; i < mine; ++i) noc_async_read(nn::page(argument(LISTS), page, first+i), lists.room+page*i, page);
    noc_async_read_barrier();
    lists.exchange();
#if NN_FRONT
    // The 16 candidates for again() in the original quarter of this card. One list covers a slice [start, start+NN_FRONT),
    // the other the words around it. Both are sorted, including ties. Return the keys, not their FP32 values.
    if (!mine) return;
    const uint32_t card = *nn::sum::area(nn::sum::ME), c = argument(NUMBERS+2*card), start = argument(NUMBERS+2*card+1);
    for (uint32_t i = 0; i < mine; i += 2) {
        const auto left = pick::keys(lists.of(c)+page*i), right = pick::keys(lists.of(c^1)+page*(i+1));
        pick::Best best;
        for (uint32_t k = 0, l = 0, r = 0; k < pick::many; ++k) {
            const uint32_t w = right[r+1]-(c^1)*NN_WORDS-NN_FRONT;
            if (left[l] > right[r] || (left[l] == right[r] && w >= start)) {
                best.key[k] = left[l];
                best.word[k] = card*NN_WORDS+start+(left[l+1]-c*NN_WORDS);
                l += 2;
            } else {
                best.key[k] = right[r];
                best.word[k] = card*NN_WORDS+w+(w >= start ? NN_FRONT : 0);
                r += 2;
            }
        }
        const uint32_t to = lists.room+512*NN_EACH+page*(i/2);
        best.store(to);
        noc_async_write(to, nn::page(argument(WORDS), page, (first+i)/2), page);
    }
#elif NN_BARS
    // For near.py: of every row the largest key that does not count, that of a logit which is so much less than the largest one of all cards. A row that nobody has gets the largest number that there is.
    const uint32_t to = lists.room+512*NN_EACH;
    for (uint32_t i = 0; mine && i < 32; ++i) nn::words(to)[i] = INT32_MAX;
    for (uint32_t i = 0; i < mine; ++i) {
        int32_t high = pick::least;
        for (uint32_t c = 0; c < NN_CARDS; ++c) high = std::max(high, pick::keys(lists.of(c)+page*i)[0]);
        const float low = __builtin_bit_cast(float, pick::bits(high))-__builtin_bit_cast(float, argument(NUMBERS));
        if (high != pick::least) nn::words(to)[i] = static_cast<int32_t>(pick::bits(__builtin_bit_cast(int32_t, low)))-1;          // a key again: bits() is its own inverse
    }
    if (mine) {
        pick::settle(nn::words(to)+31);
        noc_async_write(to, nn::bank(0, argument(WORDS)), 128);
    }
#else
    for (uint32_t i = 0; i < mine; ++i) {
        pick::Best best;
        best.clear();
        for (uint32_t c = 0; c < NN_CARDS; ++c) best.merge(pick::keys(lists.of(c)+page*i));
        const uint32_t to = lists.room+512*NN_EACH+2*half*i;
        for (uint32_t k = 0; k < pick::many; ++k) {
            nn::words(to)[k] = best.word[k];
            nn::words(to+half)[k] = pick::bits(best.key[k]);
        }
        pick::settle(nn::words(to+half)+pick::many-1);
        noc_async_write(to, nn::page(argument(WORDS), half, first+i), 4*pick::many);
        if (argument(NUMBERS)) noc_async_write(to+half, nn::page(argument(NUMBERS), half, first+i), 4*pick::many);
    }
#endif
    noc_async_write_barrier();
}
