#if NN_REFILL
#include "nn_io.hpp"

// The draft head: one page of the matrix is all columns of this core for a row of tiles. Keep them packed, not padded to
// groups of eight as the compute kernel takes them: with nine columns, the padding alone would take another 258 KB.
// If it has two matrices, one below the other, the rows of the second one come behind those of the first. NN_SKIP: bytes of a page that stay away.
void kernel_main() {
    constexpr uint32_t rows[2] = {NN_REFILL, NN_REFILL1}, bytes[2] = {NN_BYTES, NN_BYTES1}, skip[2] = {NN_SKIP, NN_SKIP1};
    uint32_t to = get_common_arg_val<uint32_t>(0);
    for (uint32_t m = 0; m < 2; to += rows[m]*bytes[m], ++m)
        for (uint32_t row = noc_index; row < rows[m]; row += 2)
            noc_async_read(nn::page(get_common_arg_val<uint32_t>(1+m), skip[m]+bytes[m], row*NN_SPAN+nn::me())+skip[m], to+row*bytes[m], bytes[m]);
    noc_async_read_barrier();
}
#else
#include "mcast.hpp"  // one: the root, on each NoC
#include "nn_dense_input.hpp"
#include "nn_ring.hpp"
#ifndef NN_SPLIT
#define NN_SPLIT 0
#endif
#ifndef NN_THEIRS
#define NN_THEIRS 0
#endif
#if NN_K
#include "nn_pick_io.hpp"
#endif

// Runs on both processors of all cores that have a part in the product.
using namespace dense;

namespace {
constexpr uint32_t tile_y = NN_TILE_Y;                  // bytes of a tile of the line that is made

// With NN_TOLD the memory stands still, and this product does not take its weights from a ring. When it has read them, the memory goes on (nn_ring.hpp). A core
// that reads none waits as long as the memory needs for those of all cores.
inline void told(uint32_t self, uint32_t start) {
#if NN_TOLD
    if (side) return;
    while (!NN_COMPUTES && nn::clock()-start < NN_READING) {}
    nn::ring::resume(self, NN_TOLD, 3+(NN_COMPUTES ? inputs : 0));
#endif
}

#if NN_COMPUTES && NN_RING
// The memory pushes the blocks of this core into the ring, one after the other. This processor hands them to the compute kernel, and tells the memory when
// it has used them.
struct Stream {
    static constexpr uint32_t all = NN_STORED0/block, cb = cb_w(0, 0);
    nn::ring::Blocks<NN_RING, tiles*NN_SIZE0> blocks;
    uint32_t here = 0, used = 0;
    uint16_t popped = 0;

    Stream(uint32_t, uint32_t) {
        if (side) return;
        popped = *get_cb_tiles_acked_ptr(cb);
        blocks.begin(all, 3+inputs);
    }
    bool done() const { return side || used == all; }
    void open() {
        if (side || here == all || !blocks.next()) return;
        cb_push_back(cb, tiles);
        nn::mark(++here == 1 ? 6 : 7);
    }
    void close() {
        if (side || used == here) return;
        const uint32_t now = static_cast<uint16_t>(*get_cb_tiles_acked_ptr(cb)-popped)/tiles;
        if (now != used) blocks.give_back(now-used);
        used = now;
    }
};
#elif NN_COMPUTES
// The weights of this core. Up to `ahead` blocks are on their way. The cores near a door of the memory would get theirs first and leave the
// others behind, which end the program. So a block is not asked for before its time: NN_PACE clocks after the last one. Then all are done
// together, and the requests do not stand in the way of the input.
struct Stream {
    static constexpr uint32_t ahead = NN_AHEAD, slots[2] = {NN_SLOTS0, NN_SLOTS1};
    static_assert(ahead < 15 && slots[0] >= ahead);
    static constexpr uint32_t size[2] = {NN_SIZE0, NN_SIZE1};           // bytes of a tile
    const uint32_t mine;                                // the first block of this core. NN_SPAN cores have those of the same rows side by side
    uint64_t door[nn::banks];
    uint32_t base[inputs], slot[inputs] = {};
    uint32_t row = 0, input = 0, at = 0, turn = 0;      // the next block: its first row, its input, the first column of its group
    uint32_t opened = 0, closed = 0, due;               // blocks of this side, and when the next one may be asked for
    uint8_t kind[16];

#if NN_BROUGHT
    // Common arguments behind the matrices and the memory's: where the blocks of this core come, one behind the other, and a word for each side that counts those that are there
    static constexpr uint32_t behind = 3+inputs+3*NN_TOLD;
    const uint32_t area = common(behind);
    nn::word* const there = nn::words(common(behind+1)+4*side);
#endif
#if NN_NEAR && NN_SPLIT
    const uint32_t local = get_arg_val<uint32_t>(*nn::words(common(0)));  // first column in the draft head on this card, or -1
#endif
#if NN_THEIRS
    const uint32_t drafts = (NN_THEIR_TILES-mine+NN_SPAN-1)/NN_SPAN;     // how many of the first columns are in the table of the drafts: all, or all but the last one (nn_order.hpp)
#endif

    Stream(uint32_t self, uint32_t now) : mine(self-NN_FIRST), due(now) {
        for (uint32_t i = 0; i < inputs; ++i) base[i] = get_write_ptr(cb_w(i, side));
        for (uint32_t b = 0; b < nn::banks; ++b) door[b] = nn::bank(b, 0);
        seek();
    }
    void advance() {
        ++turn;
        if ((row += block) < used(input)) return;
        row = 0;
        if (++input < inputs) return;
        input = 0;
        at += width;
    }
    void seek() {                                       // the next block of this side
        while (at < columns && turn%2 != side) advance();
    }
    bool done() const { return at >= columns && closed == opened; }
    // Ask for the next block, if it is time for it and there is room.
    void open() {
        if (at >= columns || opened-closed == ahead || static_cast<int32_t>(nn::clock()-due) < 0) return;
        const uint32_t cb = cb_w(input, side), bytes = size[input];
        uint32_t waiting = 1;
        for (uint32_t i = closed; i < opened; ++i) waiting += kind[i%ahead] == input;
        if (!cb_pages_reservable_at_back(cb, waiting*tiles)) return;
#if NN_BROUGHT
        const bool brought = turn < NN_BROUGHT;
        if (brought && *there <= opened) return;
#else
        constexpr bool brought = false;
#endif
        // A piece of the matrix has the columns of a core and `block` rows, or all of them (NN_DEEP). The banks have the pieces in turn.
        // NN_ONE: it is the matrix of both inputs, and the second one begins with a piece of its own behind the rows of the first.
        const uint32_t wide = columns-at < width ? columns-at : width, high = used(input)-row < block ? used(input)-row : block;
        const uint32_t below = row+(NN_ONE && input ? rows[0] : 0);
        const uint32_t piece = NN_DEEP ? mine : below/block*NN_SPAN+mine;
        const uint32_t whole = (NN_DEEP ? NN_ONE || !input ? NN_STORED0 : NN_STORED1 : block)*columns*bytes;
        const uint32_t count = high*wide*bytes, step = count > 8704 ? (count/2+63)&~63u : count;
#if NN_THEIRS
        // Of the first NN_THEIRS columns of a core NN_THEIR_ROWS rows of both matrices stand in the table that the drafts have in L1, and of the others NN_NEAR in one of their own.
        static_assert(block == 1 && !NN_DEEP && !NN_BROUGHT);
        const uint32_t to = base[input]+slot[input]*tiles*bytes, before = input ? rows[0] : 0, end = at+wide;
        const uint32_t theirs = std::min(end, std::max(at, drafts)), ours = std::min(end, std::max(at, uint32_t(NN_THEIRS)));          // where those end, and these begin
        const uint64_t page = door[piece%nn::banks]+common(3+input)+piece/nn::banks*whole;
        const auto table = [&](uint32_t cb, uint32_t each) { return get_noc_addr(get_read_ptr(cb)+before*each*size[0]+row*each*bytes); };
        const bool left = theirs > at && before+row < NN_THEIR_ROWS, right = ours < end && before+row < NN_NEAR;
        const uint32_t from = left ? theirs : at, until = right ? ours : end;                      // what comes from GDDR
        const bool here = from >= until;
        noc_async_read_set_trid(1+opened%ahead);
        if (left) noc_async_read_one_packet(table(8, NN_THEIRS)+at*bytes, to, (theirs-at)*bytes);
        if (right) noc_async_read_one_packet(table(7, columns-NN_THEIRS)+(ours-NN_THEIRS)*bytes, to+(ours-at)*bytes, (end-ours)*bytes);
        if (!here) {
            noc_async_read_one_packet(page+from*bytes, to+(from-at)*bytes, (until-from)*bytes);
        }
#else
#if NN_NEAR
        static_assert(block == 1 && NN_NEAR <= total);  // rows of both matrices together
        constexpr uint32_t near_rows[2] = {NN_NEAR < rows[0] ? NN_NEAR : rows[0], NN_NEAR < rows[0] ? 0 : NN_NEAR-rows[0]};
        const uint32_t table = get_read_ptr(7)+(input ? rows[0]*columns*size[0] : 0);
        const bool near = row < near_rows[input];
#else
        constexpr bool near = false;
#endif
        const uint32_t to = base[input]+slot[input]*tiles*bytes;
        noc_async_read_set_trid(1+opened%ahead);
#if NN_NEAR && NN_SPLIT
        const bool here = near && local != ~0u;
        if (here) {
            // A step takes up to eight columns. They are on one or two cores of the draft, nine columns each.
            static_assert(width <= NN_SPLIT);
            const uint32_t other = (local+at)/NN_SPLIT, offset = (local+at)%NN_SPLIT;
            const uint32_t start = table+row*NN_SPLIT*bytes, first = (NN_SPLIT-offset)*bytes;
            noc_async_read_one_packet(nn::at(other, start+offset*bytes), to, first < count ? first : count);
            if (first < count) noc_async_read_one_packet(nn::at(other+1, start), to+first, count-first);
        } else
#else
        const bool here = near || brought;
#endif
        {
#if NN_BROUGHT
            const uint32_t place = (input ? blocks(0)*tiles*size[0] : 0)+row/block*tiles*bytes;
            const uint64_t from = brought ? get_noc_addr(area+place) :
#else
#if NN_NEAR
            const uint64_t from = !NN_SPLIT && near ? get_noc_addr(table+(row*columns+at)*bytes) :
#else
            const uint64_t from =
#endif
#endif
                                  door[piece%nn::banks]+common(3+input)+piece/nn::banks*whole+((NN_DEEP ? below*columns : 0)+at)*bytes;
            for (uint32_t i = 0; i < count; i += step) noc_async_read_one_packet(from+i, to+i, count-i < step ? count-i : step);
        }
#endif
        if (++slot[input] == slots[input]) slot[input] = 0;
        kind[opened%ahead] = input;
        ++opened;
        if (!here) due += NN_PACE;
        advance();
        seek();
    }
    // Give the compute kernel the oldest block, if it is there. A request counts only when it has left the command buffer.
    void close() {
        if (closed == opened || !noc_cmd_buf_ready(noc_index, read_cmd_buf) ||
            !ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1+closed%ahead)) return;
        cb_push_back(cb_w(kind[closed%ahead], side), tiles);
        ++closed;
        nn::mark(closed == 1 ? 6 : 7);
    }
};
#endif
#if NN_COMPUTES
// `count` outputs of this core go to the cores of the line that have its tiles from `from` on.
inline void bring(uint32_t from, uint32_t count) {
    cb_wait_front(cb_y, count);
    for (uint32_t t = from; t < from+count; ++t)
        noc_async_write_one_packet(get_read_ptr(cb_y)+(t-from)*tile_y, nn::at(t/each, common(NN_COMMONS-1)+t%each*tile_y), tile_y);
}

// A pair that is on two cores: the right one gives the sum of its first column to the left one. Then the outputs go to the cores of the line.
inline void finish(uint32_t self, uint32_t flag) {
    const bool left = self%2 == 0;
    const uint32_t there = get_write_ptr(cb_other);
    if (left) {
        nn::until(nn::words(flag), 1);
        cb_push_back(cb_other, 1);
    } else {
        cb_wait_front(cb_gift, 1);
        noc_async_write_one_packet(get_read_ptr(cb_gift), nn::at(self-1, there), 128*NN_LINES);
        nn::tell(self-1, flag);
    }
    bring(self/2*columns+(left ? 0 : outputs(true)), outputs(left));
}

// The cores behind the first part of the inputs send their sums to that of the first part. This side goes up and to the left.
inline void unfold(uint32_t self, uint32_t flag) {
    const uint32_t there = get_write_ptr(cb_other), part = (self-NN_FIRST)/first_ones, to = NN_FIRST+(self-NN_FIRST)%first_ones, bytes = columns*128*NN_LINES;
    if (part) {
        cb_wait_front(cb_gift, columns);
        noc_async_write_one_packet(get_read_ptr(cb_gift), nn::at(to, there+(part-1)*bytes), bytes);
        nn::tell(to, flag);
    } else {
        nn::until(nn::words(flag), folds-1);
        cb_push_back(cb_other, (folds-1)*columns);
    }
}
#endif
}  // namespace

void kernel_main() {
    nn::mark(0);
    const uint32_t start = nn::clock(), self = nn::me(), room = get_write_ptr(cb_x+side), ready = get_semaphore(side);
#if NN_COMPUTES
    if (self != NN_ROOT) expect(room, ready);
    Stream stream{self, start};
    if (self == NN_ROOT && pieces) dense::cast(room, ready);
    for (uint32_t there = 0; there < pieces || !stream.done();) {
        stream.open();
        stream.close();
        if (there < pieces || NN_BROUGHT) invalidate_l1_cache();
        if (there < pieces && here(room, ready, there)) {   // the next piece of the input
            cb_push_back(cb_x+side, tiles_of(there));
            nn::mark(there ? 3 : 2);
            ++there;
        }
    }
    noc_async_read_set_trid(0);
#if NN_BROUGHT
    *stream.there = 0;                                  // for the next product
#endif
    told(self, start);
    if constexpr (halves && side) finish(self, get_semaphore(2));
    if constexpr (folds > 1 && side) unfold(self, get_semaphore(2));
    if constexpr (NN_FAR && side) {
        const uint32_t nth = self-NN_FIRST;
        if (nth < first_ones) bring(NN_HOME+nth*columns, columns);
        if (nth == first_ones-1)
            for (uint32_t t = NN_HOME+first_ones*columns, end = t+NN_BLANKS; t < end; ++t)
                for (uint32_t at = 0; at < tile_y; at += MEM_ZEROS_SIZE)
                    noc_async_write_one_packet(MEM_ZEROS_BASE, nn::at(t/each, common(NN_COMMONS-1)+t%each*tile_y+at), tile_y-at < MEM_ZEROS_SIZE ? tile_y-at : MEM_ZEROS_SIZE);
    }
#else
    if (self == NN_ROOT && pieces) dense::cast(room, ready);
    told(self, start);
#endif
#if NN_SPLIT
    // One row per home. All cores send as usual. Each processor merges one half of the row, in place.
    static_assert(NN_HOMES == NN_LINES && NN_K == 16);
    const uint32_t lists = get_write_ptr(pick::cb_room), count = get_semaphore(2);
    if (NN_COMPUTES) pick::send(self, lists, count);
    if (self < NN_HOMES) {
        nn::until(nn::words(count), 2*NN_BUSY);
        const uint32_t first = lists+side*NN_BUSY*pick::slot;
        pick::choose(2*self+side, first, first, common(NN_COMMONS-1));
    }
#elif NN_K
    pick::finish(self, common(NN_COMMONS-1));
#endif
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    nn::mark(8);
}
#endif
