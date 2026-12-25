#include "nn_io.hpp"
#include "nn_room.hpp"
#include "nn_chunk.hpp"

// On the cores that compute. Processor 1 hands on x, processor 0 brings the weights. On a short product both take outputs away.
using namespace chunk;

namespace {
inline uint32_t common(uint32_t i) { return get_common_arg_val<uint32_t>(i); }

// How often `tiles` have been taken out of a buffer since the start.
struct Taken {
    const uint32_t cb, tiles;
    uint32_t times = 0;
    uint16_t seen;
    Taken(uint32_t cb, uint32_t tiles) : cb(cb), tiles(tiles), seen(*get_cb_tiles_acked_ptr(cb)) {}
    uint32_t now() {
        while (static_cast<uint16_t>(*get_cb_tiles_acked_ptr(cb)-seen) >= tiles) seen += tiles, ++times;
        return times;
    }
};

// The weights of this core, `block` rows after the other. A piece of the matrix has NN_WIDTH columns and NN_HIGH rows, or all of them (NN_DEEP), and
// the banks have the pieces in turn. With NN_FOLDS there are so many parts of all rows, the pieces of one behind those of the other. If all cores of the
// first group ask at once, those near a door of the memory get theirs first, and all wait for the last one. So each asks for the next rows after NN_PACE
// clocks, and has no more than two blocks of them on their way. What has come goes on to the next group: there is room, for each group says how many are
// gone in its own cores and in all behind it.
struct Weights {
    static constexpr uint32_t bytes = NN_TILE_W, size = weights*bytes, ahead = 2;
    static constexpr uint32_t part = inputs/NN_FOLDS, side_by_side = NN_SPAN/NN_FOLDS;  // rows of a part, and its pieces
    static constexpr uint32_t stand = NN_DEEP ? part : NN_HIGH, whole = (NN_DEEP ? NN_STORED : NN_HIGH)*NN_WIDTH*bytes;     // rows of a piece, its bytes
    static_assert(ahead < 15);
    // The reads of a block have one number: one for each row in each piece, or for all rows that stand behind each other both there and here.
    static constexpr uint32_t behind = below == NN_WIDTH ? 16384/(NN_WIDTH*bytes) : 1, across = (columns+NN_WIDTH-2)/NN_WIDTH+1;
    static constexpr uint32_t zeros = (NN_WIDTH*bytes+MEM_ZEROS_SIZE-1)/MEM_ZEROS_SIZE;     // for a row that is not there
    static_assert(nn::counted(across*(behind > 1 ? block/behind+block/stand+2 : block)+zeros));
    const uint32_t self, base = get_write_ptr(cb_w);
    const bool fed = self >= group, feeds = self+group < groups*group;
    uint32_t asked = 0, came = 0, gone = 0, due = nn::clock();
    Taken taken{cb_w, weights};
    uint64_t door[nn::banks];

    explicit Weights(uint32_t self) : self(self) {
        for (uint32_t b = 0; b < nn::banks; ++b) door[b] = nn::bank(b, common(0));
    }
    bool done() const { return gone == loads; }
    void clear(uint32_t at, uint32_t size) {            // from the zeros that every core has, and waits for them
        for (; size; at += MEM_ZEROS_SIZE) {
            const uint32_t some = size < MEM_ZEROS_SIZE ? size : MEM_ZEROS_SIZE;
            noc_async_read_one_packet(nn::at(self, MEM_ZEROS_BASE), at, some);
            size -= some;
        }
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf) || !ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1+asked%ahead)) {}
    }
    void ask() {
        const uint32_t pass = asked/blocks, from = asked%blocks*block, begin = (pass*cores+number(self)-first)*columns;
        const uint32_t to = base+asked%room*size;
        noc_async_read_set_trid(1+asked%ahead);
        for (uint32_t c = 0, n; c < columns; c += n) {
            const uint32_t column = begin+c, side = column/NN_WIDTH, in = column%NN_WIDTH;
            n = columns-c < NN_WIDTH-in ? columns-c : NN_WIDTH-in;
            if (column >= side_by_side*NN_WIDTH) {      // there is no such column. Nobody looks at what it gives, but where y goes on with zeros
                for (uint32_t k = 0; column/operands < common(4) && k < block; ++k) clear(to+(k*below+c*beside)*bytes, n*bytes);
                continue;
            }
            const uint32_t most = n == below && n == NN_WIDTH ? 16384/(n*bytes) : 1;        // rows that stand behind each other here and there
            for (uint32_t k = 0, high; k < block; k += high) {
                const uint32_t row = from+k, inside = row%part, left = part-inside, next = stand-inside%stand;
                high = block-k < left ? block-k : left;
                if (high > next) high = next;
                if (high > most) high = most;
                const uint32_t p = inside/stand*NN_SPAN+row/part*side_by_side+side;
                const uint64_t at = door[p%nn::banks]+p/nn::banks*whole+(inside%stand*NN_WIDTH+in)*bytes;
                noc_async_read_one_packet(at, to+(k*below+c*beside)*bytes, high*n*bytes);
            }
        }
        ++asked;
        due += NN_PACE;
    }
    void step() {
        invalidate_l1_cache();
        uint32_t used = taken.now();
        if (feeds)
            if (const uint32_t there = *nn::words(get_semaphore(f_used)); there < used) used = there;
        if (fed && used > gone) nn::raise(self-group, get_semaphore(f_used), used-gone);
        gone = used;
        if (!fed && asked < loads && asked-came < ahead && asked-gone < room && static_cast<int32_t>(nn::clock()-due) >= 0) ask();
        if (fed ? came < *nn::words(get_semaphore(f_given))
                : came < asked && noc_cmd_buf_ready(noc_index, read_cmd_buf) && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1+came%ahead)) {
            const uint32_t from = base+came%room*size;
            constexpr uint32_t packet = 16384;
            for (uint32_t at = 0; feeds && at < size; at += packet)
                noc_async_write_one_packet(from+at, nn::at(self+group, from+at), size-at < packet ? size-at : packet, noc_index, channel);
            cb_push_back(cb_w, weights);
            if (feeds) nn::tell(self+group, get_semaphore(f_given));
            ++came;
        }
    }
};

// The outputs, `rows` x `outputs` tiles at a time. In a row of y this matrix has `many` tiles, from `at` on.
struct Outputs {
    static constexpr uint32_t tiles = rows*outputs, all = passes*turns, bytes = NN_TILE_Y;
    const uint32_t self, y = common(1), wide = common(2), at = common(3), many = common(4);
    // When there is little to multiply for each output, writing y on NoC 0 can take longer than computing it. On the left
    // of each row send it the other way. Each core uses just one NoC for y; the address of a bank depends on the NoC.
    static constexpr bool both = inputs <= 40;
    uint32_t gone = 0, last[nn::banks] = {};

    explicit Outputs(uint32_t core) : self(core) {
        if constexpr (both) {
            if ((core%NN_WIDE < (NN_WIDE+1)/2) != (noc_index == 1)) {
                gone = all;
                return;
            }
            // Last tile of this sender for each bank, for the fence. A column returns to its bank after at most `banks` rows.
            const uint32_t top = core/group*turns*rows, end = top+turns*rows < NN_TALL ? top+turns*rows : NN_TALL;
            const uint32_t tail = wide%nn::banks ? nn::banks : 1;
            for (uint32_t pass = 0; pass < passes; ++pass) {
                const uint32_t begin = (pass*cores+number(core)-first)*outputs;
                for (uint32_t row = top+tail < end ? end-tail : top; row < end; ++row)
                    for (uint32_t c = 0; c < outputs && begin+c < many; ++c) {
                        const uint32_t tile = row*wide+at+begin+c;
                        last[tile%nn::banks] = tile;
                    }
            }
        }
    }
    bool done() const { return gone == all; }
    void step() {
        if (gone == all || !cb_pages_available_at_front(cb_y, tiles)) return;
        const uint32_t row = (self/group*turns+gone%turns)*rows, begin = (gone/turns*cores+number(self)-first)*outputs;
        uint32_t from = get_read_ptr(cb_y);
        for (uint32_t r = 0; r < rows; ++r)
            for (uint32_t c = 0; c < outputs; ++c, from += bytes)
                if (begin+c < many && row+r < NN_TALL) {
                    const uint32_t tile = (row+r)*wide+at+begin+c;
                    const uint64_t to = nn::page(y, bytes, tile);
                    if (both && tile != last[tile%nn::banks]) noc_async_write_one_packet<true, true>(from, to, bytes, noc_index, channel);
                    else {
                        // Only the last write to a bank needs a reply, on the same NoC and VC as the posted ones (engine.md, 5).
                        if constexpr (both) noc_async_posted_writes_flushed();
                        noc_async_write_one_packet(from, to, bytes, noc_index, channel);
                    }
                }
        if constexpr (both) noc_async_posted_writes_flushed();
        noc_async_writes_flushed();
        cb_pop_front(cb_y, tiles);
        ++gone;
    }
};

void inputs_side(uint32_t self, Outputs& y) {
    const auto there = nn::words(get_semaphore(f_there));
    const uint32_t mine = root_of(self);
    Taken taken{cb_x, piece};
    for (uint32_t came = 0, free = 0; free < pieces || (Outputs::both && !y.done());) {
        if constexpr (Outputs::both) y.step();
        invalidate_l1_cache();
        for (; static_cast<int32_t>(*there-came) > 0; ++came) cb_push_back(cb_x, piece);
        for (const uint32_t now = taken.now(); free < now; ++free) nn::raise(mine, get_semaphore(f_free+free%slots));
    }
    if constexpr (Outputs::both) noc_async_write_barrier();
    noc_async_atomic_barrier();
}
}  // namespace

void kernel_main() {
    const uint32_t self = nn::me();
    Outputs y{self};
    if (noc_index == 1) return inputs_side(self, y);
    Weights w{self};
    while (!w.done() || !y.done()) w.step(), y.step();
    noc_async_read_set_trid(0);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
