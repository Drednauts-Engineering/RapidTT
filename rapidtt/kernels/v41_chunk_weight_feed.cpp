#include "nn_carry_copy.hpp"
#include "nn_io.hpp"
#include "host_read.hpp"

// On the borrowed cores, for as long as the card is open (rapidtt/v41/chunk_weight_feed.py): copies images of weights from the RAM of the host to their tensors
// in GDDR, as they are. In the RAM an image is in one piece. Its tensor is interleaved, with a page for each row, of any multiple of 64 bytes.
//
// What a layer needs is a lot. There is one at a time: the host writes the next one when all cores have said that this one is there. The cores take
// turns with its pieces, each of BURST bytes of an image or what is left of it. A lot can come behind experts that other borrowed cores bring
// (v41_expert_fetch.cpp): it begins when those are there.
namespace {
constexpr uint32_t BURST = NN_BURST;                    // the RAM gives all that it has if it is asked for so much at once (docs/measure.md)
static_assert(BURST <= NOC_MAX_BURST_SIZE && BURST%64 == 0);

struct Image {
    uint32_t segment, offset;                           // in the RAM: the row of the segment table, and bytes
    uint32_t home, page, bytes;                         // of the tensor: its address in every bank, the bytes of a page and of all
    uint32_t end;                                       // so many pieces has the lot up to here
};

struct Box {                                            // at the same address in the L1 of every one of these cores
    uint32_t posted, unused[15];                        // so many jobs there have been. A job is a piece for each core
    uint32_t done, unused2[15];                         // of so many jobs this core has its pieces in GDDR
    uint32_t first, images;                             // the lot: the number of its first job, and so many images
    uint32_t place, at, others, count;                  // The experts before it: x | y << 16 of the core that knows how far those are that bring
                                                        // them, and the address there (aside::Box::done); how many they are; and the number
                                                        // behind the last record. place 0: none
    Image image[NN_IMAGES];
};

struct Lot {
    static constexpr uint32_t least = NN_USED, burst = BURST;
    static constexpr uint32_t pieces(uint32_t) { return NN_USED; }
    const volatile tt_l1_ptr Box* const box;
    const uint32_t table;                               // the rows of the segments, in L1: address, place of PCIe, length

    struct Piece { const volatile tt_l1_ptr Image* image; uint32_t offset, bytes; };

    // What a piece is. Nothing, if the last job of the lot has fewer than there are cores.
    Piece find(uint32_t job, uint32_t piece) const {
        const uint32_t number = (job-box->first)*NN_USED+piece, images = box->images;
        for (uint32_t i = 0, start = 0; i < images; ++i) {
            const auto image = box->image+i;
            const uint32_t end = image->end;
            if (number < end) {
                const uint32_t offset = (number-start)*BURST, left = image->bytes-offset;
                return {image, offset, left < BURST ? left : BURST};
            }
            start = end;
        }
        return {nullptr, 0, 0};
    }

    void read(uint32_t job, uint32_t piece, uint32_t to) const {
        const Piece p = find(job, piece);
        if (!p.bytes) return;
        const auto row = reinterpret_cast<const volatile uint32_t*>(table+64*p.image->segment);
        weight_read<carry::Channel>(row, p.image->offset+p.offset, to, p.bytes);
    }

    void write(uint32_t job, uint32_t piece, uint32_t from, uint32_t id) const {
        const Piece p = find(job, piece);
        if (!p.bytes) return;
        const uint32_t home = p.image->home, page = p.image->page, end = from+p.bytes;
        for (uint32_t i = p.offset/page, inside = p.offset%page; from < end; ++i, inside = 0) {
            const uint32_t left = end-from, some = left < page-inside ? left : page-inside;
            carry::send(from, nn::page(home, page, i, inside), some, id);
            from += some;
        }
    }

    // Whether the experts before it are there. Nothing else is on its way to this core then: the lot before is over. line: 64 bytes of L1
    bool turn(uint32_t line) const {
        const uint32_t place = box->place, others = box->others, count = box->count;
        if (!place) return true;
        noc_async_read_one_packet(get_noc_addr(place & 0xffff, place >> 16, box->at), line, 16);
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t k = 0; k < others; ++k)
            if (static_cast<int32_t>(nn::words(line)[k]-count) < 0) return false;
        return true;
    }
};
}  // namespace

void kernel_main() {
    const uint32_t me = get_arg_val<uint32_t>(0);
    const auto stop = nn::words(get_common_arg_val<uint32_t>(0));
    const auto box = reinterpret_cast<volatile tt_l1_ptr Box*>(get_common_arg_val<uint32_t>(1));
    const uint32_t table = get_common_arg_val<uint32_t>(2), line = get_common_arg_val<uint32_t>(3), buffer = get_common_arg_val<uint32_t>(4);
    for (uint32_t i = 0; i < NN_SEGMENTS; ++i) nn::words(table+64*i)[2] = NOC_XY_ENCODING(PCIE_NOC_X, PCIE_NOC_Y);

    const Lot lot{box, table};
    carry::Copies<Lot, NN_USED, 1, NN_LOADS> copies(lot, me, buffer);
    uint32_t free = 0;                                  // the jobs before this one may begin
    while (invalidate_l1_cache(), !*stop) {
        const uint32_t posted = box->posted;
        if (free != posted && lot.turn(line)) free = posted;
        copies.step(free);
        box->done = copies.done;
    }
    copies.finish();
    noc_async_write_barrier();
    stop[1+noc_index] = 1;
}
