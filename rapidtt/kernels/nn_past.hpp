#pragma once
// The rows of a step, and where they have their keys and values, for the kernels of nn/attention.py and nn/context.py.
//
// The cache is in the DRAM in BFP8: heads of 128 numbers, four tiles side by side. All positions: pages of 4,096 positions, which a table in
// the L1 lists for every slot. A window: a ring of as many for every slot.
namespace past {
constexpr uint32_t page_rows = 128;                         // of tiles in a page of the cache, and in the ring of a window

struct Run {
    uint32_t first, rows, start, slot;                      // its first row in the table, how many, their first position
};

// How many places a head has for the rows of a run, where the rows of several heads stand one below the other: 1, 4, 8, 16 or 32, as a power of 2.
constexpr uint32_t places(uint32_t rows) {
    uint32_t log = rows > 1 ? 2 : 0;
    while (1u << log < rows) ++log;
    return log;
}

// The table (nn/rows.py): rows, runs, ..., then the fields token, position, slot and first, each [most].
struct Table {
    const volatile tt_l1_ptr uint32_t* w;
    uint32_t most;
    Table(uint32_t address, uint32_t most) : w(reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(address)), most(most) {}
    uint32_t rows() const { return w[0]; }
    uint32_t runs() const { return w[1]; }
    // The run that begins with this row
    Run from(uint32_t row) const {
        const auto position = w+4+most, slot = w+4+2*most, first = w+4+3*most;
        uint32_t end = row+1;
        while (end < rows() && first[end] == row) ++end;
        return {row, end-row, position[row], slot[row]};
    }
    // Run i, and the one behind a run. Behind the last one is the first.
    Run run(uint32_t i) const {
        Run r = from(0);
        while (i--) r = next(r);
        return r;
    }
    Run next(const Run& r) const { return from(r.first+r.rows < rows() ? r.first+r.rows : 0); }
};

struct Cache {
    const volatile tt_l1_ptr uint32_t* pages;               // the table, only without a window
    uint32_t wide, window, heads;                           // pages of a slot in the table, KV heads on this card
    Cache(uint32_t address, uint32_t wide, uint32_t window, uint32_t heads) :
        pages(reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(address)), wide(wide), window(window), heads(heads) {}
    // The first of the four tiles of the positions 32t..
    uint32_t tile(uint32_t slot, uint32_t head, uint32_t t) const {
        const uint32_t page = window ? slot : pages[slot*wide+t/page_rows];
        return ((page*heads+head)*page_rows+t%page_rows)*4;
    }
};

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
constexpr uint32_t bytes = 1088;                            // of a tile in BFP8: an exponent for every row of a face, then the numbers

// Byte `offset` of a page of an interleaved buffer in L1
inline uint64_t page_l1(uint32_t buffer, uint32_t size, uint32_t i, uint32_t offset = 0) {
    return get_noc_addr_from_bank_id<false>(i%NUM_L1_BANKS, buffer+i/NUM_L1_BANKS*size+offset);
}

// The rows of a run go to the cache: from `from` on four tiles of keys, four of values, and so on for `heads` KV heads, first the head `head`.
// The tiles have 32 rows, or 8 as one face. `lines`: 64 bytes of room for each tile.
//
// In BFP8 the half of a row in a face is a byte with the exponent of its 16 numbers and 16 bytes with the numbers, and no other row has a
// part in them. So they are written alone, those that stay together on both sides in one piece.
inline void put(const Run& run, uint32_t skip, const Cache& cache, uint32_t keys, uint32_t values, uint32_t head, uint32_t heads, uint32_t from,
                uint32_t lines, uint32_t height) {
    const bool big = height == 32;
    const uint32_t header = big ? 64 : 16, size = header+height*32;
    const auto place = [](uint32_t row, uint32_t right) { return (row/16*2+right)*16+row%16; };
    const auto source_at = [&](uint32_t r, uint32_t right) { return big ? place(r, right) : 8*right+r; };
    for (uint32_t i = 0, n; i < run.rows; i += n) {
        const uint32_t r = skip+i, row = (run.start+i)%32, whole = big ? 16 : 8;
        n = whole-r%whole;
        if (n > 16-row%16) n = 16-row%16;
        if (n > run.rows-i) n = run.rows-i;
        // Stage all exponents first: one L1 readback covers the whole batch of NoC writes.
        for (uint32_t t = 0; t < 8*heads; ++t)
            for (uint32_t right = 0; right < 2; ++right) {
                const uint32_t f = from+t*size+source_at(r, right), g = lines+64*t+place(row, right);
                for (uint32_t b = 0; b < n; ++b)
                    *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(g+b) = *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(f+b);
            }
        nn::settle((lines+64*(8*heads-1)+place(row, 1)+n-1)&~3u);
        for (uint32_t t = 0; t < 8*heads; ++t) {
            const uint32_t source = from+t*size, line = lines+64*t;
            const uint64_t to = nn::page(t%8 < 4 ? keys : values, bytes, cache.tile(run.slot, head+t/8, (run.start+i)/32)+t%4);
            for (uint32_t right = 0; right < 2; ++right) {
                const uint32_t f = source_at(r, right), g = place(row, right);
                noc_async_write(line+g, to+g, n);
                noc_async_write(source+header+16*f, to+64+16*g, 16*n);
            }
        }
        noc_async_writes_flushed();
    }
}
#endif
}  // namespace past
