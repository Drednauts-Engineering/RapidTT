#pragma once
// The queue of the cores that bring experts from host RAM beside the programs (rapidtt/aside.py, v41_expert_fetch.cpp). A record is a matrix. They come
// in the order of the queue, each to a compact home: page p of the home gets the packet that belongs there, as it is in RAM (T1792-I in a page
// of 1,920 bytes), and the last eight pages the dictionary. The program that computes with it makes a TB1920 packet of each on the way.
//
// Whoever wants experts (v41_expert_jobs.cpp) writes the records to every one of these cores, waits until they are there, and then writes `posted`.
// Whoever needs a matrix (v41_expert_products_io.cpp) reads from the first of these cores how far each of them is: 16 bytes.
#include <cstdint>

namespace aside {
constexpr uint32_t RECORDS = 2048;      // of the ring, a power of 2. A chunk of the prefill posts three for each expert of a layer: chunk_expert_fetch.py
constexpr uint32_t CORES = 3;           // at most

struct Record {
    uint32_t segment, offset;           // in host RAM: a row of the segment table (host_pages.py), counted from 1, and bytes
    uint32_t home;                      // address in every bank
    uint32_t blocks;                    // of K: 20 for Gate and Up, 9 for Down
};

struct Box {                            // at the same address in the L1 of each of these cores
    Record ring[RECORDS];               // record n since the start is in ring[n % RECORDS]
    uint32_t posted, unused[15];        // so many records there have been
    uint32_t done[CORES];               // only on the first core: of so many records, from the first one on, core k has done its part
    uint32_t refused, unused2[12];      // ... : not 0 if a record was not possible, which nobody has brought then
};
static_assert(sizeof(Record) == 16 && sizeof(Box) % 64 == 0);

// What the table of jobs says of an expert that comes this way. BROUGHT stands for its segment, the addresses are those of its home, and two more
// words say which records it is: that of Gate, with Up behind it, and that of Down.
constexpr uint32_t BROUGHT = 256, GATE_RECORD = 28, DOWN_RECORD = 29;

// The experts of a chunk of the prefill are there before it computes with them (chunk_expert_fetch.py). What its table of jobs says of them (v41_chunk_expert_products_io.cpp):
// the addresses are those of homes on the card, but the packets are those of host RAM.
constexpr uint32_t MARK = 0x42524754;
}  // namespace aside
