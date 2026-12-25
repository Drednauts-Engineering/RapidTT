// The attention of the first rows of a text: queries that see their window and all records before them, 512 at most. A plane has two panels of 32
// queries, and each of its 32 consumers one head of one of them: the first 16 cores those of the first panel. They need the same groups of 16 tiles, each
// of 32 keys: five for the window, then the records. The 23 cores behind them make these. One or none has a group of the records, which
// v41_chunk_heads_pool_compute.cpp decodes. The first 20 lay out the two windows, 16 rows each. And all make the masks of what they have, for each panel. The last
// one has none of this to do: it reads the tables of the two panels and sends them to all cores of the plane.
#define NN_WIDE 11
#include "v41_graph.hpp"
#include "internal/firmware_common.h"
#include "v41_kv_pages.hpp"
#include "v41_chunk_heads_panel.hpp"
#include "nn_tell.hpp"
#include "mcast.hpp"  // apart: the last core of each plane to the five rows of the plane, from their last corner

namespace {
constexpr uint32_t heads=16, consumers=2*heads, owners=23, halves=10, group=65536;
enum Argument : uint32_t {RECORDS, SINKS, BOX, RATIO, PART, FIRST, PAGE_TABLE, PANELS};
enum Panel : uint32_t {Q, WINDOW, OUT, CTRL, COEFF, STRIDE, EACH};              // PANELS: these of the first panel, then those of the second one
// Words of the mailbox. They are 0 between two programs. ready: one for each group.
enum Word : uint32_t {DONE=0, HAD=16, TAKEN=32, TOLD=64, SIDE=80, READY=96};
// In CB11 of an owner: 16 half tiles of a window, the masks, and rows of a window on their way there. A mask has 2 KB for 32 queries and 16 keys.
constexpr uint32_t MASKS=32768, RAW=65536;
constexpr uint32_t mask_at(uint32_t panel, uint32_t half) { return MASKS+2048*(1+2*panel+half); }     // of the records. That of the window is the first

inline uint64_t at(uint32_t worker, uint32_t addr) { return nn::at(graph_arg(FIRST)+worker, addr); }
inline void until(uint32_t word, uint32_t n) { nn::until(nn::words(word), n); }
inline void clear(uint32_t word) { *nn::words(word)=0; }
inline uint32_t oldest(const FlashPanel& panel) { return panel.start>127 ? panel.start-127 : 0; }      // row of the window

// In CB13 of all cores: the tables of the two panels, and what they say
constexpr uint32_t FOUND=4096;
inline FlashPanel told(uint32_t which) {
    const uint32_t tables=get_write_ptr(13);
    return FlashPanel::with(tables+2048*which, tables+FOUND+64*which);
}

// In the order in which the SFPU reads a tile: which of 16 keys from `key` on each query sees. The keys are rows of the window, or records.
inline void mask(uint32_t to, uint32_t key, bool window, uint32_t ratio, const FlashPanel& panel) {
    auto* bits=nn::words(to);
    auto among=[key](uint32_t k) { return k<key ? 0 : k-key<16 ? k-key : 16; };
    for (uint32_t r=0; r<32; ++r, bits+=16) {
        const uint32_t p=panel.valid(r) ? panel.pos(r) : panel.start;
        const uint32_t first=among(window && p>127 ? p-127 : 0), end=among(window ? p+1 : (p+1)/ratio);
#pragma GCC unroll 16
        for (uint32_t j=0; j<16; ++j) bits[j]=j-first<end-first ? 0u : 0xff800000u;
    }
    nn::settle(bits-1);
}

#if CHUNK_DECODER
// Rows j..end of the 16 of a window that are at `raw`. A face has a row for each of 16 numbers, and a column for each key.
inline void lay(uint32_t raw, uint32_t to, uint32_t j, uint32_t end) {
    noc_async_read_one_packet_set_state(get_noc_addr(0), 64);
    for (; j<end; ++j) {
        uint32_t src=raw+2048*j, dst=to+64*j;
#pragma GCC unroll 4
        for (uint32_t f=0; f<32; ++f, src+=64, dst+=1024) noc_async_read_one_packet_with_state<false>(src, dst);
        noc_reads_num_issued[noc_index]+=32;
    }
    noc_async_read_barrier();
}
#else
// The numbers of a head in all queries of its panel, 1,024 times 64 bytes, from some of the eight banks. A page has 32 numbers of all heads for one query,
// 16 of them in each of two faces.
inline void queries(uint32_t q, uint32_t head, uint32_t to, uint32_t first, uint32_t end) {
    const auto pages=graph_mem(q, 2048);
    for (uint32_t n=first; n<end; ++n) {
        const uint32_t b=(head+n)%8;                            // not all cores begin with the same one
        const uint64_t bank=pages.get_noc_addr(b, 64*head);
        noc_async_read_one_packet_set_state(bank, 64);
        uint32_t src=static_cast<uint32_t>(bank);
        for (uint32_t half=0; half<2; ++half) {
            uint32_t dst=to+4096*b+2048*half;
#pragma GCC unroll 1
            for (uint32_t r=0; r<16; ++r, src+=4096, dst+=64) {
                noc_async_read_one_packet_with_state<false>(src, dst);
                noc_async_read_one_packet_with_state<false>(src+1024, dst+1024);
                noc_async_read_one_packet_with_state<false>(src+2048, dst+8*4096);
                noc_async_read_one_packet_with_state<false>(src+3072, dst+8*4096+1024);
            }
        }
        noc_reads_num_issued[noc_index]+=128;
    }
}
#endif
} // namespace

void kernel_main() {
    nn::mark(0);
    [[maybe_unused]] const uint32_t i=graph_first(), ratio=graph_arg(RATIO), box=graph_arg(BOX), store=get_write_ptr(11);
#if CHUNK_DECODER
    // Both sides have a half of the rows of a window. SIDE: 1 when these are there, then 2 when the first side has laid its half
    const uint32_t raw=store+RAW, side=box+SIDE;
#if !GRAPH_SIDE
    if (i==owners-1) {
        const uint32_t tables=get_write_ptr(13), found=tables+FOUND, first=graph_arg(FIRST), last=first+consumers+owners-1;
        for (uint32_t p=0; p<2; ++p) FlashPanel::ask(PANELS+p*EACH+CTRL, tables+2048*p);
        noc_async_read_barrier();
        nn::mark(1);
        for (uint32_t p=0; p<2; ++p) FlashPanel::find(tables+2048*p).keep(found+64*p);
        nn::settle(found+64+12);
        mcast::write(tables, nn::over(first, last, tables), FOUND+128, consumers+owners-1);
        nn::tell_all(first, last, box+TOLD, 1, consumers+owners-1);
        noc_async_write_barrier();
        clear(box+TOLD);                                        // the other side of this core has nothing to do with it
        nn::mark(2);
    }
    uint32_t n=0;
    if (i<2*halves) {
        until(side, 1);
        nn::mark(3);
        const uint32_t end0=told(0).end, end1=told(1).end;
        n=(end0>end1 ? end0 : end1)/ratio;
        lay(raw, store, 8, 16);
        *nn::words(side)=2;
        nn::mark(4);
    }
    const bool mine=32*i<n;
    cb_reserve_back(9, 1);
    *reinterpret_cast<volatile uint32_t*>(get_write_ptr(9))=mine;
    cb_push_back(9, 1);
    if (!mine) return;
    uint32_t cached_slot=dsa_paged::INVALID;
    const uint32_t slot=told(told(1).end>0).slot, codes0=get_write_ptr(14);
    const auto* pt=dsa_paged::pt_cached(graph_mem(PAGE_TABLE, 1024), slot, get_write_ptr(12), cached_slot);
    const auto records=graph_mem(RECORDS, 384);
    for (uint32_t h=0; h<2; ++h) {
        for (uint32_t j=0; j<16; ++j) {
            const uint32_t id=32*i+16*h+j, page=id<n ? dsa_paged::pt_page(pt, id) : dsa_paged::INVALID;
            noc_async_read_one_packet(page==dsa_paged::INVALID ? get_noc_addr(MEM_ZEROS_BASE) : records.get_noc_addr(dsa_paged::pt_key_row(page, id)),
                                      codes0+384*j, 384);
        }
        noc_async_read_barrier();
        cb_reserve_back(0, 1);
        cb_reserve_back(1, 1);
        const uint32_t codes=get_write_ptr(0), image=get_write_ptr(1);
        for (uint32_t j=0; j<16; ++j) {
            const auto src=get_noc_addr(codes0+384*j);
            noc_async_read_one_packet(src, codes+256*j, 256);
            noc_async_read_one_packet(src+256, image+128*j, 128);
        }
        noc_async_read_barrier();
        cb_push_back(0, 1);
        cb_push_back(1, 1);
        nn::mark(5+h);
    }
#else
    bool mine=false;
    if (i<2*halves) {
        until(box+TOLD, 1);
        clear(box+TOLD);
        nn::mark(1);
        const FlashPanel panels[2]={told(0), told(1)};
        const uint32_t end=panels[0].end>panels[1].end ? panels[0].end : panels[1].end;
        mine=32*i<end/ratio;
        const uint32_t which=i/halves, first=PANELS+which*EACH;
        const FlashPanel& panel=panels[which];
        const uint32_t row=oldest(panel)+i%halves*16, ring=panel.slot*graph_arg(first+STRIDE);
        const auto window=graph_mem(first+WINDOW, 2048);
        for (uint32_t j=0; j<16; ++j) {
            if (row+j<panel.end) noc_async_read_one_packet(window.get_noc_addr(ring+(row+j)%160), raw+2048*j, 2048);
            else for (uint32_t z=0; z<4; ++z) noc_async_read_one_packet(get_noc_addr(MEM_ZEROS_BASE), raw+2048*j+512*z, 512);
        }
        nn::mark(2);
        mask(store+MASKS, row, true, ratio, panel);
        nn::mark(3);
        noc_async_read_barrier();
        *nn::words(side)=1;
        nn::mark(4);
        lay(raw, store, 0, 8);
        nn::mark(5);
        until(side, 2);
        clear(side);
        noc_semaphore_inc(at(which*heads, box+READY+4*(i%halves/2)), 1);
        nn::mark(6);
        if (mine) {
        for (uint32_t p=0; p<2; ++p) for (uint32_t h=0; h<2; ++h) mask(store+mask_at(p, h), 32*i+16*h, false, ratio, panels[p]);
        nn::mark(7);
        cb_wait_front(16, 16);
        for (uint32_t p=0; p<2; ++p)                            // the first panel may end before this group: nobody there would take the word back
            if (32*i<panels[p].end/ratio) noc_semaphore_inc(at(p*heads, box+READY+4*(5+i)), 1);
        nn::mark(8);
        }
    } else if (i<owners-1) {
        until(box+TOLD, 1);
        clear(box+TOLD);
    }
    noc_async_atomic_barrier();
    until(box+DONE, consumers);
    clear(box+DONE);
    if (mine) cb_pop_front(16, 16);
    nn::mark(9);
#endif
#else
    const uint32_t which=i/heads, head=i%heads, first=PANELS+which*EACH;
#if !GRAPH_SIDE
    cb_reserve_back(8, 1);
    cb_reserve_back(2, 16);
    const uint32_t line=get_write_ptr(8);
    noc_async_read_one_packet(graph_mem(SINKS, 256).get_noc_addr(0, graph_arg(PART)*64), line, 64);
    queries(first+Q, head, get_write_ptr(2), 0, 4);             // half on each NoC: 5, 6 or all 8 banks on this one take 26, 58 and 98 us longer
    nn::mark(1);
    until(box+TOLD, 1);
    clear(box+TOLD);
    nn::mark(2);
    const uint32_t groups=5+(told(which).end/ratio+31)/32;
    noc_async_read_barrier();
    nn::mark(3);
    auto* words=nn::words(line);
    words[1]=words[head];
    words[0]=groups;
    cb_push_back(8, 1);
    until(box+SIDE, 1);                                         // the other side has read its part
    clear(box+SIDE);
    cb_push_back(2, 16);
    nn::mark(4);

    // The first consumer of a panel reads a group from its owners, as soon as they have it, and each other one from the one before it in a binary tree: 32
    // cores that read a group from the same one would wait 24 us for it. HAD: how many groups the one before has. TAKEN: how many each of the two behind
    // has read here.
    const uint32_t panel0=which*heads, had=box+HAD, taken=box+TAKEN;
    const uint32_t behind=(2*head+1<heads)+(2*head+2<heads);
    const uint64_t before=head ? at(panel0+(head-1)/2, 0) : 0;
    for (uint32_t t=0; t<groups; ++t) {
        cb_reserve_back(3, 16);
        cb_reserve_back(4, 1);
        if (t>1) for (uint32_t k=0; k<behind; ++k) until(taken+16*k, t-1);      // there is room for two
        const uint32_t dst=get_write_ptr(3), hidden=get_write_ptr(4);
        if (head) {
            until(had, t+1);
            for (uint32_t k=0; k<8; ++k) noc_async_read_one_packet(before+dst+8192*k, dst+8192*k, 8192);
            noc_async_read_one_packet(before+hidden, hidden, 4096);
        } else {
            const uint32_t ready=box+READY+4*t;
            until(ready, t<5 ? 2 : 1);
            clear(ready);
            if (t==0) nn::mark(5);
            for (uint32_t h=0; h<2; ++h) {
                const auto src=at(consumers+(t<5 ? which*halves+2*t+h : t-5), 0);
                if (t<5) for (uint32_t k=0; k<16; ++k) noc_async_read_one_packet(src+store+2048*k, dst+4096*k+2048*h, 2048);
                else for (uint32_t k=4*h; k<4*h+4; ++k) noc_async_read_one_packet(src+get_read_ptr(16)+8192*k, dst+8192*k, 8192);
                const uint32_t hides=store+(t<5 ? MASKS : mask_at(which, h));
                for (uint32_t face=0; face<2; ++face) noc_async_read_one_packet(src+hides+1024*face, hidden+2048*face+1024*h, 1024);
            }
        }
        noc_async_read_barrier();
        if (head) noc_semaphore_inc(at(panel0+(head-1)/2, taken+16*((head+1)%2)), 1);
        cb_push_back(3, 16);
        cb_push_back(4, 1);
        for (uint32_t k=1; k<=behind; ++k) noc_semaphore_inc(at(panel0+2*head+k, had), 1);
        nn::mark(t<4 ? 6+t : 10);
    }
    for (uint32_t k=0; k<behind; ++k) until(taken+16*k, groups);
    for (uint32_t k=0; k<3; ++k) clear(had+16*k);
    for (uint32_t p=0; p<owners; ++p) noc_semaphore_inc(at(consumers+p, box+DONE), 1);
    noc_async_atomic_barrier();
    nn::mark(11);
    // The phases of the inverse rotation: a column of tiles for all heads.
    const auto coeff=graph_mem(first+COEFF, 512);
    for (uint32_t col=0; col<2; ++col) {
        cb_reserve_back(5, 1);
        for (uint32_t r=0; r<32; ++r) for (uint32_t f=0; f<2; ++f)
            noc_async_read(coeff.get_noc_addr(r, 128*col+64*f), get_write_ptr(5)+(r/16*32+f*16+r%16)*64, 64);
        noc_async_read_barrier();
        cb_push_back(5, 1);
    }
    nn::mark(12);
#else
    queries(first+Q, head, get_write_ptr(2), 4, 8);
    nn::mark(1);
    noc_async_read_barrier();
    *nn::words(box+SIDE)=1;
    nn::mark(2);
    cb_wait_front(17, 1);                                       // so the first side has been told what the table says
    nn::mark(3);
    const FlashPanel panel=told(which);
    const auto out=graph_mem(first+OUT, 2048);
    for (uint32_t k=0; k<16; ++k) {
        cb_wait_front(17, 1);
        noc_async_write(panel.clean(get_read_ptr(17)), out.get_noc_addr(16*head+k), 2048);
        noc_async_write_barrier();
        cb_pop_front(17, 1);
    }
    nn::mark(4);
#endif
#endif
}
